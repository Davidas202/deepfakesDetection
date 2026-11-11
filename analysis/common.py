"""Shared helpers for the diagnostic analysis scripts (no training of the network).

Model loading, audio preprocessing (fixed length, repeat-padding) and the score convention are
imported unchanged from scripts/eval_eer.py:
  - 16 kHz mono, first 64 600 samples (~4 s), repeated if shorter (eval_eer.pad);
  - score = out[:, 1], higher = more bona fide; label 1 = bona fide, 0 = spoof.
"""
import io
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import eval_eer  # noqa: E402  (teammates' script, imported as is)

SR = eval_eer.SR
CUT = eval_eer.CUT
SEED = 7030
DEFAULT_OUT = REPO / "outputs" / "analyse_diagnostic"
DEFAULT_ASV = REPO / "data" / "LA"
DEFAULT_SSL = DEFAULT_OUT / "external" / "SSL_Anti-spoofing"
DEFAULT_WEIGHTS = DEFAULT_OUT / "poids" / "Best_LA_model_for_DF.pth"
MLITW_PREFIX = "hf:nccm2p2/ML-ITW:eval:"
MIN_PER_CLASS = 100  # below this, a cell is flagged as unreliable
TRANSFORMER_LAYERS = [4, 8, 12, 16, 20, 24]
REPRESENTATIONS = ["conv"] + [f"l{k}" for k in TRANSFORMER_LAYERS] + ["aasist"]


# ---------------------------------------------------------------- arguments, seeds, folders

def add_common_args(p, model=False):
    p.add_argument("--out", default=str(DEFAULT_OUT), help="dossier de sorties (hors git)")
    p.add_argument("--limit", type=int, default=None,
                   help="essai rapide : N extraits par groupe, sorties dans <out>/essai_limitN")
    p.add_argument("--seed", type=int, default=SEED)
    if model:
        p.add_argument("--ssl-repo", default=str(DEFAULT_SSL), help="dépôt SSL_Anti-spoofing")
        p.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="Best_LA_model_for_DF.pth")
        p.add_argument("--device", default=None, help="cuda, mps ou cpu (défaut : détection)")
        p.add_argument("--batch", type=int, default=8)
        # On MPS (M2 Pro), loader workers compete with the GPU host thread: 21 clips/s with 0
        # workers against 9 with 2. Raise it on CUDA machines.
        p.add_argument("--workers", type=int, default=0)
    return p


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def base_dir(args):
    """Root of the outputs; --limit runs go to a separate subfolder so real runs stay clean."""
    d = Path(args.out)
    if args.limit:
        d = d / f"essai_limit{args.limit}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def sub_dir(args, *parts):
    d = base_dir(args).joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_dir(args, *parts):
    """Per-clip caches (scores, durations, embeddings) are shared by trial and real runs:
    a clip gives the same result whatever the run, so a trial already fills the cache."""
    d = Path(args.out).joinpath("cache", *parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def read_parts(folder):
    files = sorted(Path(folder).glob("part_*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else None


def next_part(folder):
    return Path(folder) / f"part_{len(list(Path(folder).glob('part_*.parquet'))):05d}.parquet"


def manifest_path(args):
    return base_dir(args) / "manifest.parquet"


def split_path(args):
    # The speaker split is shared by trial and real runs
    return Path(args.out) / "decoupage_mlitw_locuteurs.csv"


def write_parquet(df, path):
    tmp = Path(str(path) + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def write_csv(df, path, **kw):
    tmp = Path(str(path) + ".tmp")
    df.to_csv(tmp, **kw)
    os.replace(tmp, path)


def load_manifest(args):
    p = manifest_path(args)
    if not p.exists():
        sys.exit(f"Manifeste absent : {p}. Lance d'abord analysis/build_manifest.py"
                 + (f" --limit {args.limit}" if args.limit else ""))
    return pd.read_parquet(p)


def write_summary_fragment(args, name, text):
    """Each script writes its section of resume.md; make_summary.py assembles them."""
    d = sub_dir(args, "resume")
    (d / f"{name}.md").write_text(text.strip() + "\n", encoding="utf-8")


# ---------------------------------------------------------------- device and model

def detect_device(requested=None):
    import torch
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(args):
    device = detect_device(args.device)
    model = eval_eer.build_model(args.ssl_repo, args.weights, device)
    return model, device


# ---------------------------------------------------------------- audio

_MLITW = None


def mlitw_dataset():
    """ML-ITW from the Hugging Face cache, audio not decoded (eval_eer.load_mlitw, unchanged)."""
    global _MLITW
    if _MLITW is None:
        _MLITW = eval_eer.load_mlitw(None)
    return _MLITW


def is_hf(path):
    return str(path).startswith(MLITW_PREFIX)


def hf_index(path):
    return int(str(path)[len(MLITW_PREFIX):])


def read_raw(path, target_sr=SR):
    """Waveform before crop and pad, mono, resampled to target_sr (None = native rate).

    Same decoding as eval_eer: librosa.load for files (FileSet), soundfile + librosa.resample
    for ML-ITW bytes (HFSet). Returns (x, sr_out, native_sr).
    """
    import librosa
    import soundfile as sf
    if is_hf(path):
        a = mlitw_dataset()[hf_index(path)]["file"]
        if a.get("bytes"):
            x, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32", always_2d=False)
        else:
            x, sr = sf.read(a["path"], dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(axis=1)
        native = sr
        if target_sr and sr != target_sr:
            x = librosa.resample(x, orig_sr=sr, target_sr=target_sr)
            sr = target_sr
        return x.astype(np.float32), sr, native
    native = sf.info(path).samplerate
    x, sr = librosa.load(path, sr=target_sr)
    return x.astype(np.float32), sr, native


def model_input(path):
    """Fixed-length model input, exactly as eval_eer (no crop, eval_eer.pad)."""
    x, _, _ = read_raw(path, SR)
    return eval_eer.pad(x)


class ManifestAudio:
    """torch Dataset over manifest rows: (waveform 64 600, row position)."""

    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        import torch
        return torch.tensor(model_input(self.paths[i]), dtype=torch.float32), i


def make_loader(paths, batch, workers):
    from torch.utils.data import DataLoader
    # fork-safe enough: the HF dataset is memory-mapped and reopened lazily in each worker
    return DataLoader(ManifestAudio(paths), batch_size=batch, shuffle=False,
                      num_workers=workers, persistent_workers=False)


# ---------------------------------------------------------------- metrics

def eer(labels, scores):
    return eval_eer.compute_eer(np.asarray(labels), np.asarray(scores))


def eer_threshold(labels, scores):
    """EER and the threshold where FAR ~ FRR (same rule as eval_eer.compute_eer)."""
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2), float(thr[i])


def auc(labels, scores):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(labels, scores))


def speaker_bootstrap(df, stat, n_boot=1000, seed=SEED, group="speaker"):
    """95 % percentile interval of stat(df_resampled), resampling speakers with replacement.

    Draws where a class is missing are skipped; the number of valid draws is returned.
    """
    rng = np.random.default_rng(seed)
    groups = df[group].astype(str).to_numpy()
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    labels = df["label"].to_numpy()
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[g] for g in pick])
        if labels[idx].min() == labels[idx].max():
            continue
        vals.append(stat(df.iloc[idx]))
    if not vals:
        return np.nan, np.nan, 0
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi), len(vals)


def pct(v, digits=2):
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{100 * v:.{digits}f}"


# ---------------------------------------------------------------- subsampling (C1, A4)

def stratified_subsample(df, max_per_class, seed, strata):
    """At most max_per_class rows per label, spread evenly over the strata column."""
    rng = np.random.default_rng(seed)
    keep = []
    for _, g in df.groupby("label"):
        if len(g) <= max_per_class:
            keep.append(g.index.to_numpy())
            continue
        groups = {k: rng.permutation(v.index.to_numpy()) for k, v in g.groupby(strata, dropna=False)}
        # round-robin over strata until the quota is filled: small strata are kept whole
        quota, chosen = max_per_class, []
        sizes = {k: len(v) for k, v in groups.items()}
        take = {k: 0 for k in groups}
        while quota > 0:
            open_ = [k for k in groups if take[k] < sizes[k]]
            share = max(1, quota // len(open_))
            for k in open_:
                t = min(share, sizes[k] - take[k], quota)
                take[k] += t
                quota -= t
                if quota == 0:
                    break
        for k, v in groups.items():
            chosen.append(v[:take[k]])
        keep.append(np.concatenate(chosen))
    return df.loc[np.sort(np.concatenate(keep))]


def embedding_subset(man, max_per_class, seed):
    """C1 subset: per corpus and class, ML-ITW (diagnostic only) by language, ASVspoof by attack."""
    parts = []
    for corpus, g in man.groupby("corpus"):
        if corpus == "mlitw":
            g = g[g.partie == "diagnostic"]
            strata = "language"
        elif corpus.startswith("asv19"):
            strata = "attack"
        else:
            strata = "speaker"
        parts.append(stratified_subsample(g, max_per_class, seed, strata))
    return pd.concat(parts).sort_values("uid").reset_index(drop=True)


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def __str__(self):
        s = time.time() - self.t0
        return f"{s / 60:.1f} min" if s > 90 else f"{s:.1f} s"


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


# ---------------------------------------------------------------- figures

CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
OTHER = "#6f6e69"
CLASS_COLOR = {1: CATEGORICAL[0], 0: CATEGORICAL[1]}
CLASS_NAME = {1: "vrai", 0: "faux"}


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
        "axes.edgecolor": "#b9b8b2", "axes.labelcolor": "#0b0b0b", "text.color": "#0b0b0b",
        "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.grid": True,
        "grid.color": "#e7e6e1", "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10, "legend.frameon": False,
        "lines.linewidth": 2, "savefig.dpi": 150, "savefig.bbox": "tight",
    })
    return plt


def category_colors(values, max_named=7):
    """Fixed order (by frequency, then name); beyond max_named, values fold into 'autres'."""
    counts = pd.Series(values).fillna("n/a").value_counts()
    named = sorted(counts.index[:max_named], key=lambda v: (-counts[v], str(v)))
    mapping = {v: CATEGORICAL[i] for i, v in enumerate(named)}
    folded = pd.Series(values).fillna("n/a").map(lambda v: v if v in mapping else "autres")
    if (folded == "autres").any():
        mapping["autres"] = OTHER
    return folded.to_numpy(), mapping


def asv_threshold(man):
    """Threshold at the EER of ASVspoof 2019 LA eval (clips scored by score.py)."""
    asv = man[(man.corpus == "asv19_eval") & man.get("score_utilise", False) & man.score.notna()]
    return eer_threshold(asv.label, asv.score)[1]
