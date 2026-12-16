"""Shared helpers for the diagnostic analysis scripts (no training of the network).

Model loading, audio preprocessing (fixed length, repeat-padding) and the score convention are
imported unchanged from scripts/eval_eer.py:
  - 16 kHz mono, first 64 600 samples (~4 s), repeated if shorter (eval_eer.pad);
  - score = out[:, 1], higher = more bona fide; label 1 = bona fide, 0 = spoof.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Callable, Iterable, Sequence

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    import torch
    from torch.utils.data import DataLoader

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts"))
import eval_eer  # noqa: E402  (teammates' script, imported as is)


SAMPLE_RATE: int = eval_eer.SR
MODEL_INPUT_SAMPLES: int = eval_eer.CUT
SEED = 7030

DEFAULT_OUTPUT_DIRECTORY = REPOSITORY_ROOT / "outputs" / "analyse_diagnostic"
DEFAULT_ASVSPOOF_ROOT = REPOSITORY_ROOT / "data" / "LA"
DEFAULT_SSL_REPOSITORY = DEFAULT_OUTPUT_DIRECTORY / "external" / "SSL_Anti-spoofing"
DEFAULT_WEIGHTS = DEFAULT_OUTPUT_DIRECTORY / "poids" / "Best_LA_model_for_DF.pth"

MLITW_PATH_PREFIX = "hf:nccm2p2/ML-ITW:eval:"
MIN_CLIPS_PER_CLASS = 100  # below this, a cell is flagged as unreliable

TRANSFORMER_LAYERS = [4, 8, 12, 16, 20, 24]
REPRESENTATIONS = ["conv"] + [f"l{layer}" for layer in TRANSFORMER_LAYERS] + ["aasist"]
# Representations the corpus comparison puts forward (and the only ones of its costliest analyses)
KEY_REPRESENTATIONS = ["l8", "l24", "aasist"]

# Corpus comparison (étapes 2 à 5): the four corpora, in display order
ANALYSIS_CORPORA = ["asv19_train", "scl_train", "itw", "mlitw"]
CORPUS_NAME = {"asv19_train": "ASVspoof", "scl_train": "SpoofCeleb", "itw": "In-the-Wild",
               "mlitw": "ML-ITW", "asv19_eval": "ASVspoof eval"}
# Generator family of each SpoofCeleb training attack (Jung et al., SpoofCeleb)
SPOOFCELEB_FAMILY = {"A01": "VITS", "A02": "jetons", "A03": "jetons", "A04": "jetons",
                     "A05": "GradTTS", "A06": "GradTTS", "A07": "GradTTS",
                     "A08": "MatchaTTS", "A09": "MatchaTTS", "A10": "MatchaTTS"}



# ================================================================ arguments, seeds, folders


# Adds the options shared by every script; with_model_options adds the model and loader options.
def add_common_arguments(
    parser: argparse.ArgumentParser, with_model_options: bool = False
) -> argparse.ArgumentParser:
    parser.add_argument("--out", default=str(DEFAULT_OUTPUT_DIRECTORY), help="dossier de sorties (hors git)")
    parser.add_argument("--limit", type=int, default=None,
                        help="essai rapide : N extraits par groupe, sorties dans <out>/essai_limitN")
    parser.add_argument("--seed", type=int, default=SEED)

    if with_model_options:
        parser.add_argument("--ssl-repo", default=str(DEFAULT_SSL_REPOSITORY), help="dépôt SSL_Anti-spoofing")
        parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="Best_LA_model_for_DF.pth")
        parser.add_argument("--device", default=None, help="cuda, mps ou cpu (défaut : détection)")
        parser.add_argument("--batch", type=int, default=8)
        # On MPS (M2 Pro), loader workers compete with the GPU host thread: 21 clips/s with 0
        # workers against 9 with 2. Raise it on CUDA machines.
        parser.add_argument("--workers", type=int, default=0)

    return parser


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


# Root of the outputs; --limit runs go to a separate subfolder so real runs stay clean.
def output_root(arguments: argparse.Namespace) -> Path:
    directory = Path(arguments.out)
    if arguments.limit:
        directory = directory / f"essai_limit{arguments.limit}"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def output_subdirectory(arguments: argparse.Namespace, *parts: str) -> Path:
    directory = output_root(arguments).joinpath(*parts)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


# Per-clip caches (scores, durations, embeddings) are shared by trial and real runs:
# a clip gives the same result whatever the run, so a trial already fills the cache.
def cache_directory(arguments: argparse.Namespace, *parts: str) -> Path:
    directory = Path(arguments.out).joinpath("cache", *parts)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


# Concatenates every part_*.parquet of a cache folder (None if the folder holds no part yet).
def read_cached_parts(folder: Path | str) -> pd.DataFrame | None:
    part_files = sorted(Path(folder).glob("part_*.parquet"))
    if not part_files:
        return None
    return pd.concat([pd.read_parquet(part_file) for part_file in part_files], ignore_index=True)


def next_part_path(folder: Path | str) -> Path:
    existing_part_count = len(list(Path(folder).glob("part_*.parquet")))
    return Path(folder) / f"part_{existing_part_count:05d}.parquet"


def manifest_path(arguments: argparse.Namespace) -> Path:
    return output_root(arguments) / "manifest.parquet"


# The speaker split is shared by trial and real runs
def speaker_split_path(arguments: argparse.Namespace) -> Path:
    return Path(arguments.out) / "decoupage_mlitw_locuteurs.csv"


# Atomic write: a run interrupted mid-write never leaves a truncated file behind.
def write_parquet(frame: pd.DataFrame, path: Path | str) -> None:
    temporary_path = Path(str(path) + ".tmp")
    frame.to_parquet(temporary_path, index=False)
    os.replace(temporary_path, path)


def write_csv(frame: pd.DataFrame, path: Path | str, **to_csv_options: Any) -> None:
    temporary_path = Path(str(path) + ".tmp")
    frame.to_csv(temporary_path, **to_csv_options)
    os.replace(temporary_path, path)


def load_manifest(arguments: argparse.Namespace) -> pd.DataFrame:
    path = manifest_path(arguments)
    if not path.exists():
        limit_option = f" --limit {arguments.limit}" if arguments.limit else ""
        sys.exit(f"Manifeste absent : {path}. Lance d'abord analysis/build_manifest.py" + limit_option)
    return pd.read_parquet(path)


# Each script writes its section of resume.md; make_summary.py assembles them.
def write_summary_fragment(arguments: argparse.Namespace, name: str, text: str) -> None:
    summary_directory = output_subdirectory(arguments, "resume")
    (summary_directory / f"{name}.md").write_text(text.strip() + "\n", encoding="utf-8")


def save_json(content: Any, path: Path | str) -> None:
    Path(path).write_text(json.dumps(content, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


class Timer:
    def __init__(self) -> None:
        self.start_time = time.time()

    def __str__(self) -> str:
        elapsed_seconds = time.time() - self.start_time
        return f"{elapsed_seconds / 60:.1f} min" if elapsed_seconds > 90 else f"{elapsed_seconds:.1f} s"



# ================================================================ device and model


def detect_device(requested_device: str | None = None) -> str:
    import torch

    if requested_device:
        return requested_device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(arguments: argparse.Namespace) -> tuple[torch.nn.Module, str]:
    device = detect_device(arguments.device)
    model = eval_eer.build_model(arguments.ssl_repo, arguments.weights, device)
    return model, device



# ================================================================ audio


_MLITW_DATASET = None


# ML-ITW from the Hugging Face cache, audio not decoded (eval_eer.load_mlitw, unchanged).
def mlitw_dataset() -> Any:
    global _MLITW_DATASET
    if _MLITW_DATASET is None:
        _MLITW_DATASET = eval_eer.load_mlitw(None)
    return _MLITW_DATASET


def is_huggingface_path(path: str | Path) -> bool:
    return str(path).startswith(MLITW_PATH_PREFIX)


def huggingface_index(path: str | Path) -> int:
    return int(str(path)[len(MLITW_PATH_PREFIX):])


# Waveform before crop and pad, mono, resampled to target_sample_rate (None = native rate).
# Same decoding as eval_eer: librosa.load for files (FileSet), soundfile + librosa.resample
# for ML-ITW bytes (HFSet). Returns (waveform, output sample rate, native sample rate).
def read_waveform(
    path: str | Path, target_sample_rate: int | None = SAMPLE_RATE
) -> tuple[np.ndarray, int, int]:
    import librosa
    import soundfile

    if is_huggingface_path(path):
        audio_entry = mlitw_dataset()[huggingface_index(path)]["file"]
        if audio_entry.get("bytes"):
            waveform, sample_rate = soundfile.read(io.BytesIO(audio_entry["bytes"]), dtype="float32", always_2d=False)
        else:
            waveform, sample_rate = soundfile.read(audio_entry["path"], dtype="float32", always_2d=False)

        if waveform.ndim > 1:
            waveform = waveform.mean(axis=1)

        native_sample_rate = sample_rate
        if target_sample_rate and sample_rate != target_sample_rate:
            waveform = librosa.resample(waveform, orig_sr=sample_rate, target_sr=target_sample_rate)
            sample_rate = target_sample_rate
        return waveform.astype(np.float32), sample_rate, native_sample_rate

    native_sample_rate = soundfile.info(path).samplerate
    waveform, sample_rate = librosa.load(path, sr=target_sample_rate)
    return waveform.astype(np.float32), sample_rate, native_sample_rate


# Fixed-length model input, exactly as eval_eer (no crop, eval_eer.pad). The optional transform, f(waveform),
# changes the decoded 16 kHz audio before the crop / repeat (e.g. degrade_itw.niveau_rms, étape 13).
def model_input_waveform(path: str | Path, transform: Callable[[np.ndarray], np.ndarray] | None = None) -> np.ndarray:
    waveform, _, _ = read_waveform(path, SAMPLE_RATE)
    if transform is not None:
        waveform = np.asarray(transform(waveform), dtype=np.float32)
    return eval_eer.pad(waveform)


# torch Dataset over manifest rows: yields (waveform of 64 600 samples, row position).
class ManifestAudioDataset:
    def __init__(self, paths: Iterable[str], transform: Callable[[np.ndarray], np.ndarray] | None = None) -> None:
        self.paths = list(paths)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, position: int) -> tuple[torch.Tensor, int]:
        import torch

        return torch.tensor(model_input_waveform(self.paths[position], self.transform), dtype=torch.float32), position


def make_audio_loader(paths: Iterable[str], batch_size: int, worker_count: int,
                      transform: Callable[[np.ndarray], np.ndarray] | None = None) -> DataLoader:
    from torch.utils.data import DataLoader

    # fork-safe enough: the HF dataset is memory-mapped and reopened lazily in each worker
    return DataLoader(ManifestAudioDataset(paths, transform), batch_size=batch_size, shuffle=False,
                      num_workers=worker_count, persistent_workers=False)



# ================================================================ metrics


def compute_eer(labels: Sequence[int] | np.ndarray | pd.Series, scores: Sequence[float] | np.ndarray | pd.Series) -> float:
    return eval_eer.compute_eer(np.asarray(labels), np.asarray(scores))


# EER and the threshold where FAR ~ FRR (same rule as eval_eer.compute_eer).
def compute_eer_and_threshold(labels: np.ndarray | pd.Series, scores: np.ndarray | pd.Series) -> tuple[float, float]:
    from sklearn.metrics import roc_curve

    false_positive_rate, true_positive_rate, thresholds = roc_curve(labels, scores, pos_label=1)
    false_negative_rate = 1 - true_positive_rate
    crossing = np.nanargmin(np.abs(false_negative_rate - false_positive_rate))
    equal_error_rate = (false_positive_rate[crossing] + false_negative_rate[crossing]) / 2
    return float(equal_error_rate), float(thresholds[crossing])


def compute_auc(labels: np.ndarray | pd.Series, scores: np.ndarray | pd.Series) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(labels, scores))


# Row positions of each speaker (or other group) of the frame, in sorted group order.
def group_members(frame: pd.DataFrame, group_column: str = "speaker") -> list[np.ndarray]:
    groups = frame[group_column].astype(str).to_numpy()
    unique_groups, group_of_row = np.unique(groups, return_inverse=True)
    return [np.flatnonzero(group_of_row == group) for group in range(len(unique_groups))]


# Draws as many groups as there are, with replacement, and returns the row positions of the draw.
def resample_groups(members: list[np.ndarray], random_generator: np.random.Generator) -> np.ndarray:
    drawn_groups = random_generator.integers(0, len(members), len(members))
    return np.concatenate([members[group] for group in drawn_groups])


# 95 % percentile interval of statistic(resampled frame), resampling speakers with replacement.
# Draws where a class is missing are skipped; the number of valid draws is returned.
def speaker_bootstrap(
    frame: pd.DataFrame,
    statistic: Callable[[pd.DataFrame], float],
    bootstrap_draws: int = 1000,
    seed: int = SEED,
    group_column: str = "speaker",
) -> tuple[float, float, int]:
    random_generator = np.random.default_rng(seed)
    members = group_members(frame, group_column)
    labels = frame["label"].to_numpy()

    values = []
    for _ in range(bootstrap_draws):
        drawn_rows = resample_groups(members, random_generator)
        if labels[drawn_rows].min() == labels[drawn_rows].max():
            continue
        values.append(statistic(frame.iloc[drawn_rows]))

    if not values:
        return np.nan, np.nan, 0
    lower_bound, upper_bound = np.percentile(values, [2.5, 97.5])
    return float(lower_bound), float(upper_bound), len(values)


def format_percent(value: float | None, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return f"{100 * value:.{digits}f}"


# "12.3 [10.1 ; 14.5]" from row[key] and its interval columns (default <key>_ic_bas, <key>_ic_haut).
def format_with_interval(
    row: pd.Series | dict, key: str, lower_key: str | None = None, upper_key: str | None = None
) -> str:
    if pd.isna(row.get(key)):
        return "—"
    lower_bound = row.get(lower_key or f"{key}_ic_bas")
    upper_bound = row.get(upper_key or f"{key}_ic_haut")
    interval = "" if pd.isna(lower_bound) else f" [{format_percent(lower_bound, 1)} ; {format_percent(upper_bound, 1)}]"
    return format_percent(row[key], 1) + interval



# ================================================================ subsampling (C1, A4)


# At most max_per_class rows per label, spread evenly over the strata column.
def stratified_subsample(
    frame: pd.DataFrame, max_per_class: int, seed: int, strata_column: str
) -> pd.DataFrame:
    random_generator = np.random.default_rng(seed)
    kept_indices = []

    for _, class_rows in frame.groupby("label"):
        if len(class_rows) <= max_per_class:
            kept_indices.append(class_rows.index.to_numpy())
            continue

        shuffled_indices_per_stratum = {
            stratum: random_generator.permutation(stratum_rows.index.to_numpy())
            for stratum, stratum_rows in class_rows.groupby(strata_column, dropna=False)
        }
        stratum_sizes = {stratum: len(indices) for stratum, indices in shuffled_indices_per_stratum.items()}
        taken_per_stratum = {stratum: 0 for stratum in shuffled_indices_per_stratum}

        # Round-robin over the strata until the quota is filled: small strata are kept whole
        remaining_quota = max_per_class
        while remaining_quota > 0:
            open_strata = [stratum for stratum in shuffled_indices_per_stratum
                           if taken_per_stratum[stratum] < stratum_sizes[stratum]]
            share = max(1, remaining_quota // len(open_strata))
            for stratum in open_strata:
                taken_now = min(share, stratum_sizes[stratum] - taken_per_stratum[stratum], remaining_quota)
                taken_per_stratum[stratum] += taken_now
                remaining_quota -= taken_now
                if remaining_quota == 0:
                    break

        chosen_indices = [indices[:taken_per_stratum[stratum]]
                          for stratum, indices in shuffled_indices_per_stratum.items()]
        kept_indices.append(np.concatenate(chosen_indices))

    return frame.loc[np.sort(np.concatenate(kept_indices))]


# C1 subset: per corpus and class, ML-ITW (diagnostic only) by language, ASVspoof by attack.
def embedding_subset(manifest: pd.DataFrame, max_per_class: int, seed: int) -> pd.DataFrame:
    subsets = []
    for corpus, corpus_rows in manifest.groupby("corpus"):
        if corpus == "mlitw":
            corpus_rows = corpus_rows[corpus_rows.partie == "diagnostic"]
            strata_column = "language"
        elif corpus.startswith("asv19"):
            strata_column = "attack"
        else:
            strata_column = "speaker"
        subsets.append(stratified_subsample(corpus_rows, max_per_class, seed, strata_column))
    return pd.concat(subsets).sort_values("uid").reset_index(drop=True)


# Speaker identifier unique across corpora (two corpora may reuse a speaker name), for grouped folds
# and bootstraps that mix corpora.
def corpus_speaker(frame: pd.DataFrame) -> pd.Series:
    return frame.corpus.astype(str) + ":" + frame.speaker.astype(str)


# Runs function(item) for every item, in parallel processes (joblib), keeping the order.
def parallel_map(function: Callable[[Any], Any], items: Sequence[Any], job_count: int) -> list[Any]:
    if job_count <= 1 or len(items) <= 1:
        return [function(item) for item in items]
    from joblib import Parallel, delayed

    return Parallel(n_jobs=job_count)(delayed(function)(item) for item in items)


# List of uids from a .parquet or .csv file with a "uid" column.
def read_uid_list(path: Path | str) -> list[str]:
    path = Path(path)
    frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    return frame.uid.astype(str).tolist()


# Threshold at the EER of ASVspoof 2019 LA eval (clips scored by score.py).
def asvspoof_eer_threshold(manifest: pd.DataFrame) -> float:
    asvspoof_eval = manifest[(manifest.corpus == "asv19_eval")
                             & manifest.get("score_utilise", False)
                             & manifest.score.notna()]
    _, threshold = compute_eer_and_threshold(asvspoof_eval.label, asvspoof_eval.score)
    return threshold



# ================================================================ figures


CATEGORICAL_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
OTHER_COLOR = "#6f6e69"
CLASS_COLOR = {1: CATEGORICAL_COLORS[0], 0: CATEGORICAL_COLORS[1]}
CLASS_NAME = {1: "vrai", 0: "faux"}
CLASS_NAME_PLURAL = {1: "vrais", 0: "faux"}


def setup_matplotlib() -> ModuleType:
    # Notebooks export MPLBACKEND=module://matplotlib_inline..., which this environment lacks.
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as pyplot

    pyplot.rcParams.update({
        "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
        "axes.edgecolor": "#b9b8b2", "axes.labelcolor": "#0b0b0b", "text.color": "#0b0b0b",
        "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.grid": True,
        "grid.color": "#e7e6e1", "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10, "legend.frameon": False,
        "lines.linewidth": 2, "savefig.dpi": 150, "savefig.bbox": "tight",
    })
    return pyplot


# Fixed order (by frequency, then name); beyond max_named, values fold into 'autres'.
# Returns the folded values and the {value: color} mapping.
def category_colors(values: Iterable, max_named: int = 7) -> tuple[np.ndarray, dict[Any, str]]:
    filled_values = pd.Series(values).fillna("n/a")
    counts = filled_values.value_counts()
    named_values = sorted(counts.index[:max_named], key=lambda value: (-counts[value], str(value)))
    mapping = {value: CATEGORICAL_COLORS[position] for position, value in enumerate(named_values)}

    folded_values = filled_values.map(lambda value: value if value in mapping else "autres")
    if (folded_values == "autres").any():
        mapping["autres"] = OTHER_COLOR
    return folded_values.to_numpy(), mapping
