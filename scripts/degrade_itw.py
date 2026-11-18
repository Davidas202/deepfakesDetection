"""Piste B : dégradation contrôlée d'In-the-Wild.

On applique à In-the-Wild une transformation à la fois (compression, bande limitée,
redécoupage par VAD, niveau), identique pour les vrais et les faux, et on mesure ce qui
fait tomber le modèle. Rien n'est écrit sur le disque à part les scores : chaque extrait
est dégradé à la volée.

Pour chaque condition : EER (avec intervalle à 95 % par bootstrap sur les locuteurs), AUC,
et taux de vrais rejetés / faux acceptés au seuil EER du dev ASVspoof 2019 (--dev).

Exemple :
  python scripts/degrade_itw.py --root data/release_in_the_wild \\
      --repo external/SSL_Anti-spoofing --weights poids/Best_LA_model_for_DF.pth \\
      --tag tak --dev scores/tak_dev.csv --subset 8000

Les scores vont dans <out_dir>/<tag>_<condition>.csv ; une condition déjà calculée est
réutilisée. Le résumé va dans <out_dir>/<tag>_resume.csv.
"""
import argparse
import csv
import os
import random
import subprocess
import sys
from pathlib import Path

import librosa
import numpy as np
import torch
from scipy.signal import resample_poly
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from augment import apply_codec, find_ffmpeg  # noqa: E402
from eval_eer import SR, build_model, compute_eer, pad  # noqa: E402
from seuil_fixe import lire, seuil_eer, taux  # noqa: E402

FFMPEG, OPUS_ENCODER = find_ffmpeg()


# ================================================================ transformations
# Toutes déterministes : un même extrait reçoit toujours la même dégradation.

def aac(bitrate):
    # AAC (encodeur interne de ffmpeg), le format audio de YouTube, TikTok, Douyin, etc.
    def f(x):
        pcm = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
        raw = ["-f", "s16le", "-ar", str(SR), "-ac", "1"]
        run = lambda args, data: subprocess.run(
            [FFMPEG, "-loglevel", "error", *args], input=data,
            capture_output=True, check=True).stdout
        enc = run([*raw, "-i", "pipe:0", "-c:a", "aac", "-b:a", bitrate, "-f", "adts", "pipe:1"], pcm)
        dec = run(["-i", "pipe:0", *raw, "pipe:1"], enc)
        y = np.frombuffer(dec, dtype="<i2").astype(np.float32) / 32768
        if len(y) < len(x):
            y = np.pad(y, (0, len(x) - len(y)))
        return y[:len(x)]
    return f


def mp3(bitrate):
    return lambda x: apply_codec(x, "mp3", bitrate, FFMPEG)


def opus(bitrate):
    return lambda x: apply_codec(x, "opus", bitrate, FFMPEG, OPUS_ENCODER)


def bande_8k(x):
    # Rééchantillonné à 8 kHz puis ramené à 16 kHz : plus rien au-dessus de 4 kHz.
    y = resample_poly(resample_poly(x, 1, 2), 2, 1)
    return y[:len(x)].astype(np.float32)


def niveau_rms(x, dbfs=-23.0):
    # Même niveau RMS pour tous les extraits (ML-ITW : faux plus forts de 3,6 dB en médiane).
    rms = np.sqrt(np.mean(x ** 2) + 1e-10)
    y = x * (10 ** (dbfs / 20) / rms)
    peak = np.max(np.abs(y))
    return (y / peak if peak > 1.0 else y).astype(np.float32)


_VAD = None


def vad(x):
    # Silero VAD, mêmes réglages que build_mirror_pairs.py (défauts, speech_pad_ms=0) :
    # on garde du début de la première parole à la fin de la dernière.
    global _VAD
    from silero_vad import get_speech_timestamps, load_silero_vad
    if _VAD is None:
        torch.set_num_threads(1)
        _VAD = load_silero_vad()
    ts = get_speech_timestamps(torch.from_numpy(np.ascontiguousarray(x)), _VAD,
                               sampling_rate=SR, speech_pad_ms=0)
    if not ts:
        return x
    return x[ts[0]["start"]:ts[-1]["end"]]


CONDITIONS = {
    "ref": [],
    "aac128": [aac("128k")],
    "aac64": [aac("64k")],
    "mp3_32": [mp3("32k")],
    "opus_16": [opus("16k")],
    "bande_8k": [bande_8k],
    "niveau": [niveau_rms],
    "vad": [vad],
    "vad_aac64": [vad, aac("64k")],
}


# ================================================================ données

def load_itw(root):
    items = []
    with open(os.path.join(root, "meta.csv")) as f:
        for row in csv.DictReader(f):
            items.append((row["file"], os.path.join(root, row["file"]),
                          1 if row["label"] == "bona-fide" else 0, row["speaker"]))
    return items


def subset_by_speaker(items, n, seed):
    # Même fraction pour chaque locuteur, graine fixe : tous les locuteurs restent représentés.
    if not n or n >= len(items):
        return items
    rng = random.Random(seed)
    frac = n / len(items)
    by_speaker = {}
    for i, it in enumerate(items):
        by_speaker.setdefault(it[3], []).append(i)
    keep = []
    for speaker in sorted(by_speaker):
        idx = by_speaker[speaker]
        rng.shuffle(idx)
        keep += idx[:max(1, round(frac * len(idx)))]
    return [items[i] for i in sorted(keep)]


class DegradedSet(Dataset):
    def __init__(self, items, transforms):
        self.items, self.transforms = items, transforms

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        _, path, y, _ = self.items[i]
        x, _ = librosa.load(path, sr=SR)
        for t in self.transforms:
            x = t(np.asarray(x, dtype=np.float32))
        return torch.tensor(pad(x), dtype=torch.float32), y, i


# ================================================================ mesures

def bootstrap_eer(labels, scores, speakers, n=200, seed=0):
    rng = np.random.default_rng(seed)
    uniq = np.unique(speakers)
    idx = {s: np.where(speakers == s)[0] for s in uniq}
    vals = []
    for _ in range(n):
        ii = np.concatenate([idx[s] for s in rng.choice(uniq, len(uniq), replace=True)])
        if len(set(labels[ii])) == 2:
            vals.append(compute_eer(labels[ii], scores[ii]))
    return np.percentile(vals, [2.5, 97.5])


def read_scores(path):
    labels, scores, speakers = [], [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            labels.append(int(row["label"]))
            scores.append(float(row["score_authentique"]))
            speakers.append(row["speaker"])
    return np.array(labels), np.array(scores), np.array(speakers)


# ================================================================ main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="dossier release_in_the_wild (avec meta.csv)")
    p.add_argument("--repo", required=True, help="chemin du dépôt SSL_Anti-spoofing")
    p.add_argument("--weights", required=True)
    p.add_argument("--tag", required=True, help="nom du modèle : tak, aug, noaug")
    p.add_argument("--dev", required=True, help="scores du dev ASVspoof 2019 (pour le seuil)")
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    p.add_argument("--subset", type=int, default=8000, help="nombre d'extraits (0 = tout In-the-Wild)")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--out_dir", default="scores/piste_b")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()

    if FFMPEG is None:
        sys.exit("ffmpeg introuvable (MP3 et Opus requis) : module load ffmpeg/7.1.1")
    os.makedirs(a.out_dir, exist_ok=True)
    items = subset_by_speaker(load_itw(a.root), a.subset, a.seed)
    n_speakers = len({it[3] for it in items})
    print(f"In-the-Wild : {len(items)} extraits, {n_speakers} locuteurs  |  ffmpeg : {FFMPEG}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = None
    for cond in a.conditions:
        path = os.path.join(a.out_dir, f"{a.tag}_{cond}.csv")
        if os.path.exists(path) and os.path.getsize(path) > 0:
            print(f"=== {cond} : {path} existe, réutilisé ===")
            continue
        print(f"=== {cond} ===")
        if model is None:
            model = build_model(a.repo, a.weights, device)
        loader = DataLoader(DegradedSet(items, CONDITIONS[cond]), batch_size=a.batch,
                            shuffle=False, num_workers=a.workers)
        rows = []
        with torch.no_grad():
            for x, _, idx in tqdm(loader):
                out = model(x.to(device))[:, 1].cpu().numpy().ravel()
                for i, s in zip(idx.tolist(), out.tolist()):
                    utt, _, y, speaker = items[i]
                    rows.append((utt, y, s, speaker))
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["utt", "label", "score_authentique", "speaker"])
            w.writerows(rows)

    seuil, eer_dev = seuil_eer(*lire(a.dev))
    print(f"\nModèle : {a.tag}   Seuil (EER du dev) : {seuil:.4f}   EER dev : {100 * eer_dev:.2f} %\n")
    head = f"{'Condition':<12} {'EER':>7} {'IC 95 %':>16} {'AUC':>6} {'Vrais rejetés':>14} {'Faux acceptés':>14}"
    print(head)
    summary = []
    for cond in a.conditions:
        labels, scores, speakers = read_scores(os.path.join(a.out_dir, f"{a.tag}_{cond}.csv"))
        eer = compute_eer(labels, scores)
        lo, hi = bootstrap_eer(labels, scores, speakers)
        auc = roc_auc_score(labels, scores)
        frr, far, _, _ = taux(labels, scores, seuil)
        print(f"{cond:<12} {100 * eer:>6.2f}% [{100 * lo:>5.1f} ; {100 * hi:>5.1f}] {100 * auc:>6.2f} "
              f"{100 * frr:>13.2f}% {100 * far:>13.2f}%")
        summary.append([cond, eer, lo, hi, auc, frr, far])
    with open(os.path.join(a.out_dir, f"{a.tag}_resume.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "eer", "eer_ic_bas", "eer_ic_haut", "auc", "vrais_rejetes", "faux_acceptes"])
        w.writerows(summary)


if __name__ == "__main__":
    main()