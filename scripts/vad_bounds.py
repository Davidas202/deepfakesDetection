"""Bornes de parole des extraits d'ASVspoof 2019 LA (train et dev), pour retirer les silences.

Pour chaque extrait, Silero VAD donne le début de la première parole et la fin de la dernière.
Les pauses à l'intérieur de la parole sont gardées : seuls les silences de début et de fin
seront retirés (train_aug.py --vad). Réglages : défauts de get_speech_timestamps, plus
speech_pad_ms (0 par défaut, comme la condition « vad » de la piste B), puis --pad_ms de marge
ajoutée de chaque côté (0 par défaut).

Le script résume aussi la durée des silences de début et de fin par classe (authentique /
synthétique), pour vérifier dans nos données ce que rapportent Müller et al. (2021).

Exemple :
  python scripts/vad_bounds.py --database_path data/LA --out data/vad_asv19.json
"""
import argparse
import csv
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

SR = 16000
_VAD = None
_ARGS = None


def _init(args):
    global _VAD, _ARGS
    import torch
    from silero_vad import load_silero_vad
    torch.set_num_threads(1)
    _VAD = load_silero_vad()
    _ARGS = args


def _bounds(item):
    import librosa
    import torch
    from silero_vad import get_speech_timestamps
    utt, path = item
    x, _ = librosa.load(path, sr=SR)
    n = len(x)
    ts = get_speech_timestamps(torch.from_numpy(np.ascontiguousarray(x)), _VAD,
                               sampling_rate=SR, speech_pad_ms=_ARGS.speech_pad_ms)
    if not ts:
        return utt, {"start": 0, "end": n, "n": n, "speech": False}
    pad = int(_ARGS.pad_ms * SR / 1000)
    start = max(0, ts[0]["start"] - pad)
    end = min(n, ts[-1]["end"] + pad)
    return utt, {"start": start, "end": end, "n": n, "speech": True}


def read_protocol(path, audio_dir):
    items, labels = [], {}
    with open(path) as f:
        for line in f:
            _, utt, _, _, key = line.split()
            items.append((utt, os.path.join(audio_dir, utt + ".flac")))
            labels[utt] = 1 if key == "bonafide" else 0
    return items, labels


def read_csv_list(path, audio_root):
    # subset_*.csv de spoofceleb_select.py : file, label (1 = authentique), path relatif à audio_root
    items, labels = [], {}
    with open(path) as f:
        for row in csv.DictReader(f):
            items.append((row["file"], os.path.join(audio_root, row["path"])))
            labels[row["file"]] = int(row["label"])
    return items, labels


def summarize(name, bounds, labels):
    print(f"\n{name}")
    print(f"{'Classe':<12} {'n':>6} {'début méd.':>11} {'début moy.':>11} {'fin méd.':>9} {'fin moy.':>9} {'sans parole':>12}")
    rows = []
    for cls, lab in (("authentique", 1), ("synthétique", 0)):
        b = [bounds[u] for u, y in labels.items() if y == lab and u in bounds]
        sp = [v for v in b if v["speech"]]
        if not sp:
            print(f"{cls:<12} {len(b):>6}   (aucun extrait de cette classe avec parole)")
            continue
        lead = np.array([v["start"] / SR for v in sp])
        trail = np.array([(v["n"] - v["end"]) / SR for v in sp])
        print(f"{cls:<12} {len(b):>6} {np.median(lead):>10.3f}s {lead.mean():>10.3f}s "
              f"{np.median(trail):>8.3f}s {trail.mean():>8.3f}s {len(b) - len(sp):>12}")
        rows.append({"partition": name, "classe": cls, "n": len(b),
                     "debut_mediane_s": float(np.median(lead)), "debut_moyenne_s": float(lead.mean()),
                     "fin_mediane_s": float(np.median(trail)), "fin_moyenne_s": float(trail.mean()),
                     "sans_parole": len(b) - len(sp)})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--database_path", default=None, help="dossier LA (ASVspoof2019_LA_train/, _dev/, protocoles)")
    p.add_argument("--csv", nargs="+", default=None,
                   help="à la place d'ASVspoof : listes CSV (subset_*.csv de SpoofCeleb)")
    p.add_argument("--audio_root", default=None, help="avec --csv : dossier auquel la colonne path est relative")
    p.add_argument("--out", default="data/vad_asv19.json")
    p.add_argument("--speech_pad_ms", type=int, default=0, help="speech_pad_ms de Silero")
    p.add_argument("--pad_ms", type=int, default=0, help="marge gardée avant et après la parole")
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    p.add_argument("--parts", nargs="+", default=["train", "dev"], choices=["train", "dev", "eval"],
                   help="partitions (eval : pour évaluer avec silences retirés, eval_eer.py --vad)")
    p.add_argument("--limit", type=int, default=0, help="essai : N premiers extraits de chaque partition")
    a = p.parse_args()

    if a.csv:
        if not a.audio_root:
            p.error("--csv demande --audio_root")
        parts = {Path(c).stem: read_csv_list(c, a.audio_root) for c in a.csv}
    elif not a.database_path:
        p.error("--database_path ou --csv est requis")
    base = Path(a.database_path) if a.database_path else None
    proto = base / "ASVspoof2019_LA_cm_protocols" if base else None
    protocols = {
        "train": ("ASVspoof2019.LA.cm.train.trn.txt", "ASVspoof2019_LA_train"),
        "dev": ("ASVspoof2019.LA.cm.dev.trl.txt", "ASVspoof2019_LA_dev"),
        "eval": ("ASVspoof2019.LA.cm.eval.trl.txt", "ASVspoof2019_LA_eval"),
    }
    if not a.csv:
        parts = {k: read_protocol(proto / protocols[k][0], base / protocols[k][1] / "flac") for k in a.parts}
    if a.limit:
        # essai : tirage fixe dans tout le protocole, pour avoir les deux classes
        # (le protocole liste souvent les authentiques d'abord)
        rng = np.random.default_rng(0)
        parts = {k: ([items[i] for i in sorted(rng.choice(len(items), min(a.limit, len(items)), replace=False))],
                     labels)
                 for k, (items, labels) in parts.items()}

    bounds, summary = {}, []
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(a,)) as pool:
        for name, (items, labels) in parts.items():
            print(f"{name} : {len(items)} extraits ({a.workers} processus)", flush=True)
            part = {}
            for i, (utt, b) in enumerate(pool.imap(_bounds, items, chunksize=32), 1):
                part[utt] = b
                if i % 2000 == 0:
                    print(f"  {i}/{len(items)}  {time.time() - t0:.0f} s", flush=True)
            bounds.update(part)
            summary += summarize(name, part, labels)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    settings = {"model": "silero-vad", "bounds": "first speech start, last speech end",
                "speech_pad_ms": a.speech_pad_ms, "pad_ms": a.pad_ms, "sampling_rate": SR}
    out.write_text(json.dumps({"settings": settings, "summary": summary, "bounds": bounds}))
    print(f"\n{len(bounds)} bornes écrites dans {out}  ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()