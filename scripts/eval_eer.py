import argparse
import csv
import io
import json
import os
import sys

import librosa
import numpy as np
import soundfile as sf
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

SR = 16000
CUT = 64600


def pad(x, max_len=CUT):
    if len(x) >= max_len:
        return x[:max_len]
    reps = int(max_len / len(x)) + 1
    return np.tile(x, reps)[:max_len]


def crop(x, seconds, mode):
    if seconds is None:
        return x
    n = int(seconds * SR)
    if len(x) <= n:
        return x
    if mode == "start":
        return x[:n]
    start = (len(x) - n) // 2
    return x[start:start + n]


def load_asv19(root):
    proto = os.path.join(root, "ASVspoof2019_LA_cm_protocols", "ASVspoof2019.LA.cm.eval.trl.txt")
    items = []
    with open(proto) as f:
        for line in f:
            _, utt, _, _, key = line.split()
            path = os.path.join(root, "ASVspoof2019_LA_eval", "flac", utt + ".flac")
            items.append((utt, path, 1 if key == "bonafide" else 0))
    return items


def load_itw(root):
    items = []
    with open(os.path.join(root, "meta.csv")) as f:
        for row in csv.DictReader(f):
            items.append((row["file"], os.path.join(root, row["file"]),
                          1 if row["label"] == "bona-fide" else 0))
    return items


def load_protocol(protocol, audio_dir):
    # Any ASVspoof-format protocol ("speaker key - attack label"), audio in audio_dir/<key>.flac
    items = []
    with open(protocol) as f:
        for line in f:
            _, utt, _, _, key = line.split()
            items.append((utt, os.path.join(audio_dir, utt + ".flac"), 1 if key == "bonafide" else 0))
    return items


def load_mirror(manifest, split):
    # Mirror pairs from the manifest of build_mirror_pairs.py: the trimmed bonafide and its clone
    items = []
    with open(manifest) as f:
        for row in csv.DictReader(f):
            if split and row["split"] != split:
                continue
            recording = row.get("recording_id") or row["utterance_id"]
            items.append((recording + "_pair_bonafide", row["bonafide_path"], 1))
            items.append((recording + "_pair_clone", row["clone_path"], 0))
    return items


def load_csv(path, root):
    # Liste au format subset_*.csv de spoofceleb_select.py : file, speaker, attack, label, path
    # (path relatif à root). Renvoie aussi le locuteur et l'attaque de chaque extrait.
    items, meta = [], {}
    with open(path) as f:
        for row in csv.DictReader(f):
            utt = row["file"]
            items.append((utt, os.path.join(root, row["path"]), int(row["label"])))
            meta[utt] = (row["speaker"], row["attack"])
    return items, meta


def load_mlitw(lang):
    from datasets import Audio, load_dataset
    ds = load_dataset("nccm2p2/ML-ITW", split="eval")
    ds = ds.cast_column("file", Audio(decode=False))
    if lang:
        ds = ds.filter(lambda x: x["language"] == lang)
    return ds


class FileSet(Dataset):
    def __init__(self, items, seconds, mode, vad_bounds=None):
        self.items, self.seconds, self.mode = items, seconds, mode
        self.vad_bounds = vad_bounds

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        utt, path, y = self.items[i]
        x, _ = librosa.load(path, sr=SR)
        if self.vad_bounds is not None:
            # silences de début et de fin retirés (bornes de vad_bounds.py)
            b = self.vad_bounds.get(utt)
            if b is not None:
                x = x[b["start"]:b["end"]]
        duration = len(x) / SR
        x = pad(crop(x, self.seconds, self.mode))
        return torch.tensor(x, dtype=torch.float32), y, utt, duration


class HFSet(Dataset):
    def __init__(self, ds, seconds, mode):
        self.ds, self.seconds, self.mode = ds, seconds, mode

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        r = self.ds[i]
        a = r["file"]
        if a.get("bytes"):
            x, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32", always_2d=False)
        else:
            x, sr = sf.read(a["path"], dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(axis=1)
        utt = os.path.basename(a.get("path") or str(i))
        if sr != SR:
            x = librosa.resample(x, orig_sr=sr, target_sr=SR)
        duration = len(x) / SR
        x = pad(crop(x, self.seconds, self.mode))
        y = 1 if r["label"] == "bona-fide" else 0
        return torch.tensor(x), y, utt, duration


def compute_eer(labels, scores):
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2)


def build_model(repo, weights, device):
    repo = os.path.abspath(os.path.expanduser(repo))
    sys.path.insert(0, repo)
    cwd = os.getcwd()
    os.chdir(repo)
    try:
        from model import Model
        model = Model(None, device)
    finally:
        os.chdir(cwd)
    state = torch.load(weights, map_location=device)
    state = {(k[len("module."):] if k.startswith("module.") else k): v for k, v in state.items()}
    model.load_state_dict(state)
    return model.to(device).eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", required=True, choices=["asv19", "itw", "mlitw", "protocol", "mirror", "csv"])
    p.add_argument("--csv", help="csv : liste d'extraits (subset_*.csv de SpoofCeleb)")
    p.add_argument("--audio_root", help="csv : dossier auquel les chemins de la colonne path sont relatifs")
    p.add_argument("--root", help="dossier du corpus (asv19, itw)")
    p.add_argument("--lang", default=None, help="ML-ITW : filtrer une langue, ex. english")
    p.add_argument("--protocol", help="protocol : fichier de protocole au format ASVspoof")
    p.add_argument("--audio_dir", help="protocol : dossier des .flac du protocole")
    p.add_argument("--manifest", help="mirror : manifest.csv des paires miroir")
    p.add_argument("--split", default=None, help="mirror : train, dev ou eval ; vide = tout")
    p.add_argument("--repo", required=True, help="chemin du dépôt SSL_Anti-spoofing")
    p.add_argument("--weights", required=True, help="Best_LA_model_for_DF.pth")
    p.add_argument("--duration", type=float, default=None, help="1, 2 ou 4 s ; vide = 4s")
    p.add_argument("--crop", default="center", choices=["center", "start"])
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=None, help="n'évaluer que N extraits (test rapide)")
    p.add_argument("--out", default=None, help="fichier CSV des scores")
    p.add_argument("--vad", default=None,
                   help="bornes de parole (JSON de vad_bounds.py) : retire les silences de début et de fin "
                        "(asv19, protocol, itw)")
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Appareil :", device)

    vad = None
    if a.vad:
        if a.corpus in ("mlitw", "mirror"):
            raise SystemExit("--vad : seulement pour asv19, protocol et itw")
        with open(a.vad) as f:
            vad = json.load(f)["bounds"]
        print("Silences de début et de fin retirés :", a.vad)

    if a.corpus == "asv19":
        items = load_asv19(a.root)
    elif a.corpus == "protocol":
        items = load_protocol(a.protocol, a.audio_dir)
    elif a.corpus == "itw":
        items = load_itw(a.root)
    elif a.corpus == "csv":
        items, csv_meta = load_csv(a.csv, a.audio_root)
    if a.corpus in ("asv19", "protocol", "itw", "csv"):
        if vad is not None:
            missing = [u for u, _, _ in items if u not in vad]
            if missing:
                raise SystemExit(f"--vad : {len(missing)} extraits sans bornes (ex. {missing[0]})")
        data = FileSet(items, a.duration, a.crop, vad)
    elif a.corpus == "mirror":
        data = FileSet(load_mirror(a.manifest, a.split), a.duration, a.crop)
    else:
        mlitw = load_mlitw(a.lang)
        data = HFSet(mlitw, a.duration, a.crop)
    if a.limit:
        data = torch.utils.data.Subset(data, range(min(a.limit, len(data))))
    print("Extraits :", len(data))

    model = build_model(a.repo, a.weights, device)
    loader = DataLoader(data, batch_size=a.batch, shuffle=False, num_workers=a.workers)

    utts, labels, scores, durations = [], [], [], []
    with torch.no_grad():
        for x, y, u, d in tqdm(loader):
            out = model(x.to(device))
            scores += out[:, 1].cpu().numpy().ravel().tolist()
            labels += y.tolist()
            utts += list(u)
            durations += d.tolist()

    labels, scores = np.array(labels), np.array(scores)
    print(f"Authentiques : {labels.sum()}  |  Synthétiques : {len(labels) - labels.sum()}")
    if len(set(labels)) < 2:
        print("Une seule classe présente : EER impossible à calculer.")
        return
    print(f"EER : {100 * compute_eer(labels, scores):.2f} %")
    print(f"AUC : {100 * roc_auc_score(labels, scores):.2f}")

    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        # Original clip duration (before crop and pad); for ML-ITW, also its metadata, in loader order
        columns = [utts, labels.tolist(), scores.tolist(), [round(d, 3) for d in durations]]
        header = ["utt", "label", "score_authentique", "duree_s"]
        if a.corpus == "csv":
            columns.append([csv_meta[u][0] for u in utts])
            columns.append([csv_meta[u][1] for u in utts])
            header += ["speaker", "attack"]
        if a.corpus == "mlitw":
            meta = mlitw.select_columns(["speaker", "language", "platform"])
            if a.limit:
                meta = meta.select(range(len(utts)))
            for name in ["speaker", "language", "platform"]:
                columns.append(meta[name])
                header.append(name)
        with open(a.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(zip(*columns))
        print("Scores écrits dans", a.out)


if __name__ == "__main__":
    main()