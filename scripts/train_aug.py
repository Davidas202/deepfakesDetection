import argparse
import contextlib
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import roc_curve

HERE = Path(__file__).resolve().parent
ROOT = next((p for p in [HERE, *HERE.parents] if (p / "external" / "SSL_Anti-spoofing").is_dir()), HERE)
SSL_DIR = ROOT / "external" / "SSL_Anti-spoofing"
sys.path.insert(0, str(SSL_DIR))
sys.path.insert(0, str(HERE))

from data_utils_SSL import (Dataset_ASVspoof2019_train, genSpoof_list, pad,
                            process_Rawboost_feature)
from augment import Augmenter, noise_bank, rir_bank


class AugmentedASVspoof(Dataset_ASVspoof2019_train):

    def __init__(self, args, list_IDs, labels, base_dir, algo, augment=None, fixed_seed=None,
                 vad_bounds=None, paths=None):
        super().__init__(args, list_IDs, labels, base_dir, algo)
        self.augment = augment
        self.fixed_seed = fixed_seed
        self.vad_bounds = vad_bounds
        self.paths = paths  # utt -> chemin complet (SpoofCeleb, mélange) ; sinon <base_dir>/flac/<utt>.flac

    def __getitem__(self, index):
        import librosa
        utt_id = self.list_IDs[index]
        path = self.paths[utt_id] if self.paths is not None else \
            os.path.join(self.base_dir, "flac", utt_id + ".flac")
        x, fs = librosa.load(path, sr=16000)
        if self.vad_bounds is not None:
            # silences de début et de fin retirés (bornes de vad_bounds.py), avant pad et augmentation
            b = self.vad_bounds.get(utt_id)
            if b is not None:
                x = x[b["start"]:b["end"]]
        x = process_Rawboost_feature(x, fs, self.args, self.algo)
        x = pad(x, self.cut)
        if self.augment is not None:
            if self.fixed_seed is None:
                x = self.augment(x)
            else:
                state = random.getstate()
                random.seed(self.fixed_seed + index)
                x = self.augment(x)
                random.setstate(state)
        return torch.tensor(np.asarray(x, dtype=np.float32)), self.labels[utt_id]


def compute_eer(scores, labels):
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2)


@contextlib.contextmanager
def chdir(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def build_model(args, device):
    from model import Model
    with chdir(args.ssl_dir):
        model = Model(args, device)
    return model.to(device)


def load_weights(model, path, device):
    state = torch.load(path, map_location=device)
    if isinstance(state, dict) and "model" in state and "optimizer" in state:
        state = state["model"]
    state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()}
    model.load_state_dict(state)


def train_epoch(model, loader, optimizer, criterion, device, args, amp_dtype, scaler, log):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total, n, t0 = 0.0, 0, time.time()
    for step, (x, y) in enumerate(loader, 1):
        x = x.to(device, non_blocking=True)
        y = y.view(-1).long().to(device)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(x)
        loss = criterion(out.float(), y)
        scaler.scale(loss / args.accum).backward()
        if step % args.accum == 0 or step == len(loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        total += loss.item() * len(y)
        n += len(y)
        if step % args.log_every == 0:
            log(f"  pas {step}/{len(loader)}  perte {total / n:.4f}  "
                f"{(time.time() - t0) / step:.2f} s/pas")
    return total / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device, amp_dtype):
    model.eval()
    total, n, scores, labels = 0.0, 0, [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.view(-1).long().to(device)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(x)
        out = out.float()
        total += criterion(out, y).item() * len(y)
        n += len(y)
        scores.append(out[:, 1].cpu().numpy())
        labels.append(y.cpu().numpy())
    return total / max(n, 1), compute_eer(np.concatenate(scores), np.concatenate(labels))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train_csv", default=None,
                   help="entraînement sur une liste CSV (subset_train.csv de SpoofCeleb : file, label, path) "
                        "au lieu d'ASVspoof 2019")
    p.add_argument("--dev_csv", default=None,
                   help="dev de sélection en CSV (subset_development.csv) ; requis avec --train_csv")
    p.add_argument("--audio_root", default=None, help="dossier auquel la colonne path des CSV est relative")
    p.add_argument("--exclude_speakers", default=None,
                   help="avec --train_csv : fichier d'identifiants de locuteurs à retirer du train "
                        "(locuteurs en commun avec les corpus de test, locuteurs_communs.py)")
    p.add_argument("--mix_asv19", action="store_true",
                   help="avec --train_csv : ajoute le train d'ASVspoof 2019 au train CSV (le dev reste le CSV)")
    p.add_argument("--database_path", default=None,
                   help="dossier LA contenant ASVspoof2019_LA_train/ et ASVspoof2019_LA_dev/")
    p.add_argument("--protocols_dir", default=None,
                   help="défaut : <database_path>/ASVspoof2019_LA_cm_protocols")
    p.add_argument("--max_train", type=int, default=0, help="sous-ensemble pour tester (0 = tout)")
    p.add_argument("--max_dev", type=int, default=0)
    p.add_argument("--noise_dir", default=None, help="bruits : banque .npy (pack_audio.py) ou dossier (MUSAN, pointsource_noises)")
    p.add_argument("--rir_dir", default=None, help="RIR : banque .npy (pack_audio.py) ou dossier RIRS_NOISES")
    p.add_argument("--p_rir", type=float, default=0.3)
    p.add_argument("--p_noise", type=float, default=0.5)
    p.add_argument("--p_codec", type=float, default=0.3)
    p.add_argument("--snr_min", type=float, default=0.0)
    p.add_argument("--snr_max", type=float, default=20.0)
    p.add_argument("--no_augment", action="store_true",
                   help="entraînement sans augmentation ; le dev augmenté reste calculé et sert à la sélection")
    p.add_argument("--vad", nargs="+", default=None,
                   help="bornes de parole (JSON de vad_bounds.py) : retire les silences de début et de fin "
                        "du train et du dev")
    p.add_argument("--algo", type=int, default=0,
                   help="RawBoost de Tak et al. (0 = désactivé, pour un témoin propre)")
    p.add_argument("--ssl_dir", default=str(SSL_DIR), help="dossier où model.py trouve xlsr2_300m.pt")
    p.add_argument("--init_model", default=None, help="checkpoint de départ (Best_LA_model_for_DF.pth)")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--accum", type=int, default=4, help="lot effectif = batch_size x accum")
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16")
    p.add_argument("--freeze_feature_extractor", action="store_true",
                   help="gèle le front-end convolutif de XLS-R (économise de la mémoire)")
    p.add_argument("--patience", type=int, default=3, help="arrêt si l'EER de sélection stagne (0 = jamais)")
    p.add_argument("--select", choices=["aug", "clean"], default="aug",
                   help="EER qui choisit best.pth : dev augmenté (robustesse) ou dev propre")
    p.add_argument("--out_dir", default="runs/aug")
    p.add_argument("--resume", action="store_true", help="reprend depuis <out_dir>/last.pth")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args()

    for k in ("database_path", "protocols_dir", "noise_dir", "rir_dir", "ssl_dir",
              "init_model", "out_dir", "train_csv", "dev_csv", "audio_root", "exclude_speakers"):
        if getattr(args, k):
            setattr(args, k, os.path.abspath(getattr(args, k)))
    if args.vad:
        args.vad = [os.path.abspath(v) for v in args.vad]
    if args.train_csv and not (args.dev_csv and args.audio_root):
        p.error("--train_csv demande aussi --dev_csv et --audio_root")
    if (not args.train_csv or args.mix_asv19) and not args.database_path:
        p.error("--database_path est requis (ASVspoof 2019), sauf avec --train_csv sans --mix_asv19")
    if args.protocols_dir is None and args.database_path:
        args.protocols_dir = os.path.join(args.database_path, "ASVspoof2019_LA_cm_protocols")

    rawboost = dict(nBands=5, minF=20, maxF=8000, minBW=100, maxBW=1000, minCoeff=10,
                    maxCoeff=100, minG=0, maxG=0, minBiasLinNonLin=5, maxBiasLinNonLin=20,
                    N_f=5, P=10, g_sd=2, SNRmin=10, SNRmax=40)
    for k, v in rawboost.items():
        setattr(args, k, v)
    return args


def main():
    args = parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log_file = open(out / "train.log", "a")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[args.amp]
    if device == "cpu":
        amp_dtype = None
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    log(f"Appareil : {device}  précision : {args.amp if amp_dtype else 'fp32'}")
    args_file = out / ("args_reprise.json" if args.resume else "args.json")
    with open(args_file, "w") as f:
        json.dump(vars(args), f, indent=2)

    augment = None
    if args.noise_dir or args.rir_dir:
        noise_tr = rir_tr = None
        if args.noise_dir:
            noise_tr, noise_te = noise_bank(args.noise_dir).split()
            (out / "bruits_test.txt").write_text("\n".join(noise_te.item_names()))
        if args.rir_dir:
            rir_tr, rir_te = rir_bank(args.rir_dir).split()
            (out / "rir_test.txt").write_text("\n".join(rir_te.item_names()))
        augment = Augmenter(noise_tr, rir_tr, p_rir=args.p_rir, p_noise=args.p_noise,
                            p_codec=args.p_codec, snr_db=(args.snr_min, args.snr_max))
        n_noise = len(noise_tr) if noise_tr is not None else 0
        n_rir = len(rir_tr) if rir_tr is not None else 0
        log(f"Augmentation : {n_noise} bruits, {n_rir} RIR, "
            f"ffmpeg {augment.ffmpeg} (Opus via {augment.opus_encoder})")
    if args.no_augment:
        log("Augmentation de l'entraînement : désactivée (le dev augmenté reste calculé)")

    def asv19(split, proto_name, is_train):
        lab, ids = genSpoof_list(str(Path(args.protocols_dir) / proto_name), is_train=is_train)
        d = Path(args.database_path) / f"ASVspoof2019_LA_{split}" / "flac"
        return list(ids), dict(lab), {u: str(d / f"{u}.flac") for u in ids}

    def from_csv(path, exclude=frozenset()):
        ids, lab, paths = [], {}, {}
        with open(path) as f:
            for row in csv.DictReader(f):
                if row.get("speaker") in exclude:
                    continue
                u = row["file"]
                ids.append(u)
                lab[u] = int(row["label"])
                paths[u] = os.path.join(args.audio_root, row["path"])
        return ids, lab, paths

    if args.train_csv:
        exclude = frozenset()
        if args.exclude_speakers:
            exclude = frozenset(l.strip() for l in open(args.exclude_speakers) if l.strip())
            log(f"Locuteurs exclus du train : {len(exclude)} ({args.exclude_speakers})")
        ids_tr, lab_tr, paths_tr = from_csv(args.train_csv, exclude)
        if args.mix_asv19:
            i2, l2, p2 = asv19("train", "ASVspoof2019.LA.cm.train.trn.txt", True)
            ids_tr += i2; lab_tr.update(l2); paths_tr.update(p2)
        ids_dev, lab_dev, paths_dev = from_csv(args.dev_csv)
        src = "CSV " + Path(args.train_csv).name + (" + ASVspoof 2019 train" if args.mix_asv19 else "") \
              + f", dev {Path(args.dev_csv).name}"
    else:
        ids_tr, lab_tr, paths_tr = asv19("train", "ASVspoof2019.LA.cm.train.trn.txt", True)
        ids_dev, lab_dev, paths_dev = asv19("dev", "ASVspoof2019.LA.cm.dev.trl.txt", False)
        src = "ASVspoof 2019 LA train, dev 2019 LA"
    n_bona = sum(lab_tr[u] == 1 for u in ids_tr)
    log(f"Données : {src}  ({len(ids_tr)} extraits d'entraînement, dont {n_bona} authentiques)")

    vad_bounds = None
    if args.vad:
        vad_bounds = {}
        for v in args.vad:
            vad_bounds.update(json.loads(Path(v).read_text())["bounds"])
        missing = [u for u in ids_tr + ids_dev if u not in vad_bounds]
        if missing:
            raise SystemExit(f"--vad : {len(missing)} extraits sans bornes (ex. {missing[0]}) ; "
                             "relancer vad_bounds.py sur train et dev")
        log(f"Silences de début et de fin retirés (train et dev) : {', '.join(args.vad)}")
    train_set = AugmentedASVspoof(args, ids_tr, lab_tr, "", args.algo,
                                  None if args.no_augment else augment,
                                  vad_bounds=vad_bounds, paths=paths_tr)
    dev_clean = AugmentedASVspoof(args, ids_dev, lab_dev, "", 0, None,
                                  vad_bounds=vad_bounds, paths=paths_dev)
    dev_aug = AugmentedASVspoof(args, ids_dev, lab_dev, "", 0, augment, fixed_seed=10_000,
                                vad_bounds=vad_bounds, paths=paths_dev) \
        if augment is not None else None
    rng = random.Random(args.seed)
    if args.max_train:
        train_set = Subset(train_set, rng.sample(range(len(train_set)), min(args.max_train, len(train_set))))
    if args.max_dev:
        idx = rng.sample(range(len(dev_clean)), min(args.max_dev, len(dev_clean)))
        dev_clean = Subset(dev_clean, idx)
        dev_aug = Subset(dev_aug, idx) if dev_aug is not None else None
    pin = device == "cuda"
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=True,
                              num_workers=args.num_workers, pin_memory=pin,
                              persistent_workers=args.num_workers > 0)

    def dev_loader_for(ds):
        return DataLoader(ds, batch_size=args.batch_size * 2, shuffle=False,
                          num_workers=args.num_workers, pin_memory=pin)

    dev_loaders = {"propre": dev_loader_for(dev_clean)}
    if dev_aug is not None:
        dev_loaders["augmenté"] = dev_loader_for(dev_aug)
    select_key = "augmenté" if args.select == "aug" and "augmenté" in dev_loaders else "propre"
    log(f"Entraînement : {len(train_set)} extraits  dev : {len(dev_clean)} extraits  "
        f"lot effectif : {args.batch_size * args.accum}  sélection sur le dev {select_key}")

    def evaluate_all():
        return {k: evaluate(model, dl, criterion, device, amp_dtype) for k, dl in dev_loaders.items()}

    def fmt(res):
        return "  ".join(f"EER dev {k} {eer:.2%}" for k, (_, eer) in res.items())

    last_path = out / "last.pth"
    ck = None
    if args.resume and last_path.exists():
        ck = torch.load(last_path, map_location=device)
        args.freeze_feature_extractor = ck.get("freeze_feature_extractor", args.freeze_feature_extractor)
    model = build_model(args, device)
    if args.freeze_feature_extractor:
        fe = getattr(getattr(getattr(model, "ssl_model", None), "model", None), "feature_extractor", None)
        if fe is None:
            log("Attention : front-end XLS-R introuvable, rien n'a été gelé")
        else:
            for prm in fe.parameters():
                prm.requires_grad = False
            log("Front-end convolutif de XLS-R gelé")
    params = [prm for prm in model.parameters() if prm.requires_grad]
    optimizer = torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([0.1, 0.9], device=device))

    start, best_eer, stale = 0, float("inf"), 0
    if ck is not None:
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start, best_eer, stale = ck["epoch"] + 1, ck["best_eer"], ck["stale"]
        log(f"Reprise à l'époque {start} (meilleur EER dev {best_eer:.2%})")
    elif args.init_model:
        load_weights(model, args.init_model, device)
        log(f"Départ depuis {args.init_model}")
        log(f"Avant fine-tuning : {fmt(evaluate_all())}")
    elif args.resume:
        log(f"Attention : --resume demandé, mais {last_path} n'existe pas ; départ de zéro")

    csv_path = out / "historique.csv"
    if not csv_path.exists():
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoque", "perte_train", "eer_dev_propre",
                                    "eer_dev_augmente", "minutes"])

    for epoch in range(start, args.epochs):
        t0 = time.time()
        log(f"Époque {epoch}")
        tr_loss = train_epoch(model, train_loader, optimizer, criterion, device, args,
                              amp_dtype, scaler, log)
        res = evaluate_all()
        eer = res[select_key][1]
        minutes = (time.time() - t0) / 60
        log(f"Époque {epoch} : perte train {tr_loss:.4f}  {fmt(res)}  ({minutes:.1f} min)")
        aug_eer = f"{res['augmenté'][1]:.5f}" if "augmenté" in res else ""
        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{tr_loss:.5f}", f"{res['propre'][1]:.5f}",
                                    aug_eer, f"{minutes:.1f}"])

        if eer < best_eer:
            best_eer, stale = eer, 0
            torch.save(model.state_dict(), out / "best.pth")
            log(f"  nouveau meilleur modèle -> {out / 'best.pth'}")
        else:
            stale += 1
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best_eer": best_eer,
                    "stale": stale, "freeze_feature_extractor": args.freeze_feature_extractor},
                   last_path)
        if args.patience and stale >= args.patience:
            log(f"Arrêt : pas d'amélioration depuis {stale} époques")
            break

    if device == "cuda":
        log(f"Mémoire GPU maximale : {torch.cuda.max_memory_allocated() / 2**30:.1f} Go")
    log(f"Terminé. Meilleur EER dev : {best_eer:.2%}")


if __name__ == "__main__":
    main()