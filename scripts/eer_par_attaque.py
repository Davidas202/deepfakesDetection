"""EER global et EER par attaque (générateur), à partir d'un CSV de scores avec une colonne attack.

Pour chaque attaque, l'EER compare toutes les vraies voix (a00) aux faux de cette attaque.
Avec --dev, ajoute les taux de faux acceptés par attaque au seuil EER du dev ASVspoof 2019.

Exemple :
  python scripts/eer_par_attaque.py scores/tak_sc_eval.csv scores/aug_sc_eval.csv --dev_dir scores
"""
import argparse
import csv
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def compute_eer(labels, scores):
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    i = np.nanargmin(np.abs((1 - tpr) - fpr))
    return float((fpr[i] + 1 - tpr[i]) / 2)


def seuil_eer(labels, scores):
    fpr, tpr, thr = roc_curve(labels, scores, pos_label=1)
    i = np.nanargmin(np.abs((1 - tpr) - fpr))
    return float(thr[i])


def read(path, attack_col=True):
    y, s, att = [], [], []
    with open(path) as f:
        for r in csv.DictReader(f):
            y.append(int(r["label"]))
            s.append(float(r["score_authentique"]))
            att.append(r["attack"] if attack_col else "")
    return np.array(y), np.array(s), np.array(att)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scores", nargs="+", help="CSV <modèle>_<corpus>.csv avec colonnes label, score_authentique, attack")
    p.add_argument("--dev_dir", default=None, help="dossier des scores/<modèle>_dev.csv (pour le seuil fixe)")
    p.add_argument("--dev_suffix", default="dev", help="dev = dev ASVspoof 2019, scdev = dev SpoofCeleb")
    p.add_argument("--out", default=None, help="CSV du résumé")
    a = p.parse_args()

    rows = []
    for path in a.scores:
        name = Path(path).stem
        model = name.rsplit("_sc_", 1)[0] if "_sc_" in name else name.split("_")[0]
        y, s, att = read(path)
        seuil = None
        if a.dev_dir and os.path.exists(os.path.join(a.dev_dir, f"{model}_{a.dev_suffix}.csv")):
            dy, ds, _ = read(os.path.join(a.dev_dir, f"{model}_{a.dev_suffix}.csv"), attack_col=False)
            seuil = seuil_eer(dy, ds)
        bona = s[y == 1]
        frr = float(np.mean(bona < seuil)) if seuil is not None else float("nan")
        print(f"\n{name}  ({len(y)} extraits, {len(bona)} vrais)"
              + (f"   seuil du dev : {seuil:.3f}, vrais rejetés : {100 * frr:.1f} %" if seuil is not None else ""))
        print(f"{'Attaque':<8} {'n faux':>7} {'EER':>7} {'AUC':>7} {'Faux acc.':>10}")
        groups = [("tout", y == 0)] + [(t, att == t) for t in sorted(set(att)) if t != "a00"]
        for t, mask in groups:
            fake = s[mask & (y == 0)]
            yy = np.r_[np.ones(len(bona)), np.zeros(len(fake))]
            ss = np.r_[bona, fake]
            eer, auc = compute_eer(yy, ss), roc_auc_score(yy, ss)
            far = float(np.mean(fake >= seuil)) if seuil is not None else float("nan")
            print(f"{t:<8} {len(fake):>7} {100 * eer:>6.2f}% {100 * auc:>6.2f} {100 * far:>9.2f}%")
            rows.append([name, t, len(fake), eer, auc, far, frr])
    if a.out:
        with open(a.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["scores", "attaque", "n_faux", "eer", "auc", "faux_acceptes", "vrais_rejetes"])
            w.writerows(rows)


if __name__ == "__main__":
    main()