"""EER et taux à seuil fixe sur la partie diagnostic (ou finale) de ML-ITW.

Lit les scores ML-ITW écrits par eval_eer.py (avec la colonne speaker), garde les extraits
des locuteurs de la partie demandée (splits/mlitw_speaker_split.csv), puis calcule l'EER,
l'AUC et les taux de vraies voix rejetées / synthétiques acceptées au seuil EER du dev
ASVspoof 2019 de chaque modèle (scores/<modèle>_dev.csv). Aucun GPU.

La partie finale ne sert qu'une fois, pour le tableau du rapport : elle n'est calculée
qu'avec --final.

Exemple :
  python scripts/scores_par_partie.py --models tak noaug aug aug_vad
  python scripts/scores_par_partie.py --models tak noaug aug aug_vad --final
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from seuil_fixe import lire, seuil_eer, taux

REPO = Path(__file__).resolve().parents[1]


def compute_eer(labels, scores):
    # même calcul que eval_eer.py
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    i = np.nanargmin(np.abs((1 - tpr) - fpr))
    return float((fpr[i] + 1 - tpr[i]) / 2)


def read_split(path, part):
    with open(path) as f:
        return {r["speaker"] for r in csv.DictReader(f) if r["part"] == part}


def read_scores(path, speakers):
    labels, scores, total = [], [], 0
    with open(path) as f:
        reader = csv.DictReader(f)
        if "speaker" not in reader.fieldnames:
            raise SystemExit(f"{path} n'a pas de colonne speaker : relancer eval_eer.py (version d'Alex)")
        for r in reader:
            total += 1
            if r["speaker"] in speakers:
                labels.append(int(r["label"]))
                scores.append(float(r["score_authentique"]))
    return np.array(labels), np.array(scores), total


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", required=True, help="tags : tak noaug aug aug_vad ...")
    p.add_argument("--corpora", nargs="+", default=["mlitw", "mlitw_en"])
    p.add_argument("--scores_dir", default=str(REPO / "scores"))
    p.add_argument("--split_file", default=str(REPO / "splits" / "mlitw_speaker_split.csv"))
    p.add_argument("--final", action="store_true", help="partie finale (une seule fois, pour le rapport)")
    p.add_argument("--out", default=None, help="CSV du résumé (défaut : scores/mlitw_<partie>.csv)")
    a = p.parse_args()

    part = "final" if a.final else "diagnostic"
    speakers = read_split(a.split_file, part)
    print(f"Partie {part} : {len(speakers)} locuteurs\n")
    head = f"{'Modèle':<10} {'Corpus':<9} {'n':>6} {'vrais':>6} {'faux':>5} {'EER':>7} {'AUC':>6} {'Vrais rej.':>11} {'Faux acc.':>10}"
    print(head)
    rows = []
    sd = Path(a.scores_dir)
    for m in a.models:
        seuil, _ = seuil_eer(*lire(sd / f"{m}_dev.csv"))
        for c in a.corpora:
            path = sd / f"{m}_{c}.csv"
            if not path.exists():
                print(f"{m:<10} {c:<9}   (absent : {path.name})")
                continue
            y, s, total = read_scores(path, speakers)
            eer, auc = compute_eer(y, s), roc_auc_score(y, s)
            frr, far, nv, nf = taux(y, s, seuil)
            print(f"{m:<10} {c:<9} {len(y):>6} {nv:>6} {nf:>5} {100 * eer:>6.2f}% {100 * auc:>6.2f} "
                  f"{100 * frr:>10.2f}% {100 * far:>9.2f}%")
            rows.append([m, c, part, len(y), nv, nf, eer, auc, frr, far, seuil])
    out = Path(a.out) if a.out else sd / f"mlitw_{part}.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["modele", "corpus", "partie", "n", "vrais", "faux", "eer", "auc",
                    "vrais_rejetes", "faux_acceptes", "seuil_dev"])
        w.writerows(rows)
    print(f"\nRésumé écrit dans {out}")


if __name__ == "__main__":
    main()