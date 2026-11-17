import argparse
import csv
import os

import numpy as np
from sklearn.metrics import roc_curve


def lire(path):
    labels, scores = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            labels.append(int(row["label"]))
            scores.append(float(row["score_authentique"]))
    return np.array(labels), np.array(scores)


def seuil_eer(labels, scores):
    fpr, tpr, thr = roc_curve(labels, scores, pos_label=1)
    i = np.nanargmin(np.abs((1 - tpr) - fpr))
    return float(thr[i]), float((fpr[i] + 1 - tpr[i]) / 2)


def taux(labels, scores, seuil):
    vrais = scores[labels == 1]
    faux = scores[labels == 0]
    frr = float(np.mean(vrais < seuil)) if len(vrais) else float("nan")
    far = float(np.mean(faux >= seuil)) if len(faux) else float("nan")
    return frr, far, len(vrais), len(faux)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dev", required=True, help="CSV des scores du dev 2019 LA")
    p.add_argument("--test", nargs="+", required=True, help="CSV des scores de test")
    a = p.parse_args()

    seuil, eer_dev = seuil_eer(*lire(a.dev))
    print(f"Seuil (EER du dev) : {seuil:.4f}   EER dev : {100 * eer_dev:.2f} %\n")
    print(f"{'Corpus':<30} {'Vrais rejetés':>14} {'Faux acceptés':>14} {'n vrais':>8} {'n faux':>8}")
    for path in a.test:
        frr, far, nv, nf = taux(*lire(path), seuil)
        nom = os.path.splitext(os.path.basename(path))[0]
        print(f"{nom:<30} {100 * frr:>13.2f} % {100 * far:>13.2f} % {nv:>8} {nf:>8}")


if __name__ == "__main__":
    main()