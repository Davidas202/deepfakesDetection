"""Where a detector is wrong: error analysis of the score CSVs written by eval_eer.py --out.

One table per grouping (platform, language, duration), one column block per model.
At the global EER threshold of each model:
  FA (fausses alarmes) = authentic clips scored as synthetic,
  FN (faux négatifs)   = synthetic clips scored as authentic.
EER_groupe is the EER computed inside the group only (its own threshold): if it is much lower
than the global EER, the model separates the classes there but its scores are shifted.

Example (from ~/deepfakesDetection):
  python scripts/analyze_errors.py scores/base_mlitw_en.csv scores/mirror_mlitw_en.csv \
      --names base mirror --worst 30 --out_dir analyses/mlitw_en
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

MIN_PER_CLASS = 20  # below this, the group EER is not reported
DURATION_BINS = [0, 2, 4, 8, np.inf]
DURATION_LABELS = ["< 2 s", "2-4 s", "4-8 s", "> 8 s"]


def eer_and_threshold(labels, scores):
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return 100 * (fpr[i] + fnr[i]) / 2, thresholds[i]


def group_rows(df, column, threshold):
    rows = []
    for value, g in df.groupby(column, observed=True):
        real, fake = g[g.label == 1], g[g.label == 0]
        row = {column: value, "authentiques": len(real), "synthetiques": len(fake),
               "FA %": 100 * (real.score_authentique < threshold).mean() if len(real) else np.nan,
               "FN %": 100 * (fake.score_authentique >= threshold).mean() if len(fake) else np.nan,
               "EER_groupe %": np.nan}
        if len(real) >= MIN_PER_CLASS and len(fake) >= MIN_PER_CLASS:
            row["EER_groupe %"] = eer_and_threshold(g.label, g.score_authentique)[0]
        rows.append(row)
    return pd.DataFrame(rows).set_index(column)


def to_markdown(table):
    table = table.copy()
    table.columns = [" ".join(c) if isinstance(c, tuple) else c for c in table.columns]
    header = "| " + " | ".join([table.index.name or ""] + list(table.columns)) + " |"
    lines = [header, "|" + "---|" * (len(table.columns) + 1)]
    for index, row in table.astype(object).iterrows():  # object keeps the counts as integers
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append("—" if np.isnan(v) else f"{v:.1f}".replace(".", ","))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join([str(index)] + cells) + " |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv", nargs="+", help="score CSVs from eval_eer.py --out")
    p.add_argument("--names", nargs="+", help="one short name per CSV")
    p.add_argument("--worst", type=int, default=30, help="most confident errors listed per direction")
    p.add_argument("--out_dir", default=None, help="writes analyse.md and the worst-error CSVs there")
    a = p.parse_args()
    names = a.names or [os.path.splitext(os.path.basename(c))[0] for c in a.csv]
    assert len(names) == len(a.csv), "one name per CSV"

    report, tables = [], {}
    for name, path in zip(names, a.csv):
        df = pd.read_csv(path)
        if "duree_s" in df:
            df["duree"] = pd.cut(df.duree_s, DURATION_BINS, labels=DURATION_LABELS, right=False)
        eer, threshold = eer_and_threshold(df.label, df.score_authentique)
        real, fake = df[df.label == 1], df[df.label == 0]
        report.append(f"**{name}** : EER {eer:.2f} %, seuil {threshold:.3f}, "
                      f"FA {100 * (real.score_authentique < threshold).mean():.1f} %, "
                      f"FN {100 * (fake.score_authentique >= threshold).mean():.1f} %, "
                      f"score moyen authentiques {real.score_authentique.mean():.2f}, "
                      f"synthétiques {fake.score_authentique.mean():.2f}")
        for column in ["platform", "language", "duree"]:
            if column in df:
                tables.setdefault(column, []).append(group_rows(df, column, threshold))

        if "speaker" in df:
            both = df.groupby("speaker").label.agg(lambda s: s.nunique() == 2)
            mixed = df[df.speaker.isin(both[both].index)]
            line = f"Locuteurs avec des extraits des deux classes : {int(both.sum())} sur {len(both)}"
            if mixed.label.nunique() == 2:
                line += f", EER sur leurs extraits {eer_and_threshold(mixed.label, mixed.score_authentique)[0]:.2f} %"
            report.append(line)

        if a.out_dir:
            os.makedirs(a.out_dir, exist_ok=True)
            # Most confident errors, to listen to: lowest-scored authentic, highest-scored synthetic
            real.nsmallest(a.worst, "score_authentique").to_csv(
                os.path.join(a.out_dir, f"{name}_pires_fausses_alarmes.csv"), index=False)
            fake.nlargest(a.worst, "score_authentique").to_csv(
                os.path.join(a.out_dir, f"{name}_pires_faux_negatifs.csv"), index=False)

    text = ["## Vue d'ensemble", "", *[f"- {r}" for r in report], ""]
    titles = {"platform": "Par plateforme", "language": "Par langue", "duree": "Par durée de l'extrait original"}
    for column, parts in tables.items():
        merged = pd.concat(parts, axis=1, keys=names)
        # counts are the same for every model: keep them once, in front
        counts = merged[names[0]][["authentiques", "synthetiques"]].fillna(0).astype(int)
        metrics = merged.drop(columns=["authentiques", "synthetiques"], level=1)
        text += [f"## {titles[column]}", "", to_markdown(pd.concat([counts, metrics], axis=1)), ""]
    text += [f"FA et FN au seuil EER global de chaque modèle. EER_groupe omis sous {MIN_PER_CLASS} extraits par classe.", ""]

    output = "\n".join(text)
    print(output)
    if a.out_dir:
        with open(os.path.join(a.out_dir, "analyse.md"), "w") as f:
            f.write(output)
        print("Écrit dans", a.out_dir)


if __name__ == "__main__":
    main()
