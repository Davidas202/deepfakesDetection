"""Per-language errors of one model on ML-ITW (section 4.1 of the paper).

Reads the per-clip scores written by slurm/eval_scores.sh (scores/<model>_mlitw.csv and
scores/<model>_scdev.csv, not versioned) and the speaker split, then writes a Markdown report.

Example:
  python analysis/erreurs_par_langue.py --model sc_aug --speaker DobbyLee \
      --out 1_understanding_mlitw/a_baseline_ice/04_erreurs_par_langue.md
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def eer(labels, scores):
    """EER in % and its threshold (label 1 = real, higher score = more likely real)."""
    y, s = np.asarray(labels), np.asarray(scores)
    order = np.argsort(-s, kind="stable")
    y, s = y[order], s[order]
    fnr = 1 - np.cumsum(y) / y.sum()
    fpr = np.cumsum(1 - y) / (len(y) - y.sum())
    last = np.r_[s[1:] != s[:-1], True]
    fnr, fpr, thr = fnr[last], fpr[last], s[last]
    i = np.argmin(np.abs(fnr - fpr))
    return 50 * (fnr[i] + fpr[i]), thr[i]


def rates(d, thr):
    """Real clips rejected and fake clips accepted, in %."""
    real, fake = d[d.label == 1].s, d[d.label == 0].s
    return 100 * (real < thr).mean(), 100 * (fake >= thr).mean()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="sc_aug")
    p.add_argument("--speaker", default="DobbyLee")
    p.add_argument("--min_speakers", type=int, default=5)
    p.add_argument("--scores_dir", type=Path, default=Path("scores"))
    p.add_argument("--split", type=Path, default=Path("splits/mlitw_speaker_split.csv"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    full = pd.read_csv(a.scores_dir / f"{a.model}_mlitw.csv").rename(columns={"score_authentique": "s"})
    part = pd.read_csv(a.split).set_index("speaker").part
    diag = full[full.speaker.map(part) == "diagnostic"].copy()
    global_eer, thr = eer(diag.label, diag.s)

    rows, diag["shifted"] = [], 0.0
    for lang, d in diag.groupby("language"):
        e, t = eer(d.label, d.s)
        diag.loc[d.index, "shifted"] = d.s - t
        rows.append((lang, d.speaker.nunique(), int(d.label.sum()), int((d.label == 0).sum()), e, *rates(d, thr)))
    rows.sort(key=lambda r: r[4])
    recal = eer(diag.label, diag.shifted)[0]
    spk = diag[diag.speaker == a.speaker]
    dev = pd.read_csv(a.scores_dir / f"{a.model}_scdev.csv")
    dev_eer, dev_thr = eer(dev.label, dev.score_authentique)
    dev_real, dev_fake = rates(full, dev_thr)

    L = [f"# Errors of `{a.model}` by language on ML-ITW (section 4.1)", "",
         f"Written by `analysis/erreurs_par_langue.py` from `scores/{a.model}_mlitw.csv`. "
         f"Diagnostic part, {len(diag):,} clips and {diag.speaker.nunique()} speakers, EER {global_eer:.1f}%.", "",
         "The EER column uses a separate threshold for each language. The last two columns use the single "
         "threshold at the EER of the whole diagnostic part.", "",
         "| Language | Speakers | Real | Fake | EER % | Real rejected % | Fake accepted % |",
         "|---|---|---|---|---|---|---|"]
    for r in rows:
        name = f"**{r[0]}**" if r[1] >= a.min_speakers else r[0]
        L.append(f"| {name} | {r[1]} | {r[2]:,} | {r[3]:,} | {r[4]:.1f} | {r[5]:.1f} | {r[6]:.1f} |")
    big = [r for r in rows if r[1] >= a.min_speakers]
    L += ["", f"- In bold, the {len(big)} languages with at least {a.min_speakers} speakers, the only ones cited in the "
          f"paper. Their EER goes from {big[0][4]:.1f}% ({big[0][0]}) to {big[-1][4]:.1f}% ({big[-1][0]}). "
          "The other languages have too few speakers for their EER to describe the language.",
          f"- Recalibrating by language (each score minus the EER threshold of its language) gives {recal:.1f}% "
          f"on the whole diagnostic part, against {global_eer:.1f}%. These thresholds are set on the same clips, "
          "so this is an optimistic figure.",
          f"- Speaker `{a.speaker}` has {int((spk.label == 0).sum())} fakes and {int(spk.label.sum())} real clips, "
          f"platform {', '.join(sorted(spk.platform.unique()))}. {int((spk.s >= thr).sum())} of them are accepted "
          "at the single threshold.",
          f"- With the threshold of the SpoofCeleb development set (EER {dev_eer:.1f}% there), the model rejects "
          f"{dev_real:.1f}% of the real clips of the full ML-ITW and accepts {dev_fake:.1f}% of its fakes.", ""]
    a.out.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
