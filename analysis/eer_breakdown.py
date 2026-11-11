"""A3. EER and AUC breakdown of the model scores (column score of the manifest, from score.py).

- Per corpus, then on ML-ITW (diagnostic part) per language, platform and duration bin.
- 95 % interval: bootstrap over speakers inside each cell (1 000 draws by default).
- A cell with fewer than 100 clips in a class is flagged non_fiable.
- Histograms of bona fide and spoof scores per corpus.
- Threshold fixed at the EER of ASVspoof eval; at that threshold, on ITW and ML-ITW:
  FA = spoof accepted as bona fide, FR = bona fide rejected.

Example:
  python analysis/eer_breakdown.py --limit 50 --n-boot 50
  python analysis/eer_breakdown.py
"""
import argparse

import numpy as np
import pandas as pd

import common

DURATION_BINS = [0, 2, 4, 6, np.inf]
DURATION_LABELS = ["< 2 s", "2-4 s", "4-6 s", "> 6 s"]
GROUPINGS = ["language", "platform", "tranche_duree"]


def cell_stats(g, thr_asv, n_boot, seed):
    real, fake = (g.label == 1).sum(), (g.label == 0).sum()
    row = {"n_vrais": int(real), "n_faux": int(fake), "n_locuteurs": g.speaker.nunique(),
           "non_fiable": bool(real < common.MIN_PER_CLASS or fake < common.MIN_PER_CLASS)}
    for name, cls, op in [("FA_seuil_asv", 0, np.greater_equal), ("FR_seuil_asv", 1, np.less)]:
        d = g[g.label == cls]
        row[name] = float(op(d.score, thr_asv).mean()) if len(d) else np.nan
        if n_boot:
            row[f"{name}_ic_bas"], row[f"{name}_ic_haut"] = rate_bootstrap(g, cls, thr_asv, op, n_boot, seed)
    if real == 0 or fake == 0:
        return row
    row["eer"], row["seuil_eer"] = common.eer_threshold(g.label, g.score)
    row["auc"] = common.auc(g.label, g.score)
    if n_boot:
        row["eer_ic_bas"], row["eer_ic_haut"], row["tirages_valides"] = common.speaker_bootstrap(
            g, lambda d: common.eer(d.label, d.score), n_boot, seed)
        row["auc_ic_bas"], row["auc_ic_haut"], _ = common.speaker_bootstrap(
            g, lambda d: common.auc(d.label, d.score), n_boot, seed)
    return row


def rate_bootstrap(g, cls, thr, op, n_boot, seed):
    """Interval of a one-class error rate at a fixed threshold, speakers resampled."""
    d = g[g.label == cls]
    if d.empty:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    spk = d.speaker.astype(str).to_numpy()
    uniq, inv = np.unique(spk, return_inverse=True)
    hit = op(d.score.to_numpy(), thr).astype(float)
    per_n = np.bincount(inv, minlength=len(uniq))
    per_hit = np.bincount(inv, weights=hit, minlength=len(uniq))
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        vals.append(per_hit[pick].sum() / per_n[pick].sum())
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def fmt_ci(r, key):
    if pd.isna(r.get(key)):
        return "—"
    lo, hi = r.get(f"{key}_ic_bas"), r.get(f"{key}_ic_haut")
    ci = "" if pd.isna(lo) else f" [{common.pct(lo, 1)} ; {common.pct(hi, 1)}]"
    return f"{common.pct(r[key], 1)}{ci}"


def md_table(df, first):
    lines = [f"| {first} | Vrais / faux | Locuteurs | EER % [IC 95 %] | AUC % [IC 95 %] | FA au seuil ASV % | FR au seuil ASV % | Note |",
             "|---|---|---|---|---|---|---|---|"]
    for key, r in df.iterrows():
        note = "petit effectif" if r.non_fiable else ""
        if r.n_locuteurs < 5:
            note = (note + ", " if note else "") + f"{r.n_locuteurs} locuteur(s)"
        lines.append(f"| {key} | {r.n_vrais} / {r.n_faux} | {r.n_locuteurs} | {fmt_ci(r, 'eer')} | "
                     f"{fmt_ci(r, 'auc')} | {fmt_ci(r, 'FA_seuil_asv')} | {fmt_ci(r, 'FR_seuil_asv')} | {note} |")
    return "\n".join(lines)


def histograms(df, path, plt, thr):
    corpora = [c for c in ["asv19_eval", "itw", "mlitw"] if c in set(df.corpus)]
    fig, axes = plt.subplots(1, len(corpora), figsize=(4.2 * len(corpora), 3.2), squeeze=False)
    bins = np.linspace(df.score.min(), df.score.max(), 61)
    for ax, c in zip(axes[0], corpora):
        g = df[df.corpus == c]
        for lab in [1, 0]:
            s = g[g.label == lab].score
            ax.hist(s, bins=bins, density=True, histtype="stepfilled", alpha=0.35,
                    color=common.CLASS_COLOR[lab], label=f"{common.CLASS_NAME[lab]} (n = {len(s)})")
            ax.hist(s, bins=bins, density=True, histtype="step", color=common.CLASS_COLOR[lab], linewidth=1.2)
        ax.axvline(thr, color="#52514e", linestyle="--", linewidth=1, label=f"seuil EER ASVspoof ({thr:.2f})")
        ax.set_title(c)
        ax.set_xlabel("score (logit authentique)")
        ax.legend(loc="upper left")
    axes[0][0].set_ylabel("densité")
    fig.savefig(path)
    plt.close(fig)


def forest(table, title, path, plt):
    t = table.dropna(subset=["eer"]).sort_values("eer")
    if t.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 0.3 * len(t) + 1.2))
    y = np.arange(len(t))
    lo = (t.eer - t.eer_ic_bas.fillna(t.eer)).clip(lower=0) * 100
    hi = (t.eer_ic_haut.fillna(t.eer) - t.eer).clip(lower=0) * 100
    colors = [common.OTHER if nf else common.CATEGORICAL[0] for nf in t.non_fiable]
    ax.errorbar(t.eer * 100, y, xerr=[lo, hi], fmt="none", ecolor="#b9b8b2", elinewidth=1.5)
    ax.scatter(t.eer * 100, y, s=36, c=colors, zorder=3, edgecolors="#fcfcfb", linewidths=1.5)
    ax.axvline(50, color="#52514e", linewidth=0.8, linestyle="--")
    ax.set_yticks(y, [f"{k} ({r.n_vrais}/{r.n_faux})" for k, r in t.iterrows()])
    ax.set_xlabel("EER % (IC 95 % bootstrap locuteurs) ; gris = moins de 100 extraits par classe")
    ax.set_title(title)
    fig.savefig(path)
    plt.close(fig)


def main():
    p = common.add_common_args(argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--n-boot", type=int, default=1000)
    a = p.parse_args()
    common.seed_everything(a.seed)
    plt = common.setup_mpl()
    t = common.Timer()
    out = common.sub_dir(a, "A3_eer")

    man = common.load_manifest(a)
    if "score" not in man:
        raise SystemExit("Pas de scores : lance analysis/score.py")
    df = man[man.score_utilise & man.score.notna()].copy()
    df["tranche_duree"] = pd.cut(df.duree_s, DURATION_BINS, right=False, labels=DURATION_LABELS)

    # ---- threshold at the EER of ASVspoof eval
    asv = df[df.corpus == "asv19_eval"]
    _, thr = common.eer_threshold(asv.label, asv.score)

    rows = {}
    for c, g in df.groupby("corpus"):
        rows[c] = cell_stats(g, thr, a.n_boot, a.seed)
    corpus_t = pd.DataFrame(rows).T.infer_objects()
    corpus_t.index.name = "corpus"
    corpus_t["seuil_asv"] = thr
    common.write_csv(corpus_t, out / "eer_par_corpus.csv")
    print(corpus_t[["n_vrais", "n_faux", "eer", "auc", "FA_seuil_asv", "FR_seuil_asv"]].to_string())

    ml = df[df.corpus == "mlitw"]
    tables = {}
    for col in GROUPINGS:
        rows = {k: cell_stats(g, thr, a.n_boot, a.seed) for k, g in ml.groupby(col, observed=True)}
        tab = pd.DataFrame(rows).T.infer_objects()
        tab.index.name = col
        for c in ["n_vrais", "n_faux", "n_locuteurs"]:
            tab[c] = tab[c].astype(int)
        tables[col] = tab
        common.write_csv(tab, out / f"eer_mlitw_par_{col}.csv")
        forest(tab, f"ML-ITW diagnostic, EER par {col}", out / f"eer_mlitw_par_{col}.png", plt)

    histograms(df, out / "histogrammes_scores.png", plt, thr)
    for c in ["n_vrais", "n_faux", "n_locuteurs"]:
        corpus_t[c] = corpus_t[c].astype(int)
    common.write_summary_fragment(a, "03_eer", f"""
## A3, EER par corpus et par condition (modèle de départ)

- Hypothèses visées : H1 (plateforme), H2 (langue), H5 et durée d'écoute (tranches de durée).
- IC 95 % : bootstrap sur les locuteurs de chaque case, {a.n_boot} tirages. « petit effectif » = moins de
  {common.MIN_PER_CLASS} extraits dans une classe ; ces cases ne sont pas fiables.
- Seuil fixé à l'EER d'ASVspoof 2019 LA eval : {thr:.3f}. FA = faux acceptés comme vrais, FR = vrais rejetés.
- Figures : `A3_eer/histogrammes_scores.png`, `A3_eer/eer_mlitw_par_*.png`.

### Par corpus

{md_table(corpus_t, "Corpus")}

### ML-ITW diagnostic, par langue (H2)

{md_table(tables["language"], "Langue")}

### ML-ITW diagnostic, par plateforme (H1)

{md_table(tables["platform"], "Plateforme")}

### ML-ITW diagnostic, par tranche de durée de l'extrait original

{md_table(tables["tranche_duree"], "Durée")}
""")
    print("Écrit :", out, "|", t)


if __name__ == "__main__":
    main()
