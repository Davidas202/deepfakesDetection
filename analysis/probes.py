"""C3. Linear probes on the C1 embeddings (logistic regression; the network is not trained).

Each probe: StandardScaler fitted on the training rows only, then LogisticRegression with
balanced class weights. Scores = probability of bona fide. EER and AUC with a 95 % interval
(bootstrap over speakers on the fixed test scores, so it ignores the variability of the fit).
  S1  trained on ASVspoof train (C1 subset), tested on ASVspoof eval, ITW and ML-ITW.
  S2  inside ML-ITW (diagnostic part): 5-fold cross-validation grouped by speaker,
      out-of-fold scores pooled.
  S3  control, same folds as S2, from the acoustic measures of A4 only
      (S3: 7 scalar measures; S3+: the 7 measures plus the long-term spectrum).
  S4  language and platform predicted from the embeddings in ML-ITW (grouped folds);
      balanced accuracy against chance (1 / number of classes). Classes with fewer
      than 5 speakers are dropped.
  Müller et al. (2024): dureté = EER_S2 - EER_S1(ASVspoof eval);
                        différence = EER_S1(ML-ITW) - EER_S2.
Results are cached per representation (<out>/C3_sondes/<model>/parts/), so a run resumes.

Example:
  python analysis/probes.py --limit 50 --n-boot 50
  python analysis/probes.py
  python analysis/probes.py --model pretrained
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common

warnings.filterwarnings("ignore", category=UserWarning)  # small-fold warnings in --limit runs


def probe(C=1.0):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000))


def folds(df, y, seed, n=5):
    n = min(n, df.speaker.nunique())
    return list(StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed).split(df, y, df.speaker))


def oof_scores(x, y, splits):
    s = np.full(len(y), np.nan)
    for tr, te in splits:
        if len(np.unique(y[tr])) < 2:
            continue
        m = probe().fit(x[tr], y[tr])
        s[te] = m.predict_proba(x[te])[:, list(m.classes_).index(1)]
    return s


def scored_stats(df, scores, n_boot, seed):
    d = df.assign(score=scores).dropna(subset=["score"])
    r = {"n_vrais": int((d.label == 1).sum()), "n_faux": int((d.label == 0).sum()),
         "n_locuteurs": d.speaker.nunique()}
    r["non_fiable"] = bool(min(r["n_vrais"], r["n_faux"]) < common.MIN_PER_CLASS)
    if r["n_vrais"] and r["n_faux"]:
        r["eer"], r["auc"] = common.eer(d.label, d.score), common.auc(d.label, d.score)
        if n_boot:
            r["eer_ic_bas"], r["eer_ic_haut"], _ = common.speaker_bootstrap(
                d, lambda b: common.eer(b.label, b.score), n_boot, seed)
            r["auc_ic_bas"], r["auc_ic_haut"], _ = common.speaker_bootstrap(
                d, lambda b: common.auc(b.label, b.score), n_boot, seed)
    return r


def decomposition(asv_df, s_asv, ml_df, s_cross, s_in, n_boot, seed):
    """Müller decomposition with a joint speaker bootstrap (ASVspoof and ML-ITW drawn independently)."""
    def draw(df, rng):
        spk = df.speaker.astype(str).to_numpy()
        uniq, inv = np.unique(spk, return_inverse=True)
        members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
        return np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])

    ya, ym = asv_df.label.to_numpy(), ml_df.label.to_numpy()
    ok = ~np.isnan(s_in)
    e_asv, e_cross, e_in = common.eer(ya, s_asv), common.eer(ym[ok], s_cross[ok]), common.eer(ym[ok], s_in[ok])
    res = {"eer_S1_asv": e_asv, "eer_S1_mlitw": e_cross, "eer_S2": e_in,
           "durete": e_in - e_asv, "difference": e_cross - e_in}
    if n_boot:
        rng = np.random.default_rng(seed)
        h, d = [], []
        for _ in range(n_boot):
            ia, im = draw(asv_df, rng), draw(ml_df, rng)
            im = im[ok[im]]
            if ya[ia].min() == ya[ia].max() or ym[im].min() == ym[im].max():
                continue
            ea, ec, ei = common.eer(ya[ia], s_asv[ia]), common.eer(ym[im], s_cross[im]), common.eer(ym[im], s_in[im])
            h.append(ei - ea)
            d.append(ec - ei)
        if h:
            res["durete_ic_bas"], res["durete_ic_haut"] = np.percentile(h, [2.5, 97.5])
            res["difference_ic_bas"], res["difference_ic_haut"] = np.percentile(d, [2.5, 97.5])
    return res


def attribute_probe(x, df, column, seed, n_boot, min_speakers=5):
    spk_per_class = df.groupby(column).speaker.nunique()
    keep_classes = spk_per_class[spk_per_class >= min_speakers].index
    sel = df[column].isin(keep_classes).to_numpy()
    d, xs = df[sel], x[sel]
    r = {"cible": column, "classes_gardees": len(keep_classes),
         "classes_ecartees": ", ".join(sorted(set(df[column].dropna()) - set(keep_classes))), "n": int(sel.sum())}
    if len(keep_classes) < 2:
        return r, None
    y = d[column].to_numpy()
    pred = np.empty(len(y), dtype=object)
    for tr, te in folds(d, y, seed):
        m = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000))
        m.fit(xs[tr], y[tr])
        pred[te] = m.predict(xs[te])
    r["exactitude_equilibree"] = balanced_accuracy_score(y, pred)
    r["hasard"] = 1 / len(keep_classes)
    if n_boot:
        dd = d.assign(label=1, _y=y, _p=pred)
        r["ic_bas"], r["ic_haut"], _ = common.speaker_bootstrap(
            dd.assign(label=np.arange(len(dd)) % 2),  # label only used to skip one-class draws
            lambda b: balanced_accuracy_score(b._y, b._p), n_boot, seed)
    return r, pred


def main():
    p = common.add_common_args(argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--model", default="finetune", choices=["finetune", "pretrained"])
    p.add_argument("--reps", default=",".join(common.REPRESENTATIONS))
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--force", action="store_true", help="recalculer même si en cache")
    a = p.parse_args()
    common.seed_everything(a.seed)
    t = common.Timer()
    src = common.base_dir(a) / "C1_embeddings" / a.model
    out = common.sub_dir(a, "C3_sondes", a.model)
    parts = common.sub_dir(a, "C3_sondes", a.model, "parts")
    idx = pd.read_parquet(src / "index.parquet")
    tr_asv = (idx.corpus == "asv19_train").to_numpy()
    tests = {c: (idx.corpus == c).to_numpy() for c in ["asv19_eval", "itw", "mlitw"] if (idx.corpus == c).any()}
    ml = idx[tests["mlitw"]].reset_index(drop=True)
    y_ml = ml.label.to_numpy()
    ml_folds = folds(ml, y_ml, a.seed)

    # ---- S3 control: acoustic measures of A4 on the same ML-ITW clips and folds
    acou_file = common.base_dir(a) / "A4_acoustique" / "acoustique_par_extrait.parquet"
    s3_rows = []
    if acou_file.exists():
        from acoustic_inventory import FEATURES, N_BINS
        cache = common.read_parts(common.cache_dir(a, "acoustique")).drop_duplicates("uid").set_index("uid")
        feats = ml.uid.map(lambda u: u in cache.index).to_numpy()
        if feats.all():
            scal = cache.loc[ml.uid, FEATURES].to_numpy()
            ltas = 10 * np.log10(cache.loc[ml.uid, [f"ltas_{i}" for i in range(N_BINS)]].to_numpy() + 1e-20)
            for name, x in [("S3 (7 mesures)", scal), ("S3+ (7 mesures + spectre)", np.hstack([scal, ltas]))]:
                r = scored_stats(ml, oof_scores(x, y_ml, ml_folds), a.n_boot, a.seed)
                s3_rows.append({"sonde": name, "representation": "acoustique", "test": "mlitw (VC 5 plis)", **r})
        else:
            print(f"S3 : {int((~feats).sum())} extraits ML-ITW sans mesures A4 ; lance acoustic_inventory.py")
    else:
        print("S3 : A4 absent, sonde témoin ignorée")

    rows, decomp, attrs = [], [], []
    for rep in a.reps.split(","):
        f = src / f"{rep}.npy"
        if not f.exists():
            continue
        cache = parts / f"{rep}.pkl"
        if cache.exists() and not a.force:
            r1, r2, r3 = pd.read_pickle(cache)
        else:
            x = np.load(f)
            # S1
            m = probe().fit(x[tr_asv], idx.label.to_numpy()[tr_asv])
            s1 = {c: m.predict_proba(x[sel])[:, list(m.classes_).index(1)] for c, sel in tests.items()}
            r1 = [{"sonde": "S1", "representation": rep, "test": c,
                   **scored_stats(idx[sel], s1[c], a.n_boot, a.seed)} for c, sel in tests.items()]
            # S2
            x_ml = x[tests["mlitw"]]
            s2 = oof_scores(x_ml, y_ml, ml_folds)
            r1.append({"sonde": "S2", "representation": rep, "test": "mlitw (VC 5 plis)",
                       **scored_stats(ml, s2, a.n_boot, a.seed)})
            r2 = {"representation": rep, **decomposition(idx[tests["asv19_eval"]], s1["asv19_eval"], ml,
                                                          s1["mlitw"], s2, a.n_boot, a.seed)}
            # S4
            r3 = []
            for col in ["language", "platform"]:
                r, _ = attribute_probe(x_ml, ml, col, a.seed, a.n_boot)
                r3.append({"representation": rep, **r})
            pd.to_pickle((r1, r2, r3), cache)
        rows += r1
        decomp.append(r2)
        attrs += r3
        print(f"{rep} fait | {t}")

    probes_t = pd.DataFrame(rows + s3_rows)
    decomp_t = pd.DataFrame(decomp)
    attrs_t = pd.DataFrame(attrs)
    common.write_csv(probes_t, out / "sondes_eer.csv", index=False)
    common.write_csv(decomp_t, out / "decomposition_muller.csv", index=False)
    common.write_csv(attrs_t, out / "sondes_langue_plateforme.csv", index=False)

    # ---- figure: EER per layer for S1 (each test) and S2
    plt = common.setup_mpl()
    reps = [r for r in a.reps.split(",") if r in set(probes_t.representation)]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    series = [("S1", "asv19_eval"), ("S1", "itw"), ("S1", "mlitw"), ("S2", "mlitw (VC 5 plis)")]
    for j, (s, test) in enumerate(series):
        d = probes_t[(probes_t.sonde == s) & (probes_t.test == test)].set_index("representation").reindex(reps)
        if d.eer.isna().all():
            continue
        xs = np.arange(len(reps))
        ax.plot(xs, 100 * d.eer, color=common.CATEGORICAL[j], marker="o", markersize=5, label=f"{s}, {test}")
        if "eer_ic_bas" in d:
            ax.fill_between(xs, 100 * d.eer_ic_bas, 100 * d.eer_ic_haut, color=common.CATEGORICAL[j], alpha=0.15, linewidth=0)
    for r, ls in zip(s3_rows, ["--", ":"]):
        ax.axhline(100 * r["eer"], color=common.OTHER, linestyle=ls, linewidth=1.2, label=f"{r['sonde']}, témoin")
    ax.set_xticks(np.arange(len(reps)), reps)
    ax.set_ylabel("EER % (IC 95 % bootstrap locuteurs)")
    ax.set_title(f"Sondes linéaires par représentation ({a.model})")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.savefig(out / "sondes_eer_par_couche.png")
    plt.close(fig)

    def ci(r, k):
        if pd.isna(r.get(k)):
            return "—"
        lo, hi = r.get(f"{k}_ic_bas"), r.get(f"{k}_ic_haut")
        return common.pct(r[k], 1) + ("" if pd.isna(lo) else f" [{common.pct(lo, 1)} ; {common.pct(hi, 1)}]")

    lines = ["| Sonde | Repr. | Test | Vrais / faux | Locuteurs | EER % [IC] | AUC % [IC] | Note |", "|---|---|---|---|---|---|---|---|"]
    for _, r in probes_t.iterrows():
        lines.append(f"| {r.sonde} | {r.representation} | {r.test} | {r.n_vrais} / {r.n_faux} | {r.n_locuteurs} | "
                     f"{ci(r, 'eer')} | {ci(r, 'auc')} | {'petit effectif' if r.non_fiable else ''} |")
    dl = ["| Repr. | EER S1 ASV % | EER S1 ML-ITW % | EER S2 % | Dureté (pts) [IC] | Différence (pts) [IC] |", "|---|---|---|---|---|---|"]
    for _, r in decomp_t.iterrows():
        dl.append(f"| {r.representation} | {common.pct(r.eer_S1_asv, 1)} | {common.pct(r.eer_S1_mlitw, 1)} | {common.pct(r.eer_S2, 1)} | "
                  f"{ci(r, 'durete')} | {ci(r, 'difference')} |")
    al = ["| Repr. | Cible | Classes gardées | n | Exactitude équilibrée % [IC] | Hasard % | Classes écartées (< 5 locuteurs) |", "|---|---|---|---|---|---|---|"]
    for _, r in attrs_t.iterrows():
        acc = "—" if pd.isna(r.get("exactitude_equilibree")) else (
            common.pct(r.exactitude_equilibree, 1) + ("" if pd.isna(r.get("ic_bas")) else f" [{common.pct(r.ic_bas, 1)} ; {common.pct(r.ic_haut, 1)}]"))
        al.append(f"| {r.representation} | {r.cible} | {r.classes_gardees} | {r.n} | {acc} | {common.pct(r.get('hasard'), 1)} | {r.classes_ecartees} |")
    n_tr = int(tr_asv.sum())
    common.write_summary_fragment(a, f"07_sondes_{a.model}", f"""
## C3, sondes linéaires ({a.model})

- Hypothèses visées : S1 et décomposition (écart de domaine en général), S2 contre S3 (biais de source),
  S4 (H1 plateforme et H2 langue encodées dans les représentations).
- Régression logistique, standardisation ajustée sur l'entraînement seul, classes pondérées. S1 entraînée sur
  {n_tr} extraits d'ASVspoof train. S2, S3 et S4 : validation croisée à {len(ml_folds)} plis groupés par locuteur sur
  ML-ITW diagnostic ({len(ml)} extraits). IC 95 % : bootstrap sur les locuteurs des scores de test ({a.n_boot} tirages),
  sans la variabilité de l'ajustement.
- Si S3 approche S2, la sonde S2 peut s'appuyer sur la source plutôt que sur la synthèse.

{chr(10).join(lines)}

### Décomposition à la Müller et coll. (2024)

Dureté = EER S2 − EER S1 sur ASVspoof eval. Différence = EER S1 sur ML-ITW − EER S2.

{chr(10).join(dl)}

### S4, langue et plateforme

{chr(10).join(al)}

- Figure : `C3_sondes/{a.model}/sondes_eer_par_couche.png`.
""")
    print("Écrit :", out, "|", t)


if __name__ == "__main__":
    main()
