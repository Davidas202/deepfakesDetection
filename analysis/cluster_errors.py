"""C4. K-means on the ML-ITW embeddings (diagnostic part, C1 subset), then per cluster: model error
rates at the ASVspoof EER threshold and composition (language, platform, speakers).

Embeddings standardised and reduced to 50 principal components (fitted on these ML-ITW rows),
then K-means (fixed seed). Model scores come from the manifest (score.py).
Cluster labels are cached (<out>/C4_groupes/<model>/kmeans_<rep>_k<k>.npy).

Example:
  python analysis/cluster_errors.py --limit 50 --k 4
  python analysis/cluster_errors.py --reps l8,l24,aasist --k 10
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import common


def top(series, n=3):
    share = series.value_counts(normalize=True)
    return ", ".join(f"{k} {100 * v:.0f} %" for k, v in share.head(n).items())


def main():
    p = common.add_common_args(argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--model", default="finetune", choices=["finetune", "pretrained"])
    p.add_argument("--reps", default="l8,l24,aasist")
    p.add_argument("--k", type=int, default=10)
    a = p.parse_args()
    common.seed_everything(a.seed)
    plt = common.setup_mpl()
    src = common.base_dir(a) / "C1_embeddings" / a.model
    out = common.sub_dir(a, "C4_groupes", a.model)
    idx = pd.read_parquet(src / "index.parquet")
    man = common.load_manifest(a)
    thr = common.asv_threshold(man)
    ml_mask = (idx.corpus == "mlitw").to_numpy()
    ml = idx[ml_mask].reset_index(drop=True)
    ml["score"] = ml.uid.map(man.set_index("uid").score)
    if ml.score.isna().any():
        raise SystemExit(f"{ml.score.isna().sum()} extraits ML-ITW sans score : lance score.py")
    ml["erreur"] = np.where(ml.label == 1, ml.score < thr, ml.score >= thr)

    text = []
    for rep in a.reps.split(","):
        f = src / f"{rep}.npy"
        if not f.exists():
            continue
        cache = out / f"kmeans_{rep}_k{a.k}.npy"
        if cache.exists() and len(np.load(cache)) == len(ml):
            lab = np.load(cache)
        else:
            z = StandardScaler().fit_transform(np.load(f)[ml_mask])
            z = PCA(n_components=min(50, len(z) - 1), random_state=a.seed).fit_transform(z)
            lab = KMeans(n_clusters=a.k, n_init=10, random_state=a.seed).fit_predict(z)
            np.save(cache, lab)
        rows = []
        for c in range(a.k):
            g = ml[lab == c]
            real, fake = g[g.label == 1], g[g.label == 0]
            r = {"groupe": c, "n": len(g), "n_vrais": len(real), "n_faux": len(fake),
                 "part_vrais": len(real) / len(g) if len(g) else np.nan,
                 "taux_erreur": g.erreur.mean(), "FR_vrais_rejetes": real.erreur.mean() if len(real) else np.nan,
                 "FA_faux_acceptes": fake.erreur.mean() if len(fake) else np.nan,
                 "eer_interne": common.eer(g.label, g.score) if len(real) and len(fake) else np.nan,
                 "n_locuteurs": g.speaker.nunique(), "part_locuteur_principal": g.speaker.value_counts(normalize=True).iloc[0],
                 "langues": top(g.language), "plateformes": top(g.platform),
                 "non_fiable": bool(min(len(real), len(fake)) < common.MIN_PER_CLASS)}
            rows.append(r)
        tab = pd.DataFrame(rows).sort_values("taux_erreur", ascending=False)
        common.write_csv(tab, out / f"groupes_{rep}_k{a.k}.csv", index=False)

        fig, ax = plt.subplots(figsize=(7, 0.35 * a.k + 1.2))
        y = np.arange(len(tab))
        ax.barh(y - 0.18, 100 * tab.FR_vrais_rejetes.fillna(0), height=0.34, color=common.CLASS_COLOR[1], label="vrais rejetés (FR)")
        ax.barh(y + 0.18, 100 * tab.FA_faux_acceptes.fillna(0), height=0.34, color=common.CLASS_COLOR[0], label="faux acceptés (FA)")
        ax.set_yticks(y, [f"g{r.groupe} ({r.n_vrais}/{r.n_faux}) {r.plateformes.split(',')[0]}" for _, r in tab.iterrows()], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("% au seuil EER d'ASVspoof")
        ax.set_title(f"Groupes k-means, {rep} ({a.model}), ML-ITW diagnostic")
        ax.legend(fontsize=7)
        fig.savefig(out / f"groupes_{rep}_k{a.k}.png")
        plt.close(fig)

        lines = ["| Groupe | Vrais / faux | Erreur % | FR % | FA % | EER interne % | Locuteurs (part du 1er) | Langues | Plateformes | Note |",
                 "|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in tab.iterrows():
            lines.append(f"| {r.groupe} | {r.n_vrais} / {r.n_faux} | {common.pct(r.taux_erreur, 1)} | {common.pct(r.FR_vrais_rejetes, 1)} | "
                         f"{common.pct(r.FA_faux_acceptes, 1)} | {common.pct(r.eer_interne, 1)} | {r.n_locuteurs} ({100 * r.part_locuteur_principal:.0f} %) | "
                         f"{r.langues} | {r.plateformes} | {'petit effectif' if r.non_fiable else ''} |")
        text.append(f"### Représentation {rep}\n\n" + "\n".join(lines))
        print(f"{rep} fait")

    common.write_summary_fragment(a, f"08_groupes_{a.model}", f"""
## C4, groupes d'erreurs sur ML-ITW ({a.model})

- Hypothèses visées : H1 à H4 (les erreurs se concentrent-elles dans des groupes d'une langue, d'une plateforme ou d'un locuteur ?).
- ML-ITW diagnostic, sous-échantillon C1 ({len(ml)} extraits). Standardisation, PCA 50, k-means k = {a.k}, graine {a.seed}.
- Erreurs du modèle au seuil EER d'ASVspoof ({thr:.3f}). Sans intervalle de confiance.

{chr(10).join(text)}
""")
    print("Écrit :", out)


if __name__ == "__main__":
    main()
