"""C2. PCA fitted on ASVspoof only, other corpora projected; t-SNE on the first 50 components.

For each representation (default l8, l24, aasist of the fine-tuned model):
  - standardisation and PCA fitted on the ASVspoof rows of the C1 subset (train + eval);
  - explained-variance curve (ASVspoof) and share of each corpus' variance kept by the
    first 50 ASVspoof components (low share = the corpus lies outside the ASVspoof subspace);
  - 2D scatter plots (PC1-PC2 and t-SNE) coloured by corpus, class, language and platform.
t-SNE coordinates are cached (<out>/C2_pca_tsne/<model>/tsne_<rep>.npy).

Example:
  python analysis/pca_tsne.py --limit 50
  python analysis/pca_tsne.py --reps l8,l24,aasist
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

import common

NOMS = {"corpus": "corpus", "class": "classe", "language": "langue", "platform": "plateforme"}


def kept_variance(z_std, pca):
    """Share of the total variance of z_std (centred on itself) inside the PCA subspace."""
    zc = z_std - z_std.mean(axis=0)
    proj = zc @ pca.components_.T
    return float((proj ** 2).sum() / (zc ** 2).sum())


def scatter_panel(ax, xy, idx, by, plt):
    if by == "class":
        values = idx.label.map(common.CLASS_NAME).to_numpy()
        mapping = {"vrai": common.CLASS_COLOR[1], "faux": common.CLASS_COLOR[0]}
        bg = np.zeros(len(idx), bool)
    elif by == "corpus":
        values, mapping = common.category_colors(idx.corpus.to_numpy())
        bg = np.zeros(len(idx), bool)
    else:
        # language and platform only make sense inside ML-ITW: other corpora drawn as grey background
        bg = (idx.corpus != "mlitw").to_numpy()
        values = np.array(["autres corpus"] * len(idx), dtype=object)
        if (~bg).any():
            v, m = common.category_colors(idx.loc[~bg, by].to_numpy())
            values[~bg] = v
            mapping = m
        else:
            mapping = {}
    ax.scatter(xy[bg, 0], xy[bg, 1], s=2, c="#ecebe6", linewidths=0, label="autres corpus" if bg.any() else None)
    for name, color in mapping.items():
        sel = (values == name) & ~bg
        if sel.any():
            ax.scatter(xy[sel, 0], xy[sel, 1], s=3, c=color, linewidths=0, alpha=0.7, label=f"{name} ({sel.sum()})")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(markerscale=4, fontsize=7, loc="best")


def main():
    p = common.add_common_args(argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--model", default="finetune", choices=["finetune", "pretrained"])
    p.add_argument("--reps", default="l8,l24,aasist")
    p.add_argument("--n-components", type=int, default=50)
    p.add_argument("--perplexity", type=float, default=30)
    a = p.parse_args()
    common.seed_everything(a.seed)
    plt = common.setup_mpl()
    t = common.Timer()
    src = common.base_dir(a) / "C1_embeddings" / a.model
    out = common.sub_dir(a, "C2_pca_tsne", a.model)
    idx = pd.read_parquet(src / "index.parquet")
    asv = idx.corpus.str.startswith("asv19").to_numpy()

    summary, curves = [], {}
    for rep in a.reps.split(","):
        f = src / f"{rep}.npy"
        if not f.exists():
            print(f"{rep} absent pour {a.model}, ignoré")
            continue
        z = np.load(f)
        scaler = StandardScaler().fit(z[asv])
        zs = scaler.transform(z)
        n_comp = min(a.n_components, asv.sum() - 1, z.shape[1])
        pca = PCA(n_components=n_comp, random_state=a.seed).fit(zs[asv])
        proj = pca.transform(zs)
        curves[rep] = np.cumsum(pca.explained_variance_ratio_)
        row = {"representation": rep, "dimension": z.shape[1], "n_composantes": n_comp,
               "variance_asv_2pc": curves[rep][min(1, n_comp - 1)], "variance_asv_10pc": curves[rep][min(9, n_comp - 1)],
               f"variance_asv_{n_comp}pc": curves[rep][-1]}
        for c in sorted(idx.corpus.unique()):
            sel = (idx.corpus == c).to_numpy()
            row[f"variance_gardee_{c}"] = kept_variance(zs[sel], pca)
            row[f"n_{c}"] = int(sel.sum())
        summary.append(row)

        cache = out / f"tsne_{rep}.npy"
        if cache.exists() and len(np.load(cache)) == len(idx):
            emb2 = np.load(cache)
        else:
            perp = min(a.perplexity, (len(idx) - 1) / 3)
            emb2 = TSNE(n_components=2, perplexity=perp, init="pca", random_state=a.seed).fit_transform(proj)
            np.save(cache, emb2)

        fig, axes = plt.subplots(2, 4, figsize=(18, 9))
        for j, by in enumerate(["corpus", "class", "language", "platform"]):
            scatter_panel(axes[0, j], proj[:, :2], idx, by, plt)
            scatter_panel(axes[1, j], emb2, idx, by, plt)
            axes[0, j].set_title(f"PCA (ajustée sur ASVspoof), par {NOMS[by]}")
            axes[1, j].set_title(f"t-SNE ({n_comp} CP), par {NOMS[by]}")
        fig.suptitle(f"{a.model}, représentation {rep}")
        fig.tight_layout()
        fig.savefig(out / f"pca_tsne_{rep}.png")
        plt.close(fig)
        print(f"{rep} fait | {t}")

    tab = pd.DataFrame(summary)
    common.write_csv(tab, out / "variance_expliquee.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    for j, (rep, c) in enumerate(curves.items()):
        ax.plot(np.arange(1, len(c) + 1), 100 * c, color=common.CATEGORICAL[j], label=rep)
    ax.set_xlabel("nombre de composantes")
    ax.set_ylabel("variance expliquée cumulée, ASVspoof (%)")
    ax.legend()
    fig.savefig(out / "variance_expliquee.png")
    plt.close(fig)

    corpora = sorted(idx.corpus.unique())
    head = "| Représentation | Var. ASV 2 CP | Var. ASV 10 CP | Var. ASV toutes CP | " + " | ".join(
        f"Var. gardée {c}" for c in corpora) + " |"
    lines = [head, "|" + "---|" * (4 + len(corpora))]
    for r in summary:
        last = [k for k in r if k.startswith("variance_asv_") and k.endswith("pc")][-1]
        lines.append(f"| {r['representation']} | {common.pct(r['variance_asv_2pc'], 1)} | {common.pct(r['variance_asv_10pc'], 1)} | "
                     f"{common.pct(r[last], 1)} | " + " | ".join(common.pct(r[f'variance_gardee_{c}'], 1) for c in corpora) + " |")
    counts = ", ".join(f"{c} {int((idx.corpus == c).sum())}" for c in corpora)
    common.write_summary_fragment(a, f"06_pca_{a.model}", f"""
## C2, PCA et t-SNE ({a.model})

- Hypothèses visées : H1 à H4 (les nuages se regroupent-ils par corpus, langue ou plateforme plutôt que par classe ?).
- Standardisation et PCA ajustées sur ASVspoof seulement ({a.n_components} composantes au plus), autres corpus projetés.
- Extraits : {counts}.
- « Var. gardée » = part de la variance d'un corpus (centré sur lui-même) contenue dans le sous-espace des
  composantes d'ASVspoof. Aucun intervalle n'est calculé pour ces parts.

{chr(10).join(lines)}

- Figures : `C2_pca_tsne/{a.model}/pca_tsne_<rep>.png`, `C2_pca_tsne/{a.model}/variance_expliquee.png`.
""")
    print("Écrit :", out, "|", t)


if __name__ == "__main__":
    main()
