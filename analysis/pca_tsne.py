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
from __future__ import annotations

import argparse
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

import common

if TYPE_CHECKING:
    from matplotlib.axes import Axes


COLOUR_BY_OPTIONS = ["corpus", "class", "language", "platform"]
COLOUR_BY_FRENCH_NAMES = {"corpus": "corpus", "class": "classe", "language": "langue", "platform": "plateforme"}
BACKGROUND_LABEL = "autres corpus"



# ================================================================ projections


# Share of the total variance of standardized_embeddings (centred on itself) inside the PCA subspace.
def kept_variance(standardized_embeddings: np.ndarray, pca: PCA) -> float:
    centred_embeddings = standardized_embeddings - standardized_embeddings.mean(axis=0)
    projection = centred_embeddings @ pca.components_.T
    return float((projection ** 2).sum() / (centred_embeddings ** 2).sum())


# 2D t-SNE of the PCA projection, cached per representation (recomputed if the row count changed).
def tsne_coordinates(
    pca_projection: np.ndarray, cache_path: Path, row_count: int, perplexity: float, seed: int
) -> np.ndarray:
    if cache_path.exists() and len(np.load(cache_path)) == row_count:
        return np.load(cache_path)

    effective_perplexity = min(perplexity, (row_count - 1) / 3)
    coordinates = TSNE(n_components=2, perplexity=effective_perplexity, init="pca",
                       random_state=seed).fit_transform(pca_projection)
    np.save(cache_path, coordinates)
    return coordinates



# ================================================================ figures


# Value and color of each point for one colouring; language and platform only make sense inside
# ML-ITW, so the other corpora are flagged as grey background.
def point_categories(index: pd.DataFrame, colour_by: str) -> tuple[np.ndarray, dict[Any, str], np.ndarray]:
    if colour_by == "class":
        values = index.label.map(common.CLASS_NAME).to_numpy()
        mapping = {"vrai": common.CLASS_COLOR[1], "faux": common.CLASS_COLOR[0]}
        is_background = np.zeros(len(index), bool)
        return values, mapping, is_background

    if colour_by == "corpus":
        values, mapping = common.category_colors(index.corpus.to_numpy())
        is_background = np.zeros(len(index), bool)
        return values, mapping, is_background

    is_background = (index.corpus != "mlitw").to_numpy()
    values = np.array([BACKGROUND_LABEL] * len(index), dtype=object)
    mapping: dict[Any, str] = {}
    if (~is_background).any():
        mlitw_values, mapping = common.category_colors(index.loc[~is_background, colour_by].to_numpy())
        values[~is_background] = mlitw_values
    return values, mapping, is_background


def scatter_panel(axis: Axes, coordinates: np.ndarray, index: pd.DataFrame, colour_by: str) -> None:
    values, mapping, is_background = point_categories(index, colour_by)

    axis.scatter(coordinates[is_background, 0], coordinates[is_background, 1], s=2, c="#ecebe6", linewidths=0,
                 label=BACKGROUND_LABEL if is_background.any() else None)
    for name, color in mapping.items():
        selected = (values == name) & ~is_background
        if selected.any():
            axis.scatter(coordinates[selected, 0], coordinates[selected, 1], s=3, c=color, linewidths=0,
                         alpha=0.7, label=f"{name} ({selected.sum()})")

    axis.set_xticks([])
    axis.set_yticks([])
    axis.legend(markerscale=4, fontsize=7, loc="best")


def plot_projections(
    pca_projection: np.ndarray,
    tsne_projection: np.ndarray,
    index: pd.DataFrame,
    title: str,
    component_count: int,
    path: Path,
    pyplot: ModuleType,
) -> None:
    figure, axes = pyplot.subplots(2, 4, figsize=(18, 9))
    for column, colour_by in enumerate(COLOUR_BY_OPTIONS):
        scatter_panel(axes[0, column], pca_projection[:, :2], index, colour_by)
        scatter_panel(axes[1, column], tsne_projection, index, colour_by)
        axes[0, column].set_title(f"PCA (ajustée sur ASVspoof), par {COLOUR_BY_FRENCH_NAMES[colour_by]}")
        axes[1, column].set_title(f"t-SNE ({component_count} CP), par {COLOUR_BY_FRENCH_NAMES[colour_by]}")
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path)
    pyplot.close(figure)


def plot_explained_variance(cumulative_curves: dict[str, np.ndarray], path: Path, pyplot: ModuleType) -> None:
    figure, axis = pyplot.subplots(figsize=(5.5, 3.5))
    for position, (representation, cumulative_variance) in enumerate(cumulative_curves.items()):
        axis.plot(np.arange(1, len(cumulative_variance) + 1), 100 * cumulative_variance,
                  color=common.CATEGORICAL_COLORS[position], label=representation)
    axis.set_xlabel("nombre de composantes")
    axis.set_ylabel("variance expliquée cumulée, ASVspoof (%)")
    axis.legend()
    figure.savefig(path)
    pyplot.close(figure)



# ================================================================ summary


def write_summary(
    arguments: argparse.Namespace, index: pd.DataFrame, summary_rows: list[dict[str, Any]]
) -> None:
    corpora = sorted(index.corpus.unique())
    header = ("| Représentation | Var. ASV 2 CP | Var. ASV 10 CP | Var. ASV toutes CP | "
              + " | ".join(f"Var. gardée {corpus}" for corpus in corpora) + " |")
    lines = [header, "|" + "---|" * (4 + len(corpora))]

    for row in summary_rows:
        all_components_key = [key for key in row if key.startswith("variance_asv_") and key.endswith("pc")][-1]
        kept_per_corpus = " | ".join(common.format_percent(row[f"variance_gardee_{corpus}"], 1) for corpus in corpora)
        lines.append(f"| {row['representation']} | {common.format_percent(row['variance_asv_2pc'], 1)} | "
                     f"{common.format_percent(row['variance_asv_10pc'], 1)} | "
                     f"{common.format_percent(row[all_components_key], 1)} | " + kept_per_corpus + " |")

    clip_counts = ", ".join(f"{corpus} {int((index.corpus == corpus).sum())}" for corpus in corpora)
    common.write_summary_fragment(arguments, f"06_pca_{arguments.model}", f"""
## C2, PCA et t-SNE ({arguments.model})

- Hypothèses visées : H1 à H4 (les nuages se regroupent-ils par corpus, langue ou plateforme plutôt que par classe ?).
- Standardisation et PCA ajustées sur ASVspoof seulement ({arguments.n_components} composantes au plus), autres corpus projetés.
- Extraits : {clip_counts}.
- « Var. gardée » = part de la variance d'un corpus (centré sur lui-même) contenue dans le sous-espace des
  composantes d'ASVspoof. Aucun intervalle n'est calculé pour ces parts.

{chr(10).join(lines)}

- Figures : `C2_pca_tsne/{arguments.model}/pca_tsne_<rep>.png`, `C2_pca_tsne/{arguments.model}/variance_expliquee.png`.
""")



# ================================================================ main


def main() -> None:
    parser = common.add_common_arguments(argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--model", default="finetune", choices=["finetune", "pretrained"])
    parser.add_argument("--reps", default="l8,l24,aasist")
    parser.add_argument("--n-components", type=int, default=50)
    parser.add_argument("--perplexity", type=float, default=30)
    arguments = parser.parse_args()

    common.seed_everything(arguments.seed)
    pyplot = common.setup_matplotlib()
    timer = common.Timer()

    embeddings_directory = common.output_root(arguments) / "C1_embeddings" / arguments.model
    output_directory = common.output_subdirectory(arguments, "C2_pca_tsne", arguments.model)
    index = pd.read_parquet(embeddings_directory / "index.parquet")
    is_asvspoof = index.corpus.str.startswith("asv19").to_numpy()

    summary_rows: list[dict[str, Any]] = []
    cumulative_curves: dict[str, np.ndarray] = {}

    for representation in arguments.reps.split(","):
        embeddings_file = embeddings_directory / f"{representation}.npy"
        if not embeddings_file.exists():
            print(f"{representation} absent pour {arguments.model}, ignoré")
            continue

        # ---- standardisation and PCA fitted on ASVspoof only
        embeddings = np.load(embeddings_file)
        scaler = StandardScaler().fit(embeddings[is_asvspoof])
        standardized_embeddings = scaler.transform(embeddings)
        component_count = min(arguments.n_components, is_asvspoof.sum() - 1, embeddings.shape[1])
        pca = PCA(n_components=component_count, random_state=arguments.seed).fit(standardized_embeddings[is_asvspoof])
        pca_projection = pca.transform(standardized_embeddings)
        cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
        cumulative_curves[representation] = cumulative_variance

        # ---- explained and kept variance
        summary_row = {
            "representation": representation,
            "dimension": embeddings.shape[1],
            "n_composantes": component_count,
            "variance_asv_2pc": cumulative_variance[min(1, component_count - 1)],
            "variance_asv_10pc": cumulative_variance[min(9, component_count - 1)],
            f"variance_asv_{component_count}pc": cumulative_variance[-1],
        }
        for corpus in sorted(index.corpus.unique()):
            is_corpus = (index.corpus == corpus).to_numpy()
            summary_row[f"variance_gardee_{corpus}"] = kept_variance(standardized_embeddings[is_corpus], pca)
            summary_row[f"n_{corpus}"] = int(is_corpus.sum())
        summary_rows.append(summary_row)

        # ---- t-SNE and figure
        tsne_projection = tsne_coordinates(pca_projection, output_directory / f"tsne_{representation}.npy",
                                           len(index), arguments.perplexity, arguments.seed)
        plot_projections(pca_projection, tsne_projection, index, f"{arguments.model}, représentation {representation}",
                         component_count, output_directory / f"pca_tsne_{representation}.png", pyplot)
        print(f"{representation} fait | {timer}")

    common.write_csv(pd.DataFrame(summary_rows), output_directory / "variance_expliquee.csv", index=False)
    plot_explained_variance(cumulative_curves, output_directory / "variance_expliquee.png", pyplot)
    write_summary(arguments, index, summary_rows)
    print("Écrit :", output_directory, "|", timer)


if __name__ == "__main__":
    main()
