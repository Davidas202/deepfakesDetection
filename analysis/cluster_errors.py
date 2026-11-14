"""C4. K-means on the ML-ITW embeddings (diagnostic part, C1 subset), then per cluster: model error
rates at the ASVspoof EER threshold and composition (language, platform, speakers).

Embeddings standardised and reduced to 50 principal components (fitted on these ML-ITW rows),
then K-means (fixed seed). Model scores come from the manifest (score.py).
Cluster labels are cached (<out>/C4_groupes/<model>/kmeans_<rep>_k<k>.npy).

Example:
  python analysis/cluster_errors.py --limit 50 --k 4
  python analysis/cluster_errors.py --reps l8,l24,aasist --k 10
"""
from __future__ import annotations

import argparse
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import common


PCA_COMPONENTS = 50



# ================================================================ clustering


# "a 50 %, b 30 %, c 20 %": the most frequent values of a column with their share.
def top_shares(values: pd.Series, count: int = 3) -> str:
    shares = values.value_counts(normalize=True)
    return ", ".join(f"{value} {100 * share:.0f} %" for value, share in shares.head(count).items())


# K-means labels of the ML-ITW rows, cached per representation and k (recomputed if the row count changed).
def cluster_labels(
    embeddings: np.ndarray, cluster_count: int, seed: int, cache_path: Path
) -> np.ndarray:
    if cache_path.exists() and len(np.load(cache_path)) == len(embeddings):
        return np.load(cache_path)

    standardized_embeddings = StandardScaler().fit_transform(embeddings)
    reduced_embeddings = PCA(n_components=min(PCA_COMPONENTS, len(standardized_embeddings) - 1),
                             random_state=seed).fit_transform(standardized_embeddings)
    labels = KMeans(n_clusters=cluster_count, n_init=10, random_state=seed).fit_predict(reduced_embeddings)
    np.save(cache_path, labels)
    return labels


# Size, error rates at the ASVspoof threshold and composition of one cluster.
def cluster_statistics(cluster_number: int, cluster_rows: pd.DataFrame) -> dict[str, Any]:
    bona_fide_rows = cluster_rows[cluster_rows.label == 1]
    spoof_rows = cluster_rows[cluster_rows.label == 0]
    has_both_classes = len(bona_fide_rows) and len(spoof_rows)

    return {
        "groupe": cluster_number,
        "n": len(cluster_rows),
        "n_vrais": len(bona_fide_rows),
        "n_faux": len(spoof_rows),
        "part_vrais": len(bona_fide_rows) / len(cluster_rows) if len(cluster_rows) else np.nan,
        "taux_erreur": cluster_rows.erreur.mean(),
        "FR_vrais_rejetes": bona_fide_rows.erreur.mean() if len(bona_fide_rows) else np.nan,
        "FA_faux_acceptes": spoof_rows.erreur.mean() if len(spoof_rows) else np.nan,
        "eer_interne": common.compute_eer(cluster_rows.label, cluster_rows.score) if has_both_classes else np.nan,
        "n_locuteurs": cluster_rows.speaker.nunique(),
        "part_locuteur_principal": cluster_rows.speaker.value_counts(normalize=True).iloc[0],
        "langues": top_shares(cluster_rows.language),
        "plateformes": top_shares(cluster_rows.platform),
        "non_fiable": bool(min(len(bona_fide_rows), len(spoof_rows)) < common.MIN_CLIPS_PER_CLASS),
    }



# ================================================================ figure and summary


def plot_cluster_errors(
    cluster_table: pd.DataFrame, title: str, cluster_count: int, path: Path, pyplot: ModuleType
) -> None:
    figure, axis = pyplot.subplots(figsize=(7, 0.35 * cluster_count + 1.2))
    positions = np.arange(len(cluster_table))

    axis.barh(positions - 0.18, 100 * cluster_table.FR_vrais_rejetes.fillna(0), height=0.34,
              color=common.CLASS_COLOR[1], label="vrais rejetés (FR)")
    axis.barh(positions + 0.18, 100 * cluster_table.FA_faux_acceptes.fillna(0), height=0.34,
              color=common.CLASS_COLOR[0], label="faux acceptés (FA)")

    tick_labels = [f"g{row.groupe} ({row.n_vrais}/{row.n_faux}) {row.plateformes.split(',')[0]}"
                   for _, row in cluster_table.iterrows()]
    axis.set_yticks(positions, tick_labels, fontsize=7)
    axis.invert_yaxis()
    axis.set_xlabel("% au seuil EER d'ASVspoof")
    axis.set_title(title)
    axis.legend(fontsize=7)
    figure.savefig(path)
    pyplot.close(figure)


def cluster_table_markdown(representation: str, cluster_table: pd.DataFrame) -> str:
    lines = ["| Groupe | Vrais / faux | Erreur % | FR % | FA % | EER interne % | Locuteurs (part du 1er) "
             "| Langues | Plateformes | Note |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for _, row in cluster_table.iterrows():
        note = "petit effectif" if row.non_fiable else ""
        lines.append(
            f"| {row.groupe} | {row.n_vrais} / {row.n_faux} | {common.format_percent(row.taux_erreur, 1)} | "
            f"{common.format_percent(row.FR_vrais_rejetes, 1)} | {common.format_percent(row.FA_faux_acceptes, 1)} | "
            f"{common.format_percent(row.eer_interne, 1)} | "
            f"{row.n_locuteurs} ({100 * row.part_locuteur_principal:.0f} %) | "
            f"{row.langues} | {row.plateformes} | {note} |"
        )
    return f"### Représentation {representation}\n\n" + "\n".join(lines)



# ================================================================ main


def main() -> None:
    parser = common.add_common_arguments(argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--model", default="finetune", choices=["finetune", "pretrained"])
    parser.add_argument("--reps", default="l8,l24,aasist")
    parser.add_argument("--k", type=int, default=10)
    arguments = parser.parse_args()

    common.seed_everything(arguments.seed)
    pyplot = common.setup_matplotlib()
    embeddings_directory = common.output_root(arguments) / "C1_embeddings" / arguments.model
    output_directory = common.output_subdirectory(arguments, "C4_groupes", arguments.model)

    # ---- ML-ITW rows of the C1 subset, with the model score and its error at the ASVspoof threshold
    index = pd.read_parquet(embeddings_directory / "index.parquet")
    manifest = common.load_manifest(arguments)
    asvspoof_threshold = common.asvspoof_eer_threshold(manifest)

    is_mlitw = (index.corpus == "mlitw").to_numpy()
    mlitw_rows = index[is_mlitw].reset_index(drop=True)
    mlitw_rows["score"] = mlitw_rows.uid.map(manifest.set_index("uid").score)
    if mlitw_rows.score.isna().any():
        raise SystemExit(f"{mlitw_rows.score.isna().sum()} extraits ML-ITW sans score : lance score.py")
    mlitw_rows["erreur"] = np.where(mlitw_rows.label == 1,
                                    mlitw_rows.score < asvspoof_threshold,
                                    mlitw_rows.score >= asvspoof_threshold)

    # ---- clusters per representation
    summary_sections = []
    for representation in arguments.reps.split(","):
        embeddings_file = embeddings_directory / f"{representation}.npy"
        if not embeddings_file.exists():
            continue

        labels = cluster_labels(np.load(embeddings_file)[is_mlitw], arguments.k, arguments.seed,
                                output_directory / f"kmeans_{representation}_k{arguments.k}.npy")
        cluster_table = pd.DataFrame([
            cluster_statistics(cluster_number, mlitw_rows[labels == cluster_number])
            for cluster_number in range(arguments.k)
        ]).sort_values("taux_erreur", ascending=False)
        common.write_csv(cluster_table, output_directory / f"groupes_{representation}_k{arguments.k}.csv", index=False)

        plot_cluster_errors(cluster_table, f"Groupes k-means, {representation} ({arguments.model}), ML-ITW diagnostic",
                            arguments.k, output_directory / f"groupes_{representation}_k{arguments.k}.png", pyplot)
        summary_sections.append(cluster_table_markdown(representation, cluster_table))
        print(f"{representation} fait")

    common.write_summary_fragment(arguments, f"08_groupes_{arguments.model}", f"""
## C4, groupes d'erreurs sur ML-ITW ({arguments.model})

- Hypothèses visées : H1 à H4 (les erreurs se concentrent-elles dans des groupes d'une langue, d'une plateforme ou d'un locuteur ?).
- ML-ITW diagnostic, sous-échantillon C1 ({len(mlitw_rows)} extraits). Standardisation, PCA {PCA_COMPONENTS}, k-means k = {arguments.k}, graine {arguments.seed}.
- Erreurs du modèle au seuil EER d'ASVspoof ({asvspoof_threshold:.3f}). Sans intervalle de confiance.

{chr(10).join(summary_sections)}
""")
    print("Écrit :", output_directory)


if __name__ == "__main__":
    main()
