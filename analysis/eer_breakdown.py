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
from __future__ import annotations

import argparse
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

import numpy as np
import pandas as pd

import common


DURATION_BINS = [0, 2, 4, 6, np.inf]
DURATION_LABELS = ["< 2 s", "2-4 s", "4-6 s", "> 6 s"]
MLITW_GROUPINGS = ["language", "platform", "tranche_duree"]
COUNT_COLUMNS = ["n_vrais", "n_faux", "n_locuteurs"]

# (column, class of the clips concerned, test telling that a clip of that class is an error)
ERROR_RATES_AT_ASVSPOOF_THRESHOLD: list[tuple[str, int, Callable[[Any, float], Any]]] = [
    ("FA_seuil_asv", 0, np.greater_equal),  # spoof accepted as bona fide
    ("FR_seuil_asv", 1, np.less),  # bona fide rejected
]



# ================================================================ statistics of one cell


# Counts, error rates at the ASVspoof threshold, EER and AUC (with speaker-bootstrap intervals) of one cell.
def cell_statistics(cell_rows: pd.DataFrame, asvspoof_threshold: float, bootstrap_draws: int, seed: int) -> dict[str, Any]:
    bona_fide_count = (cell_rows.label == 1).sum()
    spoof_count = (cell_rows.label == 0).sum()
    statistics: dict[str, Any] = {
        "n_vrais": int(bona_fide_count),
        "n_faux": int(spoof_count),
        "n_locuteurs": cell_rows.speaker.nunique(),
        "non_fiable": bool(bona_fide_count < common.MIN_CLIPS_PER_CLASS or spoof_count < common.MIN_CLIPS_PER_CLASS),
    }

    for column_name, error_class, is_error in ERROR_RATES_AT_ASVSPOOF_THRESHOLD:
        class_rows = cell_rows[cell_rows.label == error_class]
        statistics[column_name] = float(is_error(class_rows.score, asvspoof_threshold).mean()) if len(class_rows) else np.nan
        if bootstrap_draws:
            statistics[f"{column_name}_ic_bas"], statistics[f"{column_name}_ic_haut"] = error_rate_bootstrap(
                cell_rows, error_class, asvspoof_threshold, is_error, bootstrap_draws, seed)

    if bona_fide_count == 0 or spoof_count == 0:
        return statistics

    statistics["eer"], statistics["seuil_eer"] = common.compute_eer_and_threshold(cell_rows.label, cell_rows.score)
    statistics["auc"] = common.compute_auc(cell_rows.label, cell_rows.score)
    if bootstrap_draws:
        statistics["eer_ic_bas"], statistics["eer_ic_haut"], statistics["tirages_valides"] = common.speaker_bootstrap(
            cell_rows, lambda frame: common.compute_eer(frame.label, frame.score), bootstrap_draws, seed)
        statistics["auc_ic_bas"], statistics["auc_ic_haut"], _ = common.speaker_bootstrap(
            cell_rows, lambda frame: common.compute_auc(frame.label, frame.score), bootstrap_draws, seed)

    return statistics


# Interval of a one-class error rate at a fixed threshold, speakers resampled.
def error_rate_bootstrap(
    cell_rows: pd.DataFrame,
    error_class: int,
    threshold: float,
    is_error: Callable[[Any, float], Any],
    bootstrap_draws: int,
    seed: int,
) -> tuple[float, float]:
    class_rows = cell_rows[cell_rows.label == error_class]
    if class_rows.empty:
        return np.nan, np.nan

    random_generator = np.random.default_rng(seed)
    speakers = class_rows.speaker.astype(str).to_numpy()
    unique_speakers, speaker_of_row = np.unique(speakers, return_inverse=True)
    errors = is_error(class_rows.score.to_numpy(), threshold).astype(float)
    clips_per_speaker = np.bincount(speaker_of_row, minlength=len(unique_speakers))
    errors_per_speaker = np.bincount(speaker_of_row, weights=errors, minlength=len(unique_speakers))

    error_rates = []
    for _ in range(bootstrap_draws):
        drawn_speakers = random_generator.integers(0, len(unique_speakers), len(unique_speakers))
        error_rates.append(errors_per_speaker[drawn_speakers].sum() / clips_per_speaker[drawn_speakers].sum())

    lower_bound, upper_bound = np.percentile(error_rates, [2.5, 97.5])
    return float(lower_bound), float(upper_bound)


# One row of statistics per group of group_column, counts as integers.
def statistics_per_group(
    rows: pd.DataFrame, group_column: str, asvspoof_threshold: float, bootstrap_draws: int, seed: int
) -> pd.DataFrame:
    statistics = {
        group_name: cell_statistics(group_rows, asvspoof_threshold, bootstrap_draws, seed)
        for group_name, group_rows in rows.groupby(group_column, observed=True)
    }
    table = pd.DataFrame(statistics).T.infer_objects()
    table.index.name = group_column
    for column in COUNT_COLUMNS:
        table[column] = table[column].astype(int)
    return table



# ================================================================ markdown


def markdown_table(table: pd.DataFrame, first_column_title: str) -> str:
    lines = [
        f"| {first_column_title} | Vrais / faux | Locuteurs | EER % [IC 95 %] | AUC % [IC 95 %] "
        "| FA au seuil ASV % | FR au seuil ASV % | Note |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, row in table.iterrows():
        note = "petit effectif" if row.non_fiable else ""
        if row.n_locuteurs < 5:
            note = (note + ", " if note else "") + f"{row.n_locuteurs} locuteur(s)"
        lines.append(
            f"| {key} | {row.n_vrais} / {row.n_faux} | {row.n_locuteurs} | {common.format_with_interval(row, 'eer')} | "
            f"{common.format_with_interval(row, 'auc')} | {common.format_with_interval(row, 'FA_seuil_asv')} | "
            f"{common.format_with_interval(row, 'FR_seuil_asv')} | {note} |"
        )
    return "\n".join(lines)



# ================================================================ figures


def plot_score_histograms(scored_clips: pd.DataFrame, path: Path, pyplot: ModuleType, asvspoof_threshold: float) -> None:
    corpora = [corpus for corpus in ["asv19_eval", "itw", "mlitw"] if corpus in set(scored_clips.corpus)]
    figure, axes = pyplot.subplots(1, len(corpora), figsize=(4.2 * len(corpora), 3.2), squeeze=False)
    bin_edges = np.linspace(scored_clips.score.min(), scored_clips.score.max(), 61)

    for axis, corpus in zip(axes[0], corpora):
        corpus_rows = scored_clips[scored_clips.corpus == corpus]
        for label in [1, 0]:
            class_scores = corpus_rows[corpus_rows.label == label].score
            axis.hist(class_scores, bins=bin_edges, density=True, histtype="stepfilled", alpha=0.35,
                      color=common.CLASS_COLOR[label], label=f"{common.CLASS_NAME[label]} (n = {len(class_scores)})")
            axis.hist(class_scores, bins=bin_edges, density=True, histtype="step",
                      color=common.CLASS_COLOR[label], linewidth=1.2)
        axis.axvline(asvspoof_threshold, color="#52514e", linestyle="--", linewidth=1,
                     label=f"seuil EER ASVspoof ({asvspoof_threshold:.2f})")
        axis.set_title(corpus)
        axis.set_xlabel("score (logit authentique)")
        axis.legend(loc="upper left")

    axes[0][0].set_ylabel("densité")
    figure.savefig(path)
    pyplot.close(figure)


# EER of each cell with its interval, sorted; grey points are cells with too few clips.
def plot_forest(table: pd.DataFrame, title: str, path: Path, pyplot: ModuleType) -> None:
    sorted_table = table.dropna(subset=["eer"]).sort_values("eer")
    if sorted_table.empty:
        return

    figure, axis = pyplot.subplots(figsize=(6, 0.3 * len(sorted_table) + 1.2))
    positions = np.arange(len(sorted_table))
    eer = sorted_table.eer
    lower_error = (eer - sorted_table.eer_ic_bas.fillna(eer)).clip(lower=0) * 100
    upper_error = (sorted_table.eer_ic_haut.fillna(eer) - eer).clip(lower=0) * 100
    colors = [common.OTHER_COLOR if unreliable else common.CATEGORICAL_COLORS[0]
              for unreliable in sorted_table.non_fiable]

    axis.errorbar(eer * 100, positions, xerr=[lower_error, upper_error], fmt="none", ecolor="#b9b8b2", elinewidth=1.5)
    axis.scatter(eer * 100, positions, s=36, c=colors, zorder=3, edgecolors="#fcfcfb", linewidths=1.5)
    axis.axvline(50, color="#52514e", linewidth=0.8, linestyle="--")
    axis.set_yticks(positions, [f"{key} ({row.n_vrais}/{row.n_faux})" for key, row in sorted_table.iterrows()])
    axis.set_xlabel("EER % (IC 95 % bootstrap locuteurs) ; gris = moins de 100 extraits par classe")
    axis.set_title(title)
    figure.savefig(path)
    pyplot.close(figure)



# ================================================================ main


def main() -> None:
    parser = common.add_common_arguments(argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--n-boot", type=int, default=1000)
    arguments = parser.parse_args()

    common.seed_everything(arguments.seed)
    pyplot = common.setup_matplotlib()
    timer = common.Timer()
    output_directory = common.output_subdirectory(arguments, "A3_eer")

    manifest = common.load_manifest(arguments)
    if "score" not in manifest:
        raise SystemExit("Pas de scores : lance analysis/score.py")
    scored_clips = manifest[manifest.score_utilise & manifest.score.notna()].copy()
    scored_clips["tranche_duree"] = pd.cut(scored_clips.duree_s, DURATION_BINS, right=False, labels=DURATION_LABELS)

    # ---- threshold at the EER of ASVspoof eval
    asvspoof_eval = scored_clips[scored_clips.corpus == "asv19_eval"]
    _, asvspoof_threshold = common.compute_eer_and_threshold(asvspoof_eval.label, asvspoof_eval.score)

    # ---- per corpus
    corpus_table = statistics_per_group(scored_clips, "corpus", asvspoof_threshold, arguments.n_boot, arguments.seed)
    corpus_table["seuil_asv"] = asvspoof_threshold
    common.write_csv(corpus_table, output_directory / "eer_par_corpus.csv")
    print(corpus_table[["n_vrais", "n_faux", "eer", "auc", "FA_seuil_asv", "FR_seuil_asv"]].to_string())

    # ---- ML-ITW per language, platform and duration bin
    mlitw_clips = scored_clips[scored_clips.corpus == "mlitw"]
    mlitw_tables = {}
    for group_column in MLITW_GROUPINGS:
        table = statistics_per_group(mlitw_clips, group_column, asvspoof_threshold, arguments.n_boot, arguments.seed)
        mlitw_tables[group_column] = table
        common.write_csv(table, output_directory / f"eer_mlitw_par_{group_column}.csv")
        plot_forest(table, f"ML-ITW diagnostic, EER par {group_column}",
                    output_directory / f"eer_mlitw_par_{group_column}.png", pyplot)

    plot_score_histograms(scored_clips, output_directory / "histogrammes_scores.png", pyplot, asvspoof_threshold)

    common.write_summary_fragment(arguments, "03_eer", f"""
## A3, EER par corpus et par condition (modèle de départ)

- Hypothèses visées : H1 (plateforme), H2 (langue), H5 et durée d'écoute (tranches de durée).
- IC 95 % : bootstrap sur les locuteurs de chaque case, {arguments.n_boot} tirages. « petit effectif » = moins de
  {common.MIN_CLIPS_PER_CLASS} extraits dans une classe ; ces cases ne sont pas fiables.
- Seuil fixé à l'EER d'ASVspoof 2019 LA eval : {asvspoof_threshold:.3f}. FA = faux acceptés comme vrais, FR = vrais rejetés.
- Figures : `A3_eer/histogrammes_scores.png`, `A3_eer/eer_mlitw_par_*.png`.

### Par corpus

{markdown_table(corpus_table, "Corpus")}

### ML-ITW diagnostic, par langue (H2)

{markdown_table(mlitw_tables["language"], "Langue")}

### ML-ITW diagnostic, par plateforme (H1)

{markdown_table(mlitw_tables["platform"], "Plateforme")}

### ML-ITW diagnostic, par tranche de durée de l'extrait original

{markdown_table(mlitw_tables["tranche_duree"], "Durée")}
""")
    print("Écrit :", output_directory, "|", timer)


if __name__ == "__main__":
    main()
