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
from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

import common

warnings.filterwarnings("ignore", category=UserWarning)  # small-fold warnings in --limit runs


TEST_CORPORA = ["asv19_eval", "itw", "mlitw"]
CROSS_VALIDATION_LABEL = "mlitw (VC 5 plis)"
ATTRIBUTE_COLUMNS = ["language", "platform"]
MIN_SPEAKERS_PER_ATTRIBUTE_CLASS = 5

Fold = tuple[np.ndarray, np.ndarray]



# ================================================================ probes and folds


def make_probe(regularization_strength: float = 1.0) -> Pipeline:
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=regularization_strength, class_weight="balanced", max_iter=3000))


# Stratified folds grouped by speaker (fewer folds if there are fewer speakers).
def speaker_folds(frame: pd.DataFrame, targets: np.ndarray, seed: int, fold_count: int = 5) -> list[Fold]:
    fold_count = min(fold_count, frame.speaker.nunique())
    splitter = StratifiedGroupKFold(n_splits=fold_count, shuffle=True, random_state=seed)
    return list(splitter.split(frame, targets, frame.speaker))


def bona_fide_probability(probe: Pipeline, features: np.ndarray) -> np.ndarray:
    return probe.predict_proba(features)[:, list(probe.classes_).index(1)]


# Out-of-fold bona fide probabilities; folds whose training part has a single class stay NaN.
def out_of_fold_scores(features: np.ndarray, labels: np.ndarray, folds: list[Fold]) -> np.ndarray:
    scores = np.full(len(labels), np.nan)
    for train_rows, test_rows in folds:
        if len(np.unique(labels[train_rows])) < 2:
            continue
        probe = make_probe().fit(features[train_rows], labels[train_rows])
        scores[test_rows] = bona_fide_probability(probe, features[test_rows])
    return scores



# ================================================================ statistics


# Counts, EER and AUC (with speaker-bootstrap intervals) of fixed test scores.
def scored_statistics(frame: pd.DataFrame, scores: np.ndarray, bootstrap_draws: int, seed: int) -> dict[str, Any]:
    scored_rows = frame.assign(score=scores).dropna(subset=["score"])
    statistics: dict[str, Any] = {
        "n_vrais": int((scored_rows.label == 1).sum()),
        "n_faux": int((scored_rows.label == 0).sum()),
        "n_locuteurs": scored_rows.speaker.nunique(),
    }
    statistics["non_fiable"] = bool(min(statistics["n_vrais"], statistics["n_faux"]) < common.MIN_CLIPS_PER_CLASS)

    if statistics["n_vrais"] and statistics["n_faux"]:
        statistics["eer"] = common.compute_eer(scored_rows.label, scored_rows.score)
        statistics["auc"] = common.compute_auc(scored_rows.label, scored_rows.score)
        if bootstrap_draws:
            statistics["eer_ic_bas"], statistics["eer_ic_haut"], _ = common.speaker_bootstrap(
                scored_rows, lambda draw: common.compute_eer(draw.label, draw.score), bootstrap_draws, seed)
            statistics["auc_ic_bas"], statistics["auc_ic_haut"], _ = common.speaker_bootstrap(
                scored_rows, lambda draw: common.compute_auc(draw.label, draw.score), bootstrap_draws, seed)

    return statistics


# Müller decomposition with a joint speaker bootstrap (ASVspoof and ML-ITW drawn independently).
def muller_decomposition(
    asvspoof_rows: pd.DataFrame,
    asvspoof_scores: np.ndarray,
    mlitw_rows: pd.DataFrame,
    cross_corpus_scores: np.ndarray,
    in_corpus_scores: np.ndarray,
    bootstrap_draws: int,
    seed: int,
) -> dict[str, float]:
    asvspoof_labels = asvspoof_rows.label.to_numpy()
    mlitw_labels = mlitw_rows.label.to_numpy()
    has_in_corpus_score = ~np.isnan(in_corpus_scores)

    eer_asvspoof = common.compute_eer(asvspoof_labels, asvspoof_scores)
    eer_cross_corpus = common.compute_eer(mlitw_labels[has_in_corpus_score], cross_corpus_scores[has_in_corpus_score])
    eer_in_corpus = common.compute_eer(mlitw_labels[has_in_corpus_score], in_corpus_scores[has_in_corpus_score])
    decomposition = {
        "eer_S1_asv": eer_asvspoof,
        "eer_S1_mlitw": eer_cross_corpus,
        "eer_S2": eer_in_corpus,
        "durete": eer_in_corpus - eer_asvspoof,
        "difference": eer_cross_corpus - eer_in_corpus,
    }
    if not bootstrap_draws:
        return decomposition

    random_generator = np.random.default_rng(seed)
    asvspoof_speaker_members = common.group_members(asvspoof_rows)
    mlitw_speaker_members = common.group_members(mlitw_rows)
    hardness_draws, difference_draws = [], []

    for _ in range(bootstrap_draws):
        asvspoof_draw = common.resample_groups(asvspoof_speaker_members, random_generator)
        mlitw_draw = common.resample_groups(mlitw_speaker_members, random_generator)
        mlitw_draw = mlitw_draw[has_in_corpus_score[mlitw_draw]]
        if (asvspoof_labels[asvspoof_draw].min() == asvspoof_labels[asvspoof_draw].max()
                or mlitw_labels[mlitw_draw].min() == mlitw_labels[mlitw_draw].max()):
            continue

        draw_eer_asvspoof = common.compute_eer(asvspoof_labels[asvspoof_draw], asvspoof_scores[asvspoof_draw])
        draw_eer_cross_corpus = common.compute_eer(mlitw_labels[mlitw_draw], cross_corpus_scores[mlitw_draw])
        draw_eer_in_corpus = common.compute_eer(mlitw_labels[mlitw_draw], in_corpus_scores[mlitw_draw])
        hardness_draws.append(draw_eer_in_corpus - draw_eer_asvspoof)
        difference_draws.append(draw_eer_cross_corpus - draw_eer_in_corpus)

    if hardness_draws:
        decomposition["durete_ic_bas"], decomposition["durete_ic_haut"] = np.percentile(hardness_draws, [2.5, 97.5])
        decomposition["difference_ic_bas"], decomposition["difference_ic_haut"] = np.percentile(
            difference_draws, [2.5, 97.5])
    return decomposition


# S4: predicts an attribute (language or platform) from the embeddings, folds grouped by speaker.
# Classes with fewer than min_speakers speakers are dropped. Returns the result row and the predictions.
def attribute_probe(
    features: np.ndarray,
    frame: pd.DataFrame,
    attribute_column: str,
    seed: int,
    bootstrap_draws: int,
    min_speakers: int = MIN_SPEAKERS_PER_ATTRIBUTE_CLASS,
) -> tuple[dict[str, Any], np.ndarray | None]:
    speakers_per_class = frame.groupby(attribute_column).speaker.nunique()
    kept_classes = speakers_per_class[speakers_per_class >= min_speakers].index
    is_kept = frame[attribute_column].isin(kept_classes).to_numpy()
    kept_rows, kept_features = frame[is_kept], features[is_kept]

    dropped_classes = sorted(set(frame[attribute_column].dropna()) - set(kept_classes))
    result: dict[str, Any] = {
        "cible": attribute_column,
        "classes_gardees": len(kept_classes),
        "classes_ecartees": ", ".join(dropped_classes),
        "n": int(is_kept.sum()),
    }
    if len(kept_classes) < 2:
        return result, None

    true_classes = kept_rows[attribute_column].to_numpy()
    predicted_classes = np.empty(len(true_classes), dtype=object)
    for train_rows, test_rows in speaker_folds(kept_rows, true_classes, seed):
        probe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000))
        probe.fit(kept_features[train_rows], true_classes[train_rows])
        predicted_classes[test_rows] = probe.predict(kept_features[test_rows])

    result["exactitude_equilibree"] = balanced_accuracy_score(true_classes, predicted_classes)
    result["hasard"] = 1 / len(kept_classes)

    if bootstrap_draws:
        # speaker_bootstrap skips draws with a single label; an alternating dummy label keeps almost every draw
        bootstrap_rows = kept_rows.assign(label=np.arange(len(kept_rows)) % 2,
                                          true_class=true_classes, predicted_class=predicted_classes)
        result["ic_bas"], result["ic_haut"], _ = common.speaker_bootstrap(
            bootstrap_rows, lambda draw: balanced_accuracy_score(draw.true_class, draw.predicted_class),
            bootstrap_draws, seed)

    return result, predicted_classes



# ================================================================ probes of one representation


# S3 control: probes on the A4 acoustic measures of the same ML-ITW clips, with the same folds.
def acoustic_control_probes(
    arguments: argparse.Namespace, mlitw_rows: pd.DataFrame, mlitw_labels: np.ndarray, mlitw_folds: list[Fold]
) -> list[dict[str, Any]]:
    acoustic_file = common.output_root(arguments) / "A4_acoustique" / "acoustique_par_extrait.parquet"
    if not acoustic_file.exists():
        print("S3 : A4 absent, sonde témoin ignorée")
        return []

    from acoustic_inventory import ACOUSTIC_FEATURES, SPECTRUM_COLUMNS

    cached_measures = (common.read_cached_parts(common.cache_directory(arguments, "acoustique"))
                       .drop_duplicates("uid").set_index("uid"))
    has_measures = mlitw_rows.uid.map(lambda uid: uid in cached_measures.index).to_numpy()
    if not has_measures.all():
        print(f"S3 : {int((~has_measures).sum())} extraits ML-ITW sans mesures A4 ; lance acoustic_inventory.py")
        return []

    scalar_measures = cached_measures.loc[mlitw_rows.uid, ACOUSTIC_FEATURES].to_numpy()
    spectrum_db = 10 * np.log10(cached_measures.loc[mlitw_rows.uid, SPECTRUM_COLUMNS].to_numpy() + 1e-20)
    feature_sets = [
        ("S3 (7 mesures)", scalar_measures),
        ("S3+ (7 mesures + spectre)", np.hstack([scalar_measures, spectrum_db])),
    ]

    control_rows = []
    for probe_name, features in feature_sets:
        scores = out_of_fold_scores(features, mlitw_labels, mlitw_folds)
        statistics = scored_statistics(mlitw_rows, scores, arguments.n_boot, arguments.seed)
        control_rows.append({"sonde": probe_name, "representation": "acoustique",
                             "test": CROSS_VALIDATION_LABEL, **statistics})
    return control_rows


# S1, S2, Müller decomposition and S4 for one representation.
# Returns (probe rows, decomposition row, attribute rows), the tuple cached in parts/<rep>.pkl.
def probes_for_representation(
    representation: str,
    embeddings: np.ndarray,
    index: pd.DataFrame,
    is_asvspoof_train: np.ndarray,
    test_masks: dict[str, np.ndarray],
    mlitw_rows: pd.DataFrame,
    mlitw_labels: np.ndarray,
    mlitw_folds: list[Fold],
    arguments: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    bootstrap_draws, seed = arguments.n_boot, arguments.seed

    # ---- S1: trained on ASVspoof train, tested on each corpus
    asvspoof_probe = make_probe().fit(embeddings[is_asvspoof_train], index.label.to_numpy()[is_asvspoof_train])
    s1_scores = {corpus: bona_fide_probability(asvspoof_probe, embeddings[is_test])
                 for corpus, is_test in test_masks.items()}
    probe_rows = [
        {"sonde": "S1", "representation": representation, "test": corpus,
         **scored_statistics(index[is_test], s1_scores[corpus], bootstrap_draws, seed)}
        for corpus, is_test in test_masks.items()
    ]

    # ---- S2: cross-validation inside ML-ITW
    mlitw_embeddings = embeddings[test_masks["mlitw"]]
    s2_scores = out_of_fold_scores(mlitw_embeddings, mlitw_labels, mlitw_folds)
    probe_rows.append({"sonde": "S2", "representation": representation, "test": CROSS_VALIDATION_LABEL,
                       **scored_statistics(mlitw_rows, s2_scores, bootstrap_draws, seed)})

    # ---- Müller decomposition
    decomposition_row = {
        "representation": representation,
        **muller_decomposition(index[test_masks["asv19_eval"]], s1_scores["asv19_eval"], mlitw_rows,
                               s1_scores["mlitw"], s2_scores, bootstrap_draws, seed),
    }

    # ---- S4: language and platform
    attribute_rows = []
    for attribute_column in ATTRIBUTE_COLUMNS:
        result, _ = attribute_probe(mlitw_embeddings, mlitw_rows, attribute_column, seed, bootstrap_draws)
        attribute_rows.append({"representation": representation, **result})

    return probe_rows, decomposition_row, attribute_rows



# ================================================================ figure and summary


# EER per layer for S1 (each test corpus) and S2, with the S3 controls as horizontal lines.
def plot_eer_per_layer(
    probe_table: pd.DataFrame,
    representations: list[str],
    control_rows: list[dict[str, Any]],
    model_name: str,
    path: Path,
    pyplot: ModuleType,
) -> None:
    figure, axis = pyplot.subplots(figsize=(7, 3.6))
    series = [("S1", "asv19_eval"), ("S1", "itw"), ("S1", "mlitw"), ("S2", CROSS_VALIDATION_LABEL)]
    positions = np.arange(len(representations))

    for series_number, (probe_name, test) in enumerate(series):
        series_rows = (probe_table[(probe_table.sonde == probe_name) & (probe_table.test == test)]
                       .set_index("representation").reindex(representations))
        if series_rows.eer.isna().all():
            continue
        color = common.CATEGORICAL_COLORS[series_number]
        axis.plot(positions, 100 * series_rows.eer, color=color, marker="o", markersize=5, label=f"{probe_name}, {test}")
        if "eer_ic_bas" in series_rows:
            axis.fill_between(positions, 100 * series_rows.eer_ic_bas, 100 * series_rows.eer_ic_haut,
                              color=color, alpha=0.15, linewidth=0)

    for control_row, line_style in zip(control_rows, ["--", ":"]):
        axis.axhline(100 * control_row["eer"], color=common.OTHER_COLOR, linestyle=line_style, linewidth=1.2,
                     label=f"{control_row['sonde']}, témoin")

    axis.set_xticks(positions, representations)
    axis.set_ylabel("EER % (IC 95 % bootstrap locuteurs)")
    axis.set_title(f"Sondes linéaires par représentation ({model_name})")
    axis.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    figure.savefig(path)
    pyplot.close(figure)


def probe_table_lines(probe_table: pd.DataFrame) -> list[str]:
    lines = ["| Sonde | Repr. | Test | Vrais / faux | Locuteurs | EER % [IC] | AUC % [IC] | Note |",
             "|---|---|---|---|---|---|---|---|"]
    for _, row in probe_table.iterrows():
        note = "petit effectif" if row.non_fiable else ""
        lines.append(f"| {row.sonde} | {row.representation} | {row.test} | {row.n_vrais} / {row.n_faux} | "
                     f"{row.n_locuteurs} | {common.format_with_interval(row, 'eer')} | "
                     f"{common.format_with_interval(row, 'auc')} | {note} |")
    return lines


def decomposition_table_lines(decomposition_table: pd.DataFrame) -> list[str]:
    lines = ["| Repr. | EER S1 ASV % | EER S1 ML-ITW % | EER S2 % | Dureté (pts) [IC] | Différence (pts) [IC] |",
             "|---|---|---|---|---|---|"]
    for _, row in decomposition_table.iterrows():
        lines.append(f"| {row.representation} | {common.format_percent(row.eer_S1_asv, 1)} | "
                     f"{common.format_percent(row.eer_S1_mlitw, 1)} | {common.format_percent(row.eer_S2, 1)} | "
                     f"{common.format_with_interval(row, 'durete')} | {common.format_with_interval(row, 'difference')} |")
    return lines


def attribute_table_lines(attribute_table: pd.DataFrame) -> list[str]:
    lines = ["| Repr. | Cible | Classes gardées | n | Exactitude équilibrée % [IC] | Hasard % "
             "| Classes écartées (< 5 locuteurs) |",
             "|---|---|---|---|---|---|---|"]
    for _, row in attribute_table.iterrows():
        accuracy = common.format_with_interval(row, "exactitude_equilibree", "ic_bas", "ic_haut")
        lines.append(f"| {row.representation} | {row.cible} | {row.classes_gardees} | {row.n} | {accuracy} | "
                     f"{common.format_percent(row.get('hasard'), 1)} | {row.classes_ecartees} |")
    return lines


def write_summary(
    arguments: argparse.Namespace,
    probe_table: pd.DataFrame,
    decomposition_table: pd.DataFrame,
    attribute_table: pd.DataFrame,
    asvspoof_train_count: int,
    fold_count: int,
    mlitw_count: int,
) -> None:
    common.write_summary_fragment(arguments, f"07_sondes_{arguments.model}", f"""
## C3, sondes linéaires ({arguments.model})

- Hypothèses visées : S1 et décomposition (écart de domaine en général), S2 contre S3 (biais de source),
  S4 (H1 plateforme et H2 langue encodées dans les représentations).
- Régression logistique, standardisation ajustée sur l'entraînement seul, classes pondérées. S1 entraînée sur
  {asvspoof_train_count} extraits d'ASVspoof train. S2, S3 et S4 : validation croisée à {fold_count} plis groupés par locuteur sur
  ML-ITW diagnostic ({mlitw_count} extraits). IC 95 % : bootstrap sur les locuteurs des scores de test ({arguments.n_boot} tirages),
  sans la variabilité de l'ajustement.
- Si S3 approche S2, la sonde S2 peut s'appuyer sur la source plutôt que sur la synthèse.

{chr(10).join(probe_table_lines(probe_table))}

### Décomposition à la Müller et coll. (2024)

Dureté = EER S2 − EER S1 sur ASVspoof eval. Différence = EER S1 sur ML-ITW − EER S2.

{chr(10).join(decomposition_table_lines(decomposition_table))}

### S4, langue et plateforme

{chr(10).join(attribute_table_lines(attribute_table))}

- Figure : `C3_sondes/{arguments.model}/sondes_eer_par_couche.png`.
""")



# ================================================================ main


def main() -> None:
    parser = common.add_common_arguments(argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--model", default="finetune", choices=["finetune", "pretrained"])
    parser.add_argument("--reps", default=",".join(common.REPRESENTATIONS))
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--force", action="store_true", help="recalculer même si en cache")
    arguments = parser.parse_args()

    common.seed_everything(arguments.seed)
    timer = common.Timer()

    embeddings_directory = common.output_root(arguments) / "C1_embeddings" / arguments.model
    output_directory = common.output_subdirectory(arguments, "C3_sondes", arguments.model)
    parts_directory = common.output_subdirectory(arguments, "C3_sondes", arguments.model, "parts")

    # ---- rows of each split
    index = pd.read_parquet(embeddings_directory / "index.parquet")
    is_asvspoof_train = (index.corpus == "asv19_train").to_numpy()
    test_masks = {corpus: (index.corpus == corpus).to_numpy()
                  for corpus in TEST_CORPORA if (index.corpus == corpus).any()}
    mlitw_rows = index[test_masks["mlitw"]].reset_index(drop=True)
    mlitw_labels = mlitw_rows.label.to_numpy()
    mlitw_folds = speaker_folds(mlitw_rows, mlitw_labels, arguments.seed)

    # ---- S3 control: acoustic measures of A4 on the same ML-ITW clips and folds
    control_rows = acoustic_control_probes(arguments, mlitw_rows, mlitw_labels, mlitw_folds)

    # ---- S1, S2, decomposition and S4 per representation (cached)
    probe_rows: list[dict[str, Any]] = []
    decomposition_rows: list[dict[str, Any]] = []
    attribute_rows: list[dict[str, Any]] = []

    for representation in arguments.reps.split(","):
        embeddings_file = embeddings_directory / f"{representation}.npy"
        if not embeddings_file.exists():
            continue

        cache_path = parts_directory / f"{representation}.pkl"
        if cache_path.exists() and not arguments.force:
            representation_results = pd.read_pickle(cache_path)
        else:
            representation_results = probes_for_representation(
                representation, np.load(embeddings_file), index, is_asvspoof_train, test_masks,
                mlitw_rows, mlitw_labels, mlitw_folds, arguments)
            pd.to_pickle(representation_results, cache_path)

        representation_probe_rows, decomposition_row, representation_attribute_rows = representation_results
        probe_rows += representation_probe_rows
        decomposition_rows.append(decomposition_row)
        attribute_rows += representation_attribute_rows
        print(f"{representation} fait | {timer}")

    # ---- tables
    probe_table = pd.DataFrame(probe_rows + control_rows)
    decomposition_table = pd.DataFrame(decomposition_rows)
    attribute_table = pd.DataFrame(attribute_rows)
    common.write_csv(probe_table, output_directory / "sondes_eer.csv", index=False)
    common.write_csv(decomposition_table, output_directory / "decomposition_muller.csv", index=False)
    common.write_csv(attribute_table, output_directory / "sondes_langue_plateforme.csv", index=False)

    # ---- figure and summary
    pyplot = common.setup_matplotlib()
    representations = [representation for representation in arguments.reps.split(",")
                       if representation in set(probe_table.representation)]
    plot_eer_per_layer(probe_table, representations, control_rows, arguments.model,
                       output_directory / "sondes_eer_par_couche.png", pyplot)

    write_summary(arguments, probe_table, decomposition_table, attribute_table,
                  asvspoof_train_count=int(is_asvspoof_train.sum()), fold_count=len(mlitw_folds),
                  mlitw_count=len(mlitw_rows))
    print("Écrit :", output_directory, "|", timer)


if __name__ == "__main__":
    main()
