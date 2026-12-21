"""Étape 3. Acoustic measures of the four corpora, without the model (<out>/E3_acoustique/).

Clips: the analysis sample of sample_corpus.py, plus the bona fide clips of the complete SpoofCeleb
speakers (variability of the conditions only). Measures: acoustic_inventory.measure_clip_v2 (cache
"acoustique_v2") and the native sample rate of the manifest.

  Q1   AUC of each measure between two corpora, class by class (label 1 = first corpus of the pair;
       50 % = no difference, below 50 % = the second corpus has the higher values).
  Q2   AUC of each measure as a "bona fide" score, inside each corpus. Rule fixed beforehand, between
       ASVspoof and ML-ITW: "s'inverse" when both intervals exclude 50 % on opposite sides; "disparaît"
       when the ASVspoof interval excludes 50 % and the ML-ITW interval contains it.
  Corpus classifier   multinomial logistic regression on the standardised measures, 5 folds grouped by
       speaker: balanced accuracy, confusion matrix, weights, and the accuracy of each measure alone.
  Conditions   bona fide clips: spread of the speaker means, of the condition means inside a speaker
       (SpoofCeleb complete speakers: video; ML-ITW: platform) and inside a condition.
Intervals: 95 %, bootstrap over the speakers (--n-boot draws).

Example:
  python analysis/corpus_acoustics.py --measure-only     # fills the cache only (e.g. on the Mac)
  python analysis/corpus_acoustics.py --jobs 8
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common
from acoustic_inventory import (ACOUSTIC_FEATURES_V2, FREQUENCY_BIN_COUNT, SPECTRUM_COLUMNS, measure_clip_v2,
                                run_measures)


FEATURES = ACOUSTIC_FEATURES_V2 + ["sr_natif"]
CONDITION_COLUMN = {"scl_train": "video", "mlitw": "platform"}
MIN_CLIPS_PER_CONDITION = 3



# ================================================================ clips and measures


def load_clips(arguments: argparse.Namespace) -> pd.DataFrame:
    sample_directory = common.output_root(arguments) / "E2_echantillons"
    analysis_clips = pd.read_parquet(sample_directory / "analyse.parquet").assign(role="analyse")
    parts = [analysis_clips]
    complete_path = sample_directory / "complets.parquet"
    if complete_path.exists():
        complete = pd.read_parquet(complete_path)
        parts.append(complete[complete.label == 1].assign(role="complets"))
    clips = pd.concat(parts, ignore_index=True)
    manifest = common.load_manifest(arguments).set_index("uid")
    clips["chemin"] = clips.uid.map(manifest.chemin)
    clips["sr_natif"] = clips.uid.map(manifest.sr_natif).astype(float)
    clips["groupe_locuteur"] = common.corpus_speaker(clips)
    return clips


def measured_clips(clips: pd.DataFrame, arguments: argparse.Namespace) -> pd.DataFrame:
    unique_clips = clips.drop_duplicates("uid")
    measures = run_measures(unique_clips, common.cache_directory(arguments, "acoustique_v2"), arguments.jobs,
                            arguments.save_every, measure_clip_v2)
    # the duration is the measured one (same value as the manifest, from the decoded audio)
    return clips.drop(columns="duree_s").merge(measures, on="uid", how="inner")



# ================================================================ AUC tables


# AUC of one measure (label column = positive class) with a speaker-bootstrap interval.
def auc_with_interval(frame: pd.DataFrame, feature: str, bootstrap_draws: int, seed: int) -> dict[str, float]:
    if frame[feature].nunique() <= 1 or frame.label.nunique() < 2:
        return {"auc": np.nan}
    result = {"auc": common.compute_auc(frame.label, frame[feature])}
    if bootstrap_draws:
        def statistic(draw: pd.DataFrame) -> float:
            return 0.5 if draw[feature].nunique() <= 1 else common.compute_auc(draw.label, draw[feature])

        result["auc_ic_bas"], result["auc_ic_haut"], _ = common.speaker_bootstrap(
            frame, statistic, bootstrap_draws, seed, group_column="groupe_locuteur")
    return result


# Only the columns the AUC tasks need, so that each parallel task receives a small frame.
def slim(clips: pd.DataFrame) -> pd.DataFrame:
    return clips[["corpus", "label", "groupe_locuteur"] + FEATURES].copy()


# One task of the Q1 table: (class, first corpus, second corpus, measure).
def corpus_pair_task(task: tuple[pd.DataFrame, int, str, str, str, int, int]) -> dict[str, Any]:
    clips, label, first_corpus, second_corpus, feature, bootstrap_draws, seed = task
    pair_rows = clips[(clips.label == label) & clips.corpus.isin([first_corpus, second_corpus])]
    pair_rows = pair_rows.assign(label=(pair_rows.corpus == first_corpus).astype(int))
    return {
        "classe": common.CLASS_NAME[label], "corpus_a": first_corpus, "corpus_b": second_corpus, "mesure": feature,
        "mediane_a": pair_rows[pair_rows.label == 1][feature].median(),
        "mediane_b": pair_rows[pair_rows.label == 0][feature].median(),
        **auc_with_interval(pair_rows, feature, bootstrap_draws, seed),
    }


def q1_table(clips: pd.DataFrame, corpora: list[str], arguments: argparse.Namespace) -> pd.DataFrame:
    clips = slim(clips)
    tasks = [(clips, label, first_corpus, second_corpus, feature, arguments.n_boot, arguments.seed)
             for label in (1, 0)
             for first_corpus, second_corpus in itertools.combinations(corpora, 2)
             for feature in FEATURES]
    return pd.DataFrame(common.parallel_map(corpus_pair_task, tasks, arguments.jobs))


def q2_task(task: tuple[pd.DataFrame, str, str, int, int]) -> dict[str, Any]:
    clips, corpus, feature, bootstrap_draws, seed = task
    corpus_rows = clips[clips.corpus == corpus]
    return {
        "corpus": corpus, "mesure": feature,
        "mediane_vrais": corpus_rows[corpus_rows.label == 1][feature].median(),
        "mediane_faux": corpus_rows[corpus_rows.label == 0][feature].median(),
        **auc_with_interval(corpus_rows, feature, bootstrap_draws, seed),
    }


# Flag of a measure between ASVspoof and ML-ITW (rule of the module docstring).
def q2_flag(asvspoof_row: pd.Series, mlitw_row: pd.Series) -> str:
    def side(row: pd.Series) -> int:
        if pd.isna(row.get("auc_ic_bas")):
            return 0
        if row.auc_ic_bas > 0.5:
            return 1
        if row.auc_ic_haut < 0.5:
            return -1
        return 0

    asvspoof_side, mlitw_side = side(asvspoof_row), side(mlitw_row)
    if asvspoof_side and mlitw_side and asvspoof_side != mlitw_side:
        return "s'inverse"
    if asvspoof_side and not mlitw_side:
        return "disparaît"
    return ""


def q2_table(clips: pd.DataFrame, corpora: list[str], arguments: argparse.Namespace) -> pd.DataFrame:
    clips = slim(clips)
    tasks = [(clips, corpus, feature, arguments.n_boot, arguments.seed) for corpus in corpora for feature in FEATURES]
    table = pd.DataFrame(common.parallel_map(q2_task, tasks, arguments.jobs))
    flags = {}
    for feature in FEATURES:
        feature_rows = table[table.mesure == feature].set_index("corpus")
        if {"asv19_train", "mlitw"} <= set(feature_rows.index):
            flags[feature] = q2_flag(feature_rows.loc["asv19_train"], feature_rows.loc["mlitw"])
    table["asv_vers_mlitw"] = table.mesure.map(flags).fillna("")
    return table



# ================================================================ corpus classifier


def classifier_folds(clips: pd.DataFrame, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    return list(splitter.split(clips, clips.corpus, clips.groupe_locuteur))


def out_of_fold_corpus(features: np.ndarray, corpora: np.ndarray, folds: list) -> np.ndarray:
    predicted = np.empty(len(corpora), dtype=object)
    for train_rows, test_rows in folds:
        probe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000))
        probe.fit(features[train_rows], corpora[train_rows])
        predicted[test_rows] = probe.predict(features[test_rows])
    return predicted


def corpus_classifier(clips: pd.DataFrame, seed: int) -> dict[str, Any]:
    usable_features = [feature for feature in FEATURES if clips[feature].nunique() > 1]
    rows = clips.dropna(subset=usable_features).reset_index(drop=True)
    corpora = rows.corpus.to_numpy()
    folds = classifier_folds(rows, seed)

    predicted = out_of_fold_corpus(rows[usable_features].to_numpy(), corpora, folds)
    labels = sorted(set(corpora))
    accuracy_rows = [{"donnees": "toutes les mesures, deux classes",
                      "exactitude_equilibree": balanced_accuracy_score(corpora, predicted)}]
    for label in (1, 0):
        is_class = (rows.label == label).to_numpy()
        accuracy_rows.append({"donnees": f"toutes les mesures, {common.CLASS_NAME_PLURAL[label]} seulement",
                              "exactitude_equilibree": balanced_accuracy_score(corpora[is_class], predicted[is_class])})
    for feature in usable_features:
        single_prediction = out_of_fold_corpus(rows[[feature]].to_numpy(), corpora, folds)
        accuracy_rows.append({"donnees": f"{feature} seule",
                              "exactitude_equilibree": balanced_accuracy_score(corpora, single_prediction)})

    full_probe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000))
    full_probe.fit(rows[usable_features].to_numpy(), corpora)
    weights = pd.DataFrame(full_probe[-1].coef_, index=full_probe[-1].classes_, columns=usable_features)
    return {
        "exactitudes": pd.DataFrame(accuracy_rows).assign(hasard=1 / len(labels)),
        "confusion": pd.DataFrame(confusion_matrix(corpora, predicted, labels=labels), index=labels, columns=labels),
        "poids": weights,
    }



# ================================================================ variability of the conditions


# Bona fide clips: SD of the speaker means, mean SD of the condition means inside a speaker, mean SD
# inside a condition (for corpora without conditions, the condition is the speaker).
def condition_variability(clips: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for corpus in clips.corpus.unique():
        source = "complets" if corpus == "scl_train" and (clips.role == "complets").any() else "analyse"
        corpus_rows = clips[(clips.corpus == corpus) & (clips.label == 1) & (clips.role == source)]
        condition_column = CONDITION_COLUMN.get(corpus)
        conditions = corpus_rows[condition_column].astype(str) if condition_column else corpus_rows.speaker.astype(str)
        corpus_rows = corpus_rows.assign(condition=conditions)

        for feature in ACOUSTIC_FEATURES_V2:
            speaker_means = corpus_rows.groupby("speaker")[feature].mean()
            condition_stats = corpus_rows.groupby(["speaker", "condition"])[feature].agg(["mean", "std", "size"])
            condition_stats = condition_stats[condition_stats["size"] >= MIN_CLIPS_PER_CONDITION]
            spread_between_conditions = (condition_stats.groupby(level="speaker")["mean"]
                                         .agg(lambda means: means.std() if len(means) >= 2 else np.nan))
            rows.append({
                "corpus": corpus, "mesure": feature, "condition": condition_column or "(aucune)",
                "locuteurs": corpus_rows.speaker.nunique(),
                "conditions": len(condition_stats),
                "locuteurs_plusieurs_conditions": int(spread_between_conditions.notna().sum()),
                "sd_entre_locuteurs": speaker_means.std(),
                "sd_entre_conditions_meme_locuteur": spread_between_conditions.mean() if condition_column else np.nan,
                "sd_dans_condition": condition_stats["std"].mean(),
            })
    table = pd.DataFrame(rows)
    table["rapport_conditions_locuteurs"] = table.sd_entre_conditions_meme_locuteur / table.sd_entre_locuteurs
    return table



# ================================================================ figures


def group_order(corpora: list[str]) -> list[tuple[str, int]]:
    return [(corpus, label) for corpus in corpora for label in (1, 0)]


def plot_distributions(clips: pd.DataFrame, corpora: list[str], path: Path, pyplot: ModuleType) -> None:
    groups = group_order(corpora)
    column_count = 4
    row_count = int(np.ceil(len(ACOUSTIC_FEATURES_V2) / column_count))
    figure, axes = pyplot.subplots(row_count, column_count, figsize=(4.2 * column_count, 3.2 * row_count))
    for axis, feature in zip(axes.ravel(), ACOUSTIC_FEATURES_V2):
        values = [clips[(clips.corpus == corpus) & (clips.label == label)][feature].dropna() for corpus, label in groups]
        boxplot = axis.boxplot(values, showfliers=False, patch_artist=True, widths=0.6,
                               medianprops={"color": "#0b0b0b", "linewidth": 1.5})
        for box, (_, label) in zip(boxplot["boxes"], groups):
            box.set_facecolor(common.CLASS_COLOR[label])
            box.set_alpha(0.5)
        axis.set_xticks(range(1, len(groups) + 1),
                        [f"{common.CORPUS_NAME[corpus]}\n{common.CLASS_NAME[label]}" for corpus, label in groups],
                        rotation=60, fontsize=7)
        axis.set_title(feature)
    for axis in axes.ravel()[len(ACOUSTIC_FEATURES_V2):]:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(path)
    pyplot.close(figure)


def plot_long_term_spectrum(clips: pd.DataFrame, corpora: list[str], path: Path, pyplot: ModuleType) -> None:
    frequencies = np.linspace(0, common.SAMPLE_RATE / 2, FREQUENCY_BIN_COUNT)
    figure, axis = pyplot.subplots(figsize=(8, 4))
    for position, corpus in enumerate(corpora):
        for label, line_style in ((1, "-"), (0, "--")):
            rows = clips[(clips.corpus == corpus) & (clips.label == label)]
            if len(rows):
                spectrum_db = 10 * np.log10(rows[SPECTRUM_COLUMNS].mean().to_numpy() + 1e-20)
                axis.plot(frequencies, spectrum_db, color=common.CATEGORICAL_COLORS[position], linestyle=line_style,
                          linewidth=1.5, label=f"{common.CORPUS_NAME[corpus]}, {common.CLASS_NAME[label]}")
    axis.set_xlabel("fréquence (Hz)")
    axis.set_ylabel("puissance relative (dB)")
    axis.set_title("Spectre moyen à long terme (trait plein : vrais ; tirets : faux)")
    axis.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    figure.savefig(path)
    pyplot.close(figure)



# ================================================================ summary


def auc_cell(row: pd.Series) -> str:
    return common.format_with_interval(row, "auc") if pd.notna(row.get("auc")) else "—"


def write_summary(arguments: argparse.Namespace, corpora: list[str], counts: pd.DataFrame, q1: pd.DataFrame,
                  q2: pd.DataFrame, classifier: dict[str, Any], variability: pd.DataFrame) -> None:
    pairs = list(itertools.combinations(corpora, 2))
    pair_names = [f"{common.CORPUS_NAME[first]} / {common.CORPUS_NAME[second]}" for first, second in pairs]
    q1_sections = []
    for label in (1, 0):
        lines = ["| Mesure | " + " | ".join(pair_names) + " |", "|---|" + "---|" * len(pairs)]
        class_rows = q1[q1.classe == common.CLASS_NAME[label]]
        for feature in FEATURES:
            cells = [auc_cell(class_rows[(class_rows.mesure == feature) & (class_rows.corpus_a == first)
                                         & (class_rows.corpus_b == second)].iloc[0]) for first, second in pairs]
            lines.append(f"| {feature} | " + " | ".join(cells) + " |")
        q1_sections.append(f"#### {common.CLASS_NAME_PLURAL[label].capitalize()}\n\n" + "\n".join(lines))

    q2_lines = ["| Mesure | " + " | ".join(common.CORPUS_NAME[corpus] for corpus in corpora) + " | ASVspoof → ML-ITW |",
                "|---|" + "---|" * (len(corpora) + 1)]
    for feature in FEATURES:
        feature_rows = q2[q2.mesure == feature].set_index("corpus")
        cells = [auc_cell(feature_rows.loc[corpus]) for corpus in corpora]
        q2_lines.append(f"| {feature} | " + " | ".join(cells) + f" | {feature_rows.asv_vers_mlitw.iloc[0]} |")

    accuracies = classifier["exactitudes"]
    accuracy_lines = ["| Données | Exactitude équilibrée % |", "|---|---|"]
    accuracy_lines += [f"| {row.donnees} | {100 * row.exactitude_equilibree:.1f} |"
                       for row in accuracies.sort_values("exactitude_equilibree", ascending=False).itertuples()]
    confusion = classifier["confusion"]
    confusion_lines = ["| Vrai \\ prédit | " + " | ".join(common.CORPUS_NAME[c] for c in confusion.columns) + " |",
                       "|---|" + "---|" * len(confusion.columns)]
    confusion_lines += [f"| {common.CORPUS_NAME[corpus]} | " + " | ".join(str(v) for v in confusion.loc[corpus]) + " |"
                        for corpus in confusion.index]

    variability_lines = ["| Corpus | Condition | Mesure | SD entre locuteurs | SD entre conditions (même locuteur) "
                         "| SD dans une condition | Rapport |", "|---|---|---|---|---|---|---|"]
    for row in variability.itertuples():
        variability_lines.append(
            f"| {common.CORPUS_NAME[row.corpus]} | {row.condition} | {row.mesure} | {row.sd_entre_locuteurs:.3g} | "
            f"{'—' if pd.isna(row.sd_entre_conditions_meme_locuteur) else f'{row.sd_entre_conditions_meme_locuteur:.3g}'} | "
            f"{row.sd_dans_condition:.3g} | "
            f"{'—' if pd.isna(row.rapport_conditions_locuteurs) else f'{row.rapport_conditions_locuteurs:.2f}'} |")
    condition_counts = (variability.groupby("corpus")[["locuteurs", "conditions", "locuteurs_plusieurs_conditions"]]
                        .first().reset_index())
    condition_count_lines = [f"- {common.CORPUS_NAME[row.corpus]} : {row.locuteurs} locuteurs, {row.conditions} conditions "
                             f"d'au moins {MIN_CLIPS_PER_CONDITION} vrais, {row.locuteurs_plusieurs_conditions} locuteurs "
                             f"avec au moins 2 conditions." for row in condition_counts.itertuples()]

    common.write_summary_fragment(arguments, "30_acoustique", f"""
## Étape 3, mesures acoustiques (sans modèle)

- Échantillon de l'étape 2 : {", ".join(f"{common.CORPUS_NAME[row.corpus]} {row.n_vrais} vrais / {row.n_faux} faux" for row in counts.itertuples())}.
- Mesures : celles de A4, plus crête, facteur de crête, durée de parole, part d'énergie au-dessus de 4 kHz,
  coupure haute (−60 dB sous le maximum du spectre moyen), trous spectraux (cases à plus de 60 dB sous le maximum
  de leur trame, trames voisées) et fréquence d'origine. Audio à 16 kHz.
- AUC % [IC 95 %, bootstrap sur les locuteurs, {arguments.n_boot} tirages]. 50 % = aucune différence.

### Q1, écart entre corpus, classe par classe

AUC de la mesure seule pour reconnaître le premier corpus de la paire ; au-dessus de 50 %, valeurs plus
grandes dans le premier corpus.

{chr(10).join(q1_sections)}

### Q2, vrai contre faux dans chaque corpus

AUC de la mesure seule comme score « vrai » ; au-dessus de 50 %, valeurs plus grandes chez les vrais.
Dernière colonne, règle fixée d'avance : « s'inverse » si les IC d'ASVspoof et d'ML-ITW excluent 50 % de part et
d'autre ; « disparaît » si l'IC d'ASVspoof exclut 50 % et celui d'ML-ITW le contient.

{chr(10).join(q2_lines)}

### Classifieur de corpus sur les mesures seules

Régression logistique multinomiale, mesures standardisées, 5 plis groupés par locuteur. Hasard : {100 * accuracies.hasard.iloc[0]:.1f} %.

{chr(10).join(accuracy_lines)}

Matrice de confusion (toutes les mesures, deux classes) :

{chr(10).join(confusion_lines)}

- Poids du modèle ajusté sur tout l'échantillon : `E3_acoustique/classifieur_corpus_poids.csv`.

### Variabilité des conditions (vrais seulement)

Condition : vidéo pour les locuteurs complets de SpoofCeleb, plateforme pour ML-ITW, aucune pour ASVspoof et
In-the-Wild. Conditions d'au moins {MIN_CLIPS_PER_CONDITION} vrais. Rapport = SD entre conditions d'un même locuteur / SD entre locuteurs.

{chr(10).join(condition_count_lines)}

{chr(10).join(variability_lines)}

- Figures : `E3_acoustique/mesures_par_corpus_classe.png`, `E3_acoustique/spectre_moyen_long_terme.png`.
""")



# ================================================================ main


def main() -> None:
    parser = common.add_common_arguments(argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--measure-only", action="store_true", help="remplir le cache des mesures, sans analyse")
    arguments = parser.parse_args()

    common.seed_everything(arguments.seed)
    timer = common.Timer()
    clips = measured_clips(load_clips(arguments), arguments)
    print(f"Mesures prêtes : {clips.uid.nunique()} extraits | {timer}")
    if arguments.measure_only:
        return

    output_directory = common.output_subdirectory(arguments, "E3_acoustique")
    analysis_clips = clips[clips.role == "analyse"].reset_index(drop=True)
    corpora = [corpus for corpus in common.ANALYSIS_CORPORA if corpus in set(analysis_clips.corpus)]
    common.write_parquet(clips.drop(columns=SPECTRUM_COLUMNS + ["chemin"]), output_directory / "mesures_par_extrait.parquet")

    counts = (analysis_clips.groupby("corpus").label
              .agg(n_vrais=lambda labels: int((labels == 1).sum()), n_faux=lambda labels: int((labels == 0).sum()))
              .reindex(corpora).reset_index())
    q1 = q1_table(analysis_clips, corpora, arguments)
    common.write_csv(q1, output_directory / "q1_auc_entre_corpus.csv", index=False)
    print(f"Q1 fait | {timer}")
    q2 = q2_table(analysis_clips, corpora, arguments)
    common.write_csv(q2, output_directory / "q2_auc_vrai_faux.csv", index=False)
    print(f"Q2 fait | {timer}")

    classifier = corpus_classifier(analysis_clips, arguments.seed)
    common.write_csv(classifier["exactitudes"], output_directory / "classifieur_corpus_exactitude.csv", index=False)
    common.write_csv(classifier["confusion"], output_directory / "classifieur_corpus_confusion.csv")
    common.write_csv(classifier["poids"], output_directory / "classifieur_corpus_poids.csv")
    variability = condition_variability(clips)
    common.write_csv(variability, output_directory / "variabilite_conditions.csv", index=False)

    pyplot = common.setup_matplotlib()
    plot_distributions(analysis_clips, corpora, output_directory / "mesures_par_corpus_classe.png", pyplot)
    plot_long_term_spectrum(analysis_clips, corpora, output_directory / "spectre_moyen_long_terme.png", pyplot)
    write_summary(arguments, corpora, counts, q1, q2, classifier, variability)
    print("Écrit :", output_directory, "|", timer)


if __name__ == "__main__":
    main()
