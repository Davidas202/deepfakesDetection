"""Étape 4, 4a à 4e. Linear probes between the four corpora (<out>/E4_representations/<model>/).

Embeddings: extract_embeddings.py --uids-file E2_echantillons/extraction_deux_modeles.parquet
--name E4_plongements/analyse (sample of step 2). Probes as in C3 (probes.make_probe: standardisation
fitted on the training rows, logistic regression with balanced class weights). Folds are grouped by
speaker (corpus + speaker name). Intervals: 95 %, bootstrap over the test speakers (fixed scores).

  4a  separability map: AUC of a probe telling two of the eight groups (corpus x class) apart, 5 folds.
  4b  transfer matrix: bona fide / spoof probe trained on corpus A, EER on corpus B; diagonal in 5 folds.
  4c  class directions: cosine between the weight vectors of the four probes, all fitted after one
      standardisation fitted on the four corpora together.
  4d  4b again after centring each corpus on its own mean (no labels used). A constant shift of a test
      corpus moves all its linear scores by the same amount, so its EER cannot change: 4d is therefore read
      at the threshold set on the training corpus (EER threshold of the training scores), as HTER (mean of
      bona fide rejected and spoofs accepted). Variant: each corpus standardised on its own mean and
      standard deviation (changes the EER too).
  4e  (--key-reps only) residual of the ML-ITW direction once its ASVspoof-aligned part is removed;
      concept vectors (ridge on each acoustic measure of step 3; logistic for English / other language
      and for each platform in ML-ITW, and for each generator family among the SpoofCeleb spoofs), with
      their out-of-fold quality; cosines; erasure of each concept (its component removed from every
      embedding, then the four corpus probes refitted: off-diagonal EER of 4b); and the 10 ML-ITW clips at
      each end of the residual, copied to ecoute_residu/ for listening.

Example:
  python analysis/representation_maps.py --model finetune --jobs 8
  python analysis/representation_maps.py --model pretrained --skip-concepts
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import soundfile
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold
from sklearn.preprocessing import StandardScaler

import common
from probes import bona_fide_probability, make_probe, out_of_fold_scores, scored_statistics


GROUP_ORDER = [(corpus, label) for corpus in common.ANALYSIS_CORPORA for label in (1, 0)]
MIN_SPEAKERS_PER_CONCEPT_CLASS = 5
LISTENING_CLIP_COUNT = 10



# ================================================================ data


def embeddings_directory(arguments: argparse.Namespace) -> Path:
    return common.output_root(arguments) / "E4_plongements" / "analyse" / arguments.model


# Index of the embeddings, with a speaker identifier unique across corpora (used by folds and bootstraps).
def load_index(arguments: argparse.Namespace) -> pd.DataFrame:
    index = pd.read_parquet(embeddings_directory(arguments) / "index.parquet")
    index = index[index.corpus.isin(common.ANALYSIS_CORPORA)]
    return index.assign(speaker_name=index.speaker, speaker=common.corpus_speaker(index))


NORMALISATIONS = ["brut", "recentre", "standardise"]


# Embeddings of one representation for the given rows (memory-mapped file). normalisation: "brut",
# "recentre" (each corpus minus its own mean) or "standardise" (and divided by its own standard deviation).
def load_features(npy_path: Path, rows: np.ndarray, corpora: np.ndarray | None = None,
                  normalisation: str = "brut") -> np.ndarray:
    features = np.asarray(np.load(npy_path, mmap_mode="r")[rows], dtype=np.float64)
    if normalisation != "brut":
        for corpus in np.unique(corpora):
            is_corpus = corpora == corpus
            features[is_corpus] -= features[is_corpus].mean(axis=0)
            if normalisation == "standardise":
                features[is_corpus] /= features[is_corpus].std(axis=0) + 1e-8
    return features


# HTER, bona fide rejected and spoofs accepted at a fixed threshold, with a speaker-bootstrap interval.
def threshold_statistics(frame: pd.DataFrame, scores: np.ndarray, threshold: float, bootstrap_draws: int,
                         seed: int) -> dict[str, float]:
    def rates(labels: np.ndarray, clip_scores: np.ndarray) -> tuple[float, float]:
        return float((clip_scores[labels == 1] < threshold).mean()), float((clip_scores[labels == 0] >= threshold).mean())

    labels = frame.label.to_numpy()
    bona_fide_rejected, spoofs_accepted = rates(labels, scores)
    result = {"seuil": threshold, "vrais_rejetes": bona_fide_rejected, "faux_acceptes": spoofs_accepted,
              "hter": (bona_fide_rejected + spoofs_accepted) / 2}
    if bootstrap_draws:
        scored = frame.assign(score=scores)
        result["hter_ic_bas"], result["hter_ic_haut"], _ = common.speaker_bootstrap(
            scored, lambda draw: float(np.mean(rates(draw.label.to_numpy(), draw.score.to_numpy()))), bootstrap_draws, seed)
    return result


def grouped_folds(frame: pd.DataFrame, targets: np.ndarray, seed: int, fold_count: int = 5) -> list:
    fold_count = min(fold_count, frame.speaker.nunique())
    splitter = StratifiedGroupKFold(n_splits=fold_count, shuffle=True, random_state=seed)
    return list(splitter.split(frame, targets, frame.speaker))



# ================================================================ 4a, separability map


def separability_task(task: tuple) -> dict[str, Any]:
    npy_path, index, representation, first_group, second_group, bootstrap_draws, seed = task
    in_first = ((index.corpus == first_group[0]) & (index.label == first_group[1])).to_numpy()
    in_second = ((index.corpus == second_group[0]) & (index.label == second_group[1])).to_numpy()
    rows = np.flatnonzero(in_first | in_second)
    frame = index.iloc[rows].assign(label=in_first[rows].astype(int))
    targets = frame.label.to_numpy()
    scores = out_of_fold_scores(load_features(npy_path, rows), targets, grouped_folds(frame, targets, seed))

    result = {"representation": representation, "groupe_a": f"{first_group[0]}:{first_group[1]}",
              "groupe_b": f"{second_group[0]}:{second_group[1]}"}
    statistics = scored_statistics(frame, scores, bootstrap_draws, seed)
    result.update({key: statistics.get(key) for key in ("auc", "auc_ic_bas", "auc_ic_haut")})
    return result



# ================================================================ 4b and 4d, transfer matrix


# Probe trained on one corpus: EER on every corpus (its own in 5 folds), and HTER at the EER threshold
# of the training scores (own corpus: at the EER threshold of its out-of-fold scores).
def transfer_task(task: tuple) -> list[dict[str, Any]]:
    npy_path, index, representation, train_corpus, normalisation, bootstrap_draws, seed = task
    features = load_features(npy_path, np.arange(len(index)), index.corpus.to_numpy(), normalisation)
    labels = index.label.to_numpy()
    is_train = (index.corpus == train_corpus).to_numpy()

    probe = make_probe().fit(features[is_train], labels[is_train])
    training_threshold = common.compute_eer_and_threshold(
        labels[is_train], bona_fide_probability(probe, features[is_train]))[1]
    results = []
    for test_corpus in common.ANALYSIS_CORPORA:
        is_test = (index.corpus == test_corpus).to_numpy()
        test_frame = index[is_test]
        if test_corpus == train_corpus:
            scores = out_of_fold_scores(features[is_test], labels[is_test],
                                        grouped_folds(test_frame, labels[is_test], seed))
            threshold = common.compute_eer_and_threshold(labels[is_test], scores)[1]
        else:
            scores = bona_fide_probability(probe, features[is_test])
            threshold = training_threshold
        statistics = scored_statistics(test_frame, scores, bootstrap_draws, seed)
        statistics.update(threshold_statistics(test_frame, scores, threshold, bootstrap_draws, seed))
        results.append({"representation": representation, "normalisation": normalisation, "entrainement": train_corpus,
                        "test": test_corpus, **statistics})
    return results



# ================================================================ 4c, class directions


# Unit weight vector of the bona fide / spoof probe of each corpus, in the standardised space shared by
# the four corpora. Returns (directions, standardised features).
def class_directions(features: np.ndarray, index: pd.DataFrame) -> tuple[dict[str, np.ndarray], np.ndarray]:
    standardised = StandardScaler().fit_transform(features)
    directions = {}
    for corpus in common.ANALYSIS_CORPORA:
        is_corpus = (index.corpus == corpus).to_numpy()
        probe = LogisticRegression(class_weight="balanced", max_iter=3000)
        probe.fit(standardised[is_corpus], index.label.to_numpy()[is_corpus])
        weights = probe.coef_[0]
        directions[corpus] = weights / np.linalg.norm(weights)
    return directions, standardised


def cosine_matrix(directions: dict[str, np.ndarray], representation: str) -> pd.DataFrame:
    rows = [{"representation": representation, "corpus_a": first, "corpus_b": second,
             "cosinus": float(directions[first] @ directions[second])}
            for first in directions for second in directions]
    return pd.DataFrame(rows)



# ================================================================ 4e, residual and concepts


# Concept vectors (unit, standardised space) with their out-of-fold quality.
def concept_vectors(standardised: np.ndarray, index: pd.DataFrame, measures: pd.DataFrame | None,
                    seed: int) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    vectors: dict[str, np.ndarray] = {}
    quality: list[dict[str, Any]] = []

    if measures is not None:
        measure_rows = index[["uid"]].reset_index(drop=True).merge(measures, on="uid", how="left")
        for feature in [column for column in measures.columns if column != "uid"]:
            values = measure_rows[feature].to_numpy(dtype=float)
            has_value = ~np.isnan(values)
            if has_value.sum() < 100 or np.nanstd(values) == 0:
                continue
            targets = (values[has_value] - values[has_value].mean()) / values[has_value].std()
            groups = index.speaker.to_numpy()[has_value]
            predictions = np.zeros_like(targets)
            for train_rows, test_rows in GroupKFold(n_splits=5).split(targets, targets, groups):
                model = Ridge(alpha=10.0).fit(standardised[has_value][train_rows], targets[train_rows])
                predictions[test_rows] = model.predict(standardised[has_value][test_rows])
            weights = Ridge(alpha=10.0).fit(standardised[has_value], targets).coef_
            vectors[f"mesure:{feature}"] = weights / np.linalg.norm(weights)
            quality.append({"concept": f"mesure:{feature}", "type": "ridge", "n": int(has_value.sum()),
                            "qualite": r2_score(targets, predictions), "qualite_nom": "R2 hors pli"})

    def binary_concept(name: str, is_member: np.ndarray, is_eligible: np.ndarray) -> None:
        frame = index[is_eligible]
        targets = is_member[is_eligible].astype(int)
        speakers_per_side = frame.assign(target=targets).groupby("target").speaker.nunique()
        if len(speakers_per_side) < 2 or speakers_per_side.min() < MIN_SPEAKERS_PER_CONCEPT_CLASS:
            return
        features = standardised[is_eligible]
        scores = np.full(len(targets), np.nan)
        for train_rows, test_rows in grouped_folds(frame, targets, seed):
            if len(np.unique(targets[train_rows])) < 2:
                continue
            model = LogisticRegression(class_weight="balanced", max_iter=3000).fit(features[train_rows], targets[train_rows])
            scores[test_rows] = model.predict_proba(features[test_rows])[:, 1]
        has_score = ~np.isnan(scores)
        weights = LogisticRegression(class_weight="balanced", max_iter=3000).fit(features, targets).coef_[0]
        vectors[name] = weights / np.linalg.norm(weights)
        quality.append({"concept": name, "type": "logistique", "n": int(is_eligible.sum()),
                        "qualite": common.compute_auc(targets[has_score], scores[has_score]),
                        "qualite_nom": "AUC hors pli"})

    is_mlitw = (index.corpus == "mlitw").to_numpy()
    binary_concept("langue:anglais", (index.language == "english").to_numpy(), is_mlitw)
    for platform in sorted(index[is_mlitw].platform.dropna().unique()):
        binary_concept(f"plateforme:{platform}", (index.platform == platform).to_numpy(), is_mlitw)
    if "famille" in index:
        is_spoofceleb_spoof = ((index.corpus == "scl_train") & (index.label == 0)).to_numpy()
        for family in sorted(index[is_spoofceleb_spoof].famille.dropna().unique()):
            binary_concept(f"famille:{family}", (index.famille == family).to_numpy(), is_spoofceleb_spoof)
    return vectors, quality


# Off-diagonal EER of 4b (probes refitted on every corpus) after removing one direction (None = no erasure).
def erased_transfer(standardised: np.ndarray, index: pd.DataFrame, direction: np.ndarray | None) -> list[dict[str, Any]]:
    features = standardised if direction is None else standardised - np.outer(standardised @ direction, direction)
    labels = index.label.to_numpy()
    results = []
    for train_corpus in common.ANALYSIS_CORPORA:
        is_train = (index.corpus == train_corpus).to_numpy()
        probe = make_probe().fit(features[is_train], labels[is_train])
        for test_corpus in common.ANALYSIS_CORPORA:
            if test_corpus == train_corpus:
                continue
            is_test = (index.corpus == test_corpus).to_numpy()
            scores = bona_fide_probability(probe, features[is_test])
            results.append({"entrainement": train_corpus, "test": test_corpus,
                            "eer": common.compute_eer(labels[is_test], scores)})
    return results


def erasure_task(task: tuple) -> list[dict[str, Any]]:
    standardised, index, representation, concept, direction = task
    return [{"representation": representation, "concept": concept, **row}
            for row in erased_transfer(standardised, index, direction)]


# Copies the ML-ITW clips at both ends of the residual direction (16 kHz WAV) for listening.
def export_residual_ends(standardised: np.ndarray, index: pd.DataFrame, residual: np.ndarray, manifest_paths: pd.Series,
                         directory: Path) -> pd.DataFrame:
    is_mlitw = (index.corpus == "mlitw").to_numpy()
    mlitw_rows = index[is_mlitw].assign(projection=standardised[is_mlitw] @ residual)
    ordered = mlitw_rows.sort_values("projection")
    ends = pd.concat([ordered.head(LISTENING_CLIP_COUNT).assign(bout="bas"),
                      ordered.tail(LISTENING_CLIP_COUNT).assign(bout="haut")])
    directory.mkdir(parents=True, exist_ok=True)
    copied = []
    for rank, row in enumerate(ends.itertuples()):
        file_name = f"{row.bout}_{rank:02d}_{common.CLASS_NAME[row.label]}_{row.uid.replace('/', '_')}.wav"
        try:
            waveform, sample_rate, _ = common.read_waveform(manifest_paths[row.uid], common.SAMPLE_RATE)
            soundfile.write(directory / file_name, waveform, sample_rate)
            copied.append(True)
        except Exception as error:  # the audio of the clip may be absent on this machine
            print("écoute : extrait illisible", row.uid, error)
            copied.append(False)
    return ends.assign(copie=copied)[["uid", "bout", "label", "language", "platform", "speaker_name", "projection", "copie"]]


def residual_analysis(npy_path: Path, index: pd.DataFrame, representation: str, measures: pd.DataFrame | None,
                      manifest_paths: pd.Series, output_directory: Path, arguments: argparse.Namespace) -> dict[str, Any]:
    features = load_features(npy_path, np.arange(len(index)))
    directions, standardised = class_directions(features, index)
    asvspoof, mlitw, spoofceleb = directions["asv19_train"], directions["mlitw"], directions["scl_train"]
    aligned_share = float(mlitw @ asvspoof) ** 2
    residual = mlitw - (mlitw @ asvspoof) * asvspoof
    residual /= np.linalg.norm(residual)

    summary = {"representation": representation, "cos_mlitw_asv": float(mlitw @ asvspoof),
               "part_alignee_asv": aligned_share, "cos_mlitw_scl": float(mlitw @ spoofceleb),
               "cos_residu_scl": float(residual @ spoofceleb)}
    vectors, quality = concept_vectors(standardised, index, measures, arguments.seed)
    cosine_rows = [{"representation": representation, "concept": concept,
                    "cos_residu": float(residual @ vector), "cos_mlitw": float(mlitw @ vector),
                    "cos_asv": float(asvspoof @ vector), "cos_scl": float(spoofceleb @ vector)}
                   for concept, vector in vectors.items()]

    tasks = [(standardised, index, representation, "(aucun)", None)]
    tasks += [(standardised, index, representation, concept, vector) for concept, vector in vectors.items()]
    erasure_rows = [row for rows in common.parallel_map(erasure_task, tasks, arguments.jobs) for row in rows]

    ends = export_residual_ends(standardised, index, residual, manifest_paths,
                                output_directory / "ecoute_residu" / representation)
    return {"resume": summary, "qualite": [{"representation": representation, **row} for row in quality],
            "cosinus": cosine_rows, "effacement": erasure_rows, "ecoute": ends.assign(representation=representation)}



# ================================================================ figures


def plot_heatmap(matrix: pd.DataFrame, title: str, path: Path, pyplot: ModuleType, value_format: str = "{:.0f}",
                 color_range: tuple[float, float] = (0, 100)) -> None:
    figure, axis = pyplot.subplots(figsize=(1.0 + 0.75 * matrix.shape[1], 0.8 + 0.6 * matrix.shape[0]))
    image = axis.imshow(matrix.to_numpy(dtype=float), cmap="Blues", vmin=color_range[0], vmax=color_range[1])
    axis.set_xticks(range(matrix.shape[1]), matrix.columns, rotation=60, ha="right", fontsize=7)
    axis.set_yticks(range(matrix.shape[0]), matrix.index, fontsize=7)
    axis.grid(False)
    midpoint = (color_range[0] + color_range[1]) / 2
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix.iat[row, column]
            if pd.notna(value):
                axis.text(column, row, value_format.format(value), ha="center", va="center", fontsize=7,
                          color="#fcfcfb" if value > midpoint else "#0b0b0b")
    axis.set_title(title)
    figure.colorbar(image, ax=axis, shrink=0.8)
    figure.savefig(path)
    pyplot.close(figure)


def group_label(group: str) -> str:
    corpus, label = group.rsplit(":", 1)
    return f"{common.CORPUS_NAME[corpus]} {common.CLASS_NAME[int(label)]}"



# ================================================================ summary


def transfer_matrix_lines(transfer: pd.DataFrame, representation: str, normalisation: str, metric: str) -> list[str]:
    rows = transfer[(transfer.representation == representation) & (transfer.normalisation == normalisation)]
    names = [common.CORPUS_NAME[corpus] for corpus in common.ANALYSIS_CORPORA]
    lines = ["| Entraînée sur \\ testée sur | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for train_corpus in common.ANALYSIS_CORPORA:
        cells = [common.format_with_interval(rows[(rows.entrainement == train_corpus) & (rows.test == test_corpus)].iloc[0], metric)
                 for test_corpus in common.ANALYSIS_CORPORA]
        lines.append(f"| {common.CORPUS_NAME[train_corpus]} | " + " | ".join(cells) + " |")
    return lines


def write_summary(arguments: argparse.Namespace, separability: pd.DataFrame, transfer: pd.DataFrame,
                  cosines: pd.DataFrame, residual_outputs: list[dict[str, Any]], counts: str) -> None:
    sections = []
    for representation in arguments.key_reps.split(","):
        if representation not in set(transfer.representation):
            continue
        section = [f"### {representation}", "", "4b, EER % [IC 95 %] :", "",
                   *transfer_matrix_lines(transfer, representation, "brut", "eer"),
                   "", "4d, HTER % [IC 95 %] au seuil du corpus d'entraînement, sans recentrage :", "",
                   *transfer_matrix_lines(transfer, representation, "brut", "hter"),
                   "", "4d, HTER % [IC 95 %] au même type de seuil, chaque corpus recentré sur sa moyenne :", "",
                   *transfer_matrix_lines(transfer, representation, "recentre", "hter"),
                   "", "4d, variante : EER % [IC 95 %], chaque corpus standardisé sur sa moyenne et son écart-type :", "",
                   *transfer_matrix_lines(transfer, representation, "standardise", "eer")]
        cosine_rows = cosines[cosines.representation == representation]
        names = [common.CORPUS_NAME[corpus] for corpus in common.ANALYSIS_CORPORA]
        section += ["", "4c, cosinus entre directions de classe :", "",
                    "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for first in common.ANALYSIS_CORPORA:
            cells = [f"{cosine_rows[(cosine_rows.corpus_a == first) & (cosine_rows.corpus_b == second)].cosinus.iloc[0]:.2f}"
                     for second in common.ANALYSIS_CORPORA]
            section.append(f"| {common.CORPUS_NAME[first]} | " + " | ".join(cells) + " |")
        if representation in set(separability.representation):
            section += ["", f"4a : `E4_representations/{arguments.model}/4a_separabilite_{representation}.png` "
                            f"(AUC % hors pli, 8 groupes)."]
        sections.append("\n".join(section))

    residual_sections = []
    for outputs in residual_outputs:
        summary = outputs["resume"]
        representation = summary["representation"]
        quality = pd.DataFrame(outputs["qualite"]).set_index("concept")
        cosine_table = pd.DataFrame(outputs["cosinus"]).set_index("concept")
        erasure = pd.DataFrame(outputs["effacement"])
        reference = erasure[erasure.concept == "(aucun)"].set_index(["entrainement", "test"]).eer
        lines = [f"#### {representation}", "",
                 f"- cos(ML-ITW, ASVspoof) = {summary['cos_mlitw_asv']:.2f} ; part de la direction d'ML-ITW alignée sur "
                 f"ASVspoof = {100 * summary['part_alignee_asv']:.1f} %.",
                 f"- cos(ML-ITW, SpoofCeleb) = {summary['cos_mlitw_scl']:.2f} ; cos(résidu, SpoofCeleb) = {summary['cos_residu_scl']:.2f}.",
                 "",
                 "| Concept | Qualité hors pli | cos résidu | cos ML-ITW | cos ASVspoof | cos SpoofCeleb "
                 "| Δ EER ASV → ML-ITW (pts) | Δ EER SCL → ML-ITW (pts) |",
                 "|---|---|---|---|---|---|---|---|"]
        for concept in cosine_table.sort_values("cos_residu", key=np.abs, ascending=False).index:
            concept_erasure = erasure[erasure.concept == concept].set_index(["entrainement", "test"]).eer
            deltas = [100 * (concept_erasure[(train, "mlitw")] - reference[(train, "mlitw")])
                      for train in ("asv19_train", "scl_train")]
            row = cosine_table.loc[concept]
            lines.append(f"| {concept} | {quality.loc[concept, 'qualite_nom']} {quality.loc[concept, 'qualite']:.2f} | "
                         f"{row.cos_residu:+.2f} | {row.cos_mlitw:+.2f} | {row.cos_asv:+.2f} | {row.cos_scl:+.2f} | "
                         f"{deltas[0]:+.1f} | {deltas[1]:+.1f} |")
        residual_sections.append("\n".join(lines))

    common.write_summary_fragment(arguments, f"40_representations_{arguments.model}", f"""
## Étape 4, représentations : carte, transfert, directions ({arguments.model})

- Échantillon de l'étape 2 : {counts}. Sondes comme en C3, plis groupés par locuteur, IC 95 % par bootstrap
  sur les locuteurs du test ({arguments.n_boot} tirages, sans la variabilité de l'ajustement).
- Toutes les représentations : `4b_transfert.csv` (avec 4d) et `4c_cosinus.csv` ; 4a sur {arguments.key_reps}.
- 4d : un recentrage décale tous les scores linéaires d'un corpus d'une même constante, donc ne change pas son EER.
  Il est lu au seuil fixé sur le corpus d'entraînement (seuil d'EER de ses propres scores ; diagonale : seuil d'EER
  des scores hors pli), en HTER = moyenne des vrais rejetés et des faux acceptés.
  Ci-dessous, les représentations {arguments.key_reps}.

{chr(10).join(sections)}

### 4e, résidu de la direction d'ML-ITW et vecteurs de concepts

Résidu = direction d'ML-ITW moins sa part alignée sur celle d'ASVspoof (espace standardisé commun).
Concepts : ridge sur chaque mesure de l'étape 3 (R² hors pli, plis groupés par locuteur), logistique pour
l'anglais contre les autres langues et pour chaque plateforme (ML-ITW), et pour chaque famille de générateurs
(faux de SpoofCeleb) (AUC hors pli) ; classes d'au moins {MIN_SPEAKERS_PER_CONCEPT_CLASS} locuteurs. Effacement : composante du concept
retirée de tous les plongements, sondes des quatre corpus réajustées, Δ EER par rapport aux mêmes sondes sans
effacement. Concepts triés par |cos résidu|.

{chr(10).join(residual_sections) if residual_sections else "- Non calculé (--skip-concepts)."}

- Écoute : `E4_representations/{arguments.model}/ecoute_residu/<représentation>/`, {LISTENING_CLIP_COUNT} extraits d'ML-ITW à chaque bout
  du résidu (liste dans `4e_ecoute.csv`).
""")



# ================================================================ main


def main() -> None:
    parser = common.add_common_arguments(argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--model", default="finetune", choices=["finetune", "pretrained"])
    parser.add_argument("--reps", default=",".join(common.REPRESENTATIONS), help="4b, 4c et 4d")
    parser.add_argument("--key-reps", default=",".join(common.KEY_REPRESENTATIONS), help="4a et 4e")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--skip-concepts", action="store_true", help="sans 4e")
    arguments = parser.parse_args()

    common.seed_everything(arguments.seed)
    timer = common.Timer()
    pyplot = common.setup_matplotlib()
    output_directory = common.output_subdirectory(arguments, "E4_representations", arguments.model)
    index = load_index(arguments)
    available = [rep for rep in arguments.reps.split(",") if (embeddings_directory(arguments) / f"{rep}.npy").exists()]
    key_reps = [rep for rep in arguments.key_reps.split(",") if rep in available]
    npy_path = {rep: embeddings_directory(arguments) / f"{rep}.npy" for rep in available}
    counts = ", ".join(f"{common.CORPUS_NAME[corpus]} {int((index[index.corpus == corpus].label == 1).sum())} vrais / "
                       f"{int((index[index.corpus == corpus].label == 0).sum())} faux" for corpus in common.ANALYSIS_CORPORA)

    # ---- 4a
    groups = [group for group in GROUP_ORDER if ((index.corpus == group[0]) & (index.label == group[1])).any()]
    separability_tasks = [(npy_path[rep], index, rep, first, second, arguments.n_boot, arguments.seed)
                          for rep in key_reps for first, second in itertools.combinations(groups, 2)]
    separability = pd.DataFrame(common.parallel_map(separability_task, separability_tasks, arguments.jobs))
    common.write_csv(separability, output_directory / "4a_separabilite.csv", index=False)
    group_names = [f"{corpus}:{label}" for corpus, label in groups]
    for rep in key_reps:
        rep_rows = separability[separability.representation == rep]
        matrix = pd.DataFrame(np.nan, index=group_names, columns=group_names)
        for row in rep_rows.itertuples():
            matrix.loc[row.groupe_a, row.groupe_b] = matrix.loc[row.groupe_b, row.groupe_a] = 100 * row.auc
        matrix.index = matrix.columns = [group_label(name) for name in group_names]
        plot_heatmap(matrix, f"4a, AUC % entre groupes ({rep}, {arguments.model})",
                     output_directory / f"4a_separabilite_{rep}.png", pyplot, color_range=(50, 100))
    print(f"4a fait | {timer}")

    # ---- 4b and 4d
    transfer_tasks = [(npy_path[rep], index, rep, corpus, normalisation, arguments.n_boot, arguments.seed)
                      for rep in available for normalisation in NORMALISATIONS for corpus in common.ANALYSIS_CORPORA]
    transfer = pd.DataFrame([row for rows in common.parallel_map(transfer_task, transfer_tasks, arguments.jobs)
                             for row in rows])
    common.write_csv(transfer, output_directory / "4b_transfert.csv", index=False)
    for rep in key_reps:
        for normalisation, metric, name in (("brut", "eer", "4b"), ("recentre", "hter", "4d")):
            rows = transfer[(transfer.representation == rep) & (transfer.normalisation == normalisation)]
            matrix = rows.pivot(index="entrainement", columns="test", values=metric).reindex(
                index=common.ANALYSIS_CORPORA, columns=common.ANALYSIS_CORPORA) * 100
            matrix.index = [common.CORPUS_NAME[corpus] for corpus in matrix.index]
            matrix.columns = [common.CORPUS_NAME[corpus] for corpus in matrix.columns]
            plot_heatmap(matrix, f"{name}, {metric.upper()} % (lignes : entraînement ; {rep}, {arguments.model})",
                         output_directory / f"{name}_transfert_{rep}.png", pyplot, color_range=(0, 50))
    print(f"4b et 4d faits | {timer}")

    # ---- 4c
    cosines = pd.concat([cosine_matrix(class_directions(load_features(npy_path[rep], np.arange(len(index))), index)[0], rep)
                         for rep in available])
    common.write_csv(cosines, output_directory / "4c_cosinus.csv", index=False)
    print(f"4c fait | {timer}")

    # ---- 4e
    residual_outputs = []
    if not arguments.skip_concepts:
        measures_path = common.output_root(arguments) / "E3_acoustique" / "mesures_par_extrait.parquet"
        measures = None
        if measures_path.exists():
            from acoustic_inventory import ACOUSTIC_FEATURES_V2
            measures = pd.read_parquet(measures_path).drop_duplicates("uid")[["uid"] + ACOUSTIC_FEATURES_V2]
        manifest_paths = common.load_manifest(arguments).set_index("uid").chemin
        for rep in key_reps:
            residual_outputs.append(residual_analysis(npy_path[rep], index, rep, measures, manifest_paths,
                                                      output_directory, arguments))
            print(f"4e {rep} fait | {timer}")
        common.write_csv(pd.DataFrame([outputs["resume"] for outputs in residual_outputs]),
                         output_directory / "4e_residu.csv", index=False)
        for key, file_name in (("qualite", "4e_concepts_qualite.csv"), ("cosinus", "4e_concepts_cosinus.csv"),
                               ("effacement", "4e_effacement.csv")):
            common.write_csv(pd.DataFrame([row for outputs in residual_outputs for row in outputs[key]]),
                             output_directory / file_name, index=False)
        common.write_csv(pd.concat([outputs["ecoute"] for outputs in residual_outputs]),
                         output_directory / "4e_ecoute.csv", index=False)

    write_summary(arguments, separability, transfer, cosines, residual_outputs, counts)
    print("Écrit :", output_directory, "|", timer)


if __name__ == "__main__":
    main()
