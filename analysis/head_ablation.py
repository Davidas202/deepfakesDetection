"""Étape 11. What helps in the linear head of step 8 (l8_asv, l8_scl025): the mean over time, or the single
weighted sum?

Probes on the frozen Best_LA_model_for_DF.pth, transformer layer 8, no fine-tuning. Training clips: those of
l8_asv and l8_scl025 (linear_head.training_sets: ASVspoof train, plus the five draws of 0.25 % of SpoofCeleb).
Evaluation clips: those of linear_head.py score (--list evaluation.parquet, ML-ITW diagnostic part only).

Test A, the classifier (CPU, representations already cached)
  capacity   on l8 averaged over time (the cache of step 4 and the evaluation cache of linear_head.py score):
               <set>               the head of step 8 again (make_probe: StandardScaler, logistic regression with
                                   balanced classes, C = 1), checked against the scores of step 8 by report
               <set>_c             the same logistic regression, C chosen on the held-out speakers (--c-values)
               <set>_mlp_s<seed>   StandardScaler, then MLPClassifier (one hidden layer of --hidden units, ReLU,
                                   Adam), the minority class repeated up to the size of the majority class, alpha
                                   (--alphas) and the number of epochs chosen on the held-out speakers, one head
                                   per seed of --network-seeds
             The settings are chosen on clips of the training set held out by speaker (--held-out-share of the
             speakers of each training corpus, one fixed draw), never on an evaluation corpus: the network is
             trained on the other speakers epoch by epoch and stopped after --patience epochs without a lower loss
             on the held-out clips. The criterion is the log loss with balanced classes (each class weighs half),
             not the EER: on the held-out ASVspoof speakers the EER is 0 for every setting (the model was
             fine-tuned on ASVspoof LA train), so it cannot rank them; the held-out EER is still written.
             The alpha (or C) with the lowest held-out loss, averaged over the seeds and the
             draws, is kept; each head is then fitted again on all its training clips, for the number of epochs
             its seed and draw reached on the held-out clips. scl025 heads average the probabilities of their
             five draws, like linear_head.py.
Test B, the pooling over time (GPU, then CPU)
  extract-train-pooling  runs the frozen model on the training clips of l8_asv and l8_scl025 and caches, for
                         layer 8, the mean, the maximum and the standard deviation over time (keys l8_mean, l8_max,
                         l8_std; population standard deviation) in <corpus-out>/cache/<POOLING_CACHE>
  extract-eval-pooling   the same on the evaluation clips of linear_head.py score, cached in
                         <out>/E8_tete_lineaire/plongements_regroupement/<list name>
                         Both resume after a cut (clips already in a part are skipped, parts are written whole).
  pooling                fits make_probe (the head of step 8, unchanged) on l8_max (heads l8max_<set>) and on
                         l8_mean and l8_std side by side (2 048 numbers, heads l8ms_<set>); also writes the
                         reference heads <set>, and the largest gap between the new l8_mean and the cached l8.
Report
  report     EER of every head of <out>/E11_tete/scores next to l8_asv and l8_scl025, on the groups of
             finetune_eval.py (ML-ITW diagnostic, English and other languages, In-the-Wild, ASVspoof eval,
             SpoofCeleb eval), 95 % intervals from a bootstrap over speakers (--n-boot draws, the same draws for
             every head), paired differences with the reference of the same training set. Numbers only.
             Fragment resume/81_tete_capacite_regroupement.md.

Example (Colab, see outputs/colab/etape11_tete_capacite_regroupement_colab.ipynb):
  python analysis/head_ablation.py capacity --out <drive>/etape7/evaluation --corpus-out <drive>/analyse_corpus --jobs 4
  python analysis/head_ablation.py extract-train-pooling --out <drive>/etape7/evaluation --corpus-out <drive>/analyse_corpus \
      --la-root /content/etape7_paquet/LA --spoofceleb-list <drive>/etape7/protocoles/listes/C2.csv \
      --spoofceleb-root /content/spoofceleb_audio --ssl-repo ... --weights ... --device cuda --batch 16 --workers 4
  python analysis/head_ablation.py extract-eval-pooling --out <drive>/etape7/evaluation --list /content/etape7_paquet/evaluation.parquet \
      --spoofceleb-list <drive>/etape7/protocoles/evaluation_spoofceleb.csv --la-root ... --itw-root ... --spoofceleb-root ...
  python analysis/head_ablation.py pooling --out <drive>/etape7/evaluation --corpus-out <drive>/analyse_corpus
  python analysis/head_ablation.py report --out <drive>/etape7/evaluation --corpus-out <drive>/analyse_corpus
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import common
from linear_head import (EMBEDDING_CACHE, HEAD_DIRECTORY, MODEL_PREFIX, cached_features, head_probability,
                         step4_index, training_paths, training_sets)
from probes import make_probe


ABLATION_DIRECTORY = "E11_tete"
POOLING_CACHE = "embeddings_regroupement_l8_Best_LA_model_for_DF"
POOLING_FOLDER = "plongements_regroupement"
POOLING_KEYS = ["l8_mean", "l8_max", "l8_std"]
# Poolings of test B: head name prefix and the cached keys put side by side
POOLINGS = {"l8max": ["l8_max"], "l8ms": ["l8_mean", "l8_std"]}
POOLED_LAYER = 8
REPRESENTATION = "l8"
FRACTION = 0.25
SET_NAMES = ["asv", "scl025"]
SUMMARY_FRAGMENT = "81_tete_capacite_regroupement"



# ================================================================ data


def samples_directory(arguments: argparse.Namespace) -> Path:
    return Path(arguments.samples) if arguments.samples else Path(arguments.corpus_out) / "resultats" / "E2_echantillons"


# Refuses the final part of ML-ITW: only the diagnostic list is scored here.
def check_list_name(list_name: str) -> None:
    if "finale" in list_name:
        raise SystemExit(f"{list_name} : la partie finale d'ML-ITW reste réservée, étape 11 sur la partie diagnostic seulement")


# Training cache of test A: the one of step 4 by default, or another network's (--embedding-cache, e.g. coupe8_C2).
def training_cache_folder(arguments: argparse.Namespace) -> Path:
    if getattr(arguments, "embedding_cache", None):
        return Path(arguments.embedding_cache)
    return Path(arguments.corpus_out) / "cache" / EMBEDDING_CACHE


def scores_directory(arguments: argparse.Namespace) -> Path:
    return common.output_subdirectory(arguments, ABLATION_DIRECTORY, "scores")


# Index of step 4 and the training positions of the requested sets ({set name: [positions of each draw]}).
def training_data(arguments: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, list[np.ndarray]]]:
    index = step4_index(samples_directory(arguments))
    sets = training_sets(index, [FRACTION], arguments.seed, arguments.buckets)
    wanted = arguments.sets.split(",")
    unknown = [name for name in wanted if name not in sets]
    if unknown:
        raise SystemExit(f"Ensembles inconnus {unknown} : ceux de l8_asv et l8_scl025 sont {SET_NAMES}")
    return index, {name: sets[name] for name in wanted}


def union_of_positions(sets: dict[str, list[np.ndarray]]) -> np.ndarray:
    return np.unique(np.concatenate([positions for draws in sets.values() for positions in draws]))


# Features of the training positions, read once: returns a function giving the rows of any list of positions.
class TrainingFeatures:
    def __init__(self, matrix: np.ndarray, positions: np.ndarray) -> None:
        self.matrix = matrix
        self.row_of_position = pd.Series(np.arange(len(positions)), index=positions)

    def rows(self, positions: np.ndarray) -> np.ndarray:
        return self.matrix[self.row_of_position[positions].to_numpy()]


def read_training_features(cache_folder: Path, index: pd.DataFrame, positions: np.ndarray, keys: list[str]) -> TrainingFeatures:
    uids = index.uid.iloc[positions]
    matrix = np.hstack([cached_features(cache_folder, uids, key) for key in keys])
    return TrainingFeatures(matrix, positions)


# Every clip of an embedding cache: (uids, {key: matrix}) for the requested keys, rows in the order of the uids.
def read_whole_cache(cache_folder: Path, keys: list[str]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    uids: list[str] = []
    blocks: dict[str, list[np.ndarray]] = {key: [] for key in keys}
    for part_file in sorted(Path(cache_folder).glob("part_*.npz")):
        part = np.load(part_file, allow_pickle=True)
        missing = [key for key in keys if key not in part.files]
        if missing:
            raise SystemExit(f"{part_file} n'a pas {missing}")
        uids += part["uid"].tolist()
        for key in keys:
            blocks[key].append(part[key])
    if not uids:
        raise SystemExit(f"Cache vide : {cache_folder}")
    uid_array = np.array(uids, dtype=object)
    first = pd.Series(uid_array).duplicated(keep="first").to_numpy()
    return uid_array[~first], {key: np.concatenate(blocks[key])[~first] for key in keys}


def evaluation_cache_folder(arguments: argparse.Namespace, folder_name: str) -> Path:
    check_list_name(arguments.list_name)
    return Path(arguments.out) / HEAD_DIRECTORY / folder_name / arguments.list_name


# Bona fide probability of every head on the evaluation features, one parquet per head (uid, score).
def write_head_scores(heads: dict[str, dict[str, Any]], uids: np.ndarray, features: np.ndarray,
                      arguments: argparse.Namespace, timer: common.Timer) -> None:
    directory = scores_directory(arguments)
    for name, head in heads.items():
        probability = head_probability(head, features)
        common.write_parquet(pd.DataFrame({"uid": uids.astype(str), "score": probability.astype(np.float32)}),
                             directory / f"{name}.parquet")
        print(f"{name} : {len(uids)} scores | {timer}", flush=True)


# The heads of step 8 again (make_probe, C = 1, one probe per draw) on the given features.
def reference_heads(sets: dict[str, list[np.ndarray]], features: TrainingFeatures, labels: np.ndarray) -> dict[str, dict[str, Any]]:
    return {f"{REPRESENTATION}_{set_name}": {"representation": REPRESENTATION,
                                             "probes": [make_probe().fit(features.rows(positions).astype(np.float64), labels[positions])
                                                        for positions in draws]}
            for set_name, draws in sets.items()}


def save_heads(heads: dict[str, dict[str, Any]], description: dict[str, Any], name: str, arguments: argparse.Namespace) -> None:
    import joblib

    directory = common.output_subdirectory(arguments, ABLATION_DIRECTORY)
    joblib.dump(heads, directory / f"tetes_{name}.joblib")
    common.save_json(description, directory / f"tetes_{name}.json")
    print("Écrit :", directory / f"tetes_{name}.joblib")



# ================================================================ test A, capacity


# Speakers held out for the choice of settings: a fixed share of the speakers of each training corpus, drawn
# once over every training clip, so that the ASVspoof speakers held out are the same for every set and draw.
def held_out_speakers(index: pd.DataFrame, positions: np.ndarray, share: float, seed: int) -> set[str]:
    rows = index.iloc[positions]
    speaker_keys = common.corpus_speaker(rows)
    held_out: set[str] = set()
    for corpus in sorted(rows.corpus.unique()):
        speakers = np.sort(speaker_keys[rows.corpus == corpus].unique())
        count = max(1, int(round(share * len(speakers))))
        held_out.update(np.random.default_rng(seed).permutation(speakers)[:count].tolist())
    return held_out


# Rows of a training set where the minority class is repeated up to the size of the majority class (whole
# repeats, then a fixed draw for the remainder): both classes weigh the same, like class_weight="balanced".
def balanced_rows(labels: np.ndarray, seed: int) -> np.ndarray:
    counts = np.bincount(labels, minlength=2)
    minority = int(np.argmin(counts))
    minority_rows = np.flatnonzero(labels == minority)
    repeats, remainder = divmod(int(counts.max()), len(minority_rows))
    extra_rows = np.random.default_rng(seed).choice(minority_rows, remainder, replace=False)
    return np.sort(np.concatenate([np.flatnonzero(labels != minority), np.tile(minority_rows, repeats), extra_rows]))


# Log loss on the validation clips, each class weighing half (balanced, like the training).
def balanced_log_loss(labels: np.ndarray, probability: np.ndarray) -> float:
    from sklearn.metrics import log_loss
    from sklearn.utils.class_weight import compute_sample_weight

    return float(log_loss(labels, probability, sample_weight=compute_sample_weight("balanced", labels), labels=[0, 1]))


# Trains the network epoch by epoch. With validation clips, stops after `patience` epochs without a lower
# balanced log loss and returns (loss, EER) of every epoch; without, runs exactly `epochs` epochs.
def train_network(features: np.ndarray, labels: np.ndarray, alpha: float, seed: int, epochs: int,
                  arguments: argparse.Namespace, validation: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[Any, list[float]]:
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(features)
    rows = balanced_rows(labels, seed)
    scaled_features, balanced_labels = scaler.transform(features)[rows].astype(np.float32), labels[rows]
    network = MLPClassifier(hidden_layer_sizes=(arguments.hidden,), activation="relu", solver="adam",
                            alpha=alpha, batch_size=arguments.batch_size, learning_rate_init=arguments.learning_rate,
                            shuffle=True, random_state=seed)
    validation_features = None if validation is None else scaler.transform(validation[0]).astype(np.float32)
    validation_curve: list[tuple[float, float]] = []
    for _ in range(epochs):
        network.partial_fit(scaled_features, balanced_labels, classes=[0, 1])
        if validation_features is None:
            continue
        probability = network.predict_proba(validation_features)[:, list(network.classes_).index(1)]
        validation_curve.append((balanced_log_loss(validation[1], probability), common.compute_eer(validation[1], probability)))
        losses = [loss for loss, _ in validation_curve]
        if len(losses) - 1 - int(np.argmin(losses)) >= arguments.patience:
            break
    return make_pipeline(scaler, network), validation_curve


# One setting of the grid on one seed and one draw: trained on the kept speakers, loss and EER on the held-out ones.
def tuning_task(task: tuple) -> dict[str, Any]:
    kind, set_name, value, seed, draw, train, validation, arguments = task
    if kind == "mlp":
        _, curve = train_network(train[0], train[1], value, seed, arguments.max_epochs, arguments, validation)
        best = int(np.argmin([loss for loss, _ in curve]))
        return {"tete": kind, "ensemble": set_name, "valeur": value, "graine": seed, "tirage": draw,
                "epoques_faites": len(curve), "meilleure_epoque": best + 1, "perte_validation": curve[best][0],
                "eer_validation": curve[best][1]}
    probe = make_probe(value).fit(train[0].astype(np.float64), train[1])
    probability = probe.predict_proba(validation[0].astype(np.float64))[:, list(probe.classes_).index(1)]
    return {"tete": kind, "ensemble": set_name, "valeur": value, "graine": None, "tirage": draw,
            "epoques_faites": None, "meilleure_epoque": None, "perte_validation": balanced_log_loss(validation[1], probability),
            "eer_validation": common.compute_eer(validation[1], probability)}


# Final fit of one probe on all the training clips of one draw, with the chosen settings.
def final_task(task: tuple) -> tuple[str, int, Any]:
    kind, name, value, seed, epochs, draw, features, labels, arguments = task
    if kind == "mlp":
        probe, _ = train_network(features, labels, value, seed, epochs, arguments)
    else:
        probe = make_probe(value).fit(features.astype(np.float64), labels)
    return name, draw, probe


def parse_values(text: str) -> list[float]:
    return [float(value) for value in text.split(",") if value.strip()]


def capacity(arguments: argparse.Namespace) -> None:
    timer = common.Timer()
    index, sets = training_data(arguments)
    labels = index.label.to_numpy()
    positions = union_of_positions(sets)
    cache_folder = training_cache_folder(arguments)
    features = read_training_features(cache_folder, index, positions, [REPRESENTATION])
    print(f"{REPRESENTATION} des {len(positions)} extraits d'entraînement lu du cache {cache_folder.name} | {timer}", flush=True)

    # ---- held-out speakers, the same for every head
    held_out = held_out_speakers(index, positions, arguments.held_out_share, arguments.seed)
    is_held_out = common.corpus_speaker(index).isin(held_out).to_numpy()
    split: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    split_sizes = {}
    for set_name, draws in sets.items():
        split[set_name] = [(positions_of_draw[~is_held_out[positions_of_draw]], positions_of_draw[is_held_out[positions_of_draw]])
                           for positions_of_draw in draws]
        for draw, (kept, validation) in enumerate(split[set_name]):
            if labels[validation].min() == labels[validation].max():
                raise SystemExit(f"{set_name}, tirage {draw} : une seule classe chez les locuteurs mis de côté")
        split_sizes[set_name] = [{"entrainement": int(len(kept)), "validation": int(len(validation)),
                                  "vrais_validation": int(labels[validation].sum()),
                                  "locuteurs_validation": int(common.corpus_speaker(index.iloc[validation]).nunique())}
                                 for kept, validation in split[set_name]]
    for set_name, sizes in split_sizes.items():
        print(f"{set_name} : validation de {sizes[0]['validation']} extraits ({sizes[0]['vrais_validation']} vrais, "
              f"{sizes[0]['locuteurs_validation']} locuteurs), entraînement de {sizes[0]['entrainement']} (tirage 0)")

    # ---- choice of the settings on the held-out speakers
    alphas, c_values = parse_values(arguments.alphas), parse_values(arguments.c_values)
    seeds = [int(seed) for seed in arguments.network_seeds.split(",")]
    tasks = []
    for set_name in sets:
        for draw, (kept, validation) in enumerate(split[set_name]):
            train = (features.rows(kept), labels[kept])
            validation_pair = (features.rows(validation), labels[validation])
            tasks += [("linear", set_name, value, None, draw, train, validation_pair, arguments) for value in c_values]
            tasks += [("mlp", set_name, value, seed, draw, train, validation_pair, arguments) for value in alphas for seed in seeds]
    print(f"Réglage : {len(tasks)} entraînements sur les locuteurs gardés | {timer}", flush=True)
    tuning = pd.DataFrame(common.parallel_map(tuning_task, tasks, arguments.jobs))
    output_directory = common.output_subdirectory(arguments, ABLATION_DIRECTORY)
    common.write_csv(tuning, output_directory / "reglage_capacite.csv", index=False)
    print(f"Réglage fini | {timer}", flush=True)

    # ---- final heads, fitted again on all their training clips
    chosen: dict[str, dict[str, Any]] = {}
    final_tasks = []
    for set_name, draws in sets.items():
        for kind in ("linear", "mlp"):
            rows = tuning[(tuning.tete == kind) & (tuning.ensemble == set_name)]
            means = rows.groupby("valeur")[["perte_validation", "eer_validation"]].mean()
            value = float(means.perte_validation.idxmin())
            chosen[f"{set_name}_{kind}"] = {"valeur": value,
                                            "perte_validation_moyenne": {str(key): float(loss) for key, loss in means.perte_validation.items()},
                                            "eer_validation_moyenne": {str(key): float(eer) for key, eer in means.eer_validation.items()}}
            if kind == "linear":
                name = f"{REPRESENTATION}_{set_name}_c"
                final_tasks += [("linear", name, value, None, None, draw, features.rows(positions_of_draw), labels[positions_of_draw], arguments)
                                for draw, positions_of_draw in enumerate(draws)]
                continue
            kept_rows = rows[rows.valeur == value].set_index(["graine", "tirage"]).meilleure_epoque
            for seed in seeds:
                name = f"{REPRESENTATION}_{set_name}_mlp_s{seed}"
                final_tasks += [("mlp", name, value, seed, int(kept_rows.loc[(seed, draw)]), draw,
                                 features.rows(positions_of_draw), labels[positions_of_draw], arguments)
                                for draw, positions_of_draw in enumerate(draws)]
    print(f"Têtes finales : {len(final_tasks)} entraînements | {timer}", flush=True)
    fitted = common.parallel_map(final_task, final_tasks, arguments.jobs)

    heads = reference_heads(sets, features, labels)
    probes_of: dict[str, dict[int, Any]] = {}
    for name, draw, probe in fitted:
        probes_of.setdefault(name, {})[draw] = probe
    for name, probes in probes_of.items():
        heads[name] = {"representation": REPRESENTATION, "probes": [probes[draw] for draw in sorted(probes)]}
    epochs_of = {(task[1], task[5]): task[4] for task in final_tasks if task[0] == "mlp"}
    description = {
        "representation": f"{REPRESENTATION} (moyenne dans le temps, cache {cache_folder.name})",
        "locuteurs_mis_de_cote": {"part": arguments.held_out_share, "graine": arguments.seed, "effectifs": split_sizes},
        "reseau": {"unites_cachees": arguments.hidden, "activation": "relu", "solveur": "adam",
                   "taux_apprentissage": arguments.learning_rate, "lot": arguments.batch_size,
                   "epoques_max": arguments.max_epochs, "patience": arguments.patience, "graines": seeds,
                   "alphas": alphas, "classes": "classe minoritaire répétée jusqu'à la taille de la majoritaire"},
        "c_grille": c_values, "choix": chosen,
        "epoques_finales": {name: [epochs_of[(name, draw)] for draw in range(len(heads[name]["probes"]))]
                            for name in heads if "_mlp_" in name},
        "tetes": {name: {"tirages": len(head["probes"])} for name, head in heads.items()},
    }
    save_heads(heads, description, "capacite", arguments)

    # ---- scores on the evaluation clips (l8 of linear_head.py score)
    uids, evaluation_features = read_whole_cache(evaluation_cache_folder(arguments, "plongements"), [REPRESENTATION])
    print(f"Plongements d'évaluation : {len(uids)} extraits | {timer}", flush=True)
    write_head_scores(heads, uids, evaluation_features[REPRESENTATION], arguments, timer)
    print("Écrit :", scores_directory(arguments), "|", timer)



# ================================================================ test B, pooling over time


# Mean, maximum and standard deviation over time of the output of one transformer layer (time x batch x channels).
class PoolingRecorder:
    def __init__(self, wav2vec_model: Any, layer_number: int = POOLED_LAYER) -> None:
        self.activations: dict[str, Any] = {}
        self.handle = wav2vec_model.encoder.layers[layer_number - 1].register_forward_hook(self.record)

    def record(self, module: Any, inputs: Any, output: tuple) -> None:
        frames = output[0].float()
        self.activations = {"l8_mean": frames.mean(dim=0), "l8_max": frames.amax(dim=0),
                            "l8_std": frames.std(dim=0, unbiased=False)}

    # Activations of the last batch as float32 arrays, then cleared.
    def pop(self) -> dict[str, np.ndarray]:
        batch_activations = {key: tensor.cpu().numpy().astype(np.float32) for key, tensor in self.activations.items()}
        self.activations = {}
        return batch_activations


# Runs the frozen model on the clips (uid, chemin_complet) and appends parts of pooled layer 8 to the cache.
def extract_pooled(clips: pd.DataFrame, cache_folder: Path, arguments: argparse.Namespace, timer: common.Timer) -> None:
    import torch
    from extract_embeddings import save_embedding_part

    model, device = common.load_model(arguments)
    recorder = PoolingRecorder(model.ssl_model.model)
    print(f"Appareil : {device} ; {len(clips)} extraits à passer dans le réseau", flush=True)
    loader = common.make_audio_loader(clips.chemin_complet.tolist(), arguments.batch, arguments.workers)
    part_number = len(list(cache_folder.glob("part_*.npz")))
    buffer: dict[str, list] = {"uid": []}
    done_count = 0
    with torch.no_grad():
        for waveforms, positions in loader:
            model(waveforms.to(device))
            activations = recorder.pop()
            buffer["uid"] += clips.uid.iloc[positions.numpy()].tolist()
            for key in POOLING_KEYS:
                buffer.setdefault(key, []).append(activations[key])
            done_count += len(waveforms)
            if len(buffer["uid"]) >= arguments.save_every:
                save_embedding_part(cache_folder, part_number, buffer)
                part_number, buffer = part_number + 1, {"uid": []}
                print(f"{done_count}/{len(clips)} | {timer}", flush=True)
    if buffer["uid"]:
        save_embedding_part(cache_folder, part_number, buffer)
    print("Écrit :", cache_folder, "|", timer)


def cached_keys(cache_folder: Path) -> set[str]:
    from extract_embeddings import cached_uids

    return cached_uids(cache_folder)


def extract_train_pooling(arguments: argparse.Namespace) -> None:
    timer = common.Timer()
    index, sets = training_data(arguments)
    positions = union_of_positions(sets)
    cache_folder = Path(arguments.corpus_out) / "cache" / POOLING_CACHE
    cache_folder.mkdir(parents=True, exist_ok=True)
    positions = positions[~index.uid.iloc[positions].isin(cached_keys(cache_folder)).to_numpy()]
    if arguments.limit:
        positions = np.concatenate([positions[index.corpus.to_numpy()[positions] == corpus][:arguments.limit]
                                    for corpus in ("asv19_train", "scl_train")])
    print(f"Extraits d'entraînement à passer dans le réseau : {len(positions)} | {timer}", flush=True)
    if not len(positions):
        return
    clips = pd.DataFrame({"uid": index.uid.to_numpy()[positions], "chemin_complet": training_paths(index, positions, arguments)})
    extract_pooled(clips, cache_folder, arguments, timer)


def extract_eval_pooling(arguments: argparse.Namespace) -> None:
    from finetune_eval import check_mlitw_order, load_evaluation_list

    timer = common.Timer()
    arguments.list_name = Path(arguments.list).stem
    cache_folder = evaluation_cache_folder(arguments, POOLING_FOLDER)
    cache_folder.mkdir(parents=True, exist_ok=True)
    clips = load_evaluation_list(arguments)
    clips = clips[~clips.uid.isin(cached_keys(cache_folder))].reset_index(drop=True)
    if arguments.limit:
        clips = clips.groupby("corpus", group_keys=False).head(arguments.limit).reset_index(drop=True)
    print(f"Extraits d'évaluation à passer dans le réseau : {len(clips)} | {timer}", flush=True)
    if clips.empty:
        return
    check_mlitw_order(clips, arguments.seed)
    missing = [path for root, path in zip(clips.racine, clips.chemin_complet) if root != "mlitw" and not Path(path).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} fichiers audio absents, par exemple {missing[0]}")
    extract_pooled(clips, cache_folder, arguments, timer)


# Largest gap between the new l8_mean and the l8 of an older cache, on the given uids.
def mean_gap(new_mean: np.ndarray, old_mean: np.ndarray) -> dict[str, float]:
    gap = np.abs(new_mean.astype(np.float64) - old_mean.astype(np.float64))
    return {"ecart_max": float(gap.max()), "ecart_moyen": float(gap.mean()),
            "valeur_absolue_moyenne": float(np.abs(old_mean).mean())}


def pooling(arguments: argparse.Namespace) -> None:
    timer = common.Timer()
    index, sets = training_data(arguments)
    labels = index.label.to_numpy()
    positions = union_of_positions(sets)
    pooled_folder = Path(arguments.corpus_out) / "cache" / POOLING_CACHE
    pooled = read_training_features(pooled_folder, index, positions, POOLING_KEYS)
    mean_features = read_training_features(Path(arguments.corpus_out) / "cache" / EMBEDDING_CACHE, index, positions, [REPRESENTATION])
    width = pooled.matrix.shape[1] // len(POOLING_KEYS)
    column_of = {key: slice(number * width, (number + 1) * width) for number, key in enumerate(POOLING_KEYS)}
    checks = {"entrainement": mean_gap(pooled.matrix[:, column_of["l8_mean"]], mean_features.matrix)}
    print(f"Regroupements des {len(positions)} extraits d'entraînement lus ; l8_mean contre l8 du cache : {checks['entrainement']} | {timer}", flush=True)

    heads = reference_heads(sets, mean_features, labels)
    for prefix, keys in POOLINGS.items():
        columns = np.concatenate([np.arange(len(POOLING_KEYS) * width)[column_of[key]] for key in keys])
        features = TrainingFeatures(pooled.matrix[:, columns], positions)
        for set_name, draws in sets.items():
            heads[f"{prefix}_{set_name}"] = {"representation": prefix, "keys": keys,
                                             "probes": [make_probe().fit(features.rows(positions_of_draw).astype(np.float64), labels[positions_of_draw])
                                                        for positions_of_draw in draws]}
            print(f"{prefix}_{set_name} : {len(draws)} sonde(s), {features.matrix.shape[1]} nombres | {timer}", flush=True)

    # ---- evaluation clips
    uids, evaluation = read_whole_cache(evaluation_cache_folder(arguments, POOLING_FOLDER), POOLING_KEYS)
    old_uids, old_evaluation = read_whole_cache(evaluation_cache_folder(arguments, "plongements"), [REPRESENTATION])
    old_row = pd.Series(np.arange(len(old_uids)), index=old_uids)
    common_uids = np.intersect1d(uids.astype(str), old_uids.astype(str))
    new_row = pd.Series(np.arange(len(uids)), index=uids)
    checks["evaluation"] = mean_gap(evaluation["l8_mean"][new_row[common_uids].to_numpy()],
                                    old_evaluation[REPRESENTATION][old_row[common_uids].to_numpy()])
    checks["extraits_evaluation"] = {"regroupements": int(len(uids)), "cache_l8": int(len(old_uids)), "communs": int(len(common_uids))}
    print(f"Évaluation : {checks['extraits_evaluation']} ; l8_mean contre l8 : {checks['evaluation']} | {timer}", flush=True)

    reference = {name: head for name, head in heads.items() if head["representation"] == REPRESENTATION}
    write_head_scores(reference, old_uids, old_evaluation[REPRESENTATION], arguments, timer)
    for prefix, keys in POOLINGS.items():
        prefixed = {name: head for name, head in heads.items() if head["representation"] == prefix}
        write_head_scores(prefixed, uids, np.hstack([evaluation[key] for key in keys]), arguments, timer)

    description = {"cache_entrainement": str(pooled_folder), "regroupements": {prefix: keys for prefix, keys in POOLINGS.items()},
                   "ecart_type": "population (sans correction de biais)", "verifications_moyenne": checks,
                   "tetes": {name: {"cles": head.get("keys", [REPRESENTATION]), "tirages": len(head["probes"])}
                             for name, head in heads.items()}}
    save_heads(heads, description, "regroupement", arguments)



# ================================================================ report


# Heads in display order: references, tuned linear, networks by seed, then the poolings.
def ordered_heads(found: list[str]) -> list[str]:
    order = []
    for set_name in SET_NAMES:
        reference = f"{REPRESENTATION}_{set_name}"
        order += [name for name in [reference, f"{reference}_c"] if name in found]
        order += sorted((name for name in found if name.startswith(f"{reference}_mlp_s")), key=lambda name: int(name.rsplit("_s", 1)[1]))
        order += [f"{prefix}_{set_name}" for prefix in POOLINGS if f"{prefix}_{set_name}" in found]
    return order + sorted(set(found) - set(order))


def reference_of(name: str) -> str | None:
    for set_name in SET_NAMES:
        reference = f"{REPRESENTATION}_{set_name}"
        if name == reference:
            return None
        if name.startswith(f"{reference}_") or name in {f"{prefix}_{set_name}" for prefix in POOLINGS}:
            return reference
    return None


def report(arguments: argparse.Namespace) -> None:
    from finetune_eval import GROUPS, eer_draws, group_rows, interval, with_interval

    check_list_name(arguments.list_name)
    directory = scores_directory(arguments)
    found = sorted(path.stem for path in directory.glob("*.parquet"))
    if not found:
        raise SystemExit(f"Aucun score dans {directory} : lance capacity ou pooling d'abord")
    names = ordered_heads(found)
    step7_scores = Path(arguments.out) / "E7_finetuning" / "scores" / arguments.list_name
    clips = pd.read_parquet(step7_scores / "extraits.parquet")
    for name in names:
        clips[name] = clips.uid.map(pd.read_parquet(directory / f"{name}.parquet").drop_duplicates("uid").set_index("uid").score)
    # Other heads already scored (E7_finetuning/scores/<list>/lin_<name>), shown and compared with every head of test A
    compared = [name for name in (arguments.compare or "").split(",") if name]
    for name in compared:
        cached = common.read_cached_parts(step7_scores / f"{MODEL_PREFIX}{name}")
        if cached is None:
            raise SystemExit(f"Aucun score pour {MODEL_PREFIX}{name} dans {step7_scores}")
        clips[name] = clips.uid.map(cached.drop_duplicates("uid").set_index("uid").score)
    names = names + compared
    complete = clips[names].notna().all(axis=1)
    dropped = int((~complete).sum())
    if dropped:
        print(f"{dropped} extraits sans score pour au moins une tête : écartés")
    clips = clips[complete].reset_index(drop=True)

    # ---- the recomputed references against the scores of step 8
    step8_check = {}
    for set_name in SET_NAMES:
        name = f"{REPRESENTATION}_{set_name}"
        step8 = common.read_cached_parts(step7_scores / f"{MODEL_PREFIX}{arguments.step8_prefix}{name}")
        if name in names and step8 is not None:
            previous = clips.uid.map(step8.drop_duplicates("uid").set_index("uid").score)
            known = previous.notna()
            step8_check[name] = (int(known.sum()), float(np.abs(clips.loc[known, name] - previous[known]).max()) if known.any() else np.nan)

    eer_rows, difference_rows = [], []
    for group, _ in GROUPS:
        frame = group_rows(clips, group)
        if frame.empty or frame.label.nunique() < 2:
            continue
        point, draws = eer_draws(frame, names, arguments.n_boot, arguments.seed)
        for name in names:
            lower, upper = interval(draws[name])
            eer_rows.append({"tete": name, "groupe": group, "extraits": len(frame), "vrais": int(frame.label.sum()),
                             "locuteurs": frame.speaker.nunique(), "eer": point[name], "eer_ic_bas": lower,
                             "eer_ic_haut": upper, "tirages": len(draws)})
            references = [reference_of(name)] + ([] if name in compared else compared)
            for reference in references:
                if reference is None or reference not in names:
                    continue
                lower, upper = interval(draws[name] - draws[reference])
                difference_rows.append({"tete": name, "reference": reference, "groupe": group, "points": point[name] - point[reference],
                                        "ic_bas": lower, "ic_haut": upper})
    eers, differences = pd.DataFrame(eer_rows), pd.DataFrame(difference_rows)
    output_directory = common.output_subdirectory(arguments, ABLATION_DIRECTORY)
    common.write_csv(eers, output_directory / "eer.csv", index=False)
    common.write_csv(differences, output_directory / "differences.csv", index=False)

    # ---- markdown
    titles = dict(GROUPS)
    groups = [group for group, _ in GROUPS if group in set(eers.groupe)]
    eer_of = eers.set_index(["tete", "groupe"])
    header = "| Tête | " + " | ".join(titles[group] for group in groups) + " |"
    rule = "|---" * (len(groups) + 1) + "|"
    eer_lines = [header, rule] + [
        f"| {name} | " + " | ".join(with_interval(eer_of.loc[(name, group), "eer"],
                                                  (eer_of.loc[(name, group), "eer_ic_bas"], eer_of.loc[(name, group), "eer_ic_haut"]))
                                    for group in groups) + " |" for name in names]
    difference_lines = [header.replace("Tête", "Différence"), rule]
    if not differences.empty:
        difference_of = differences.set_index(["tete", "reference", "groupe"])
        for name, reference in dict.fromkeys(zip(differences.tete, differences.reference)):
            difference_lines.append(f"| {name} − {reference} | " + " | ".join(
                with_interval(difference_of.loc[(name, reference, group), "points"],
                              (difference_of.loc[(name, reference, group), "ic_bas"], difference_of.loc[(name, reference, group), "ic_haut"]), sign=True)
                for group in groups) + " |")

    # Networks: spread of the point EER and of the paired differences over the seeds
    spread_lines = []
    for set_name in SET_NAMES:
        seeds = [name for name in names if name.startswith(f"{REPRESENTATION}_{set_name}_mlp_s")]
        if not seeds:
            continue
        for label, frame, column in (("EER", eers, "eer"), ("différence", differences, "points")):
            if column == "points":
                frame = frame[frame.reference == f"{REPRESENTATION}_{set_name}"]
            values = frame[frame.tete.isin(seeds)].groupby("groupe")[column]
            spread_lines.append(f"| {REPRESENTATION}_{set_name}_mlp ({len(seeds)} graines), {label} | " + " | ".join(
                f"{100 * values.mean()[group]:{'+' if column == 'points' else ''}.1f} [{100 * values.min()[group]:.1f} ; {100 * values.max()[group]:.1f}]"
                if group in values.mean().index else "—" for group in groups) + " |")

    capacity_description = json.loads((output_directory / "tetes_capacite.json").read_text()) if (output_directory / "tetes_capacite.json").exists() else None
    pooling_description = json.loads((output_directory / "tetes_regroupement.json").read_text()) if (output_directory / "tetes_regroupement.json").exists() else None

    tuning_lines = []
    if capacity_description is not None:
        for key, choice in capacity_description["choix"].items():
            grid = ", ".join(f"{float(value):g} : {choice['perte_validation_moyenne'][value]:.4f} / {100 * eer:.1f}"
                             for value, eer in choice["eer_validation_moyenne"].items())
            tuning_lines.append(f"| {key} | {choice['valeur']:g} | {grid} |")
        for name, epochs in capacity_description["epoques_finales"].items():
            tuning_lines.append(f"| {name}, époques | {', '.join(map(str, epochs))} | |")
    split_lines = []
    if capacity_description is not None:
        for set_name, sizes in capacity_description["locuteurs_mis_de_cote"]["effectifs"].items():
            split_lines.append(f"| {set_name} | " + " | ".join(
                f"{np.mean([size[key] for size in sizes]):.0f}" for key in ("entrainement", "validation", "vrais_validation", "locuteurs_validation")) + " |")
    network = capacity_description["reseau"] if capacity_description else None
    sizes = ", ".join(f"{titles[group]} {int(eer_of.loc[(names[0], group), 'extraits'])} extraits "
                      f"({int(eer_of.loc[(names[0], group), 'vrais'])} vrais) / {int(eer_of.loc[(names[0], group), 'locuteurs'])} locuteurs"
                      for group in groups)
    check_text = "; ".join(f"{name} {count} extraits, écart max {value:.2e}" for name, (count, value) in step8_check.items()) or "—"
    mean_check = "—"
    if pooling_description is not None:
        checks = pooling_description["verifications_moyenne"]
        mean_check = (f"entraînement, écart max {checks['entrainement']['ecart_max']:.2e} (moyen {checks['entrainement']['ecart_moyen']:.2e}, "
                      f"|l8| moyen {checks['entrainement']['valeur_absolue_moyenne']:.3f}) ; évaluation, écart max "
                      f"{checks['evaluation']['ecart_max']:.2e} (moyen {checks['evaluation']['ecart_moyen']:.2e}) ; extraits d'évaluation "
                      f"{checks['extraits_evaluation']}")

    text = f"""
## Étape 11, tête de l'étape 8 : capacité du classifieur et regroupement dans le temps

- {arguments.network_label}, couche 8, 64 600 échantillons. Entraînement : extraits de l8_asv et l8_scl025
  (ASVspoof train ; plus 0,25 % de SpoofCeleb, cinq tirages, probabilités moyennées).
- Têtes : `<ensemble>` tête de l'étape 8 refaite (moyenne dans le temps, régression logistique C = 1) ;
  `_c` même régression, C choisi ; `_mlp_s<graine>` une couche cachée
  {f"de {network['unites_cachees']} unités (ReLU, Adam, taux {network['taux_apprentissage']:g}, lots de {network['lot']}, au plus {network['epoques_max']} époques, patience {network['patience']})" if network else "(test A non lancé)"} ;
  `l8max_` maximum dans le temps (1 024 nombres) ; `l8ms_` moyenne et écart-type dans le temps (2 048 nombres), régression de l'étape 8.
- Réglages (C, alpha, nombre d'époques) choisis par la perte logistique à classes équilibrées sur des locuteurs de l'entraînement mis de côté
  ({f"{100 * capacity_description['locuteurs_mis_de_cote']['part']:.0f} % des locuteurs de chaque corpus" if capacity_description else "—"}),
  aucun corpus d'évaluation. Têtes finales réentraînées sur tous leurs extraits.
- Scores de l'étape 8 ({MODEL_PREFIX}{arguments.step8_prefix}l8_*) contre têtes de référence refaites : {check_text}.
- l8_mean recalculé contre l8 en cache : {mean_check}.
- ML-ITW : partie diagnostic seulement. Extraits : {sizes}{f" ; {dropped} extraits écartés faute de score" if dropped else ""}.
- IC 95 % par bootstrap sur les locuteurs ({arguments.n_boot} tirages, graine {arguments.seed}), les mêmes tirages pour
  toutes les têtes : les différences sont appariées.

### Réglage sur les locuteurs mis de côté (moyenne sur les tirages)

| Ensemble | Entraînement | Validation | dont vrais | Locuteurs de validation |
|---|---|---|---|---|
{chr(10).join(split_lines) or '| — | — | — | — | — |'}

| Tête | Valeur retenue | Par valeur (C ou alpha) : perte logistique équilibrée / EER (%) de validation, moyennes |
|---|---|---|
{chr(10).join(tuning_lines) or '| — | — | — |'}

### EER (%)

{chr(10).join(eer_lines)}

### Différences appariées avec la tête de l'étape 8 du même ensemble (points d'EER, négatif = EER plus bas)

{chr(10).join(difference_lines)}

### Réseau, moyenne [min ; max] sur les graines

| Têtes | {' | '.join(titles[group] for group in groups)} |
{rule}
{chr(10).join(spread_lines) or '| — |'}
"""
    common.write_summary_fragment(arguments, SUMMARY_FRAGMENT, text)
    print(text)
    print("Écrit :", output_directory)



# ================================================================ main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def add_training_options(command_parser: argparse.ArgumentParser) -> None:
        command_parser.add_argument("--corpus-out", required=True, help="dossier analyse_corpus (cache et échantillons de l'étape 4)")
        command_parser.add_argument("--samples", default=None, help="défaut : <corpus-out>/resultats/E2_echantillons")
        command_parser.add_argument("--buckets", type=int, default=2, help="seaux de SpoofCeleb, comme speaker_dose_probes.py")
        command_parser.add_argument("--sets", default=",".join(SET_NAMES), help="ensembles d'entraînement (asv, scl025)")

    def add_list_name(command_parser: argparse.ArgumentParser) -> None:
        command_parser.add_argument("--list-name", default="evaluation", help="liste d'évaluation (evaluation = ML-ITW diagnostic)")

    capacity_parser = common.add_common_arguments(commands.add_parser("capacity"))
    add_training_options(capacity_parser)
    add_list_name(capacity_parser)
    capacity_parser.add_argument("--held-out-share", type=float, default=0.2, help="part des locuteurs de chaque corpus mise de côté")
    capacity_parser.add_argument("--hidden", type=int, default=256)
    capacity_parser.add_argument("--alphas", default="1e-4,1e-3,1e-2,1e-1,1", help="régularisation L2 du réseau, grille")
    capacity_parser.add_argument("--c-values", default="1e-4,1e-3,1e-2,1e-1,1,10", help="C de la régression logistique, grille")
    capacity_parser.add_argument("--network-seeds", default="0,1,2,3,4")
    capacity_parser.add_argument("--learning-rate", type=float, default=1e-3)
    capacity_parser.add_argument("--batch-size", type=int, default=256)
    capacity_parser.add_argument("--max-epochs", type=int, default=100)
    capacity_parser.add_argument("--patience", type=int, default=10)
    capacity_parser.add_argument("--jobs", type=int, default=1)
    capacity_parser.add_argument("--embedding-cache", default=None,
                                 help=f"cache des extraits d'entraînement (défaut : <corpus-out>/cache/{EMBEDDING_CACHE}) ; "
                                      "ex. etape9/sondes_coupe8/cache/embeddings_coupe8_C2")

    train_parser = common.add_common_arguments(commands.add_parser("extract-train-pooling"), with_model_options=True)
    add_training_options(train_parser)
    train_parser.add_argument("--la-root", required=True, help="dossier LA (ASVspoof2019_LA_train/flac)")
    train_parser.add_argument("--spoofceleb-list", required=True, help="liste d'un run de l'étape 7 (listes/C2.csv)")
    train_parser.add_argument("--spoofceleb-root", required=True)
    train_parser.add_argument("--save-every", type=int, default=400)

    eval_parser = common.add_common_arguments(commands.add_parser("extract-eval-pooling"), with_model_options=True)
    eval_parser.add_argument("--list", required=True, help="evaluation.parquet (jamais evaluation_finale)")
    eval_parser.add_argument("--spoofceleb-list", help="evaluation_spoofceleb.csv (build_spoofceleb_protocol.py)")
    eval_parser.add_argument("--la-root", default="data/LA")
    eval_parser.add_argument("--itw-root", default="data/release_in_the_wild")
    eval_parser.add_argument("--spoofceleb-root", default="data/spoofceleb")
    eval_parser.add_argument("--save-every", type=int, default=2000)

    pooling_parser = common.add_common_arguments(commands.add_parser("pooling"))
    add_training_options(pooling_parser)
    add_list_name(pooling_parser)

    report_parser = common.add_common_arguments(commands.add_parser("report"))
    add_list_name(report_parser)
    report_parser.add_argument("--n-boot", type=int, default=1000)
    report_parser.add_argument("--step8-prefix", default="", help="préfixe des têtes de l'étape 8 du même réseau (ex. c8_)")
    report_parser.add_argument("--compare", default="", help="têtes déjà scorées (sans lin_), comparées à chaque tête (ex. l8_coupe8_C2)")
    report_parser.add_argument("--network-label", default="Modèle figé Best_LA_model_for_DF.pth", help="réseau décrit dans le rapport")

    arguments = parser.parse_args()
    common.seed_everything(arguments.seed)
    {"capacity": capacity, "extract-train-pooling": extract_train_pooling, "extract-eval-pooling": extract_eval_pooling,
     "pooling": pooling, "report": report}[arguments.command](arguments)


if __name__ == "__main__":
    main()
