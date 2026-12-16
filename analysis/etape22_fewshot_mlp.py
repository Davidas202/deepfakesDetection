"""Étape 22. Sondes few-shot non linéaires sur la couche 8 figée (ML-ITW diagnostic). (<out>/E22_fewshot_mlp/)

Question. À l'étape 20, une régression logistique sur la couche 8 figée de c8_mlp_temoin, entraînée avec des étiquettes
d'ML-ITW diagnostic, descend à 15,8 % d'EER (tête du modèle : 21,8 %). La tête non linéaire de c8_mlp_temoin n'a été
apprise qu'en labo. Avec les mêmes étiquettes d'ML-ITW, une tête non linéaire fait-elle mieux que la régression
logistique ? Partir de la tête apprise en labo aide-t-il quand on a peu de locuteurs étiquetés ? Analyse diagnostique :
rien ici ne change le modèle final, aucun choix de modèle n'en dépend, la partie finale d'ML-ITW n'est jamais lue.

Têtes comparées, mêmes représentations, mêmes plis, mêmes tirages, seule la tête change.
  L    régression logistique de probes.py (StandardScaler, classes pondérées), refaite dans la même passe. Elle doit
       redonner les EER de l'étape 20 tirage par tirage (contrôle bloquant, --reference-dir).
  M0   même architecture que la tête de c8_mlp_temoin (truncated_model.CommitteeHead : 25 MLP de 256 unités ReLU côte
       à côte, logit de la moyenne de leurs probabilités, sans dropout), initialisation aléatoire (celle de PyTorch
       pour un Linear, membre par membre ; graine par tirage). Entrée : la couche 8 standardisée par un StandardScaler
       ajusté sur les extraits d'entraînement du tirage, comme probes.py.
  M1   la tête de c8_mlp_temoin elle-même (poids de retenu.pth, appris en labo), puis ajustée sur ML-ITW. Entrée : la
       couche 8 brute, parce que la normalisation de labo est repliée dans sa première couche. M1 − M0 confond donc
       l'initialisation et la normalisation de l'entrée.
Représentations : couche 8 de c8_mlp_temoin (principale, L, M0, M1), couche 8 du réseau de Tak (secondaire, L et M0).

Plis et tirages (repris de etape20_adaptation.fewshot sans changement). 5 plis externes groupés par locuteur
(probes.speaker_folds, graine 7030). Dans la partie entraînement de chaque pli, k locuteurs par classe
(etape20_adaptation.draw_rows, générateur np.random.default_rng([graine, pli, k, tirage])), --draws tirages par k, et
« tous » (toute la partie entraînement, un tirage). Les scores hors pli des 5 plis d'un tirage sont mis ensemble : un
EER par tirage sur les 17 050 extraits.

Recette d'entraînement fixée d'avance (aucun réglage sur ML-ITW, pas d'ensemble de validation cible).
  Entropie croisée binaire sur le logit de bona fide, pondérée par classe (n / (2 n_classe), comme class_weight
  "balanced"). Adam, taux 1e-3 (M0) et 1e-4 (M1), weight decay 1e-4 (L2 d'Adam : il tire les poids vers 0, y compris
  ceux de labo de M1). Lots de --batch-size (64), --epochs passes (50) pour tous les k, pas d'arrêt précoce. Le nombre
  de mises à jour croît donc avec k. Graine par (tirage, pli, tête, réglage), sauvegardée.
  Sensibilité, rapportée mais jamais utilisée pour choisir : point « tous », M0 et M1 sur la représentation
  principale, avec la moitié et le double des passes, et avec un weight decay de 1e-3.

Mesures. EER par tirage, médiane, plus bas et plus haut des tirages, part des tirages sous l'EER de la tête du modèle.
« tous » : EER avec IC 95 % par bootstrap sur les locuteurs (--n-boot tirages, graine 7030, les mêmes pour toutes les
têtes, donc différences appariées), M0 − L, M1 − L, M1 − M0, chaque tête − tête du modèle, et EER par plateforme.

Règles fixées avant les résultats (représentation principale).
  - Tête non linéaire contre régression logistique, au point « tous » : M0 − L (ou M1 − L) « fait mieux » si la
    différence est sous −--seed-gap (1,4 point) et si son IC est entièrement sous 0, « fait pire » si au-dessus de
    +1,4 point avec un IC entièrement au-dessus de 0, « indéterminé » sinon.
  - Partir de la tête de labo « aide à peu de locuteurs » si, à k = 1, 2 ou 4, la médiane des différences appariées
    M1 − M0 (tirage par tirage) est sous −1,4 point et si au moins --few-shot-min-draws (8) des tirages appariés ont
    une différence sous −1,4 point.

Commande
  fewshot  (GPU conseillé) L sur CPU d'abord, puis le contrôle contre l'étape 20, puis M0 et M1. Chaque tirage
           terminé est écrit dans E22_fewshot_mlp/scores/ : un run coupé reprend où il était.
           Sorties : E22_fewshot_mlp/fewshot_mlp_*.csv, fewshot_mlp_tirages_uids.parquet, fewshot_mlp_courbe.png,
           fewshot_mlp_config.json, resume/220_fewshot_mlp.md.

Exemple (Colab, voir outputs/colab/etape22_fewshot_mlp_colab.ipynb) :
  python analysis/etape22_fewshot_mlp.py fewshot --out <drive>/etape22 --clips <...>/extraits.parquet \\
      --platforms <drive>/mlitw_plateformes.csv \\
      --representation c8_mlp_temoin=<drive>/etape19/B/plongements/c8_mlp_temoin \\
      --representation tak=<drive>/etape16/plongements/diagnostic \\
      --run-weights <drive>/etape14/runs/c8_mlp_temoin/retenu.pth \\
      --model-scores c8_mlp_temoin=<drive>/etape14/evaluation/E7_finetuning/scores/evaluation/c8_mlp_temoin \\
      --reference-dir <drive>/etape20/E20_adaptation --device cuda --jobs 2
"""
from __future__ import annotations

import argparse
import copy
import os
import time
import warnings
from pathlib import Path

# Must be set before CUDA starts, for deterministic cuBLAS (torch.use_deterministic_algorithms)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd

import common
import finetune_eval
from etape20_adaptation import (ALL, draw_rows, fit_and_score, load_head, model_scores_frame, parse_named, percent,
                                platform_table, representation_features, speaker_counts, with_interval)

warnings.filterwarnings("ignore", category=UserWarning)

OUTPUT_DIRECTORY = "E22_fewshot_mlp"
SCORES_DIRECTORY = "scores"
HEADS = ["L", "M0", "M1"]
HEAD_TITLE = {"L": "L (régression logistique)", "M0": "M0 (comité, aléatoire)", "M1": "M1 (comité, labo puis ML-ITW)"}
HEAD_CODE = {"L": 0, "M0": 1, "M1": 2}
LEARNING_RATE = {"M0": 1e-3, "M1": 1e-4}
BASE = "base"



# ================================================================ settings


def training_settings(arguments: argparse.Namespace) -> dict[str, dict]:
    epochs, decay = arguments.epochs, arguments.weight_decay
    return {
        BASE: {"epochs": epochs, "weight_decay": decay, "code": 0, "titre": f"{epochs} passes, weight decay {decay:g}"},
        "passes_moitie": {"epochs": max(1, epochs // 2), "weight_decay": decay, "code": 1,
                          "titre": f"{max(1, epochs // 2)} passes, weight decay {decay:g}"},
        "passes_double": {"epochs": 2 * epochs, "weight_decay": decay, "code": 2,
                          "titre": f"{2 * epochs} passes, weight decay {decay:g}"},
        "decay_1e-3": {"epochs": epochs, "weight_decay": arguments.sensitivity_weight_decay, "code": 3,
                       "titre": f"{epochs} passes, weight decay {arguments.sensitivity_weight_decay:g}"},
    }


# Seed of one training run: (draw, fold, head, setting) fixed, independent of the order of the runs
def training_seed(seed: int, fold: int, k: int | None, draw: int, head: str, setting_code: int) -> int:
    state = np.random.SeedSequence([seed, fold, k or 0, draw, HEAD_CODE[head], setting_code]).generate_state(1)[0]
    return int(state) % (2**31 - 1)


def k_label(k: int | None) -> str:
    return ALL if k is None else str(k)


def column_name(head: str, representation: str, setting: str = BASE) -> str:
    return f"{head}|{representation}" + ("" if setting == BASE else f"|{setting}")



# ================================================================ committee heads (torch)


def committee_shape(run_weights: str) -> tuple[dict, int, int]:
    head = load_head(run_weights)
    if not hasattr(head, "members"):
        raise SystemExit(f"{run_weights} : la tête n'est pas un comité de MLP (CommitteeHead)")
    return {key: value.detach().clone() for key, value in head.state_dict().items()}, head.members, head.hidden


# M0: the committee with PyTorch's default initialisation of a Linear, member by member (the first layer is one
# Linear(1024, members x hidden), whose bound 1/sqrt(1024) is that of each member's Linear(1024, hidden); the second
# layer of each member as a Linear(hidden, 1))
def random_committee(input_size: int, members: int, hidden: int, seed: int):
    import torch
    import truncated_model

    torch.manual_seed(seed)
    head = truncated_model.CommitteeHead(input_size, members, hidden)
    bound = 1.0 / np.sqrt(hidden)
    with torch.no_grad():
        head.second_weight.uniform_(-bound, bound)
        head.second_bias.uniform_(-bound, bound)
    return head


def laboratory_committee(state: dict, members: int, hidden: int, input_size: int):
    import truncated_model

    head = truncated_model.CommitteeHead(input_size, members, hidden)
    head.load_state_dict(copy.deepcopy(state))
    return head


# Class-weighted binary cross-entropy on the bona fide logit, Adam, fixed number of passes, no early stopping
def train_head(head, features: np.ndarray, labels: np.ndarray, learning_rate: float, weight_decay: float, epochs: int,
               batch_size: int, seed: int, device: str):
    import torch

    head = head.to(device).train()
    inputs = torch.as_tensor(np.ascontiguousarray(features, dtype=np.float32), device=device)
    targets = torch.as_tensor(labels.astype(np.float32), device=device)
    counts = np.bincount(labels.astype(int), minlength=2).astype(float)
    class_weights = len(labels) / (2.0 * np.maximum(counts, 1.0))
    weights = torch.as_tensor(class_weights[labels.astype(int)].astype(np.float32), device=device)
    optimizer = torch.optim.Adam(head.parameters(), lr=learning_rate, weight_decay=weight_decay)
    generator = torch.Generator().manual_seed(seed)
    updates = 0
    for _ in range(epochs):
        order = torch.randperm(len(labels), generator=generator).to(device)
        for start in range(0, len(labels), batch_size):
            rows = order[start:start + batch_size]
            logits = head(inputs[rows]).squeeze(1)
            loss = (weights[rows] * torch.nn.functional.binary_cross_entropy_with_logits(
                logits, targets[rows], reduction="none")).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            updates += 1
    return head.eval(), updates


def head_logits(head, features: np.ndarray, device: str, batch: int = 4096) -> np.ndarray:
    import torch

    with torch.no_grad():
        return np.concatenate([head(torch.as_tensor(np.ascontiguousarray(features[start:start + batch], dtype=np.float32),
                                                    device=device)).double().cpu().numpy().ravel()
                               for start in range(0, len(features), batch)])



# ================================================================ score cache (resume after a cut)


def score_path(directory: Path, head: str, representation: str, setting: str, k: int | None, draw: int) -> Path:
    return directory / f"{head}__{representation}__{setting}__k{k_label(k)}__t{draw}.npy"


def read_score(path: Path, size: int) -> np.ndarray | None:
    if not path.exists():
        return None
    values = np.load(path)
    if values.shape != (size,) or not np.isfinite(values).all():
        raise SystemExit(f"{path} : scores incomplets ou d'une autre taille ({values.shape}, attendu {size}) ; "
                         "à effacer si la liste d'extraits a changé")
    return values


def write_score(path: Path, values: np.ndarray) -> None:
    temporary = path.with_suffix(".tmp.npy")
    np.save(temporary, values)
    os.replace(temporary, path)



# ================================================================ fewshot


def draw_plan(frame: pd.DataFrame, labels: np.ndarray, speakers: np.ndarray, folds, counts: list[int | None],
              draws: int, seed: int) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    rows_of, records, uid_records = {}, [], []
    for k in counts:
        for draw in range(1 if k is None else draws):
            for fold, (train, test) in enumerate(folds):
                generator = np.random.default_rng([seed, fold, k or 0, draw])
                rows = draw_rows(train, labels, speakers, k, generator)
                if len(np.unique(labels[rows])) < 2:
                    raise SystemExit(f"k={k}, pli {fold} : une seule classe à l'entraînement")
                rows_of[(k, draw, fold)] = (rows, test)
                records.append({"k": k_label(k), "tirage": draw, "pli": fold,
                                "vrais": int((labels[rows] == 1).sum()), "faux": int((labels[rows] == 0).sum()),
                                "locuteurs_vrais": len(np.unique(speakers[rows][labels[rows] == 1])),
                                "locuteurs_faux": len(np.unique(speakers[rows][labels[rows] == 0]))})
                uid_records.append(pd.DataFrame({"k": k_label(k), "tirage": draw, "pli": fold,
                                                 "uid": frame.uid.to_numpy()[rows]}))
    return rows_of, pd.DataFrame(records), pd.concat(uid_records, ignore_index=True)


def logistic_scores(features_of: dict[str, np.ndarray], labels: np.ndarray, rows_of: dict, counts, draws: int,
                    score_directory: Path, size: int, jobs: int, timer) -> dict[tuple, np.ndarray]:
    scores, tasks, keys = {}, [], []
    for name, features in features_of.items():
        for k in counts:
            for draw in range(1 if k is None else draws):
                path = score_path(score_directory, "L", name, BASE, k, draw)
                cached = read_score(path, size)
                if cached is not None:
                    scores[("L", name, BASE, k, draw)] = cached
                    continue
                for fold in range(len({key[2] for key in rows_of})):
                    rows, test = rows_of[(k, draw, fold)]
                    tasks.append((features, labels, rows, test))
                    keys.append((name, k, draw, fold, test))
    if tasks:
        print(f"L : {len(tasks)} sondes à entraîner (CPU, {jobs} processus) | {timer}", flush=True)
        results = common.parallel_map(fit_and_score, tasks, jobs)
        partial: dict[tuple, np.ndarray] = {}
        for (name, k, draw, fold, test), probability in zip(keys, results):
            partial.setdefault((name, k, draw), np.full(size, np.nan))[test] = probability
        for (name, k, draw), values in partial.items():
            if np.isnan(values).any():
                raise SystemExit(f"L, {name}, k={k}, tirage {draw} : scores manquants")
            write_score(score_path(score_directory, "L", name, BASE, k, draw), values)
            scores[("L", name, BASE, k, draw)] = values
    print(f"L faite | {timer}", flush=True)
    return scores


# The paired check against step 20: same training counts in every (k, draw, fold), same EER for every draw of L
def check_reference(per_draw: pd.DataFrame, draw_table: pd.DataFrame, reference_directory: str,
                    representations: list[str], tolerance: float, output_directory: Path) -> None:
    directory = Path(reference_directory)
    reference_draws = pd.read_csv(directory / "fewshot_tirages.csv", dtype={"k": str})
    reference_training = pd.read_csv(directory / "fewshot_entrainement.csv", dtype={"k": str})
    rows, problems = [], []
    for name in representations:
        ours = per_draw[(per_draw.tete == "L") & (per_draw.representation == name) & (per_draw.reglage == BASE)]
        theirs = reference_draws[reference_draws.representation == name]
        if theirs.empty:
            problems.append(f"{name} absente de {directory / 'fewshot_tirages.csv'}")
            continue
        merged = ours.merge(theirs[["k", "tirage", "eer"]], on=["k", "tirage"], how="outer", suffixes=("", "_etape20"),
                            indicator=True)
        missing = merged[merged._merge != "both"]
        if len(missing):
            problems.append(f"{name} : {len(missing)} tirages présents d'un seul côté (par exemple k={missing.k.iloc[0]}, "
                            f"tirage {missing.tirage.iloc[0]})")
        both = merged[merged._merge == "both"]
        gap = (both.eer - both.eer_etape20).abs()
        rows.append({"representation": name, "tirages": len(both), "ecart_eer_max": float(gap.max()) if len(gap) else np.nan})
        if len(gap) and gap.max() > tolerance:
            worst = both.loc[gap.idxmax()]
            problems.append(f"{name} : écart d'EER {gap.max():.2e} > {tolerance:g} (k={worst.k}, tirage {worst.tirage})")
        theirs_training = reference_training[reference_training.representation == name]
        if not theirs_training.empty:
            columns = ["vrais", "faux", "locuteurs_vrais", "locuteurs_faux"]
            merged_training = draw_table.merge(theirs_training[["k", "tirage", "pli", *columns]], on=["k", "tirage", "pli"],
                                               how="outer", suffixes=("", "_etape20"), indicator=True)
            unmatched = merged_training[merged_training._merge != "both"]
            different = merged_training[(merged_training._merge == "both") & np.logical_or.reduce(
                [merged_training[column] != merged_training[f"{column}_etape20"] for column in columns])]
            rows[-1]["plis_comptes_differents"] = len(unmatched) + len(different)
            if len(unmatched) or len(different):
                problems.append(f"{name} : {len(unmatched) + len(different)} (k, tirage, pli) dont les extraits "
                                "d'entraînement diffèrent de l'étape 20")
    common.write_csv(pd.DataFrame(rows), output_directory / "fewshot_mlp_controle_etape20.csv", index=False)
    if problems:
        raise SystemExit("Contrôle contre l'étape 20 raté, rien n'est apparié :\n  - " + "\n  - ".join(problems))
    print("Contrôle contre l'étape 20 : mêmes plis, mêmes tirages, mêmes EER pour L "
          f"(écart maximal {max(row['ecart_eer_max'] for row in rows):.2e})", flush=True)


def committee_scores(heads: list[str], representation: str, features: np.ndarray, labels: np.ndarray, rows_of: dict,
                     counts, draws: int, settings: dict[str, dict], setting_names: list[str], laboratory: tuple,
                     score_directory: Path, size: int, arguments, seed_records: list[dict], timer) -> dict[tuple, np.ndarray]:
    from sklearn.preprocessing import StandardScaler

    state, members, hidden = laboratory
    fold_count = len({key[2] for key in rows_of})
    scores = {}
    for setting in setting_names:
        parameters = settings[setting]
        for head_name in heads:
            for k in counts if setting == BASE else [None]:
                for draw in range(1 if k is None else draws):
                    path = score_path(score_directory, head_name, representation, setting, k, draw)
                    seeds = [training_seed(arguments.seed, fold, k, draw, head_name, parameters["code"])
                             for fold in range(fold_count)]
                    for fold, seed in enumerate(seeds):
                        seed_records.append({"tete": head_name, "representation": representation, "reglage": setting,
                                             "k": k_label(k), "tirage": draw, "pli": fold, "graine": seed})
                    cached = read_score(path, size)
                    if cached is not None:
                        scores[(head_name, representation, setting, k, draw)] = cached
                        continue
                    started = time.time()
                    values, total_updates = np.full(size, np.nan), 0
                    for fold, seed in enumerate(seeds):
                        rows, test = rows_of[(k, draw, fold)]
                        if head_name == "M0":
                            scaler = StandardScaler().fit(features[rows])
                            train_input, test_input = scaler.transform(features[rows]), scaler.transform(features[test])
                            head = random_committee(features.shape[1], members, hidden, seed)
                        else:
                            train_input, test_input = features[rows], features[test]
                            head = laboratory_committee(state, members, hidden, features.shape[1])
                        head, updates = train_head(head, train_input, labels[rows], LEARNING_RATE[head_name],
                                                   parameters["weight_decay"], parameters["epochs"], arguments.batch_size,
                                                   seed, arguments.device)
                        values[test] = head_logits(head, test_input, arguments.device)
                        total_updates += updates
                    if np.isnan(values).any():
                        raise SystemExit(f"{head_name}, {representation}, k={k}, tirage {draw} : scores manquants")
                    write_score(path, values)
                    scores[(head_name, representation, setting, k, draw)] = values
                    print(f"{head_name} {representation} {setting} k={k_label(k)} tirage {draw} : EER "
                          f"{percent(common.compute_eer(labels, values))} %, {total_updates} mises à jour, "
                          f"{time.time() - started:.0f} s | {timer}", flush=True)
    return scores


def head_verdict(delta: float, bounds: tuple[float, float], gap: float) -> str:
    if delta < -gap and bounds[1] < 0:
        return "fait mieux"
    if delta > gap and bounds[0] > 0:
        return "fait pire"
    return "indéterminé"


def fewshot(arguments: argparse.Namespace) -> None:
    import sklearn
    import torch
    from etape19_langue import probe_frame
    from probes import speaker_folds

    timer = common.Timer()
    if arguments.device is None:
        arguments.device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.use_deterministic_algorithms(True, warn_only=True)
    output_directory = common.output_subdirectory(arguments, OUTPUT_DIRECTORY)
    score_directory = output_directory / SCORES_DIRECTORY
    score_directory.mkdir(parents=True, exist_ok=True)

    frame = probe_frame(arguments)
    if arguments.limit:
        kept = frame.groupby("label").speaker.unique().explode().groupby(level=0).head(arguments.limit)
        frame = frame[frame.speaker.isin(set(kept))].reset_index(drop=True)
    labels, speakers = frame.label.to_numpy().astype(int), frame.speaker.astype(str).to_numpy()
    size = len(frame)
    representations = parse_named(arguments.representation, "--representation")
    main_name = next(iter(representations))
    features_of = {name: representation_features(folder, frame.uid.tolist()) for name, folder in representations.items()}
    laboratory = committee_shape(arguments.run_weights)
    print(f"{size} extraits, {frame.speaker.nunique()} locuteurs ; représentations : {', '.join(features_of)} "
          f"(principale : {main_name}) ; tête de labo : {laboratory[1]} MLP de {laboratory[2]} unités ; "
          f"appareil : {arguments.device} | {timer}", flush=True)

    folds = speaker_folds(frame, labels, arguments.seed)
    counts: list[int | None] = speaker_counts(arguments.speakers) + [None]
    rows_of, draw_table, draw_uids = draw_plan(frame, labels, speakers, folds, counts, arguments.draws, arguments.seed)
    common.write_csv(draw_table, output_directory / "fewshot_mlp_entrainement.csv", index=False)
    draw_uids.to_parquet(output_directory / "fewshot_mlp_tirages_uids.parquet", index=False)

    # L first: the paired check against step 20 runs before any GPU time is spent
    scores = logistic_scores(features_of, labels, rows_of, counts, arguments.draws, score_directory, size,
                             arguments.jobs, timer)

    def draw_rows_table(score_map: dict[tuple, np.ndarray]) -> pd.DataFrame:
        return pd.DataFrame([{"tete": head, "representation": name, "reglage": setting, "k": k_label(k), "tirage": draw,
                              "eer": common.compute_eer(labels, values)}
                             for (head, name, setting, k, draw), values in score_map.items()])

    if arguments.limit:
        print("Essai (--limit) : pas de contrôle contre l'étape 20 (autre liste d'extraits)", flush=True)
    elif arguments.reference_dir:
        check_reference(draw_rows_table(scores), draw_table, arguments.reference_dir, list(representations),
                        arguments.reference_tolerance, output_directory)
    else:
        raise SystemExit("--reference-dir (etape20/E20_adaptation) est obligatoire hors essai : sans lui, rien ne "
                         "garantit que les tirages sont ceux de l'étape 20")

    settings = training_settings(arguments)
    sensitivity = [] if arguments.skip_sensitivity else [name for name in settings if name != BASE]
    seed_records: list[dict] = []
    for name, features in features_of.items():
        heads = ["M0", "M1"] if name == main_name else ["M0"]
        scores.update(committee_scores(heads, name, features, labels, rows_of, counts, arguments.draws, settings, [BASE],
                                       laboratory, score_directory, size, arguments, seed_records, timer))
    if sensitivity:
        scores.update(committee_scores(["M0", "M1"], main_name, features_of[main_name], labels, rows_of, counts,
                                       arguments.draws, settings, sensitivity, laboratory, score_directory, size,
                                       arguments, seed_records, timer))
    common.write_csv(pd.DataFrame(seed_records).drop_duplicates(), output_directory / "fewshot_mlp_graines.csv", index=False)
    print(f"Têtes faites | {timer}", flush=True)

    # ---------------------------------------------------------------- tables
    per_draw = draw_rows_table(scores)
    model_scores = parse_named(arguments.model_scores, "--model-scores")
    reference = next(iter(model_scores), None)
    model_frame = model_scores_frame(frame, model_scores)

    all_columns = {}
    for (head, name, setting, k, draw), values in scores.items():
        if k is None:
            all_columns[column_name(head, name, setting)] = values
    wide = pd.concat([frame, model_frame, pd.DataFrame(all_columns, index=frame.index)], axis=1)
    point, bootstrap = finetune_eval.eer_draws(wide, list(model_scores) + list(all_columns), arguments.n_boot, arguments.seed)

    base_draws = per_draw[per_draw.reglage == BASE]
    counts_mean = draw_table.groupby(["k", "tirage"]).agg(vrais=("vrais", "mean"), faux=("faux", "mean")).reset_index()
    counts_mean = counts_mean.groupby("k").agg(vrais=("vrais", "mean"), faux=("faux", "mean"))
    curve = (base_draws.groupby(["tete", "representation", "k"], sort=False)
             .agg(tirages=("eer", "size"), eer_mediane=("eer", "median"), eer_min=("eer", "min"), eer_max=("eer", "max"))
             .reset_index())
    curve = curve.join(counts_mean, on="k")
    if reference:
        curve[f"part_tirages_sous_{reference}"] = [
            float((base_draws[(base_draws.tete == row.tete) & (base_draws.representation == row.representation)
                              & (base_draws.k == row.k)].eer < point[reference]).mean()) for row in curve.itertuples()]

    def difference_row(first: str, second: str, label: str, verdict: bool) -> dict:
        delta = point[first] - point[second]
        bounds = finetune_eval.interval(bootstrap[first] - bootstrap[second])
        return {"comparaison": label, "difference": delta, "ic_bas": bounds[0], "ic_haut": bounds[1],
                "verdict": head_verdict(delta, bounds, arguments.seed_gap) if verdict else "sans verdict"}

    everything = []
    for name in representations:
        for head in (["L", "M0", "M1"] if name == main_name else ["L", "M0"]):
            column = column_name(head, name)
            everything.append({"tete": head, "representation": name, "eer": point[column],
                               **dict(zip(("eer_ic_bas", "eer_ic_haut"), finetune_eval.interval(bootstrap[column])))})
    if reference:
        everything.append({"tete": f"tête de {reference}", "representation": "—", "eer": point[reference],
                           **dict(zip(("eer_ic_bas", "eer_ic_haut"), finetune_eval.interval(bootstrap[reference])))})
    everything = pd.DataFrame(everything)

    differences = [difference_row(column_name("M0", main_name), column_name("L", main_name), f"M0 − L ({main_name})", True),
                   difference_row(column_name("M1", main_name), column_name("L", main_name), f"M1 − L ({main_name})", True),
                   difference_row(column_name("M1", main_name), column_name("M0", main_name), f"M1 − M0 ({main_name})", False)]
    for name in representations:
        if name != main_name:
            differences.append(difference_row(column_name("M0", name), column_name("L", name), f"M0 − L ({name})", False))
    if reference:
        for name in representations:
            for head in (["L", "M0", "M1"] if name == main_name else ["L", "M0"]):
                differences.append(difference_row(column_name(head, name), reference,
                                                  f"{head} ({name}) − tête de {reference}", False))
    differences = pd.DataFrame(differences)

    # Rule 2: few speakers, paired draw by draw
    few_rows = []
    for k in [k for k in counts if k is not None and k <= 4]:
        first = base_draws[(base_draws.tete == "M1") & (base_draws.representation == main_name) & (base_draws.k == str(k))]
        second = base_draws[(base_draws.tete == "M0") & (base_draws.representation == main_name) & (base_draws.k == str(k))]
        paired = first.set_index("tirage").eer - second.set_index("tirage").eer
        paired = paired.dropna()
        below = int((paired < -arguments.seed_gap).sum())
        few_rows.append({"k": k, "tirages_apparies": len(paired), "mediane_m1_moins_m0": float(paired.median()),
                         "min": float(paired.min()), "max": float(paired.max()), "tirages_sous_seuil": below,
                         "critere": bool(paired.median() < -arguments.seed_gap and below >= arguments.few_shot_min_draws)})
    few_shot = pd.DataFrame(few_rows)
    few_shot_verdict = "aide à peu de locuteurs" if len(few_shot) and few_shot.critere.any() else "n'aide pas au-delà du bruit"

    platform_columns = [column_name(head, name) for name in representations
                        for head in (["L", "M0", "M1"] if name == main_name else ["L", "M0"])] + list(model_scores)
    platforms = platform_table(wide, platform_columns, arguments.min_per_class)

    sensitivity_rows = []
    for setting in [BASE, *sensitivity]:
        for head in ("M0", "M1"):
            column = column_name(head, main_name, setting)
            if column not in point:
                continue
            delta = point[column] - point[column_name("L", main_name)]
            bounds = finetune_eval.interval(bootstrap[column] - bootstrap[column_name("L", main_name)])
            sensitivity_rows.append({"reglage": setting, "description": settings[setting]["titre"], "tete": head,
                                     "eer": point[column], **dict(zip(("eer_ic_bas", "eer_ic_haut"),
                                                                      finetune_eval.interval(bootstrap[column]))),
                                     "difference_avec_L": delta, "difference_ic_bas": bounds[0],
                                     "difference_ic_haut": bounds[1],
                                     "verdict": head_verdict(delta, bounds, arguments.seed_gap)})
    sensitivity_table = pd.DataFrame(sensitivity_rows)

    for table_name, table in (("fewshot_mlp_tirages", per_draw), ("fewshot_mlp_courbe", curve),
                              ("fewshot_mlp_tous", everything), ("fewshot_mlp_differences", differences),
                              ("fewshot_mlp_peu_de_locuteurs", few_shot), ("fewshot_mlp_plateformes", platforms),
                              ("fewshot_mlp_sensibilite", sensitivity_table)):
        common.write_csv(table, output_directory / f"{table_name}.csv", index=False)
    common.save_json({"tetes": {"L": "probes.make_probe (StandardScaler, LogisticRegression C=1, classes pondérées)",
                                "M0": "CommitteeHead aléatoire, entrée standardisée sur le tirage",
                                "M1": "CommitteeHead de c8_mlp_temoin (retenu.pth), entrée brute"},
                      "comite": {"membres": laboratory[1], "unites_cachees": laboratory[2], "dropout": 0},
                      "taux": LEARNING_RATE, "lot": arguments.batch_size, "reglages": settings,
                      "perte": "entropie croisée binaire sur le logit de bona fide, poids n / (2 n_classe)",
                      "optimiseur": "Adam (weight decay = L2 couplée)", "arret_precoce": False,
                      "graine": arguments.seed, "tirages": arguments.draws, "k": arguments.speakers,
                      "n_boot": arguments.n_boot, "seuil": arguments.seed_gap,
                      "appareil": arguments.device, "torch": torch.__version__, "sklearn": sklearn.__version__,
                      "numpy": np.__version__, "run_weights": arguments.run_weights,
                      "representations": representations}, output_directory / "fewshot_mlp_config.json")
    plot_curve(curve, point, reference, list(representations), main_name, output_directory / "fewshot_mlp_courbe.png")
    write_summary(arguments, frame, folds, curve, everything, differences, few_shot, few_shot_verdict, platforms,
                  platform_columns, sensitivity_table, point, reference, list(representations), main_name, laboratory,
                  settings)
    print("Écrit :", output_directory, "|", timer)



# ================================================================ figure and report


def plot_curve(curve: pd.DataFrame, point: pd.Series, reference: str | None, representations: list[str], main_name: str,
               path: Path) -> None:
    pyplot = common.setup_matplotlib()
    figure, axis = pyplot.subplots(figsize=(6.8, 4.2))
    styles = {"L": ("o", "-"), "M0": ("s", "-"), "M1": ("^", "-")}
    position = 0
    for name in representations:
        for head in (["L", "M0", "M1"] if name == main_name else ["L", "M0"]):
            rows = curve[(curve.tete == head) & (curve.representation == name) & (curve.k != ALL)].copy()
            if rows.empty:
                continue
            rows["k"] = rows.k.astype(int)
            rows = rows.sort_values("k")
            color = common.CATEGORICAL_COLORS[position % len(common.CATEGORICAL_COLORS)]
            position += 1
            marker, line = styles[head]
            dashed = "--" if name != main_name else line
            axis.plot(rows.k, 100 * rows.eer_mediane, marker=marker, markersize=4, color=color, linestyle=dashed,
                      label=f"{head} sur {name} (médiane)")
            axis.fill_between(rows.k, 100 * rows.eer_min, 100 * rows.eer_max, color=color, alpha=0.12, linewidth=0)
            everything = curve[(curve.tete == head) & (curve.representation == name) & (curve.k == ALL)]
            if len(everything):
                axis.scatter([rows.k.max() * 2], [100 * everything.eer_mediane.iloc[0]], color=color, marker="D", s=22)
    if reference:
        axis.axhline(100 * point[reference], color=common.OTHER_COLOR, linestyle=":", linewidth=1,
                     label=f"tête de {reference}")
    axis.set_xscale("log", base=2)
    ticks = sorted({int(k) for k in curve.k if k != ALL})
    if ticks:
        axis.set_xticks(ticks + [ticks[-1] * 2], [str(k) for k in ticks] + [ALL])
        axis.minorticks_off()
    axis.set_xlabel("locuteurs étiquetés d'ML-ITW par classe (losange : toute la partie entraînement)")
    axis.set_ylabel("EER % sur ML-ITW diagnostic")
    axis.set_title("Étape 22, courbe few-shot par tête (min–max des tirages en bande)")
    axis.legend(fontsize=7, loc="upper right", framealpha=0.9)
    figure.tight_layout()
    figure.savefig(path)
    pyplot.close(figure)


def write_summary(arguments, frame, folds, curve, everything, differences, few_shot, few_shot_verdict, platforms,
                  platform_columns, sensitivity_table, point, reference, representations, main_name, laboratory,
                  settings) -> None:
    counts = frame.groupby("label").agg(extraits=("uid", "size"), locuteurs=("speaker", "nunique"))
    base = settings[BASE]
    lines = ["## Étape 22 : sondes few-shot non linéaires sur la couche 8 figée (ML-ITW diagnostic)", "",
             f"- {len(frame)} extraits : {int(counts.loc[1, 'extraits'])} vrais ({int(counts.loc[1, 'locuteurs'])} locuteurs), "
             f"{int(counts.loc[0, 'extraits'])} faux ({int(counts.loc[0, 'locuteurs'])} locuteurs). Mêmes {len(folds)} plis "
             f"et mêmes tirages que l'étape 20 (graine {arguments.seed}, {arguments.draws} tirages par k). Partie finale "
             "d'ML-ITW non lue. Analyse diagnostique, aucun choix de modèle n'en dépend.",
             "- L : régression logistique de probes.py, refaite. "
             + ("Elle redonne les EER de l'étape 20 tirage par tirage (fewshot_mlp_controle_etape20.csv)."
                if not arguments.limit else "Essai : pas de contrôle contre l'étape 20."),
             f"- M0 : comité de {laboratory[1]} MLP de {laboratory[2]} unités (architecture de la tête de c8_mlp_temoin, "
             "sans dropout), initialisation aléatoire, entrée standardisée sur les extraits d'entraînement du tirage.",
             "- M1 : la tête de c8_mlp_temoin (poids appris en labo), ajustée sur ML-ITW, entrée brute (sa normalisation de "
             "labo est dans sa première couche). M1 − M0 confond l'initialisation et la normalisation de l'entrée.",
             f"- Entraînement fixé d'avance : entropie croisée pondérée par classe, Adam (M0 {LEARNING_RATE['M0']:g}, "
             f"M1 {LEARNING_RATE['M1']:g}), weight decay {base['weight_decay']:g} (vers 0), lots de {arguments.batch_size}, "
             f"{base['epochs']} passes pour tous les k, pas d'arrêt précoce. Le nombre de mises à jour croît avec k.", ""]
    if reference:
        lines.append(f"- Tête de {reference} sur les mêmes extraits : EER {percent(point[reference])} %.")
        lines.append("")

    heads_of = {name: (["L", "M0", "M1"] if name == main_name else ["L", "M0"]) for name in representations}
    ks = [k for k in dict.fromkeys(curve.k) if k != ALL] + [ALL]
    for name in representations:
        heads = heads_of[name]
        lines += [f"EER % par nombre de locuteurs par classe, couche 8 de {name} : médiane des tirages (plus bas – plus haut)",
                  "", "| k | " + " | ".join(heads) + " | Vrais / faux à l'entraînement (moyenne) |",
                  "|---|" + "---|" * len(heads) + "---|"]
        for k in ks:
            cells, size = [], "—"
            for head in heads:
                row = curve[(curve.tete == head) & (curve.representation == name) & (curve.k == k)]
                cells.append("—" if row.empty else f"{percent(row.eer_mediane.iloc[0])} ({percent(row.eer_min.iloc[0])}–"
                                                     f"{percent(row.eer_max.iloc[0])})")
                if not row.empty:
                    size = f"{row.vrais.iloc[0]:.0f} / {row.faux.iloc[0]:.0f}"
            lines.append(f"| {k} | " + " | ".join(cells) + f" | {size} |")
        lines.append("")
    if reference:
        share = f"part_tirages_sous_{reference}"
        columns = [(head, name) for name in representations for head in heads_of[name]]
        lines += [f"Part des tirages sous l'EER de la tête de {reference} ({percent(point[reference])} %), en %", "",
                  "| k | " + " | ".join(f"{head} {name}" for head, name in columns) + " |", "|---|" + "---|" * len(columns)]
        for k in ks:
            cells = []
            for head, name in columns:
                row = curve[(curve.tete == head) & (curve.representation == name) & (curve.k == k)]
                cells.append("—" if row.empty else f"{100 * row[share].iloc[0]:.0f}")
            lines.append(f"| {k} | " + " | ".join(cells) + " |")
        lines.append("")

    lines += [f"« tous », EER % [IC 95 %, bootstrap locuteurs, {arguments.n_boot} tirages, les mêmes pour toutes les têtes]",
              "", "| Tête | Représentation | EER |", "|---|---|---|"]
    lines += [f"| {row.tete} | {row.representation} | {with_interval(row.eer, (row.eer_ic_bas, row.eer_ic_haut))} |"
              for row in everything.itertuples()]
    lines += ["", f"« tous », différences appariées, points [IC 95 %]. Règle fixée avant les résultats ({main_name}) : fait "
              f"mieux si sous −{100 * arguments.seed_gap:g} point avec un IC entièrement sous 0, fait pire si au-dessus de "
              f"+{100 * arguments.seed_gap:g} point avec un IC entièrement au-dessus de 0, indéterminé sinon.", "",
              "| Comparaison | Différence | Verdict |", "|---|---|---|"]
    lines += [f"| {row.comparaison} | {with_interval(row.difference, (row.ic_bas, row.ic_haut), sign=True)} | {row.verdict} |"
              for row in differences.itertuples()]
    lines += ["", f"Peu de locuteurs, {main_name} : M1 − M0 tirage par tirage (points). Règle fixée avant les résultats : "
              f"aide si, à k = 1, 2 ou 4, la médiane des différences appariées est sous −{100 * arguments.seed_gap:g} point "
              f"et si au moins {arguments.few_shot_min_draws} tirages sur {arguments.draws} sont sous "
              f"−{100 * arguments.seed_gap:g} point.", "",
              "| k | Tirages appariés | Médiane | Plus bas – plus haut | Tirages sous le seuil | Critère rempli |",
              "|---|---|---|---|---|---|"]
    for row in few_shot.itertuples():
        lines.append(f"| {row.k} | {row.tirages_apparies} | {100 * row.mediane_m1_moins_m0:+.1f} | "
                     f"{100 * row.min:+.1f} – {100 * row.max:+.1f} | {row.tirages_sous_seuil} | "
                     f"{'oui' if row.critere else 'non'} |")
    lines += ["", f"**Verdict, partir de la tête de labo** : {few_shot_verdict}.", ""]

    if not platforms.empty:
        lines += [f"« tous », EER % par plateforme (au moins {arguments.min_per_class} extraits par classe)", "",
                  "| Plateforme | Vrais / faux (locuteurs) | " + " | ".join(
                      column.replace("|", " sur ") if "|" in column else f"tête de {column}" for column in platform_columns)
                  + " |", "|---|---|" + "---|" * len(platform_columns)]
        for _, row in platforms.iterrows():
            lines.append(f"| {row['platform']} | {row['vrais']} / {row['faux']} ({row['locuteurs']}) | "
                         + " | ".join(percent(row[column]) for column in platform_columns) + " |")
        lines.append("")

    if not sensitivity_table.empty:
        lines += [f"Sensibilité au réglage, « tous », {main_name} (rapportée, jamais utilisée pour choisir)", "",
                  "| Réglage | Tête | EER | Différence avec L | Verdict |", "|---|---|---|---|---|"]
        for row in sensitivity_table.itertuples():
            lines.append(f"| {row.description} | {row.tete} | {with_interval(row.eer, (row.eer_ic_bas, row.eer_ic_haut))} | "
                         f"{with_interval(row.difference_avec_L, (row.difference_ic_bas, row.difference_ic_haut), sign=True)} | "
                         f"{row.verdict} |")
        changed = [head for head, part in sensitivity_table.groupby("tete") if part.verdict.nunique() > 1]
        lines += ["", "- Le verdict contre L change selon le réglage pour : " + ", ".join(changed) + "."
                  if changed else "- Le verdict contre L est le même pour tous les réglages.", ""]

    lines += ["Limites", "",
              "- Mêmes réserves qu'à l'étape 20 : sondes entraînées et testées dans ML-ITW diagnostic, locuteurs différents "
              "mais plateformes et sources partagées (plateforme seule 33,7 %, niveau seul 39,9 % à l'étape 20).",
              "- Un MLP surapprend facilement avec 1 à 8 locuteurs par classe ; aux petits k, le nombre de mises à jour est "
              "faible (passes fixes).",
              "- Un seul réglage d'entraînement, fixé sans validation cible ; la sensibilité ne couvre que « tous ».",
              "- Borne atteinte avec des étiquettes du domaine cible, pas un détecteur proposé.", "",
              f"- Tableaux : `{OUTPUT_DIRECTORY}/fewshot_mlp_*.csv`, uid des tirages : `fewshot_mlp_tirages_uids.parquet`, "
              "graines : `fewshot_mlp_graines.csv`, figure : `fewshot_mlp_courbe.png`."]
    common.write_summary_fragment(arguments, "220_fewshot_mlp", "\n".join(lines))
    print("\n".join(lines))



# ================================================================ main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    fewshot_parser = common.add_common_arguments(commands.add_parser("fewshot"))
    fewshot_parser.add_argument("--clips", required=True, help="extraits.parquet de la partie diagnostic")
    fewshot_parser.add_argument("--platforms", required=True)
    fewshot_parser.add_argument("--representation", action="append", required=True,
                                help="nom=dossier (clé l8), répétable ; la première est la principale (L, M0, M1)")
    fewshot_parser.add_argument("--run-weights", required=True, help="retenu.pth de c8_mlp_temoin (sa tête, pour M1)")
    fewshot_parser.add_argument("--model-scores", action="append", help="nom=scores du modèle (référence)")
    fewshot_parser.add_argument("--reference-dir", default=None, help="etape20/E20_adaptation (contrôle bloquant)")
    fewshot_parser.add_argument("--reference-tolerance", type=float, default=1e-6, help="écart d'EER toléré pour L")
    fewshot_parser.add_argument("--speakers", default="1,2,4,8,16,32", help="k, locuteurs par classe")
    fewshot_parser.add_argument("--draws", type=int, default=10)
    fewshot_parser.add_argument("--epochs", type=int, default=50, help="passes sur les données, tous les k")
    fewshot_parser.add_argument("--batch-size", type=int, default=64)
    fewshot_parser.add_argument("--weight-decay", type=float, default=1e-4)
    fewshot_parser.add_argument("--sensitivity-weight-decay", type=float, default=1e-3)
    fewshot_parser.add_argument("--skip-sensitivity", action="store_true", help="essai seulement")
    fewshot_parser.add_argument("--seed-gap", type=float, default=0.014, help="seuil des règles, en fraction (1,4 point)")
    fewshot_parser.add_argument("--few-shot-min-draws", type=int, default=8)
    fewshot_parser.add_argument("--min-per-class", type=int, default=100)
    fewshot_parser.add_argument("--n-boot", type=int, default=1000)
    fewshot_parser.add_argument("--device", default=None, help="cuda ou cpu (défaut : cuda si disponible)")
    fewshot_parser.add_argument("--jobs", type=int, default=1, help="processus pour L (CPU)")

    arguments = parser.parse_args()
    common.seed_everything(arguments.seed)
    {"fewshot": fewshot}[arguments.command](arguments)


if __name__ == "__main__":
    main()
