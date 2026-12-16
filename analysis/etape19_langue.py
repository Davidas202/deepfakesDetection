"""Étape 19, bloc B. Une sonde entraînée sur une langue transfère-t-elle à l'autre, avant et après notre fine-tuning ?
(<out>/E19_langue/)

Représentations : la sortie de la couche 8 de XLS-R moyennée dans le temps, sur les 17 050 extraits d'ML-ITW
diagnostic, (1) du réseau de Tak figé (Best_LA_model_for_DF.pth, cache de l'étape 16, plongements/diagnostic) et (2) du
réseau de c8_mlp_temoin (l'entrée de sa tête, extraite ici). Les deux sont la même grandeur (sortie de la couche 8, sans
la normalisation finale de l'encodeur).

Groupes : anglais (36 locuteurs) contre autres langues (82 locuteurs). Quatre cases par représentation :
  - anglais → anglais et autres → autres : validation croisée à 5 plis groupés par locuteur (StratifiedGroupKFold,
    graine 7030), scores hors pli mis ensemble ;
  - anglais → autres et autres → anglais : sonde entraînée sur le groupe source, testée sur tout le groupe cible.
Sondes : recette de probes.py (StandardScaler ajusté sur l'entraînement, régression logistique à classes pondérées).

Tailles égales. Toutes les sondes d'un tableau s'entraînent sur le même nombre de vrais et de faux : par classe, le plus
petit des ensembles d'entraînement possibles (parties entraînement des plis des deux groupes et groupes sources entiers),
tiré sans remise. Cinq tirages (graines dérivées de --seed), liste des extraits tirés écrite dans tirages.parquet.

Mesures. Score d'une case = probabilité de bona fide moyennée sur les cinq tirages. EER de chaque case avec son IC 95 %
(bootstrap sur les locuteurs du groupe testé, 1000 tirages, graine 7030), et EER de chaque tirage (plus bas, plus haut).
Écart de transfert = EER croisé − EER même langue, sur le même groupe testé, IC apparié (mêmes tirages de locuteurs).

Règle fixée avant les résultats. L'écart de transfert compte s'il dépasse l'écart entre les tirages (plus haut moins
plus bas des écarts de transfert calculés tirage par tirage) et si son IC ne touche pas 0. La différence des écarts de
transfert entre les deux représentations (c8_mlp_temoin − Tak, même groupe testé, IC apparié) est rapportée sans verdict.

Analyse secondaire, provenance : les quatre cases refaites en ne gardant que les plateformes où les deux groupes ont au
moins 3 locuteurs (avec leurs propres plis et leur propre taille commune). Si aucune plateforme ne passe, le rapport le
dit. Ces sondes s'entraînent dans ML-ITW diagnostic et ne servent à aucun choix de modèle. Chiffres seulement.

Commandes
  extract  (GPU) couche 8 du réseau d'un modèle coupé (--truncated-model nom=retenu.pth) sur les extraits ML-ITW d'une
           liste (extraits.parquet), cache <out>/plongements/<nom>/part_*.npz (clés uid, l8, score). Le score de sa tête
           sur ces plongements est comparé aux scores déjà calculés du modèle (--check-scores) : contrôle.
  probes   (CPU) les quatre cases pour chaque --representation nom=dossier, tableaux, rapport resume/191_langue.md.

Exemple :
  python analysis/etape19_langue.py extract --out <drive>/etape19/B --clips <...>/evaluation/extraits.parquet \\
      --ssl-repo ... --weights poids/Best_LA_model_for_DF.pth --truncated-model c8_mlp_temoin=<...>/retenu.pth \\
      --check-scores <drive>/etape14/evaluation/E7_finetuning/scores/evaluation/c8_mlp_temoin
  python analysis/etape19_langue.py probes --out <drive>/etape19/B --clips <...>/evaluation/extraits.parquet \\
      --platforms <drive>/mlitw_plateformes.csv --representation tak=<drive>/etape16/plongements/diagnostic \\
      --representation c8_mlp_temoin=<drive>/etape19/B/plongements/c8_mlp_temoin \\
      --model-scores c8_mlp_temoin=<drive>/etape14/evaluation/E7_finetuning/scores/evaluation/c8_mlp_temoin --jobs 8
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import common
import finetune_eval

warnings.filterwarnings("ignore", category=UserWarning)

OUTPUT_DIRECTORY = "E19_langue"
SUMMARY_NAME = "191_langue"
REPRESENTATION_KEY = "l8"
GROUPS = ["anglais", "autres"]
GROUP_TITLE = {"anglais": "anglais", "autres": "autres langues"}
MIN_SPEAKERS_PER_PLATFORM = 3
SCOPES = [("toutes", "toutes les plateformes"), ("plateformes_communes", "plateformes communes aux deux groupes")]



# ================================================================ extract (GPU)


def parse_named(specifications: list[str] | None, option: str) -> dict[str, str]:
    named = {}
    for specification in specifications or []:
        name, separator, path = specification.partition("=")
        if not separator or not name or not path:
            raise SystemExit(f"{option} mal écrit : {specification} (attendu nom=chemin)")
        named[name] = path
    return named


# ML-ITW clips of an evaluation list (extraits.parquet of finetune_eval.py score), diagnostic part only.
def mlitw_clips(path: str | Path) -> pd.DataFrame:
    clips = pd.read_parquet(path)
    clips = clips[clips.corpus == "mlitw"].copy()
    clips["uid"] = clips.uid.astype(str)
    return clips.drop_duplicates("uid").sort_values("uid").reset_index(drop=True)


def extract(arguments: argparse.Namespace) -> None:
    import torch
    import truncated_model
    from extract_embeddings import cached_uids, save_embedding_part

    timer = common.Timer()
    named = parse_named(arguments.truncated_model, "--truncated-model")
    if len(named) != 1:
        raise SystemExit("extract : un seul --truncated-model nom=retenu.pth")
    (name, weights), = named.items()
    cache_folder = common.output_subdirectory(arguments, "plongements", name)
    clips = mlitw_clips(arguments.clips)
    clips = clips[~clips.uid.isin(cached_uids(cache_folder))].reset_index(drop=True)
    if arguments.limit:
        clips = clips.groupby([clips.language.eq("english"), "label"], group_keys=False).head(arguments.limit).reset_index(drop=True)
    print(f"{name} : {len(clips)} extraits ML-ITW à passer dans le réseau | {timer}", flush=True)
    if len(clips):
        if (clips.racine != "mlitw").any():
            raise SystemExit("La liste contient des extraits ML-ITW hors Hugging Face")
        finetune_eval.check_mlitw_order(clips, arguments.seed)
        device = common.detect_device(arguments.device)
        model = truncated_model.load_truncated(arguments.ssl_repo, arguments.weights, weights, arguments.truncated_layers, device)
        if not hasattr(model, "embed"):
            raise SystemExit(f"{weights} garde AASIST : pas de représentation d'entrée de tête à extraire")
        loader = common.make_audio_loader(clips.chemin.tolist(), arguments.batch, arguments.workers)
        part_number = len(list(cache_folder.glob("part_*.npz")))
        buffer: dict[str, list] = {"uid": [], REPRESENTATION_KEY: [], "score": []}
        done, start = 0, time.time()
        with torch.no_grad():
            for waveforms, positions in loader:
                embedding = model.embed(waveforms.to(device))
                buffer["uid"] += clips.uid.iloc[positions.numpy()].tolist()
                buffer[REPRESENTATION_KEY].append(embedding.float().cpu().numpy())
                buffer["score"].append(model.head(embedding).float().cpu().numpy().ravel())
                done += len(waveforms)
                if len(buffer["uid"]) >= arguments.save_every:
                    save_embedding_part(cache_folder, part_number, buffer)
                    part_number, buffer = part_number + 1, {"uid": [], REPRESENTATION_KEY: [], "score": []}
                    print(f"{done}/{len(clips)} ({done / (time.time() - start):.1f} extraits/s) | {timer}", flush=True)
        if buffer["uid"]:
            save_embedding_part(cache_folder, part_number, buffer)
    if arguments.check_scores:
        check_head_scores(cache_folder, arguments.check_scores)
    print("Écrit :", cache_folder, "|", timer)


# Control: the head of the model on the extracted representation gives back the scores already computed for the model.
def check_head_scores(cache_folder: Path, scores_path: str) -> None:
    from etape15_finale import read_scores

    parts = [np.load(path, allow_pickle=True) for path in sorted(cache_folder.glob("part_*.npz"))]
    extracted = pd.Series(np.concatenate([part["score"] for part in parts]),
                          index=np.concatenate([part["uid"] for part in parts]).astype(str))
    extracted = extracted[~extracted.index.duplicated()]
    known = read_scores(scores_path)
    shared = extracted.index.intersection(known.index)
    gap = (extracted[shared] - known[shared]).abs()
    print(f"Contrôle : {len(shared)} extraits comparés aux scores du modèle, écart maximal {gap.max():.2e}, "
          f"écart moyen {gap.mean():.2e} (attendu de l'ordre de 1e-3 au plus, précision du GPU)", flush=True)



# ================================================================ probes (CPU)


# One row per ML-ITW diagnostic clip: uid, label, speaker, group (anglais or autres) and platform.
def probe_frame(arguments: argparse.Namespace) -> pd.DataFrame:
    clips = mlitw_clips(arguments.clips)
    if "partie" in clips and (clips.partie != "diagnostic").any():
        raise SystemExit("La liste contient des extraits hors de la partie diagnostic d'ML-ITW")
    platforms = pd.read_csv(arguments.platforms, dtype=str).drop_duplicates("uid").set_index("uid").platform
    clips["platform"] = clips.uid.map(platforms)
    if clips.platform.isna().any():
        raise SystemExit(f"{int(clips.platform.isna().sum())} extraits sans plateforme dans {arguments.platforms}")
    clips["groupe"] = np.where(clips.language == "english", "anglais", "autres")
    return clips[["uid", "label", "speaker", "language", "platform", "groupe"]].reset_index(drop=True)


# Platforms where both groups have at least MIN_SPEAKERS_PER_PLATFORM speakers.
def shared_platforms(frame: pd.DataFrame) -> list[str]:
    speakers = frame.groupby(["platform", "groupe"]).speaker.nunique().unstack(fill_value=0).reindex(columns=GROUPS, fill_value=0)
    return sorted(speakers[(speakers >= MIN_SPEAKERS_PER_PLATFORM).all(axis=1)].index)


def load_features(cache_folder: str, uids: list[str]) -> np.ndarray:
    from linear_head import cached_features

    features = cached_features(Path(cache_folder), uids, REPRESENTATION_KEY)
    missing = int(np.isnan(features).any(axis=1).sum())
    if missing:
        raise SystemExit(f"{cache_folder} : {missing} extraits sans plongement {REPRESENTATION_KEY}")
    return features


# Training pools of the four cells, as positions in the frame: (cell, fold, train positions, test positions).
# Same-language cells: the 5 folds grouped by speaker; cross cells: the whole source group against the whole target group.
def cell_pools(frame: pd.DataFrame, seed: int) -> list[tuple[str, int, np.ndarray, np.ndarray]]:
    from probes import speaker_folds

    pools = []
    for group in GROUPS:
        members = np.flatnonzero(frame.groupe.to_numpy() == group)
        group_frame = frame.iloc[members].reset_index(drop=True)
        for fold, (train, test) in enumerate(speaker_folds(group_frame, group_frame.label.to_numpy(), seed)):
            pools.append((f"{group}>{group}", fold, members[train], members[test]))
    for source, target in (("anglais", "autres"), ("autres", "anglais")):
        pools.append((f"{source}>{target}", 0, np.flatnonzero(frame.groupe.to_numpy() == source),
                      np.flatnonzero(frame.groupe.to_numpy() == target)))
    return pools


# Common training size per class: the smallest pool of every cell.
def common_sizes(frame: pd.DataFrame, pools: list[tuple[str, int, np.ndarray, np.ndarray]]) -> dict[int, int]:
    labels = frame.label.to_numpy()
    return {label: int(min((labels[train] == label).sum() for _, _, train, _ in pools)) for label in (1, 0)}


# The same number of bona fide and spoofed training clips in every pool, drawn without replacement.
def draw_training_rows(train: np.ndarray, labels: np.ndarray, sizes: dict[int, int], generator: np.random.Generator) -> np.ndarray:
    return np.sort(np.concatenate([generator.choice(train[labels[train] == label], sizes[label], replace=False) for label in (1, 0)]))


def fit_and_score(task: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    from probes import bona_fide_probability, make_probe

    train_features, train_labels, test_features, _ = task
    probe = make_probe().fit(train_features, train_labels)
    return bona_fide_probability(probe, test_features)


# Scores of the four cells for one representation: score[cell] (positions of the target group, rows = draws).
def cell_scores(frame: pd.DataFrame, features: np.ndarray, pools, sizes: dict[int, int], draws: int, seed: int,
                jobs: int) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    labels = frame.label.to_numpy()
    tasks, keys, drawn_rows = [], [], []
    for draw in range(draws):
        generator = np.random.default_rng([seed, draw])
        for cell, fold, train, test in pools:
            rows = draw_training_rows(train, labels, sizes, generator)
            tasks.append((features[rows], labels[rows], features[test], test))
            keys.append((draw, cell, test))
            drawn_rows.append(pd.DataFrame({"tirage": draw, "case": cell, "pli": fold, "uid": frame.uid.to_numpy()[rows]}))
    results = common.parallel_map(fit_and_score, tasks, jobs)
    scores: dict[str, np.ndarray] = {}
    for (draw, cell, test), probability in zip(keys, results):
        target = np.flatnonzero(frame.groupe.to_numpy() == cell.split(">")[1])
        if cell not in scores:
            scores[cell] = np.full((draws, len(target)), np.nan)
        scores[cell][draw, np.searchsorted(target, test)] = probability
    for cell, values in scores.items():
        if np.isnan(values).any():
            raise SystemExit(f"{cell} : {int(np.isnan(values).sum())} scores manquants")
    return scores, pd.concat(drawn_rows, ignore_index=True)


def draw_eers(labels: np.ndarray, values: np.ndarray) -> np.ndarray:
    return np.array([common.compute_eer(labels, row) for row in values])


# EER of every cell (score averaged over the draws), transfer gaps and the c8 − Tak differences, for one scope.
def scope_tables(frame: pd.DataFrame, scores: dict[str, dict[str, np.ndarray]], arguments: argparse.Namespace,
                 scope: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    representations = list(scores)
    eer_rows, gap_rows, difference_rows = [], [], []
    for target in GROUPS:
        source = [group for group in GROUPS if group != target][0]
        same, cross = f"{target}>{target}", f"{source}>{target}"
        target_frame = frame[frame.groupe == target].reset_index(drop=True)
        labels = target_frame.label.to_numpy()
        columns = {}
        for representation in representations:
            for cell in (same, cross):
                columns[f"{representation}|{cell}"] = scores[representation][cell].mean(axis=0)
        wide = pd.concat([target_frame, pd.DataFrame(columns)], axis=1)
        point, draws = finetune_eval.eer_draws(wide, list(columns), arguments.n_boot, arguments.seed)
        for representation in representations:
            per_draw = {cell: draw_eers(labels, scores[representation][cell]) for cell in (same, cross)}
            for cell in (same, cross):
                column = f"{representation}|{cell}"
                bounds = finetune_eval.interval(draws[column])
                eer_rows.append({"perimetre": scope, "representation": representation, "case": cell, "groupe_teste": target,
                                 "extraits": len(target_frame), "locuteurs": target_frame.speaker.nunique(),
                                 "eer": point[column], "eer_ic_bas": bounds[0], "eer_ic_haut": bounds[1],
                                 "eer_tirage_min": per_draw[cell].min(), "eer_tirage_max": per_draw[cell].max()})
            gap_draws = draws[f"{representation}|{cross}"] - draws[f"{representation}|{same}"]
            gap = point[f"{representation}|{cross}"] - point[f"{representation}|{same}"]
            per_draw_gaps = per_draw[cross] - per_draw[same]
            spread = float(per_draw_gaps.max() - per_draw_gaps.min())
            bounds = finetune_eval.interval(gap_draws)
            gap_rows.append({"perimetre": scope, "representation": representation, "groupe_teste": target,
                             "croise": cross, "meme_langue": same, "ecart": gap, "ic_bas": bounds[0], "ic_haut": bounds[1],
                             "ecart_entre_tirages": spread, "verdict": gap_verdict(gap, bounds, spread)})
        for representation in representations[1:]:
            first, second = representation, representations[0]
            difference_draws = ((draws[f"{first}|{cross}"] - draws[f"{first}|{same}"])
                                - (draws[f"{second}|{cross}"] - draws[f"{second}|{same}"]))
            value = ((point[f"{first}|{cross}"] - point[f"{first}|{same}"])
                     - (point[f"{second}|{cross}"] - point[f"{second}|{same}"]))
            bounds = finetune_eval.interval(difference_draws)
            difference_rows.append({"perimetre": scope, "difference": f"{first} − {second}", "groupe_teste": target,
                                    "valeur": value, "ic_bas": bounds[0], "ic_haut": bounds[1]})
    return pd.DataFrame(eer_rows), pd.DataFrame(gap_rows), pd.DataFrame(difference_rows)


# Rule fixed before the results (see the module docstring)
def gap_verdict(gap: float, bounds: tuple[float, float], spread: float) -> str:
    if abs(gap) > spread and np.isfinite(bounds[0]) and (bounds[0] > 0 or bounds[1] < 0):
        return "compte"
    return "ne compte pas"


# EER of a model's own scores on ML-ITW diagnostic, whole, English and other languages (paired draws).
def model_eers(frame: pd.DataFrame, model_scores: dict[str, str], arguments: argparse.Namespace) -> pd.DataFrame:
    from etape15_finale import read_scores

    if not model_scores:
        return pd.DataFrame()
    clips = frame.assign(corpus="mlitw")
    for name, path in model_scores.items():
        clips[name] = clips.uid.map(read_scores(path))
    clips = clips.dropna(subset=list(model_scores)).reset_index(drop=True)
    rows = []
    for group, title in (("mlitw", "ML-ITW"), ("mlitw_anglais", "anglais"), ("mlitw_autres", "autres langues")):
        part = finetune_eval.group_rows(clips, group).reset_index(drop=True)
        point, draws = finetune_eval.eer_draws(part, list(model_scores), arguments.n_boot, arguments.seed)
        for name in model_scores:
            bounds = finetune_eval.interval(draws[name])
            rows.append({"modele": name, "groupe": title, "extraits": len(part), "locuteurs": part.speaker.nunique(),
                         "eer": point[name], "eer_ic_bas": bounds[0], "eer_ic_haut": bounds[1]})
    return pd.DataFrame(rows)


def probes(arguments: argparse.Namespace) -> None:
    timer = common.Timer()
    output_directory = common.output_subdirectory(arguments, OUTPUT_DIRECTORY)
    representations = parse_named(arguments.representation, "--representation")
    if len(representations) < 1:
        raise SystemExit("--representation nom=dossier, au moins une")
    full_frame = probe_frame(arguments)
    if arguments.limit:
        kept = full_frame.groupby(["groupe", "label"]).speaker.unique().explode().groupby(level=[0, 1]).head(arguments.limit)
        full_frame = full_frame[full_frame.speaker.isin(set(kept))].reset_index(drop=True)
    features_of = {name: load_features(folder, full_frame.uid.tolist()) for name, folder in representations.items()}
    print(f"Plongements lus ({', '.join(representations)}) : {len(full_frame)} extraits | {timer}", flush=True)

    platforms = shared_platforms(full_frame)
    eer_tables, gap_tables, difference_tables, sizes_of, draw_tables = [], [], [], {}, []
    for scope, _ in SCOPES:
        kept = np.ones(len(full_frame), dtype=bool) if scope == "toutes" else full_frame.platform.isin(platforms).to_numpy()
        frame = full_frame[kept].reset_index(drop=True)
        if scope != "toutes" and (not platforms or frame.groupby("groupe").label.nunique().reindex(GROUPS).fillna(0).min() < 2):
            print(f"{scope} : aucune plateforme utilisable", flush=True)
            continue
        pools = cell_pools(frame, arguments.seed)
        sizes = common_sizes(frame, pools)
        sizes_of[scope] = (sizes, len(frame), frame.groupby("groupe").speaker.nunique().to_dict())
        scores = {}
        for name, features in features_of.items():
            scores[name], drawn = cell_scores(frame, features[kept], pools, sizes, arguments.draws, arguments.seed, arguments.jobs)
            draw_tables.append(drawn.assign(perimetre=scope, representation=name))
            print(f"{scope} / {name} : sondes faites ({sizes[1]} vrais, {sizes[0]} faux par sonde) | {timer}", flush=True)
        eers, gaps, differences = scope_tables(frame, scores, arguments, scope)
        eer_tables.append(eers)
        gap_tables.append(gaps)
        difference_tables.append(differences)

    eers, gaps = pd.concat(eer_tables, ignore_index=True), pd.concat(gap_tables, ignore_index=True)
    differences = pd.concat(difference_tables, ignore_index=True)
    model_table = model_eers(full_frame, parse_named(arguments.model_scores, "--model-scores"), arguments)
    for name, table in (("eer", eers), ("ecarts", gaps), ("differences", differences), ("eer_modeles", model_table)):
        common.write_csv(table, output_directory / f"{name}.csv", index=False)
    common.write_parquet(pd.concat(draw_tables, ignore_index=True), output_directory / "tirages.parquet")
    write_summary(arguments, full_frame, platforms, sizes_of, eers, gaps, differences, model_table, list(representations))
    print("Écrit :", output_directory, "|", timer)



# ================================================================ summary


def cell_text(row: Any) -> str:
    return (finetune_eval.with_interval(row.eer, (row.eer_ic_bas, row.eer_ic_haut))
            + f" ({100 * row.eer_tirage_min:.1f}–{100 * row.eer_tirage_max:.1f})")


def speaker_text(speakers: dict[str, int]) -> str:
    return " et ".join(f"{speakers.get(group, 0)} locuteurs {GROUP_TITLE[group]}" for group in GROUPS) + " en tout"


def write_summary(arguments, frame, platforms, sizes_of, eers, gaps, differences, model_table, representations) -> None:
    counts = frame.groupby(["groupe", "label"]).agg(extraits=("uid", "size"), locuteurs=("speaker", "nunique"))
    lines = ["## Étape 19, bloc B : transfert d'une langue à l'autre (sondes linéaires, ML-ITW diagnostic)", "",
             "- Représentation : couche 8 de XLS-R moyennée dans le temps ; " + ", ".join(representations) + ".",
             "- Groupes : " + "; ".join(
                 f"{GROUP_TITLE[group]} {int(counts.loc[(group, 1), 'extraits'])} vrais ({int(counts.loc[(group, 1), 'locuteurs'])} loc.) "
                 f"/ {int(counts.loc[(group, 0), 'extraits'])} faux ({int(counts.loc[(group, 0), 'locuteurs'])} loc.)"
                 for group in GROUPS) + " ; " + speaker_text(frame.groupby("groupe").speaker.nunique().to_dict()) + ".",
             f"- Même langue : validation croisée à 5 plis groupés par locuteur ; croisé : sonde entraînée sur tout le groupe source. "
             f"{arguments.draws} tirages de la taille commune, score = probabilité moyenne des tirages.",
             f"- EER % [IC 95 %, bootstrap sur les locuteurs du groupe testé, {arguments.n_boot} tirages, graine {arguments.seed}] "
             "(plus bas – plus haut des tirages).",
             "- Écart de transfert = EER croisé − EER même langue, même groupe testé, IC apparié. Règle fixée avant les résultats : "
             "il compte s'il dépasse l'écart entre les tirages (plus haut − plus bas des écarts calculés tirage par tirage) et si "
             "son IC ne touche pas 0.",
             f"- Plateformes où les deux groupes ont au moins {MIN_SPEAKERS_PER_PLATFORM} locuteurs : "
             + (", ".join(platforms) if platforms else "aucune") + ".",
             "- Garde-fou : sondes entraînées dans ML-ITW diagnostic, aucun choix de modèle n'en dépend.", ""]
    for scope, title in SCOPES:
        if scope not in sizes_of:
            lines += [f"### Périmètre : {title}", "", "Aucune plateforme ne passe le seuil : analyse non faite.", ""]
            continue
        sizes, clip_count, speakers = sizes_of[scope]
        lines += [f"### Périmètre : {title}", "",
                  f"- {clip_count} extraits, {speaker_text(speakers)}. Chaque sonde s'entraîne sur {sizes[1]} vrais et {sizes[0]} faux.", ""]
        part = eers[eers.perimetre == scope].set_index(["representation", "case"])
        for representation in representations:
            lines += [f"{representation}, EER % (lignes : langue d'entraînement, colonnes : langue testée)", "",
                      "| Entraînée sur | Testée sur anglais | Testée sur autres langues |", "|---|---|---|"]
            for source in GROUPS:
                lines.append(f"| {GROUP_TITLE[source]} | " + " | ".join(
                    cell_text(part.loc[(representation, f"{source}>{target}")]) for target in GROUPS) + " |")
            lines.append("")
        gap_part = gaps[gaps.perimetre == scope]
        lines += ["Écarts de transfert (points) [IC 95 %]", "",
                  "| Représentation | Groupe testé | Écart | Écart entre tirages | Verdict |", "|---|---|---|---|---|"]
        for row in gap_part.itertuples():
            lines.append(f"| {row.representation} | {GROUP_TITLE[row.groupe_teste]} | "
                         f"{finetune_eval.with_interval(row.ecart, (row.ic_bas, row.ic_haut), sign=True)} | "
                         f"{100 * row.ecart_entre_tirages:.1f} | {row.verdict} |")
        difference_part = differences[differences.perimetre == scope] if not differences.empty else differences
        if not difference_part.empty:
            lines += ["", "Différence des écarts de transfert entre représentations (points) [IC 95 %], sans verdict", "",
                      "| Différence | Groupe testé | Valeur |", "|---|---|---|"]
            for row in difference_part.itertuples():
                lines.append(f"| {row.difference} | {GROUP_TITLE[row.groupe_teste]} | "
                             f"{finetune_eval.with_interval(row.valeur, (row.ic_bas, row.ic_haut), sign=True)} |")
        lines.append("")
    if not model_table.empty:
        lines += ["### Rappel, EER des modèles eux-mêmes sur ML-ITW diagnostic (%)", "",
                  "| Modèle | ML-ITW | anglais | autres langues |", "|---|---|---|---|"]
        of = model_table.set_index(["modele", "groupe"])
        for name in dict.fromkeys(model_table.modele):
            lines.append(f"| {name} | " + " | ".join(
                finetune_eval.with_interval(of.loc[(name, group), "eer"], (of.loc[(name, group), "eer_ic_bas"], of.loc[(name, group), "eer_ic_haut"]))
                for group in ("ML-ITW", "anglais", "autres langues")) + " |")
    lines += ["", "- Tableaux : `E19_langue/eer.csv`, `ecarts.csv`, `differences.csv`, `eer_modeles.csv` ; tirages : `tirages.parquet`."]
    common.write_summary_fragment(arguments, SUMMARY_NAME, "\n".join(lines))
    print("\n".join(lines))



# ================================================================ main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    extract_parser = common.add_common_arguments(commands.add_parser("extract"), with_model_options=True)
    extract_parser.add_argument("--clips", required=True, help="extraits.parquet de la partie diagnostic")
    extract_parser.add_argument("--truncated-model", action="append", required=True, help="nom=retenu.pth")
    extract_parser.add_argument("--truncated-layers", type=int, default=8)
    extract_parser.add_argument("--check-scores", default=None, help="scores du modèle sur la même liste (contrôle)")
    extract_parser.add_argument("--save-every", type=int, default=1000)

    probes_parser = common.add_common_arguments(commands.add_parser("probes"))
    probes_parser.add_argument("--clips", required=True, help="extraits.parquet de la partie diagnostic")
    probes_parser.add_argument("--platforms", required=True, help="CSV uid, platform des extraits d'ML-ITW")
    probes_parser.add_argument("--representation", action="append", required=True,
                               help="nom=dossier de plongements (clé l8), la référence en premier, répétable")
    probes_parser.add_argument("--model-scores", action="append", help="nom=scores du modèle (rappel de ses EER)")
    probes_parser.add_argument("--draws", type=int, default=5)
    probes_parser.add_argument("--n-boot", type=int, default=1000)
    probes_parser.add_argument("--jobs", type=int, default=1)
    arguments = parser.parse_args()
    common.seed_everything(arguments.seed)
    {"extract": extract, "probes": probes}[arguments.command](arguments)


if __name__ == "__main__":
    main()
