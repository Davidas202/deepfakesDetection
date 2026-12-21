"""Étape 16. Couches 10 et 12 du modèle figé, et fusion de couches (<out> = etape16).

Question : une tête sur une couche plus profonde que 8 (10, 12, ou 6 en option) fait-elle mieux sur ML-ITW, et la
fusion de plusieurs couches, seule ou avec c8_mlp_temoin, passe-t-elle sous 20 % ?

Réseau : Best_LA_model_for_DF.pth figé (celui des étapes 4, 8 et 11), sortie des couches du transformeur moyennée
dans le temps, 64 600 échantillons (même entrée qu'eval_eer.py). Le passage s'arrête après la couche la plus haute
demandée (AASIST et les couches suivantes ne sont pas calculés, les couches demandées sont identiques).

Têtes : exactement la recette de l8_scl025_mlp de l'étape 11 (head_ablation.train_network : StandardScaler, une
couche cachée de 256 unités, ReLU, Adam, taux 1e-3, lots de 256, classe minoritaire répétée), entraînée sur les
extraits de l8_scl025 (ASVspoof train et 0,25 % de SpoofCeleb, cinq tirages dont les probabilités sont moyennées).
alpha = 0,1 fixé (valeur choisie à l'étape 11 pour scl025_mlp). Nombre d'époques choisi par graine et par tirage sur
les locuteurs de l'entraînement mis de côté (20 %, patience 10), puis tête réentraînée sur tous ses extraits.
Deux comités par couche, deux « graines » : A = graines 0 à 4 (celles de l8_scl025_mlp, le comité A de la couche 8
doit donc redonner l8_scl025_mlp de l'étape 11, c'est le contrôle), B = graines 5 à 9. Un comité moyenne les
probabilités de ses cinq têtes.

Fusion, règle écrite ici avant tout calcul. Chaque membre est le logit de la probabilité de bona fide (ou le score de
c8_mlp_temoin, déjà un logit), centré-réduit avec sa moyenne et son écart-type sur ML-ITW diagnostic. Candidats :
  - couches seules : l8, l10, l12 (et l6 si extraite) ;
  - fusions de couches, moyenne simple : l8+l10, l8+l12, l8+l10+l12 (et l6+l8+l10+l12) ;
  - c8_mlp_temoin seul, et temoin+<chaque candidat précédent>, poids 1/2 au témoin et 1/2 à la moyenne des couches.
La règle retenue est le candidat de plus bas EER ponctuel sur ML-ITW diagnostic avec le comité A (à égalité, le
moins de membres). Elle est écrite dans <out>/regle_fusion.json, avec ses constantes de normalisation, avant toute
lecture de la partie finale. Le comité B est rapporté avec la même règle, comme contrôle de graine.

Commandes
  extract-train   (GPU) couches demandées des extraits d'entraînement de l8_scl025, cache <out>/cache/entrainement
  extract-eval    (GPU) mêmes couches des extraits ML-ITW d'une liste (extraits.parquet), cache
                  <out>/plongements/<nom> ; aucune étiquette n'est lue
  heads           (CPU) têtes MLP, deux comités par couche, scores sur la partie diagnostic seulement, contrôles
  choose          (CPU) EER des candidats sur ML-ITW diagnostic, règle écrite dans regle_fusion.json,
                  rapport resume/160_couches_diagnostic.md
  final           (CPU) refuse sans regle_fusion.json ; scores de la partie finale, EER sur la partie finale et sur
                  ML-ITW complet, rapport resume/161_couches_finale.md

Toutes les sorties vont dans <out> (etape16) ; rien n'est écrit dans les dossiers des étapes 4 à 15.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import common
from linear_head import EMBEDDING_CACHE, cached_features, head_probability, step4_index, training_paths, training_sets


FRACTION = 0.25
SET_NAME = "scl025"
ALPHA = 0.1
COMMITTEES = {"A": [0, 1, 2, 3, 4], "B": [5, 6, 7, 8, 9]}
DEFAULT_LAYERS = "6,8,10,12"
BASE_LAYERS = [8, 10, 12]
OPTIONAL_LAYER = 6
WITNESS = "temoin"
RULE_FILE = "regle_fusion.json"
EVALUATION_GROUPS = [("mlitw", "ML-ITW"), ("mlitw_anglais", "ML-ITW anglais"), ("mlitw_autres", "ML-ITW autres langues")]



# ================================================================ extraction


class StopForward(Exception):
    pass


# Time-averaged output of the requested transformer layers; the forward pass stops after the highest one.
class LayerRecorder:
    def __init__(self, wav2vec_model: Any, layers: list[int]) -> None:
        self.layers, self.last = layers, max(layers)
        self.activations: dict[str, Any] = {}
        self.handles = [wav2vec_model.encoder.layers[number - 1].register_forward_hook(self._hook(number)) for number in layers]

    def _hook(self, number: int):
        def record(module: Any, inputs: Any, output: tuple) -> None:
            self.activations[f"l{number}"] = output[0].float().mean(dim=0)
            if number == self.last:
                raise StopForward
        return record

    def pop(self) -> dict[str, np.ndarray]:
        missing = [f"l{number}" for number in self.layers if f"l{number}" not in self.activations]
        if missing:
            raise SystemExit(f"Couches non enregistrées : {missing}")
        values = {key: tensor.cpu().numpy().astype(np.float32) for key, tensor in self.activations.items()}
        self.activations = {}
        return values


def parse_layers(text: str) -> list[int]:
    layers = sorted({int(value) for value in text.split(",") if value.strip()})
    if not layers or min(layers) < 1 or max(layers) > 24:
        raise SystemExit(f"--layers {text} : couches de 1 à 24")
    return layers


def extract(clips: pd.DataFrame, cache_folder: Path, arguments: argparse.Namespace, timer: common.Timer) -> None:
    import torch
    from extract_embeddings import save_embedding_part

    model, device = common.load_model(arguments)
    layers = parse_layers(arguments.layers)
    recorder = LayerRecorder(model.ssl_model.model, layers)
    print(f"Appareil : {device} ; couches {layers} ; {len(clips)} extraits à passer dans le réseau", flush=True)
    loader = common.make_audio_loader(clips.chemin_complet.tolist(), arguments.batch, arguments.workers)
    part_number = len(list(cache_folder.glob("part_*.npz")))
    buffer: dict[str, list] = {"uid": []}
    done_count, start = 0, time.time()
    with torch.no_grad():
        for waveforms, positions in loader:
            try:
                model(waveforms.to(device))
            except StopForward:
                pass
            activations = recorder.pop()
            buffer["uid"] += clips.uid.iloc[positions.numpy()].tolist()
            for key, values in activations.items():
                buffer.setdefault(key, []).append(values)
            done_count += len(waveforms)
            if len(buffer["uid"]) >= arguments.save_every:
                save_embedding_part(cache_folder, part_number, buffer)
                part_number, buffer = part_number + 1, {"uid": []}
                print(f"{done_count}/{len(clips)} ({done_count / (time.time() - start):.1f} extraits/s) | {timer}", flush=True)
    if buffer["uid"]:
        save_embedding_part(cache_folder, part_number, buffer)
    print("Écrit :", cache_folder, "|", timer)


def cached_uids(cache_folder: Path) -> set[str]:
    from extract_embeddings import cached_uids as uids_of

    return uids_of(cache_folder)


def training_data(arguments: argparse.Namespace) -> tuple[pd.DataFrame, list[np.ndarray]]:
    samples = Path(arguments.samples) if arguments.samples else Path(arguments.corpus_out) / "resultats" / "E2_echantillons"
    index = step4_index(samples)
    draws = training_sets(index, [FRACTION], arguments.seed, arguments.buckets)[SET_NAME]
    return index, draws


def extract_train(arguments: argparse.Namespace) -> None:
    timer = common.Timer()
    index, draws = training_data(arguments)
    positions = np.unique(np.concatenate(draws))
    cache_folder = common.output_subdirectory(arguments, "cache", "entrainement")
    positions = positions[~index.uid.iloc[positions].isin(cached_uids(cache_folder)).to_numpy()]
    if arguments.limit:
        positions = np.concatenate([positions[index.corpus.to_numpy()[positions] == corpus][:arguments.limit]
                                    for corpus in ("asv19_train", "scl_train")])
    print(f"Extraits d'entraînement à passer dans le réseau : {len(positions)} | {timer}", flush=True)
    if not len(positions):
        return
    clips = pd.DataFrame({"uid": index.uid.to_numpy()[positions], "chemin_complet": training_paths(index, positions, arguments)})
    extract(clips, cache_folder, arguments, timer)


# ML-ITW clips of a clip list written by finetune_eval.py or linear_head.py score (uid, racine, chemin, fichier, ...).
def mlitw_clips(path: str | Path) -> pd.DataFrame:
    clips = pd.read_parquet(path)
    clips = clips[clips.corpus == "mlitw"].copy()
    clips["uid"] = clips.uid.astype(str)
    return clips.drop_duplicates("uid").sort_values("uid").reset_index(drop=True)


def extract_eval(arguments: argparse.Namespace) -> None:
    from finetune_eval import check_mlitw_order

    timer = common.Timer()
    cache_folder = common.output_subdirectory(arguments, "plongements", arguments.name)
    clips = mlitw_clips(arguments.clips)
    clips = clips[~clips.uid.isin(cached_uids(cache_folder))].reset_index(drop=True)
    if arguments.limit:
        clips = clips.groupby("language", group_keys=False).head(arguments.limit).reset_index(drop=True)
    print(f"{arguments.name} : {len(clips)} extraits ML-ITW à passer dans le réseau | {timer}", flush=True)
    if clips.empty:
        return
    if (clips.racine != "mlitw").any():
        raise SystemExit("La liste contient des extraits ML-ITW hors Hugging Face")
    check_mlitw_order(clips, arguments.seed)
    clips["chemin_complet"] = clips.chemin
    extract(clips, cache_folder, arguments, timer)



# ================================================================ heads


def read_cache(cache_folder: Path, uids: list[str] | np.ndarray, key: str) -> np.ndarray:
    return cached_features(cache_folder, list(uids), key)


# Every clip of a cache: uids in the order of the parts, without repeats.
def cache_uids(cache_folder: Path) -> np.ndarray:
    uids: list[str] = []
    for part_file in sorted(Path(cache_folder).glob("part_*.npz")):
        uids += np.load(part_file, allow_pickle=True)["uid"].tolist()
    if not uids:
        raise SystemExit(f"Cache vide : {cache_folder}")
    return np.array(list(dict.fromkeys(str(uid) for uid in uids)), dtype=object)


def cached_layers(cache_folder: Path) -> list[int]:
    first = sorted(Path(cache_folder).glob("part_*.npz"))
    if not first:
        raise SystemExit(f"Cache vide : {cache_folder}")
    return sorted(int(key[1:]) for key in np.load(first[0], allow_pickle=True).files if key.startswith("l"))


def mean_gap(new: np.ndarray, old: np.ndarray) -> dict[str, float]:
    gap = np.abs(new.astype(np.float64) - old.astype(np.float64))
    return {"ecart_max": float(gap.max()), "ecart_moyen": float(gap.mean()), "valeur_absolue_moyenne": float(np.abs(old).mean())}


def heads(arguments: argparse.Namespace) -> None:
    import joblib
    from head_ablation import final_task, held_out_speakers, tuning_task

    timer = common.Timer()
    out = Path(arguments.out)
    index, draws = training_data(arguments)
    labels = index.label.to_numpy()
    positions = np.unique(np.concatenate(draws))
    train_cache = out / "cache" / "entrainement"
    layers = parse_layers(arguments.layers)
    available = cached_layers(train_cache)
    if set(layers) - set(available):
        raise SystemExit(f"Couches {sorted(set(layers) - set(available))} absentes du cache {train_cache}")
    uids = index.uid.iloc[positions].tolist()
    row_of_position = pd.Series(np.arange(len(positions)), index=positions)

    checks: dict[str, Any] = {}
    step4_cache = Path(arguments.corpus_out) / "cache" / EMBEDDING_CACHE
    for layer in (8, 12):
        if layer in layers and step4_cache.exists():
            try:
                old = read_cache(step4_cache, uids, f"l{layer}")
            except SystemExit as error:
                print(f"Contrôle l{layer} contre le cache de l'étape 4 impossible : {error}")
                continue
            checks[f"l{layer}_entrainement_contre_etape4"] = mean_gap(read_cache(train_cache, uids, f"l{layer}"), old)
            print(f"l{layer} recalculé contre le cache de l'étape 4 : {checks[f'l{layer}_entrainement_contre_etape4']}", flush=True)

    held_out = held_out_speakers(index, positions, arguments.held_out_share, arguments.seed)
    is_held_out = common.corpus_speaker(index).isin(held_out).to_numpy()
    split = [(draw[~is_held_out[draw]], draw[is_held_out[draw]]) for draw in draws]
    seeds = [seed for committee in COMMITTEES.values() for seed in committee]
    tetes_folder = common.output_subdirectory(arguments, "tetes")
    diagnostic_cache = out / "plongements" / "diagnostic"
    diagnostic_uids = cache_uids(diagnostic_cache)
    scores_folder = common.output_subdirectory(arguments, "scores", "diagnostic")
    description: dict[str, Any] = {"reseau": "Best_LA_model_for_DF.pth figé", "alpha": ALPHA, "unites_cachees": arguments.hidden,
                                   "comites": COMMITTEES, "locuteurs_mis_de_cote": arguments.held_out_share,
                                   "controles": checks, "epoques": {}}

    for layer in layers:
        key = f"l{layer}"
        head_file = tetes_folder / f"tetes_{key}.joblib"
        if head_file.exists() and not arguments.force:
            fitted_heads = joblib.load(head_file)
            print(f"{key} : têtes déjà en cache ({head_file.name}), relance avec --force pour les refaire", flush=True)
        else:
            matrix = read_cache(train_cache, uids, key)
            rows = lambda wanted: matrix[row_of_position[wanted].to_numpy()]  # noqa: E731
            tasks = []
            for draw, (kept, validation) in enumerate(split):
                train, validation_pair = (rows(kept), labels[kept]), (rows(validation), labels[validation])
                tasks += [("mlp", SET_NAME, ALPHA, seed, draw, train, validation_pair, arguments) for seed in seeds]
            print(f"{key} : réglage du nombre d'époques, {len(tasks)} entraînements | {timer}", flush=True)
            tuning = pd.DataFrame(common.parallel_map(tuning_task, tasks, arguments.jobs))
            common.write_csv(tuning, tetes_folder / f"reglage_{key}.csv", index=False)
            epochs = tuning.set_index(["graine", "tirage"]).meilleure_epoque
            draw_data = [(rows(draw_positions), labels[draw_positions]) for draw_positions in draws]
            final_tasks = [("mlp", f"{key}_mlp_s{seed}", ALPHA, seed, int(epochs.loc[(seed, draw)]), draw,
                            draw_data[draw][0], draw_data[draw][1], arguments)
                           for seed in seeds for draw in range(len(draws))]
            print(f"{key} : têtes finales, {len(final_tasks)} entraînements | {timer}", flush=True)
            probes: dict[str, dict[int, Any]] = {}
            for name, draw, probe in common.parallel_map(final_task, final_tasks, arguments.jobs):
                probes.setdefault(name, {})[draw] = probe
            fitted_heads = {name: {"representation": key, "probes": [found[draw] for draw in sorted(found)]}
                            for name, found in probes.items()}
            joblib.dump(fitted_heads, head_file)
            description["epoques"][key] = {name: [int(epochs.loc[(int(name.rsplit("_s", 1)[1]), draw)]) for draw in range(len(draws))]
                                           for name in fitted_heads}
            del matrix
        features = read_cache(diagnostic_cache, diagnostic_uids, key)
        for committee, committee_seeds in COMMITTEES.items():
            probability = np.mean([head_probability(fitted_heads[f"{key}_mlp_s{seed}"], features) for seed in committee_seeds], axis=0)
            common.write_parquet(pd.DataFrame({"uid": diagnostic_uids.astype(str), "score": probability.astype(np.float32)}),
                                 scores_folder / f"{key}_{committee}.parquet")
        print(f"{key} : scores diagnostic des comités {', '.join(COMMITTEES)} ({len(diagnostic_uids)} extraits) | {timer}", flush=True)

    # Control: committee A of layer 8 against the five l8_scl025_mlp heads of step 11 (same recipe, same seeds)
    if arguments.step11_scores and 8 in layers:
        step11 = Path(arguments.step11_scores)
        names = [f"l8_scl025_mlp_s{seed}" for seed in COMMITTEES["A"]]
        if all((step11 / f"{name}.parquet").exists() for name in names):
            old = pd.concat([pd.read_parquet(step11 / f"{name}.parquet").drop_duplicates("uid").set_index("uid").score.rename(name)
                             for name in names], axis=1).mean(axis=1)
            new = pd.read_parquet(scores_folder / "l8_A.parquet").set_index("uid").score
            common_uids = new.index.intersection(old.index)
            gap = (new[common_uids] - old[common_uids]).abs()
            checks["l8_A_contre_etape11"] = {"extraits": int(len(common_uids)), "ecart_max": float(gap.max()), "ecart_moyen": float(gap.mean())}
            print(f"Comité A de l8 contre l8_scl025_mlp de l'étape 11 (moyenne des 5 graines) : {checks['l8_A_contre_etape11']}")
        else:
            print(f"Contrôle de l'étape 11 sauté : scores absents de {step11}")
    description["controles"] = checks
    description_file = tetes_folder / "tetes.json"
    if description_file.exists():
        previous = json.loads(description_file.read_text())
        previous["epoques"].update(description["epoques"])
        previous["controles"].update(checks)
        description = previous
    common.save_json(description, description_file)
    print("Écrit :", tetes_folder, "et", scores_folder, "|", timer)



# ================================================================ fusion


def logit(probability: pd.Series) -> pd.Series:
    clipped = probability.astype(float).clip(1e-7, 1 - 1e-7)
    return np.log(clipped / (1 - clipped))


def read_scores(path: str | Path) -> pd.Series:
    path = Path(path)
    if path.is_dir():
        frame = common.read_cached_parts(path)
        if frame is None:
            raise SystemExit(f"Aucune part_*.parquet dans {path}")
    elif path.exists():
        frame = pd.read_parquet(path)
    else:
        raise SystemExit(f"Scores absents : {path}")
    frame = frame[["uid", "score"]].drop_duplicates("uid")
    return frame.assign(uid=frame.uid.astype(str)).set_index("uid").score.astype(float)


def candidates(layers: list[int], with_witness: bool) -> dict[str, list[str]]:
    layer_sets = [[f"l{layer}"] for layer in layers]
    layer_sets += [["l8", "l10"], ["l8", "l12"], ["l8", "l10", "l12"]]
    if OPTIONAL_LAYER in layers:
        layer_sets += [[f"l{OPTIONAL_LAYER}", "l8", "l10", "l12"]]
    layer_sets = [members for members in layer_sets if all(int(member[1:]) in layers for member in members)]
    found = {"+".join(members): members for members in layer_sets}
    if with_witness:
        found[WITNESS] = [WITNESS]
        found.update({f"{WITNESS}+{'+'.join(members)}": [WITNESS] + members for members in layer_sets})
    return found


# Members of one committee as logits, side by side (index uid). The witness is the same for both committees.
def member_logits(score_folder: Path, layers: list[int], committee: str, witness: pd.Series | None) -> pd.DataFrame:
    columns = {f"l{layer}": logit(read_scores(score_folder / f"l{layer}_{committee}.parquet")) for layer in layers}
    if witness is not None:
        columns[WITNESS] = witness
    return pd.DataFrame(columns)


# Fused score: the witness weighs 1/2 and the mean of the layers 1/2; without witness, the plain mean of the layers.
def fuse(frame: pd.DataFrame, members: list[str], normalization: dict[str, dict[str, float]]) -> pd.Series:
    z = {member: (frame[member] - normalization[member]["moyenne"]) / normalization[member]["ecart_type"] for member in members}
    layers = [member for member in members if member != WITNESS]
    layer_mean = sum(z[member] for member in layers) / len(layers) if layers else None
    if WITNESS in members:
        return z[WITNESS] if layer_mean is None else 0.5 * z[WITNESS] + 0.5 * layer_mean
    return layer_mean


def eer_table(clips: pd.DataFrame, names: list[str], arguments: argparse.Namespace, pairs: list[tuple[str, str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    from finetune_eval import eer_draws, group_rows, interval

    eer_rows, difference_rows = [], []
    for group, _ in EVALUATION_GROUPS:
        frame = group_rows(clips, group)
        if frame.empty or frame.label.nunique() < 2:
            continue
        point, draws = eer_draws(frame, names, arguments.n_boot, arguments.bootstrap_seed)
        for name in names:
            lower, upper = interval(draws[name])
            eer_rows.append({"modele": name, "groupe": group, "extraits": len(frame), "locuteurs": frame.speaker.nunique(),
                             "eer": point[name], "eer_ic_bas": lower, "eer_ic_haut": upper})
        for first, second in pairs:
            lower, upper = interval(draws[first] - draws[second])
            difference_rows.append({"difference": f"{first} − {second}", "groupe": group, "points": point[first] - point[second],
                                    "ic_bas": lower, "ic_haut": upper})
    return pd.DataFrame(eer_rows), pd.DataFrame(difference_rows)


def markdown_tables(eers: pd.DataFrame, differences: pd.DataFrame) -> str:
    from finetune_eval import with_interval

    titles = dict(EVALUATION_GROUPS)
    groups = [group for group, _ in EVALUATION_GROUPS if group in set(eers.groupe)]
    header = "| {} | " + " | ".join(titles[group] for group in groups) + " |"
    rule = "|---" * (len(groups) + 1) + "|"
    eer_of = eers.set_index(["modele", "groupe"])
    lines = [header.format("Modèle"), rule]
    for name in dict.fromkeys(eers.modele):
        lines.append(f"| {name} | " + " | ".join(with_interval(eer_of.loc[(name, group), "eer"],
                                                               (eer_of.loc[(name, group), "eer_ic_bas"], eer_of.loc[(name, group), "eer_ic_haut"]))
                                                 for group in groups) + " |")
    if not differences.empty:
        difference_of = differences.set_index(["difference", "groupe"])
        lines += ["", "Différences appariées (points d'EER, négatif = EER plus bas)", "", header.format("Différence"), rule]
        for name in dict.fromkeys(differences.difference):
            lines.append(f"| {name} | " + " | ".join(with_interval(difference_of.loc[(name, group), "points"],
                                                                   (difference_of.loc[(name, group), "ic_bas"], difference_of.loc[(name, group), "ic_haut"]), sign=True)
                                                     for group in groups) + " |")
    return "\n".join(lines)


def clip_frame(clips_path: str | Path) -> pd.DataFrame:
    clips = mlitw_clips(clips_path)
    return clips[["uid", "corpus", "label", "speaker", "language"]].reset_index(drop=True)


def choose(arguments: argparse.Namespace) -> None:
    out = Path(arguments.out)
    rule_path = out / RULE_FILE
    final_report = out / "resume" / "161_couches_finale.md"
    if final_report.exists():
        raise SystemExit(f"{final_report} existe déjà : la partie finale a été lue, la règle ne peut plus changer")
    if rule_path.exists() and not arguments.force:
        raise SystemExit(f"{rule_path} existe déjà (relance avec --force tant que la partie finale n'a pas été lue)")
    layers = parse_layers(arguments.layers)
    score_folder = out / "scores" / "diagnostic"
    witness = logit_free(read_scores(arguments.witness)) if arguments.witness else None
    clips = clip_frame(arguments.clips)
    found = candidates(layers, witness is not None)

    columns, normalization = {}, {}
    for committee in COMMITTEES:
        members = member_logits(score_folder, layers, committee, witness)
        members = members.reindex(clips.uid)
        missing = int(members.isna().any(axis=1).sum())
        if missing:
            raise SystemExit(f"Comité {committee} : {missing} extraits ML-ITW diagnostic sans score")
        normalization[committee] = {member: {"moyenne": float(members[member].mean()), "ecart_type": float(members[member].std())}
                                    for member in members}
        for name, member_list in found.items():
            if name == WITNESS and committee != "A":
                continue
            column = name if name == WITNESS else f"{name} [{committee}]"
            columns[column] = fuse(members, member_list, normalization[committee]).to_numpy()
    frame = pd.concat([clips, pd.DataFrame(columns)], axis=1)

    labels = frame.label.to_numpy()
    point_a = {name: common.compute_eer(labels, frame[name if name == WITNESS else f"{name} [A]"].to_numpy()) for name in found}
    chosen = min(found, key=lambda name: (round(point_a[name], 6), len(found[name])))
    names = list(columns)
    pairs = []
    if witness is not None:
        pairs += [(f"{chosen} [{committee}]", WITNESS) for committee in COMMITTEES if chosen != WITNESS]
    pairs += [(f"l{layer} [A]", "l8 [A]") for layer in layers if layer != 8]
    if chosen != WITNESS and chosen != "l8":
        pairs += [(f"{chosen} [{committee}]", f"l8 [{committee}]") for committee in COMMITTEES]
    eers, differences = eer_table(frame, names, arguments, list(dict.fromkeys(pairs)))
    common.write_csv(eers, common.output_subdirectory(arguments, "E16_couches") / "eer_diagnostic.csv", index=False)
    common.write_csv(differences, common.output_subdirectory(arguments, "E16_couches") / "differences_diagnostic.csv", index=False)

    rule = {"choisie": chosen, "membres": found[chosen], "fixee_le": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
            "critere": "plus bas EER ponctuel sur ML-ITW diagnostic, comité A (à égalité, le moins de membres)",
            "poids": "témoin 1/2 et moyenne des couches 1/2 ; sans témoin, moyenne simple des couches",
            "normalisation": "logit centré-réduit avec la moyenne et l'écart-type sur ML-ITW diagnostic",
            "constantes": normalization, "eer_diagnostic_A": point_a[chosen],
            "eer_diagnostic_A_par_candidat": point_a, "temoin": arguments.witness, "couches": layers}
    common.save_json(rule, rule_path)

    text = f"""
## Étape 16, couches du modèle figé et fusion de couches, partie diagnostic d'ML-ITW

- Réseau Best_LA_model_for_DF.pth figé, sortie des couches {', '.join(f'l{layer}' for layer in layers)} moyennée dans le temps.
  Têtes MLP de l8_scl025_mlp (étape 11), alpha 0,1, comité A = graines 0 à 4, comité B = graines 5 à 9.
- Fusion : logits centrés-réduits sur ML-ITW diagnostic, moyenne des couches ; avec c8_mlp_temoin, témoin 1/2 et couches 1/2.
- ML-ITW diagnostic : {len(frame)} extraits, {frame.speaker.nunique()} locuteurs. IC 95 % par bootstrap sur les locuteurs
  ({arguments.n_boot} tirages, graine {arguments.bootstrap_seed}), mêmes tirages pour tous, différences appariées.
- **Règle retenue avant la partie finale : {chosen}** (comité A, EER diagnostic {100 * point_a[chosen]:.1f} %),
  écrite dans {RULE_FILE}. Ce chiffre est optimiste, il a servi au choix ; la partie finale le juge.

{markdown_tables(eers, differences)}
"""
    common.write_summary_fragment(arguments, "160_couches_diagnostic", text)
    print(text)
    print("Règle écrite :", rule_path)


# The witness is already a logit (c8_mlp_temoin); a parquet of probabilities is refused.
def logit_free(scores: pd.Series) -> pd.Series:
    if scores.min() >= 0 and scores.max() <= 1:
        raise SystemExit("Les scores du témoin ressemblent à des probabilités : attendu les logits de c8_mlp_temoin")
    return scores


def final(arguments: argparse.Namespace) -> None:
    import joblib

    timer = common.Timer()
    out = Path(arguments.out)
    rule_path = out / RULE_FILE
    if not rule_path.exists():
        raise SystemExit(f"{rule_path} absent : lance choose d'abord, la règle se fixe sur la partie diagnostic")
    rule = json.loads(rule_path.read_text())
    layers = rule["couches"]
    if WITNESS in rule["membres"] and not arguments.witness_final:
        raise SystemExit("La règle contient c8_mlp_temoin : --witness-final (ses scores de la partie finale, étape 15) est requis")
    if arguments.witness_final and rule["temoin"] is None:
        print("Règle fixée sans témoin : --witness-final ignoré")
        arguments.witness_final = None

    # ---- scores of the final part (heads already fitted, nothing tuned here)
    final_cache = out / "plongements" / "finale"
    final_uids = cache_uids(final_cache)
    final_scores = common.output_subdirectory(arguments, "scores", "finale")
    for layer in layers:
        key = f"l{layer}"
        fitted_heads = joblib.load(out / "tetes" / f"tetes_{key}.joblib")
        features = read_cache(final_cache, final_uids, key)
        for committee, committee_seeds in COMMITTEES.items():
            probability = np.mean([head_probability(fitted_heads[f"{key}_mlp_s{seed}"], features) for seed in committee_seeds], axis=0)
            common.write_parquet(pd.DataFrame({"uid": final_uids.astype(str), "score": probability.astype(np.float32)}),
                                 final_scores / f"{key}_{committee}.parquet")
        print(f"{key} : scores de la partie finale ({len(final_uids)} extraits) | {timer}", flush=True)

    tables = {}
    witness_parts = {"diagnostic": rule["temoin"], "finale": arguments.witness_final}
    for table, folders in (("finale", ["finale"]), ("complet", ["diagnostic", "finale"])):
        clips = pd.concat([clip_frame(arguments.final_clips if folder == "finale" else arguments.clips) for folder in folders], ignore_index=True)
        columns = {}
        for committee in COMMITTEES:
            parts = []
            for folder in folders:
                witness = logit_free(read_scores(witness_parts[folder])) if witness_parts[folder] and arguments.witness_final else None
                parts.append(member_logits(out / "scores" / folder, layers, committee, witness))
            members = pd.concat(parts).reindex(clips.uid)
            missing = int(members.isna().any(axis=1).sum())
            if missing:
                raise SystemExit(f"[{table}] comité {committee} : {missing} extraits sans score")
            constants = rule["constantes"][committee]
            if WITNESS in members and committee == "A":
                columns[WITNESS] = members[WITNESS].to_numpy()
            for layer in layers:
                columns[f"l{layer} [{committee}]"] = members[f"l{layer}"].to_numpy()
            if rule["choisie"] != WITNESS and rule["choisie"] not in [f"l{layer}" for layer in layers]:
                columns[f"{rule['choisie']} [{committee}]"] = fuse(members, rule["membres"], constants).to_numpy()
        frame = pd.concat([clips, pd.DataFrame(columns)], axis=1)
        chosen_columns = [WITNESS] if rule["choisie"] == WITNESS else [f"{rule['choisie']} [{committee}]" for committee in COMMITTEES]
        pairs = []
        if WITNESS in columns:
            pairs += [(column, WITNESS) for column in chosen_columns if column != WITNESS]
        pairs += [(f"l{layer} [A]", "l8 [A]") for layer in layers if layer != 8]
        pairs += [(column, f"l8 [{column[-2]}]") for column in chosen_columns if column != WITNESS and not column.startswith("l8 [")]
        names = list(columns)
        eers, differences = eer_table(frame, names, arguments, list(dict.fromkeys(pairs)))
        common.write_csv(eers, common.output_subdirectory(arguments, "E16_couches") / f"eer_{table}.csv", index=False)
        common.write_csv(differences, common.output_subdirectory(arguments, "E16_couches") / f"differences_{table}.csv", index=False)
        tables[table] = (len(frame), frame.speaker.nunique(), markdown_tables(eers, differences))
        print(f"[{table}] {len(frame)} extraits, {frame.speaker.nunique()} locuteurs | {timer}", flush=True)

    text = f"""
## Étape 16, couches du modèle figé et fusion de couches, partie finale d'ML-ITW

- Règle fixée le {rule['fixee_le']} sur la partie diagnostic, avant cette lecture : **{rule['choisie']}**
  (EER diagnostic du comité A {100 * rule['eer_diagnostic_A']:.1f} %, chiffre optimiste puisqu'il a servi au choix).
- Constantes de normalisation de la partie diagnostic, appliquées telles quelles. Têtes de la partie diagnostic, rien
  n'est réentraîné ni réglé ici. Comité A = graines 0 à 4, comité B = graines 5 à 9.
- IC 95 % par bootstrap sur les locuteurs ({arguments.n_boot} tirages, graine {arguments.bootstrap_seed}), différences appariées.

### Partie finale ({tables['finale'][0]} extraits, {tables['finale'][1]} locuteurs)

{tables['finale'][2]}

### ML-ITW complet, diagnostic + finale ({tables['complet'][0]} extraits, {tables['complet'][1]} locuteurs)

{tables['complet'][2]}
"""
    common.write_summary_fragment(arguments, "161_couches_finale", text)
    print(text)



# ================================================================ main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def add_training(command_parser: argparse.ArgumentParser) -> None:
        command_parser.add_argument("--corpus-out", required=True, help="dossier analyse_corpus (échantillons et cache de l'étape 4)")
        command_parser.add_argument("--samples", default=None, help="défaut : <corpus-out>/resultats/E2_echantillons")
        command_parser.add_argument("--buckets", type=int, default=2)

    def add_layers(command_parser: argparse.ArgumentParser) -> None:
        command_parser.add_argument("--layers", default=DEFAULT_LAYERS, help="couches du transformeur, ex. 6,8,10,12")

    train_parser = common.add_common_arguments(commands.add_parser("extract-train"), with_model_options=True)
    add_training(train_parser)
    add_layers(train_parser)
    train_parser.add_argument("--la-root", required=True)
    train_parser.add_argument("--spoofceleb-list", required=True, help="listes/C2.csv")
    train_parser.add_argument("--spoofceleb-root", required=True)
    train_parser.add_argument("--save-every", type=int, default=400)

    eval_parser = common.add_common_arguments(commands.add_parser("extract-eval"), with_model_options=True)
    add_layers(eval_parser)
    eval_parser.add_argument("--clips", required=True, help="extraits.parquet (seuls les extraits ML-ITW sont passés)")
    eval_parser.add_argument("--name", required=True, choices=["diagnostic", "finale"])
    eval_parser.add_argument("--save-every", type=int, default=1000)

    heads_parser = common.add_common_arguments(commands.add_parser("heads"))
    add_training(heads_parser)
    add_layers(heads_parser)
    heads_parser.add_argument("--held-out-share", type=float, default=0.2)
    heads_parser.add_argument("--hidden", type=int, default=256)
    heads_parser.add_argument("--learning-rate", type=float, default=1e-3)
    heads_parser.add_argument("--batch-size", type=int, default=256)
    heads_parser.add_argument("--max-epochs", type=int, default=100)
    heads_parser.add_argument("--patience", type=int, default=10)
    heads_parser.add_argument("--jobs", type=int, default=1)
    heads_parser.add_argument("--step11-scores", default=None, help="etape7/evaluation/E11_tete/scores (contrôle du comité A de l8)")
    heads_parser.add_argument("--force", action="store_true", help="refait les têtes déjà en cache")

    for name in ("choose", "final"):
        command_parser = common.add_common_arguments(commands.add_parser(name))
        command_parser.add_argument("--clips", required=True, help="extraits.parquet de la partie diagnostic")
        command_parser.add_argument("--n-boot", type=int, default=1000)
        command_parser.add_argument("--bootstrap-seed", type=int, default=7030)
        if name == "choose":
            add_layers(command_parser)
            command_parser.add_argument("--witness", default=None, help="scores diagnostic de c8_mlp_temoin (logits)")
            command_parser.add_argument("--force", action="store_true", help="réécrit la règle (refusé après la lecture de la finale)")
        else:
            command_parser.add_argument("--final-clips", required=True, help="extraits.parquet de la partie finale")
            command_parser.add_argument("--witness-final", default=None, help="scores de c8_mlp_temoin sur la partie finale (étape 15)")

    arguments = parser.parse_args()
    common.seed_everything(arguments.seed)
    {"extract-train": extract_train, "extract-eval": extract_eval, "heads": heads, "choose": choose,
     "final": final}[arguments.command](arguments)


if __name__ == "__main__":
    main()
