"""Étape 20. Combler l'écart labo-terrain de c8_mlp_temoin sur ML-ITW diagnostic sans toucher au réseau. (<out>/E20_adaptation/)

Point de départ (étape 19, bloc B) : une sonde linéaire sur la couche 8 du réseau de c8_mlp_temoin, entraînée dans ML-ITW
diagnostic avec des plis groupés par locuteur, descend à 11-16 % d'EER, quand la tête du modèle donne 21,8 %. Deux
questions, sur la partie diagnostic seulement (la partie finale n'est jamais lue ici, aucun choix de modèle n'en dépend).

Bloc A, courbe few-shot (fewshot). Combien de locuteurs étiquetés du terrain faut-il pour battre la tête du modèle ?
  - 5 plis externes groupés par locuteur (probes.speaker_folds, graine 7030) : les locuteurs testés ne sont jamais vus.
  - Dans la partie entraînement de chaque pli, k locuteurs par classe, tirés au hasard : les vrais de k locuteurs ayant
    des vrais et les faux de k locuteurs ayant des faux (tirages indépendants, un locuteur peut tomber dans les deux).
    k dans --speakers, plus « tous » (toute la partie entraînement, un seul tirage). --draws tirages par k.
  - Sonde de probes.py (StandardScaler, régression logistique à classes pondérées). Les scores hors pli des 5 plis d'un
    même tirage sont mis ensemble : un EER par tirage, sur les 17 050 extraits. Pas de moyenne des scores entre tirages
    (elle utiliserait plus de locuteurs que k) : médiane, plus bas et plus haut des EER des tirages.
  - « tous » : IC 95 % par bootstrap sur les locuteurs, et différence appariée avec la tête du modèle (--model-scores).
  - Contrôles de raccourcis, même procédure : « niveau seul » (une variable, le niveau RMS de l'extrait en dBFS) et
    « plateforme seule » (indicatrices de plateforme), et, si une représentation extraite après normalisation du niveau
    est donnée (extract --level-dbfs), la différence appariée avec la même représentation sans normalisation.
    Pour « tous », EER par plateforme (plateformes ayant au moins --min-per-class extraits par classe).

Bloc B, adaptation sans étiquettes (adapt). La tête du modèle, inchangée, notée sur la couche 8 d'ML-ITW rapprochée de la
distribution des données de labo, sans aucune étiquette d'ML-ITW.
  - Source : couche 8 du même réseau sur des extraits de labo jamais vus à l'entraînement (extract --source : ASVspoof
    eval de l'échantillon de l'étape 5, dans le paquet audio, et la liste SpoofCeleb eval de l'étape 7), autant de vrais
    que de faux par corpus (sous-échantillon, graine 7030), pour que la proportion de faux ne déplace pas la moyenne.
  - Méthodes : centrage (x − μ_T + μ_S), standardisation (par dimension), CORAL (covariances, avec rétrécissement
    --shrinkage × trace/d vers l'identité). Avec une tête linéaire, le centrage ne change pas l'EER (contrôle).
  - Inductif (verdict) : statistiques d'ML-ITW calculées sur les autres locuteurs (5 plis groupés par locuteur, sans
    étiquette). Transductif : sur tous les extraits. Secondaire : standardisation par plateforme (transductive).
  - Règle fixée avant les résultats, sur la version inductive : une méthode aide si Δ EER < −--seed-gap (1,4 point) et si
    l'IC de Δ ne touche pas 0, nuit si Δ > +1,4 point et IC au-dessus de 0, sinon « pas au-delà du bruit ».
  - Calibration : seuil EER de la tête sur ASVspoof eval de la source (sans adaptation), vrais rejetés et faux acceptés
    sur ML-ITW avec chaque méthode.

Contrôle de l'étape 19 (controle). L'extraction 7a donnait un écart maximal de 2,18e-2 entre le score de la tête sur la
couche 8 extraite et les scores de l'étape 14 (écart moyen 1,84e-3). Distribution de l'écart, les extraits les plus
éloignés (durée, niveau, langue, plateforme), et la tête recalculée sur CPU à partir de la couche 8 en cache.

Commandes
  extract   (GPU) couche 8 du réseau d'un modèle coupé, avec le niveau RMS (dBFS) et la durée de l'audio décodé ;
            --target : les extraits ML-ITW d'une liste (extraits.parquet), --source : les extraits de labo ; option
            --level-dbfs (degrade_itw.niveau_rms avant la coupe, comme finetune_eval.py score --level-dbfs).
            Cache <out>/plongements/<nom>/part_*.npz (uid, l8, score, rms_dbfs, duree) et extraits.parquet.
  controle  (CPU) contrôle de l'extraction de l'étape 19, resume/202_controle.md.
  fewshot   (CPU) bloc A, E20_adaptation/fewshot_*.csv, fewshot_courbe.png, resume/200_fewshot.md.
  adapt     (CPU) bloc B, E20_adaptation/adaptation_*.csv, resume/201_adaptation.md.

Exemple :
  python analysis/etape20_adaptation.py extract --target --out <drive>/etape20 --clips <...>/extraits.parquet \\
      --ssl-repo ... --weights poids/Best_LA_model_for_DF.pth --truncated-model c8_niveau=<...>/retenu.pth --level-dbfs -23
  python analysis/etape20_adaptation.py fewshot --out <drive>/etape20 --clips <...>/extraits.parquet \\
      --platforms <drive>/mlitw_plateformes.csv --representation c8_mlp_temoin=<drive>/etape19/B/plongements/c8_mlp_temoin \\
      --representation tak=<drive>/etape16/plongements/diagnostic --level-representation c8_niveau=<drive>/etape20/plongements/c8_niveau \\
      --model-scores c8_mlp_temoin=<drive>/etape14/evaluation/E7_finetuning/scores/evaluation/c8_mlp_temoin --jobs 8
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import common
import finetune_eval

warnings.filterwarnings("ignore", category=UserWarning)

OUTPUT_DIRECTORY = "E20_adaptation"
REPRESENTATION_KEY = "l8"
LEVEL_KEY = "rms_dbfs"
DURATION_KEY = "duree"
CLIPS_NAME = "extraits.parquet"
SOURCE_CORPORA = ["asv19_eval", "scl_eval"]
CORPUS_TITLE = {"asv19_eval": "ASVspoof eval", "scl_eval": "SpoofCeleb eval", "mlitw": "ML-ITW diagnostic"}
ALL = "tous"
LEVEL_ONLY = "niveau seul"
PLATFORM_ONLY = "plateforme seule"
ADAPTATION_METHODS = ["aucune", "centrage", "standardisation", "coral"]



# ================================================================ shared


def parse_named(specifications: list[str] | None, option: str) -> dict[str, str]:
    named: dict[str, str] = {}
    for specification in specifications or []:
        name, separator, path = specification.partition("=")
        if not separator or not name or not path:
            raise SystemExit(f"{option} mal écrit : {specification} (attendu nom=chemin)")
        if name in named:
            raise SystemExit(f"{option} : {name} donné deux fois")
        named[name] = path
    return named


# Every array of a cache folder (part_*.npz), one row per uid (first occurrence kept), as a dict of arrays.
def read_cache(folder: str | Path, keys: list[str]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    parts = [np.load(path, allow_pickle=True) for path in sorted(Path(folder).glob("part_*.npz"))]
    if not parts:
        raise SystemExit(f"Aucune part_*.npz dans {folder}")
    # Parts without every key are skipped (as linear_head.cached_features); missing uids are caught by aligned()
    parts = [part for part in parts if all(key in part.files for key in keys)]
    if not parts:
        raise SystemExit(f"{folder} : aucune part n'a les clés {keys} (refaire extract de l'étape 20 ?)")
    uids = np.concatenate([part["uid"] for part in parts]).astype(str)
    _, first = np.unique(uids, return_index=True)
    first = np.sort(first)
    return uids[first], {key: np.concatenate([part[key] for part in parts])[first] for key in keys}


# Rows of the cache in the order of the given uids (SystemExit if one is missing).
def aligned(cache_uids: np.ndarray, arrays: dict[str, np.ndarray], uids: list[str] | np.ndarray, folder: str) -> dict[str, np.ndarray]:
    position = pd.Series(np.arange(len(cache_uids)), index=cache_uids)
    rows = position.reindex(np.asarray(uids, dtype=str))
    if rows.isna().any():
        raise SystemExit(f"{folder} : {int(rows.isna().sum())} extraits sur {len(rows)} absents du cache "
                         f"(par exemple {rows.index[rows.isna()][0]})")
    rows = rows.to_numpy().astype(int)
    return {key: values[rows] for key, values in arrays.items()}


def representation_features(folder: str, uids: list[str], key: str = REPRESENTATION_KEY) -> np.ndarray:
    cache_uids, arrays = read_cache(folder, [key])
    features = aligned(cache_uids, arrays, uids, folder)[key].astype(np.float32)
    if not np.isfinite(features).all():
        raise SystemExit(f"{folder} : valeurs non finies dans {key}")
    return features


def model_scores_frame(frame: pd.DataFrame, model_scores: dict[str, str]) -> pd.DataFrame:
    from etape15_finale import read_scores

    scores = pd.DataFrame(index=frame.index)
    for name, path in model_scores.items():
        values = frame.uid.map(read_scores(path))
        if values.isna().any():
            raise SystemExit(f"{name} : {int(values.isna().sum())} extraits sans score dans {path}")
        scores[name] = values.to_numpy()
    return scores


# EER and its interval for one score column of a frame (speaker bootstrap of finetune_eval.eer_draws).
def eer_with_interval(frame: pd.DataFrame, column: str, draws: int, seed: int) -> tuple[float, tuple[float, float], pd.Series]:
    point, bootstrap = finetune_eval.eer_draws(frame, [column], draws, seed)
    return float(point[column]), finetune_eval.interval(bootstrap[column]), bootstrap[column]


def percent(value: float) -> str:
    return "—" if not np.isfinite(value) else f"{100 * value:.1f}"


def with_interval(value: float, bounds: tuple[float, float], sign: bool = False) -> str:
    return finetune_eval.with_interval(value, bounds, sign=sign)



# ================================================================ extract (GPU)


class LevelAudioDataset:
    """Model input of eval_eer (64 600 samples, repeated), after an optional RMS level; also the RMS level (dBFS) and
    the duration (s) of the decoded 16 kHz audio before any change."""

    def __init__(self, paths: list[str], level_dbfs: float | None) -> None:
        self.paths, self.level_dbfs = list(paths), level_dbfs

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, position: int):
        import torch
        import degrade_itw

        waveform, _, _ = common.read_waveform(self.paths[position], common.SAMPLE_RATE)
        level = float(20 * np.log10(np.sqrt(np.mean(np.square(waveform, dtype=np.float64))) + 1e-10))
        duration = len(waveform) / common.SAMPLE_RATE
        if self.level_dbfs is not None:
            waveform = degrade_itw.niveau_rms(waveform, dbfs=self.level_dbfs)
        model_input = common.eval_eer.pad(np.asarray(waveform, dtype=np.float32))
        return torch.tensor(model_input, dtype=torch.float32), position, level, duration


def target_clips(path: str) -> pd.DataFrame:
    from etape19_langue import mlitw_clips

    clips = mlitw_clips(path)
    if "partie" in clips and (clips.partie != "diagnostic").any():
        raise SystemExit("La liste contient des extraits hors de la partie diagnostic d'ML-ITW")
    if (clips.racine != "mlitw").any():
        raise SystemExit("La liste contient des extraits ML-ITW hors Hugging Face")
    return clips


def source_clips(arguments: argparse.Namespace) -> pd.DataFrame:
    from etape19_interventions import spoofceleb_eval_clips, step5_clips

    if not arguments.pack or not arguments.spoofceleb_list or not arguments.spoofceleb_root or not arguments.step5_clips:
        raise SystemExit("--source : --step5-clips, --pack, --spoofceleb-list et --spoofceleb-root")
    asvspoof = step5_clips(arguments.step5_clips, Path(arguments.pack))
    asvspoof = asvspoof[asvspoof.corpus == "asv19_eval"]
    spoofceleb = spoofceleb_eval_clips(arguments.spoofceleb_list, Path(arguments.spoofceleb_root), 10**9, arguments.seed)
    clips = pd.concat([asvspoof, spoofceleb], ignore_index=True).sort_values(["corpus", "uid"]).reset_index(drop=True)
    missing = [path for path in clips.chemin if not Path(path).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} fichiers audio absents, par exemple {missing[0]}")
    return clips


def extract(arguments: argparse.Namespace) -> None:
    import torch
    import truncated_model
    from extract_embeddings import cached_uids, save_embedding_part

    timer = common.Timer()
    if arguments.target == arguments.source:
        raise SystemExit("extract : --target ou --source, un seul")
    named = parse_named(arguments.truncated_model, "--truncated-model")
    if len(named) != 1:
        raise SystemExit("extract : un seul --truncated-model nom=retenu.pth")
    (name, weights), = named.items()
    cache_folder = common.output_subdirectory(arguments, "plongements", name)
    finetune_eval.check_normalization(cache_folder, arguments.level_dbfs)
    clips = target_clips(arguments.clips) if arguments.target else source_clips(arguments)
    if arguments.limit:
        clips = clips.groupby(["corpus", "label"], group_keys=False).head(arguments.limit).reset_index(drop=True)
    kept_columns = [column for column in ("uid", "corpus", "label", "speaker", "language") if column in clips]
    common.write_parquet(clips[kept_columns], cache_folder / CLIPS_NAME)
    clips = clips[~clips.uid.isin(cached_uids(cache_folder))].reset_index(drop=True)
    level_text = f", niveau RMS imposé {arguments.level_dbfs} dBFS" if arguments.level_dbfs is not None else ""
    print(f"{name} : {len(clips)} extraits à passer dans le réseau{level_text} | {timer}", flush=True)
    if len(clips):
        if arguments.target:
            finetune_eval.check_mlitw_order(clips, arguments.seed)
        device = common.detect_device(arguments.device)
        model = truncated_model.load_truncated(arguments.ssl_repo, arguments.weights, weights, arguments.truncated_layers, device)
        if not hasattr(model, "embed"):
            raise SystemExit(f"{weights} garde AASIST : pas de représentation d'entrée de tête à extraire")
        from torch.utils.data import DataLoader
        loader = DataLoader(LevelAudioDataset(clips.chemin.tolist(), arguments.level_dbfs), batch_size=arguments.batch,
                            shuffle=False, num_workers=arguments.workers)
        part_number = len(list(cache_folder.glob("part_*.npz")))
        empty = lambda: {"uid": [], REPRESENTATION_KEY: [], "score": [], LEVEL_KEY: [], DURATION_KEY: []}  # noqa: E731
        buffer, done, start = empty(), 0, time.time()
        with torch.no_grad():
            for waveforms, positions, levels, durations in loader:
                embedding = model.embed(waveforms.to(device))
                buffer["uid"] += clips.uid.iloc[positions.numpy()].tolist()
                buffer[REPRESENTATION_KEY].append(embedding.float().cpu().numpy())
                buffer["score"].append(model.head(embedding).float().cpu().numpy().ravel())
                buffer[LEVEL_KEY].append(levels.numpy().astype(np.float32))
                buffer[DURATION_KEY].append(durations.numpy().astype(np.float32))
                done += len(waveforms)
                if len(buffer["uid"]) >= arguments.save_every:
                    save_embedding_part(cache_folder, part_number, buffer)
                    part_number, buffer = part_number + 1, empty()
                    print(f"{done}/{len(clips)} ({done / (time.time() - start):.1f} extraits/s) | {timer}", flush=True)
        if buffer["uid"]:
            save_embedding_part(cache_folder, part_number, buffer)
    print("Écrit :", cache_folder, "|", timer)



# ================================================================ head of the model (CPU)


# The head of a truncated run (linear or committee of MLPs), read from its retenu.pth, on the CPU.
def load_head(run_weights: str):
    import torch
    import truncated_model

    state = {key.removeprefix("module."): value for key, value in torch.load(run_weights, map_location="cpu").items()}
    if "out_layer.weight" in state:
        raise SystemExit(f"{run_weights} garde AASIST : pas de tête sur la couche 8")
    head = truncated_model.head_from_state(state) or torch.nn.Linear(1024, 1)
    head.load_state_dict({key[len("head."):]: value for key, value in state.items() if key.startswith("head.")})
    return head.eval()


def head_scores(head, features: np.ndarray, batch: int = 4096) -> np.ndarray:
    import torch

    with torch.no_grad():
        return np.concatenate([head(torch.from_numpy(np.ascontiguousarray(features[start:start + batch], dtype=np.float32)))
                               .double().numpy().ravel() for start in range(0, len(features), batch)])


def is_linear(head) -> bool:
    import torch
    return isinstance(head, torch.nn.Linear)



# ================================================================ controle (CPU)


def controle(arguments: argparse.Namespace) -> None:
    from etape15_finale import read_scores
    from etape19_langue import probe_frame

    timer = common.Timer()
    frame = probe_frame(arguments)
    cache_uids, arrays = read_cache(arguments.cache, [REPRESENTATION_KEY, "score"])
    cached = aligned(cache_uids, arrays, frame.uid.tolist(), arguments.cache)
    known = frame.uid.map(read_scores(arguments.check_scores))
    if known.isna().any():
        raise SystemExit(f"{int(known.isna().sum())} extraits sans score dans {arguments.check_scores}")
    frame["score_extrait"] = cached["score"].astype(float)
    frame["score_modele"] = known.to_numpy()
    frame["ecart"] = (frame.score_extrait - frame.score_modele).abs()
    lines = ["## Étape 20, contrôle de l'extraction 7a de l'étape 19 (couche 8 de c8_mlp_temoin, ML-ITW diagnostic)", "",
             f"- {len(frame)} extraits. Écart = |score de la tête sur la couche 8 extraite (étape 19) − score du modèle "
             "(étape 14)|.", ""]
    quantiles = frame.ecart.quantile([0.5, 0.9, 0.99, 0.999, 1.0])
    lines += ["| Médiane | 90 % | 99 % | 99,9 % | Maximum | Extraits > 1e-2 | Extraits > 5e-3 |", "|---|---|---|---|---|---|---|",
              "| " + " | ".join(f"{value:.2e}" for value in quantiles) + f" | {int((frame.ecart > 1e-2).sum())} | "
              f"{int((frame.ecart > 5e-3).sum())} |", ""]
    labels = frame.label.to_numpy()
    eer_model, eer_extracted = (common.compute_eer(labels, frame[column].to_numpy()) for column in ("score_modele", "score_extrait"))
    spread = float(frame.score_modele.std())
    lines += [f"- Échelle : écart-type des scores du modèle {spread:.2f}, l'écart maximal en vaut {100 * frame.ecart.max() / spread:.2f} %. "
              f"EER avec les scores du modèle {percent(eer_model)} %, avec les scores de la couche 8 extraite "
              f"{percent(eer_extracted)} % (différence {100 * (eer_extracted - eer_model):+.2f} point).", ""]
    if arguments.weights_run:
        recomputed = head_scores(load_head(arguments.weights_run), cached[REPRESENTATION_KEY])
        head_gap = np.abs(recomputed - frame.score_extrait.to_numpy())
        lines += [f"- Tête recalculée sur CPU à partir de la couche 8 en cache : écart maximal {head_gap.max():.2e} avec le "
                  "score écrit à l'extraction (la tête n'y est pour rien si cet écart est minuscule).", ""]
    if arguments.info_cache:
        info_uids, info = read_cache(arguments.info_cache, [LEVEL_KEY, DURATION_KEY])
        info = aligned(info_uids, info, frame.uid.tolist(), arguments.info_cache)
        frame["niveau_dbfs"], frame["duree_s"] = info[LEVEL_KEY], info[DURATION_KEY]
        frame["entree_repetee"] = frame.duree_s * common.SAMPLE_RATE < common.MODEL_INPUT_SAMPLES
        correlation = frame[["ecart", "duree_s", "niveau_dbfs"]].corr(method="spearman").ecart
        lines += [f"- Corrélation de rang de l'écart avec la durée : {correlation.duree_s:+.2f}, avec le niveau : "
                  f"{correlation.niveau_dbfs:+.2f}. Écart médian, extraits plus courts que l'entrée (répétés) : "
                  f"{frame[frame.entree_repetee].ecart.median():.2e} ({int(frame.entree_repetee.sum())} extraits), "
                  f"autres : {frame[~frame.entree_repetee].ecart.median():.2e}.", ""]
    worst = frame.sort_values("ecart", ascending=False).head(arguments.top)
    columns = ["uid", "label", "language", "platform", "score_modele", "score_extrait", "ecart"]
    columns += [column for column in ("duree_s", "niveau_dbfs") if column in worst]
    lines += [f"Les {arguments.top} extraits les plus éloignés", "", "| " + " | ".join(columns) + " |",
              "|" + "---|" * len(columns)]
    for row in worst[columns].itertuples(index=False):
        lines.append("| " + " | ".join(f"{value:.4g}" if isinstance(value, float) else str(value) for value in row) + " |")
    output_directory = common.output_subdirectory(arguments, OUTPUT_DIRECTORY)
    common.write_csv(frame.drop(columns=[c for c in ("entree_repetee",) if c in frame]), output_directory / "controle_7a.csv", index=False)
    common.write_summary_fragment(arguments, "202_controle", "\n".join(lines))
    print("\n".join(lines))
    print("Écrit :", output_directory, "|", timer)



# ================================================================ fewshot (CPU)


def speaker_counts(text: str) -> list[int]:
    counts = sorted({int(value) for value in text.split(",") if value.strip()})
    if not counts or counts[0] < 1:
        raise SystemExit("--speakers : entiers positifs séparés par des virgules")
    return counts


# Training rows of one draw: the bona fide clips of k bona fide speakers and the spoofed clips of k spoof speakers of the
# training part of the fold (k = None: the whole training part).
def draw_rows(train: np.ndarray, labels: np.ndarray, speakers: np.ndarray, k: int | None,
              generator: np.random.Generator) -> np.ndarray:
    if k is None:
        return train
    chosen = []
    for label in (1, 0):
        rows = train[labels[train] == label]
        pool = np.unique(speakers[rows])
        picked = generator.choice(pool, min(k, len(pool)), replace=False)
        chosen.append(rows[np.isin(speakers[rows], picked)])
    return np.sort(np.concatenate(chosen))


def fit_and_score(task: tuple) -> np.ndarray:
    from probes import bona_fide_probability, make_probe

    features, labels, train, test = task
    probe = make_probe().fit(features[train], labels[train])
    return bona_fide_probability(probe, features[test])


def platform_indicators(frame: pd.DataFrame) -> np.ndarray:
    return pd.get_dummies(frame.platform.astype(str)).to_numpy(dtype=np.float32)


def fewshot(arguments: argparse.Namespace) -> None:
    from etape19_langue import probe_frame
    from probes import speaker_folds

    timer = common.Timer()
    output_directory = common.output_subdirectory(arguments, OUTPUT_DIRECTORY)
    frame = probe_frame(arguments)
    if arguments.limit:
        kept = frame.groupby("label").speaker.unique().explode().groupby(level=0).head(arguments.limit)
        frame = frame[frame.speaker.isin(set(kept))].reset_index(drop=True)
    labels, speakers = frame.label.to_numpy().astype(int), frame.speaker.astype(str).to_numpy()
    representations = parse_named(arguments.representation, "--representation")
    level_representations = parse_named(arguments.level_representation, "--level-representation")
    features_of = {name: representation_features(folder, frame.uid.tolist())
                   for name, folder in {**representations, **level_representations}.items()}
    if level_representations:
        level_uids, level_arrays = read_cache(next(iter(level_representations.values())), [LEVEL_KEY])
        level = aligned(level_uids, level_arrays, frame.uid.tolist(), "niveau")[LEVEL_KEY]
        features_of[LEVEL_ONLY] = level.astype(np.float32)[:, None]
    features_of[PLATFORM_ONLY] = platform_indicators(frame)
    print(f"{len(frame)} extraits, {frame.speaker.nunique()} locuteurs ; représentations : {', '.join(features_of)} | {timer}",
          flush=True)

    folds = speaker_folds(frame, labels, arguments.seed)
    counts: list[int | None] = speaker_counts(arguments.speakers) + [None]
    tasks, keys, draw_records = [], [], []
    for name, features in features_of.items():
        baseline = name in (LEVEL_ONLY, PLATFORM_ONLY)
        for k in ([None] if baseline else counts):
            draws = 1 if k is None else arguments.draws
            for draw in range(draws):
                for fold, (train, test) in enumerate(folds):
                    generator = np.random.default_rng([arguments.seed, fold, k or 0, draw])
                    rows = draw_rows(train, labels, speakers, k, generator)
                    if len(np.unique(labels[rows])) < 2:
                        raise SystemExit(f"{name}, k={k}, pli {fold} : une seule classe à l'entraînement")
                    tasks.append((features, labels, rows, test))
                    keys.append((name, k, draw, fold, test))
                    draw_records.append({"representation": name, "k": ALL if k is None else k, "tirage": draw, "pli": fold,
                                         "vrais": int((labels[rows] == 1).sum()), "faux": int((labels[rows] == 0).sum()),
                                         "locuteurs_vrais": len(np.unique(speakers[rows][labels[rows] == 1])),
                                         "locuteurs_faux": len(np.unique(speakers[rows][labels[rows] == 0]))})
    print(f"{len(tasks)} sondes à entraîner | {timer}", flush=True)
    results = common.parallel_map(fit_and_score, tasks, arguments.jobs)
    print(f"Sondes faites | {timer}", flush=True)

    scores: dict[tuple, np.ndarray] = {}
    for (name, k, draw, fold, test), probability in zip(keys, results):
        scores.setdefault((name, k, draw), np.full(len(frame), np.nan))[test] = probability
    draw_table = pd.DataFrame(draw_records)
    rows = []
    for (name, k, draw), values in scores.items():
        if np.isnan(values).any():
            raise SystemExit(f"{name}, k={k}, tirage {draw} : scores manquants")
        part = draw_table[(draw_table.representation == name) & (draw_table.k == (ALL if k is None else k))
                          & (draw_table.tirage == draw)]
        rows.append({"representation": name, "k": ALL if k is None else k, "tirage": draw,
                     "eer": common.compute_eer(labels, values), "vrais_moyen": part.vrais.mean(), "faux_moyen": part.faux.mean()})
    per_draw = pd.DataFrame(rows)

    model_scores = parse_named(arguments.model_scores, "--model-scores")
    model_frame = model_scores_frame(frame, model_scores)
    full_columns = {}
    for name in features_of:
        full_columns[f"sonde|{name}"] = scores[(name, None, 0)]
    head_columns = {}
    for level_name, folder in level_representations.items():
        head_uids, head_arrays = read_cache(folder, ["score"])
        head_columns[f"tête|{level_name}"] = aligned(head_uids, head_arrays, frame.uid.tolist(), folder)["score"].astype(float)
    wide = pd.concat([frame, model_frame, pd.DataFrame({**full_columns, **head_columns}, index=frame.index)], axis=1)
    point, bootstrap = finetune_eval.eer_draws(wide, list(model_scores) + list(full_columns) + list(head_columns),
                                               arguments.n_boot, arguments.seed)

    curve = (per_draw.groupby(["representation", "k"], sort=False)
             .agg(tirages=("eer", "size"), eer_mediane=("eer", "median"), eer_min=("eer", "min"), eer_max=("eer", "max"),
                  vrais=("vrais_moyen", "mean"), faux=("faux_moyen", "mean")).reset_index())
    for name in model_scores:
        curve[f"part_tirages_sous_{name}"] = [
            float((per_draw[(per_draw.representation == row.representation) & (per_draw.k == row.k)].eer < point[name]).mean())
            for row in curve.itertuples()]
    comparisons = []
    reference = next(iter(model_scores), None)
    for name in features_of:
        column = f"sonde|{name}"
        row = {"representation": name, "eer": point[column], **dict(zip(("eer_ic_bas", "eer_ic_haut"), finetune_eval.interval(bootstrap[column])))}
        if reference:
            row["reference"] = reference
            row["difference"] = point[column] - point[reference]
            row["difference_ic_bas"], row["difference_ic_haut"] = finetune_eval.interval(bootstrap[column] - bootstrap[reference])
        comparisons.append(row)
    comparisons = pd.DataFrame(comparisons)
    level_pairs = []
    for level_name in level_representations:
        base = arguments.level_pair.get(level_name) if arguments.level_pair else None
        base = base or next((name for name in representations if level_name.startswith(name.split("_")[0])), None)
        if base in representations:
            difference = bootstrap[f"sonde|{level_name}"] - bootstrap[f"sonde|{base}"]
            level_pairs.append({"normalisee": level_name, "brute": base,
                                "difference": point[f"sonde|{level_name}"] - point[f"sonde|{base}"],
                                **dict(zip(("ic_bas", "ic_haut"), finetune_eval.interval(difference)))})
    level_pairs = pd.DataFrame(level_pairs)
    platforms = platform_table(wide, [f"sonde|{name}" for name in representations] + list(model_scores), arguments.min_per_class)

    for table_name, table in (("fewshot_tirages", per_draw), ("fewshot_courbe", curve), ("fewshot_tous", comparisons),
                              ("fewshot_niveau", level_pairs), ("fewshot_plateformes", platforms),
                              ("fewshot_entrainement", draw_table)):
        common.write_csv(table, output_directory / f"{table_name}.csv", index=False)
    plot_curve(curve, point, model_scores, representations, level_representations, output_directory / "fewshot_courbe.png")
    write_fewshot_summary(arguments, frame, folds, curve, comparisons, level_pairs, platforms, point, bootstrap,
                          model_scores, representations, level_representations)
    print("Écrit :", output_directory, "|", timer)


# EER of each score column inside each platform with at least min_per_class clips of each class.
def platform_table(wide: pd.DataFrame, columns: list[str], min_per_class: int) -> pd.DataFrame:
    rows = []
    for platform, part in wide.groupby("platform"):
        counts = part.label.value_counts()
        if counts.get(1, 0) < min_per_class or counts.get(0, 0) < min_per_class:
            continue
        row = {"platform": platform, "vrais": int(counts.get(1, 0)), "faux": int(counts.get(0, 0)),
               "locuteurs": part.speaker.nunique()}
        row.update({column: common.compute_eer(part.label.to_numpy(), part[column].to_numpy()) for column in columns})
        rows.append(row)
    return pd.DataFrame(rows)


def plot_curve(curve: pd.DataFrame, point: pd.Series, model_scores: dict[str, str], representations: dict[str, str],
               level_representations: dict[str, str], path: Path) -> None:
    pyplot = common.setup_matplotlib()
    figure, axis = pyplot.subplots(figsize=(6.4, 4.0))
    curved = [name for name in (*representations, *level_representations)]
    for position, name in enumerate(curved):
        rows = curve[(curve.representation == name) & (curve.k != ALL)].copy()
        rows["k"] = rows.k.astype(int)
        rows = rows.sort_values("k")
        color = common.CATEGORICAL_COLORS[position % len(common.CATEGORICAL_COLORS)]
        axis.plot(rows.k, 100 * rows.eer_mediane, marker="o", markersize=4, color=color, label=f"sonde {name} (médiane)")
        axis.fill_between(rows.k, 100 * rows.eer_min, 100 * rows.eer_max, color=color, alpha=0.15, linewidth=0)
        everything = curve[(curve.representation == name) & (curve.k == ALL)]
        if len(everything):
            axis.scatter([rows.k.max() * 2], [100 * everything.eer_mediane.iloc[0]], color=color, marker="D", s=22)
    for position, name in enumerate(model_scores):
        axis.axhline(100 * point[name], color=common.OTHER_COLOR, linestyle="--", linewidth=1, label=f"tête de {name}")
    for name, style in ((LEVEL_ONLY, ":"), (PLATFORM_ONLY, "-.")):
        if f"sonde|{name}" in point:
            axis.axhline(100 * point[f"sonde|{name}"], color=common.OTHER_COLOR, linestyle=style, linewidth=1, label=name)
    axis.set_xscale("log", base=2)
    ticks = sorted({int(k) for k in curve.k if k != ALL})
    if ticks:
        axis.set_xticks(ticks + [ticks[-1] * 2], [str(k) for k in ticks] + [ALL])
        axis.minorticks_off()
    axis.set_xlabel("locuteurs étiquetés d'ML-ITW par classe (losange : toute la partie entraînement)")
    axis.set_ylabel("EER % sur ML-ITW diagnostic")
    axis.set_title("Étape 20, courbe few-shot (min–max des tirages en bande)")
    axis.legend(fontsize=7, loc="upper right", framealpha=0.9)
    figure.tight_layout()
    figure.savefig(path)
    pyplot.close(figure)


def write_fewshot_summary(arguments, frame, folds, curve, comparisons, level_pairs, platforms, point, bootstrap,
                          model_scores, representations, level_representations) -> None:
    counts = frame.groupby("label").agg(extraits=("uid", "size"), locuteurs=("speaker", "nunique"))
    lines = ["## Étape 20, bloc A : courbe few-shot sur la couche 8 (ML-ITW diagnostic)", "",
             f"- {len(frame)} extraits : {int(counts.loc[1, 'extraits'])} vrais ({int(counts.loc[1, 'locuteurs'])} locuteurs), "
             f"{int(counts.loc[0, 'extraits'])} faux ({int(counts.loc[0, 'locuteurs'])} locuteurs). "
             f"{len(folds)} plis externes groupés par locuteur (graine {arguments.seed}).",
             "- k locuteurs par classe tirés dans la partie entraînement de chaque pli (vrais de k locuteurs, faux de k "
             f"locuteurs), {arguments.draws} tirages par k ; « tous » = toute la partie entraînement. Scores hors pli des 5 "
             "plis réunis, un EER par tirage (aucune moyenne des scores entre tirages).",
             "- Sonde de probes.py (StandardScaler, régression logistique à classes pondérées). Partie finale d'ML-ITW non lue.", ""]
    for name in model_scores:
        lines.append(f"- Tête de {name} sur les mêmes extraits : EER {percent(point[name])} %.")
    reference = next(iter(model_scores), None)
    for level_name in level_representations:
        column = f"tête|{level_name}"
        text = f"- Tête du modèle sur l'entrée de {level_name} (niveau normalisé) : EER {percent(point[column])} %"
        if reference:
            text += (" ; différence avec la tête sur l'entrée brute "
                     + with_interval(point[column] - point[reference], finetune_eval.interval(bootstrap[column] - bootstrap[reference]), sign=True)
                     + " point (intervention « niveau » de l'étape 19 sur toute la partie diagnostic)")
        lines.append(text + ".")
    lines += ["", "EER % par nombre de locuteurs par classe : médiane des tirages (plus bas – plus haut)", ""]
    named = [*representations, *level_representations]
    ks = [k for k in dict.fromkeys(curve.k) if k != ALL] + [ALL]
    lines += ["| k | " + " | ".join(named) + " | Vrais / faux à l'entraînement (moyenne, " + named[0] + ") |",
              "|---|" + "---|" * len(named) + "---|"]
    for k in ks:
        cells = []
        for name in named:
            row = curve[(curve.representation == name) & (curve.k == k)]
            cells.append("—" if row.empty else f"{percent(row.eer_mediane.iloc[0])} ({percent(row.eer_min.iloc[0])}–"
                                                 f"{percent(row.eer_max.iloc[0])})")
        first = curve[(curve.representation == named[0]) & (curve.k == k)]
        size = "—" if first.empty else f"{first.vrais.iloc[0]:.0f} / {first.faux.iloc[0]:.0f}"
        lines.append(f"| {k} | " + " | ".join(cells) + f" | {size} |")
    if reference:
        share_column = f"part_tirages_sous_{reference}"
        lines += ["", f"Part des tirages sous l'EER de la tête de {reference} ({percent(point[reference])} %), en %", "",
                  "| k | " + " | ".join(named) + " |", "|---|" + "---|" * len(named)]
        for k in ks:
            cells = []
            for name in named:
                row = curve[(curve.representation == name) & (curve.k == k)]
                cells.append("—" if row.empty else f"{100 * row[share_column].iloc[0]:.0f}")
            lines.append(f"| {k} | " + " | ".join(cells) + " |")
    lines += ["", "« tous », EER % [IC 95 %, bootstrap locuteurs, " f"{arguments.n_boot} tirages]"
              + (f" et différence avec la tête de {reference} (points, appariée)" if reference else ""), "",
              "| Représentation | EER | Différence |", "|---|---|---|"]
    for row in comparisons.itertuples():
        difference = (with_interval(row.difference, (row.difference_ic_bas, row.difference_ic_haut), sign=True)
                      if reference else "—")
        lines.append(f"| {row.representation} | {with_interval(row.eer, (row.eer_ic_bas, row.eer_ic_haut))} | {difference} |")
    if not level_pairs.empty:
        lines += ["", "Niveau normalisé avant le réseau, « tous » : EER(normalisée) − EER(brute), points [IC 95 %, apparié]", "",
                  "| Normalisée | Brute | Différence |", "|---|---|---|"]
        lines += [f"| {row.normalisee} | {row.brute} | {with_interval(row.difference, (row.ic_bas, row.ic_haut), sign=True)} |"
                  for row in level_pairs.itertuples()]
    if not platforms.empty:
        columns = [f"sonde|{name}" for name in representations] + list(model_scores)
        lines += ["", f"« tous », EER % par plateforme (au moins {arguments.min_per_class} extraits par classe)", "",
                  "| Plateforme | Vrais / faux (locuteurs) | " + " | ".join(column.replace("sonde|", "sonde ") for column in columns) + " |",
                  "|---|---|" + "---|" * len(columns)]
        for _, row in platforms.iterrows():
            lines.append(f"| {row['platform']} | {row['vrais']} / {row['faux']} ({row['locuteurs']}) | "
                         + " | ".join(percent(row[column]) for column in columns) + " |")
    lines += ["", "- Tableaux : `E20_adaptation/fewshot_*.csv` ; figure : `fewshot_courbe.png`."]
    common.write_summary_fragment(arguments, "200_fewshot", "\n".join(lines))
    print("\n".join(lines))



# ================================================================ adapt (CPU)


def balanced_source(clips: pd.DataFrame, seed: int) -> pd.DataFrame:
    parts = []
    for corpus, part in clips.groupby("corpus"):
        smallest = int(part.label.value_counts().min())
        parts.append(common.stratified_subsample(part.reset_index(drop=True), smallest, seed, "speaker"))
    return pd.concat(parts, ignore_index=True)


def moments(features: np.ndarray, shrinkage: float, full: bool) -> dict[str, np.ndarray]:
    data = features.astype(np.float64)
    mean, deviation = data.mean(axis=0), data.std(axis=0) + 1e-8
    result = {"mean": mean, "std": deviation}
    if full:
        covariance = np.cov(data, rowvar=False)
        covariance += shrinkage * np.trace(covariance) / len(covariance) * np.eye(len(covariance))
        values, vectors = np.linalg.eigh(covariance)
        values = np.clip(values, 1e-12, None)
        result["root"] = (vectors * np.sqrt(values)) @ vectors.T
        result["inverse_root"] = (vectors / np.sqrt(values)) @ vectors.T
    return result


def adapt_features(features: np.ndarray, method: str, target: dict[str, np.ndarray], source: dict[str, np.ndarray]) -> np.ndarray:
    data = features.astype(np.float64)
    if method == "aucune":
        return data
    if method == "centrage":
        return data - target["mean"] + source["mean"]
    if method == "standardisation":
        return (data - target["mean"]) / target["std"] * source["std"] + source["mean"]
    if method == "coral":
        return (data - target["mean"]) @ target["inverse_root"] @ source["root"] + source["mean"]
    raise SystemExit(f"Méthode inconnue : {method}")


def adapted_scores(head, features: np.ndarray, groups: list[np.ndarray] | None, source: dict[str, np.ndarray],
                   method: str, shrinkage: float) -> np.ndarray:
    full = method == "coral"
    if groups is None:
        return head_scores(head, adapt_features(features, method, moments(features, shrinkage, full), source))
    scores = np.full(len(features), np.nan)
    for statistics_rows, scored_rows in groups:
        target = moments(features[statistics_rows], shrinkage, full)
        scores[scored_rows] = head_scores(head, adapt_features(features[scored_rows], method, target, source))
    return scores


def adaptation_verdict(delta: float, bounds: tuple[float, float], seed_gap: float) -> str:
    if not np.isfinite(bounds[0]):
        return "—"
    if delta < -seed_gap and bounds[1] < 0:
        return "aide"
    if delta > seed_gap and bounds[0] > 0:
        return "nuit"
    return "pas au-delà du bruit"


def adapt(arguments: argparse.Namespace) -> None:
    from etape19_langue import probe_frame
    from sklearn.model_selection import GroupKFold

    timer = common.Timer()
    output_directory = common.output_subdirectory(arguments, OUTPUT_DIRECTORY)
    frame = probe_frame(arguments)
    head = load_head(arguments.run_weights)
    target_uids, target_arrays = read_cache(arguments.target_cache, [REPRESENTATION_KEY, "score"])
    target = aligned(target_uids, target_arrays, frame.uid.tolist(), arguments.target_cache)
    features = target[REPRESENTATION_KEY].astype(np.float32)
    check_gap = float(np.abs(head_scores(head, features) - target["score"]).max())
    print(f"Tête sur CPU contre score écrit à l'extraction : écart maximal {check_gap:.2e} | {timer}", flush=True)

    source_clips_table = pd.read_parquet(Path(arguments.source_cache) / CLIPS_NAME)
    source_clips_table["uid"] = source_clips_table.uid.astype(str)
    source_balanced = balanced_source(source_clips_table, arguments.seed)
    source_uids, source_arrays = read_cache(arguments.source_cache, [REPRESENTATION_KEY, "score"])
    source_rows = aligned(source_uids, source_arrays, source_balanced.uid.tolist(), arguments.source_cache)
    source_features = source_rows[REPRESENTATION_KEY].astype(np.float32)
    source = moments(source_features, arguments.shrinkage, full=True)
    print(f"Source : {len(source_balanced)} extraits ({source_balanced.groupby(['corpus', 'label']).size().to_dict()}) | {timer}",
          flush=True)

    # Threshold of the unadapted head at its EER on ASVspoof eval (all source ASVspoof clips, not only the balanced ones)
    asvspoof = source_clips_table[source_clips_table.corpus == "asv19_eval"]
    threshold = np.nan
    if len(asvspoof) and asvspoof.label.nunique() == 2:
        asvspoof_scores = aligned(source_uids, source_arrays, asvspoof.uid.tolist(), arguments.source_cache)["score"]
        _, threshold = common.compute_eer_and_threshold(asvspoof.label.to_numpy(), asvspoof_scores)

    folds = [(train, test) for train, test in GroupKFold(n_splits=5).split(features, groups=frame.speaker.astype(str))]
    columns: dict[str, np.ndarray] = {}
    for method in ADAPTATION_METHODS:
        columns[f"{method}|inductif"] = adapted_scores(head, features, folds, source, method, arguments.shrinkage)
        if method != "aucune":
            columns[f"{method}|transductif"] = adapted_scores(head, features, None, source, method, arguments.shrinkage)
    by_platform = np.full(len(frame), np.nan)
    for platform, rows in frame.groupby("platform").indices.items():
        if len(rows) >= arguments.min_platform_clips:
            by_platform[rows] = head_scores(head, adapt_features(features[rows], "standardisation",
                                                                 moments(features[rows], arguments.shrinkage, False), source))
    columns["standardisation par plateforme|transductif"] = by_platform
    covered = np.isfinite(by_platform)
    print(f"Scores adaptés | {timer}", flush=True)

    wide = pd.concat([frame, pd.DataFrame(columns, index=frame.index)], axis=1)
    reference = "aucune|inductif"
    main_columns = [column for column in columns if column != "standardisation par plateforme|transductif"]
    point, bootstrap = finetune_eval.eer_draws(wide, main_columns, arguments.n_boot, arguments.seed)
    rows = []
    for column in main_columns:
        method, mode = column.split("|")
        bounds = finetune_eval.interval(bootstrap[column])
        delta, delta_bounds = point[column] - point[reference], finetune_eval.interval(bootstrap[column] - bootstrap[reference])
        rates = threshold_rates(wide.label.to_numpy(), wide[column].to_numpy(), threshold)
        rows.append({"methode": method, "statistiques": mode, "eer": point[column], "eer_ic_bas": bounds[0],
                     "eer_ic_haut": bounds[1], "delta": delta, "delta_ic_bas": delta_bounds[0], "delta_ic_haut": delta_bounds[1],
                     "verdict": adaptation_verdict(delta, delta_bounds, arguments.seed_gap) if mode == "inductif" and column != reference else "—",
                     **rates})
    platform_part = wide[covered].reset_index(drop=True)
    platform_point, platform_draws = finetune_eval.eer_draws(
        platform_part, ["aucune|inductif", "standardisation par plateforme|transductif"], arguments.n_boot, arguments.seed)
    platform_row = {"methode": "standardisation par plateforme", "statistiques": "transductif",
                    "extraits": int(covered.sum()), "eer": platform_point["standardisation par plateforme|transductif"],
                    "eer_aucune_memes_extraits": platform_point["aucune|inductif"],
                    "delta": platform_point["standardisation par plateforme|transductif"] - platform_point["aucune|inductif"]}
    platform_row["delta_ic_bas"], platform_row["delta_ic_haut"] = finetune_eval.interval(
        platform_draws["standardisation par plateforme|transductif"] - platform_draws["aucune|inductif"])
    table = pd.DataFrame(rows)
    by_group = language_table(wide, main_columns)
    common.write_csv(table, output_directory / "adaptation_eer.csv", index=False)
    common.write_csv(pd.DataFrame([platform_row]), output_directory / "adaptation_plateforme.csv", index=False)
    common.write_csv(by_group, output_directory / "adaptation_langues.csv", index=False)
    write_adapt_summary(arguments, frame, source_balanced, head, check_gap, threshold, table, platform_row, by_group)
    print("Écrit :", output_directory, "|", timer)


def threshold_rates(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    if not np.isfinite(threshold):
        return {"vrais_rejetes": np.nan, "faux_acceptes": np.nan}
    return {"vrais_rejetes": float((scores[labels == 1] < threshold).mean()),
            "faux_acceptes": float((scores[labels == 0] >= threshold).mean())}


def language_table(wide: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for group in ("anglais", "autres"):
        part = wide[wide.groupe == group]
        rows.append({"groupe": group, **{column: common.compute_eer(part.label.to_numpy(), part[column].to_numpy())
                                         for column in columns}})
    return pd.DataFrame(rows)


def write_adapt_summary(arguments, frame, source_balanced, head, check_gap, threshold, table, platform_row, by_group) -> None:
    composition = source_balanced.groupby(["corpus", "label"]).size()
    source_text = ", ".join(f"{CORPUS_TITLE.get(corpus, corpus)} {int(composition.get((corpus, 1), 0))} vrais / "
                            f"{int(composition.get((corpus, 0), 0))} faux" for corpus in dict.fromkeys(source_balanced.corpus))
    head_kind = "linéaire" if is_linear(head) else f"comité de {head.members} MLP"
    lines = ["## Étape 20, bloc B : adaptation sans étiquettes de la couche 8 (tête de c8_mlp_temoin inchangée)", "",
             f"- ML-ITW diagnostic : {len(frame)} extraits, {frame.speaker.nunique()} locuteurs, aucune étiquette utilisée pour "
             "adapter. Tête " + head_kind + f" (retenu.pth), recalculée sur CPU : écart maximal {check_gap:.1e} avec les "
             "scores écrits à l'extraction.",
             f"- Source (couche 8 du même réseau, extraits de labo jamais vus à l'entraînement, autant de vrais que de faux par "
             f"corpus) : {source_text}.",
             f"- CORAL avec rétrécissement {arguments.shrinkage:g} × trace/d vers l'identité. Inductif : statistiques d'ML-ITW "
             "sur les autres locuteurs (5 plis groupés par locuteur) ; transductif : sur tous les extraits.",
             f"- EER % [IC 95 %, bootstrap locuteurs, {arguments.n_boot} tirages] ; Δ = EER − EER sans adaptation, apparié. "
             f"Règle fixée avant les résultats (inductif) : aide si Δ < −{100 * arguments.seed_gap:g} point et IC sous 0, nuit si "
             f"Δ > +{100 * arguments.seed_gap:g} point et IC au-dessus de 0.",
             "- Seuil : EER de la tête sans adaptation sur ASVspoof eval de la source"
             + (f" ({threshold:.3f})" if np.isfinite(threshold) else " (absent)") + "."]
    if is_linear(head):
        lines.append("- Tête linéaire : le centrage ne peut pas changer l'EER (contrôle).")
    lines += ["", "| Méthode | Statistiques | EER | Δ | Verdict | Vrais rejetés % | Faux acceptés % |", "|---|---|---|---|---|---|---|"]
    for row in table.itertuples():
        lines.append(f"| {row.methode} | {row.statistiques} | {with_interval(row.eer, (row.eer_ic_bas, row.eer_ic_haut))} | "
                     f"{with_interval(row.delta, (row.delta_ic_bas, row.delta_ic_haut), sign=True)} | {row.verdict} | "
                     f"{percent(row.vrais_rejetes)} | {percent(row.faux_acceptes)} |")
    lines += ["", f"Secondaire, standardisation par plateforme (transductive, plateformes d'au moins {arguments.min_platform_clips} "
              f"extraits, {platform_row['extraits']} extraits) : EER {percent(platform_row['eer'])} % contre "
              f"{percent(platform_row['eer_aucune_memes_extraits'])} % sans adaptation sur les mêmes extraits, Δ "
              f"{with_interval(platform_row['delta'], (platform_row['delta_ic_bas'], platform_row['delta_ic_haut']), sign=True)}.", "",
              "EER % par langue", "", "| Groupe | " + " | ".join(column.replace("|", ", ") for column in by_group.columns[1:]) + " |",
              "|---|" + "---|" * (len(by_group.columns) - 1)]
    for row in by_group.itertuples(index=False):
        lines.append(f"| {row[0]} | " + " | ".join(percent(value) for value in row[1:]) + " |")
    lines += ["", "- Tableaux : `E20_adaptation/adaptation_eer.csv`, `adaptation_plateforme.csv`, `adaptation_langues.csv`."]
    common.write_summary_fragment(arguments, "201_adaptation", "\n".join(lines))
    print("\n".join(lines))



# ================================================================ main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    extract_parser = common.add_common_arguments(commands.add_parser("extract"), with_model_options=True)
    extract_parser.add_argument("--target", action="store_true", help="extraits ML-ITW de --clips")
    extract_parser.add_argument("--source", action="store_true", help="extraits de labo (ASVspoof eval et SpoofCeleb eval)")
    extract_parser.add_argument("--clips", help="extraits.parquet de la partie diagnostic (avec --target)")
    extract_parser.add_argument("--step5-clips", help="E2_echantillons/intervention.parquet (avec --source)")
    extract_parser.add_argument("--pack", help="paquet audio de l'étape 2, avec son index.csv (avec --source)")
    extract_parser.add_argument("--spoofceleb-list", help="evaluation_spoofceleb.csv de l'étape 7 (avec --source)")
    extract_parser.add_argument("--spoofceleb-root", help="dossier de l'audio SpoofCeleb eval (avec --source)")
    extract_parser.add_argument("--truncated-model", action="append", required=True, help="nom=retenu.pth")
    extract_parser.add_argument("--truncated-layers", type=int, default=8)
    extract_parser.add_argument("--level-dbfs", type=float, default=None, help="niveau RMS imposé avant la coupe")
    extract_parser.add_argument("--save-every", type=int, default=1000)

    control_parser = common.add_common_arguments(commands.add_parser("controle"))
    control_parser.add_argument("--clips", required=True)
    control_parser.add_argument("--platforms", required=True)
    control_parser.add_argument("--cache", required=True, help="plongements de c8_mlp_temoin de l'étape 19 (7a)")
    control_parser.add_argument("--check-scores", required=True, help="scores du modèle (étape 14)")
    control_parser.add_argument("--weights-run", default=None, help="retenu.pth, pour recalculer la tête sur CPU")
    control_parser.add_argument("--info-cache", default=None, help="cache de l'étape 20 avec rms_dbfs et duree")
    control_parser.add_argument("--top", type=int, default=15)

    fewshot_parser = common.add_common_arguments(commands.add_parser("fewshot"))
    fewshot_parser.add_argument("--clips", required=True)
    fewshot_parser.add_argument("--platforms", required=True)
    fewshot_parser.add_argument("--representation", action="append", required=True, help="nom=dossier (clé l8), répétable")
    fewshot_parser.add_argument("--level-representation", action="append",
                                help="nom=dossier extrait avec --level-dbfs (clés l8 et rms_dbfs) ; donne aussi « niveau seul »")
    fewshot_parser.add_argument("--level-pair", type=lambda text: dict([text.split("=")]), default=None,
                                help="normalisee=brute, si les noms ne suffisent pas à les apparier")
    fewshot_parser.add_argument("--model-scores", action="append", help="nom=scores du modèle (référence)")
    fewshot_parser.add_argument("--speakers", default="1,2,4,8,16,32", help="k, locuteurs par classe")
    fewshot_parser.add_argument("--draws", type=int, default=10)
    fewshot_parser.add_argument("--min-per-class", type=int, default=100)
    fewshot_parser.add_argument("--n-boot", type=int, default=1000)
    fewshot_parser.add_argument("--jobs", type=int, default=1)

    adapt_parser = common.add_common_arguments(commands.add_parser("adapt"))
    adapt_parser.add_argument("--clips", required=True)
    adapt_parser.add_argument("--platforms", required=True)
    adapt_parser.add_argument("--target-cache", required=True, help="couche 8 du modèle sur ML-ITW diagnostic")
    adapt_parser.add_argument("--source-cache", required=True, help="couche 8 du modèle sur la source (extract --source)")
    adapt_parser.add_argument("--run-weights", required=True, help="retenu.pth du modèle (sa tête)")
    adapt_parser.add_argument("--shrinkage", type=float, default=0.1)
    adapt_parser.add_argument("--seed-gap", type=float, default=0.014, help="seuil de la règle, en fraction (0,014 = 1,4 point)")
    adapt_parser.add_argument("--min-platform-clips", type=int, default=200)
    adapt_parser.add_argument("--n-boot", type=int, default=1000)

    arguments = parser.parse_args()
    common.seed_everything(arguments.seed)
    {"extract": extract, "controle": controle, "fewshot": fewshot, "adapt": adapt}[arguments.command](arguments)


if __name__ == "__main__":
    main()
