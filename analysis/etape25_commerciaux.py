"""Étape 25. Générateurs commerciaux et canal de réseau social, sur la couche 8 figée de c8_mlp_temoin (<out>/E25_commerciaux/)

Question. Des faux de générateurs commerciaux (ElevenLabs, OpenAI, Fish Audio S2 Pro) aident-ils une sonde de labo sur ML-ITW plus que des
clones F5 sur les mêmes textes ? Et l'effet change-t-il quand les extraits passent par un canal de réseau social (AAC à
32 kb/s, comme aac32 des étapes 5 et 19), selon que le canal touche les faux, les vrais ou les deux ?

Montage, repris de l'étape 21 (etape21_generateurs.py). Même réseau figé (c8_mlp_temoin, sortie de la couche 8 moyennée
dans le temps), même base de labo (couche 8 sur ASVspoof eval et SpoofCeleb eval, autant de vrais que de faux par corpus,
etape20_adaptation.balanced_source, graine 7030), même sonde (probes.make_probe), même évaluation (ML-ITW diagnostic,
cache de l'étape 19 ; la partie finale n'est jamais lue). Cibles : le groupe A du plan de l'étape 21 (1 000 vraies voix
SpoofCeleb de C2 et leurs clones F5 de l'étape 10, déjà dans le cache de l'étape 21).

Sources d'entraînement (V = vraies voix des cibles, X = faux d'un générateur sur les mêmes textes)
  vrai, f5                         cache de l'étape 21 (rien à refaire)
  eleven, openai, fish             scripts/build_commercial_clones.py (voix toutes faites, niveau de la vraie voix)
  vrai_aac, f5_aac, eleven_aac, openai_aac, fish_aac   les mêmes extraits passés en AAC 32 kb/s (commande recompress)

Bras, pour chaque générateur g parmi f5, eleven, openai et fish (base de labo toujours incluse)
  g_p    V + g                 générateur seul
  g_r    V + g_aac             canal sur les faux seulement
  g_rv   V_aac + g_aac         canal sur les deux classes
  g_vr   V_aac + g             canal sur les vrais seulement (raccourci inverse)
  labo   base seule
Doses (--doses, cibles par tirage) et --draws tirages par dose : dans un tirage, les mêmes cibles pour tous les bras.
Score d'un bras = probabilité de bona fide moyennée sur les tirages ; l'EER de chaque tirage est aussi rapporté.

Règles fixées avant les résultats, à la plus grande dose, ML-ITW diagnostic, seuil --seed-gap (1,4 point), IC 95 % par
bootstrap sur les locuteurs (--n-boot tirages, appariés entre bras)
  P1, générateur commercial   eleven_p − f5_p, openai_p − f5_p et fish_p − f5_p : confirmée si ≤ −1,4 et IC sous 0 ; contredite si
                              ≥ +1,4 et IC au-dessus de 0 ; sinon indéterminée.
  P2, canal sur les deux      g_rv − g_p : confirmée si ≤ −1,4, IC sous 0 et part des vrais rejetés (seuil 0,5) plus
                              basse que pour g_p ; contredite si ≥ +1,4 et IC au-dessus de 0 ; sinon indéterminée.
  P3, raccourci côté faux     g_r − g_p : confirmée si ≥ +1,4 et IC au-dessus de 0 ; contredite si ≤ −1,4 et IC sous 0 ;
                              sinon indéterminée.
  Sans verdict : g_vr − g_p, g_rv − g_vr, g_p − labo.

Commandes
  vrais       (CPU) copie depuis les zips SpoofCeleb de Drive les vraies voix du groupe A (--audio-root).
  recompress  (CPU) AAC 32 kb/s des vraies voix, des clones F5 et des clones commerciaux ; <out>/aac32/<source>/.
  extract     (GPU) couche 8 du réseau sur les clones commerciaux et les versions AAC ; <out>/plongements/<nom>/.
  probes      (CPU) bras, tirages, rapport resume/250_generateurs_commerciaux.md et E25_commerciaux/*.csv.

Exemple :
  python analysis/etape25_commerciaux.py vrais --out <drive>/etape25 --plan <drive>/etape21/plan.csv \\
      --spoofceleb-drive <drive>/spoofceleb --audio-root /content/spoofceleb_train
  python analysis/etape25_commerciaux.py recompress --out <drive>/etape25 --plan <drive>/etape21/plan.csv \\
      --audio-root /content/spoofceleb_train --f5-dir <drive>/etape10/clones_c2 \\
      --clone-dir eleven=<drive>/etape25/clones_eleven --clone-dir openai=<drive>/etape25/clones_openai
  python analysis/etape25_commerciaux.py extract --out <drive>/etape25 --clone-dir eleven=... --clone-dir openai=... \\
      --truncated-model c8_mlp_temoin=<drive>/etape14/runs/c8_mlp_temoin/retenu.pth --ssl-repo ... --weights ...
  python analysis/etape25_commerciaux.py probes --out <drive>/etape25 --plan <drive>/etape21/plan.csv \\
      --step21-cache <drive>/etape21/plongements/c8_mlp_temoin --train-cache <drive>/etape25/plongements/c8_mlp_temoin \\
      --source-cache <drive>/etape20/plongements/c8_source --clips <...>/extraits.parquet \\
      --platforms <drive>/mlitw_plateformes.csv --target-cache <drive>/etape19/B/plongements/c8_mlp_temoin \\
      --model-scores c8_mlp_temoin=<...> --jobs 8
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import common
import finetune_eval
from etape20_adaptation import (CLIPS_NAME, DURATION_KEY, LEVEL_KEY, REPRESENTATION_KEY, aligned, balanced_source,
                                language_table, parse_named, percent, platform_table, read_cache,
                                representation_features, threshold_rates, with_interval)

OUTPUT_DIRECTORY = "E25_commerciaux"
SUMMARY_NAME = "250_generateurs_commerciaux"
GROUP = "A"
REAL = "vrai"
CODEC = "aac"
GENERATORS = ["f5", "eleven", "openai", "fish"]
COMMERCIAL = ["eleven", "openai", "fish"]
VARIANTS = {"p": (REAL, ""), "r": (REAL, CODEC), "rv": (f"{REAL}_{CODEC}", CODEC), "vr": (f"{REAL}_{CODEC}", "")}
VARIANT_TITLE = {"p": "propres", "r": "faux en AAC", "rv": "vrais et faux en AAC", "vr": "vrais en AAC"}
PROBABILITY_THRESHOLD = 0.5
MIN_PER_CLASS_PLATFORM = 100
MANIFEST = "clones.csv"


def coded(source: str) -> str:
    return f"{source}_{CODEC}"


def arm_sources(generator: str, variant: str) -> tuple[str, str]:
    real, fake_suffix = VARIANTS[variant]
    return real, coded(generator) if fake_suffix else generator


def plan_group(path: str, limit: int | None = None) -> pd.DataFrame:
    plan = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows = plan[plan.groupe == GROUP].sort_values("cle_source").reset_index(drop=True)
    if rows.empty:
        raise SystemExit(f"Aucune cible du groupe {GROUP} dans {path}")
    return rows.head(limit) if limit else rows



# ================================================================ vrais (CPU)


def vrais(arguments: argparse.Namespace) -> None:
    from etape21_generateurs import SpoofCelebArchives, bona_fide_segments

    timer = common.Timer()
    rows = plan_group(arguments.plan, arguments.limit)
    segments = bona_fide_segments(Path(arguments.spoofceleb_drive))
    missing = sorted(set(rows.cle_source) - set(segments.index))
    if missing:
        raise SystemExit(f"{len(missing)} cibles absentes du manifeste SpoofCeleb, par exemple {missing[0]}")
    archives = SpoofCelebArchives(Path(arguments.spoofceleb_drive), Path(arguments.audio_root))
    for position, key in enumerate(rows.cle_source, start=1):
        archives.copy(segments.loc[key])
        if position % 250 == 0:
            print(f"{position}/{len(rows)} vraies voix copiées | {timer}", flush=True)
    absent = [path for path in rows.chemin_vrai if not (Path(arguments.audio_root) / path).exists()]
    if absent:
        raise SystemExit(f"{len(absent)} vraies voix absentes après la copie, par exemple {absent[0]}")
    print(f"{len(rows)} vraies voix du groupe {GROUP} dans {arguments.audio_root} | {timer}")



# ================================================================ recompress (CPU)


# Every clean training clip of the step: the real targets of group A, their F5 clones and the commercial clones made.
def clean_clips(arguments: argparse.Namespace) -> pd.DataFrame:
    rows = plan_group(arguments.plan, arguments.limit)
    audio_root, f5_directory = Path(arguments.audio_root), Path(arguments.f5_dir)
    parts = [pd.DataFrame({"source": REAL, "cle_source": rows.cle_source, "label": 1, "speaker": rows.locuteur,
                           "chemin": [str(audio_root / p) for p in rows.chemin_vrai]}),
             pd.DataFrame({"source": "f5", "cle_source": rows.cle_source, "label": 0, "speaker": rows.locuteur,
                           "chemin": [str(f5_directory / p) for p in rows.chemin_f5]})]
    for name, folder in parse_named(arguments.clone_dir, "--clone-dir").items():
        manifest = Path(folder) / MANIFEST
        if not manifest.exists():
            print(f"{name} : pas de {MANIFEST} dans {folder}, ignoré")
            continue
        made = pd.read_csv(manifest, dtype=str, keep_default_na=False).drop_duplicates("cle_source")
        made = made[made.cle_source.isin(set(rows.cle_source))]
        parts.append(pd.DataFrame({"source": name, "cle_source": made.cle_source, "label": 0, "speaker": made.locuteur,
                                   "chemin": [str(Path(folder) / p) for p in made.chemin]}))
    return pd.concat(parts, ignore_index=True)


def recompress_one(task: tuple[str, str]) -> tuple[str, float, float]:
    import soundfile as sf
    import degrade_itw

    source_path, target_path = task
    waveform, _, _ = common.read_waveform(source_path, common.SAMPLE_RATE)
    waveform = np.asarray(waveform, dtype=np.float32)
    coded_waveform = degrade_itw.aac("32k")(waveform)
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.stem + ".tmp.flac")
    sf.write(temporary, np.clip(coded_waveform, -1.0, 1.0), common.SAMPLE_RATE, subtype="PCM_16", format="FLAC")
    temporary.replace(target)
    level = lambda x: float(20 * np.log10(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-10))  # noqa: E731
    return target_path, level(waveform), level(coded_waveform)


def recompress(arguments: argparse.Namespace) -> None:
    from joblib import Parallel, delayed

    timer = common.Timer()
    out_directory = common.output_root(arguments)
    clips = clean_clips(arguments)
    absent = [path for path in clips.chemin if not Path(path).exists()]
    if absent:
        raise SystemExit(f"{len(absent)} fichiers audio absents, par exemple {absent[0]} (relancer vrais ?)")
    for source, part in clips.groupby("source", sort=False):
        folder = out_directory / "aac32" / coded(source)
        targets = [folder / "audio" / f"{key}.flac" for key in part.cle_source]
        todo = [(path, str(target)) for path, target in zip(part.chemin, targets) if not target.exists()]
        print(f"{coded(source)} : {len(part)} extraits, {len(todo)} à coder | {timer}", flush=True)
        results = Parallel(n_jobs=arguments.jobs)(delayed(recompress_one)(task) for task in todo)
        levels = {target: (before, after) for target, before, after in results}
        manifest = pd.DataFrame({"uid": [f"{coded(source)}/{key}" for key in part.cle_source],
                                 "cle_source": part.cle_source.to_numpy(), "locuteur": part.speaker.to_numpy(),
                                 "label": part.label.to_numpy(), "source_propre": part.chemin.to_numpy(),
                                 "chemin": [str(Path("audio") / f"{key}.flac") for key in part.cle_source],
                                 "codec": "aac 32 kb/s (degrade_itw.aac, ffmpeg)"})
        manifest["niveau_avant_dbfs"] = [levels.get(str(t), (np.nan, np.nan))[0] for t in targets]
        manifest["niveau_apres_dbfs"] = [levels.get(str(t), (np.nan, np.nan))[1] for t in targets]
        common.write_csv(manifest, folder / MANIFEST, index=False)
    print("Écrit :", out_directory / "aac32", "|", timer)



# ================================================================ extract (GPU)


# Clips to pass through the network: the commercial clones and every AAC version (the clean reals and F5 clones are
# already in the cache of step 21).
def new_clips(arguments: argparse.Namespace) -> pd.DataFrame:
    out_directory = common.output_root(arguments)
    parts = []
    for name, folder in parse_named(arguments.clone_dir, "--clone-dir").items():
        manifest = Path(folder) / MANIFEST
        if not manifest.exists():
            print(f"{name} : pas de {MANIFEST} dans {folder}, ignoré")
            continue
        made = pd.read_csv(manifest, dtype=str, keep_default_na=False).drop_duplicates("cle_source")
        parts.append(pd.DataFrame({"uid": [f"{name}/{key}" for key in made.cle_source], "source": name,
                                   "cle_source": made.cle_source, "label": 0, "speaker": made.locuteur,
                                   "chemin": [str(Path(folder) / p) for p in made.chemin]}))
    for folder in sorted((out_directory / "aac32").glob(f"*_{CODEC}")):
        manifest = folder / MANIFEST
        if not manifest.exists():
            continue
        made = pd.read_csv(manifest, dtype=str, keep_default_na=False)
        parts.append(pd.DataFrame({"uid": made.uid, "source": folder.name, "cle_source": made.cle_source,
                                   "label": made.label.astype(int), "speaker": made.locuteur,
                                   "chemin": [str(folder / p) for p in made.chemin]}))
    if not parts:
        raise SystemExit("Aucun extrait à passer dans le réseau (clones commerciaux ou dossiers aac32 absents)")
    clips = pd.concat(parts, ignore_index=True)
    clips["groupe"] = GROUP
    if clips.uid.duplicated().any():
        raise SystemExit(f"uid en double : {clips.uid[clips.uid.duplicated()].iloc[0]}")
    return clips


def extract(arguments: argparse.Namespace) -> None:
    import torch
    import truncated_model
    from torch.utils.data import DataLoader
    from etape20_adaptation import LevelAudioDataset
    from extract_embeddings import cached_uids, save_embedding_part

    timer = common.Timer()
    named = parse_named(arguments.truncated_model, "--truncated-model")
    if len(named) != 1:
        raise SystemExit("extract : un seul --truncated-model nom=retenu.pth")
    (name, weights), = named.items()
    cache_folder = common.output_subdirectory(arguments, "plongements", name)
    clips = new_clips(arguments)
    missing = [path for path in clips.chemin if not Path(path).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} fichiers audio absents, par exemple {missing[0]}")
    common.write_parquet(clips.drop(columns="chemin"), cache_folder / CLIPS_NAME)
    print(clips.groupby(["source", "label"]).size().to_string())
    clips = clips[~clips.uid.isin(cached_uids(cache_folder))].reset_index(drop=True)
    print(f"{name} : {len(clips)} extraits à passer dans le réseau | {timer}", flush=True)
    if len(clips):
        device = common.detect_device(arguments.device)
        model = truncated_model.load_truncated(arguments.ssl_repo, arguments.weights, weights, arguments.truncated_layers, device)
        if not hasattr(model, "embed"):
            raise SystemExit(f"{weights} garde AASIST : pas de représentation d'entrée de tête à extraire")
        loader = DataLoader(LevelAudioDataset(clips.chemin.tolist(), None), batch_size=arguments.batch, shuffle=False,
                            num_workers=arguments.workers)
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



# ================================================================ probes (CPU)


def fit_and_score(task: tuple) -> np.ndarray:
    from probes import bona_fide_probability, make_probe

    train_features, train_labels, test_features = task
    probe = make_probe().fit(train_features, train_labels)
    return bona_fide_probability(probe, test_features)


def training_table(arguments: argparse.Namespace) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Base of the lab (step 20) and the training clips of group A (step 21 cache for vrai and f5, step 25 cache for the
    rest), with their layer 8 features, levels and durations."""
    source_table = pd.read_parquet(Path(arguments.source_cache) / CLIPS_NAME)
    source_table["uid"] = source_table.uid.astype(str)
    base = balanced_source(source_table, arguments.seed)
    base = base.assign(source="labo_" + base.corpus.astype(str), cle_source="")[["uid", "source", "cle_source", "label", "speaker"]]
    base_features = representation_features(arguments.source_cache, base.uid.tolist())

    keys = set(plan_group(arguments.plan).cle_source)
    parts, features, extras = [], [], []
    for folder, wanted in ((arguments.step21_cache, {REAL, "f5"}), (arguments.train_cache, None)):
        clips = pd.read_parquet(Path(folder) / CLIPS_NAME)
        clips["uid"] = clips.uid.astype(str)
        clips = clips[clips.cle_source.isin(keys)]
        if wanted is not None:
            clips = clips[clips.source.isin(wanted)]
        clips = clips[["uid", "source", "cle_source", "label", "speaker"]].reset_index(drop=True)
        cache_uids, arrays = read_cache(folder, [REPRESENTATION_KEY, LEVEL_KEY, DURATION_KEY])
        rows = aligned(cache_uids, arrays, clips.uid.tolist(), folder)
        parts.append(clips)
        features.append(rows[REPRESENTATION_KEY].astype(np.float32))
        extras.append(pd.DataFrame({"source": clips.source, "duree": rows[DURATION_KEY], "niveau": rows[LEVEL_KEY]}))
    train = pd.concat([base] + parts, ignore_index=True)
    train["label"] = train.label.astype(int)
    train_features = np.concatenate([base_features] + features)
    if not np.isfinite(train_features).all():
        raise SystemExit("valeurs non finies dans les représentations d'entraînement")
    if train.uid.duplicated().any():
        raise SystemExit(f"uid en double à l'entraînement : {train.uid[train.uid.duplicated()].iloc[0]}")
    return train, train_features, pd.concat(extras, ignore_index=True)


def available_generators(train: pd.DataFrame, wanted: list[str] | None = None) -> list[str]:
    present = set(train.source)
    candidates = [g for g in GENERATORS if g == "f5" or not wanted or g in wanted]
    kept = [generator for generator in candidates if {generator, coded(generator)} <= present]
    for generator in GENERATORS:
        if generator not in kept:
            reason = "non demandé (--generators)" if generator not in candidates else "sources absentes"
            print(f"{generator} : bras retirés ({reason})")
    keys = train[train.cle_source != ""]
    for generator in kept:
        count = keys[keys.source.isin([generator, coded(generator)])].groupby("cle_source").source.nunique().eq(2).sum()
        print(f"{generator} : {count} cibles avec la version propre et la version AAC")
    if "f5" not in kept:
        raise SystemExit("f5 et f5_aac sont nécessaires (référence de P1)")
    return kept


def arms_for(generators: list[str]) -> dict[str, tuple[str, str] | None]:
    arms: dict[str, tuple[str, str] | None] = {"labo": None}
    for generator in generators:
        for variant in VARIANTS:
            arms[f"{generator}_{variant}"] = arm_sources(generator, variant)
    return arms


def comparisons_for(generators: list[str]) -> list[tuple[str, str, str]]:
    pairs = [(f"{g}_p", "f5_p", "P1") for g in generators if g in COMMERCIAL]
    pairs += [(f"{g}_rv", f"{g}_p", "P2") for g in generators]
    pairs += [(f"{g}_r", f"{g}_p", "P3") for g in generators]
    pairs += [(f"{g}_vr", f"{g}_p", "") for g in generators]
    pairs += [(f"{g}_rv", f"{g}_vr", "") for g in generators]
    pairs += [(f"{g}_p", "labo", "") for g in generators]
    return pairs


def verdict(rule: str, difference: float, bounds: tuple[float, float], gap: float, rejected_lower: bool) -> str:
    better = difference <= -gap and bounds[1] < 0
    worse = difference >= gap and bounds[0] > 0
    if rule == "P1":
        return "confirmée" if better else "contredite" if worse else "indéterminée"
    if rule == "P2":
        if better:
            return "confirmée" if rejected_lower else "EER plus bas, mais pas moins de vrais rejetés"
        return "contredite" if worse else "indéterminée"
    if rule == "P3":
        return "confirmée" if worse else "contredite" if better else "indéterminée"
    return ""


def probes(arguments: argparse.Namespace) -> None:
    from joblib import Parallel, delayed
    from etape19_langue import probe_frame

    timer = common.Timer()
    output_directory = common.output_subdirectory(arguments, OUTPUT_DIRECTORY + arguments.tag)

    frame = probe_frame(arguments)
    if arguments.limit:
        kept = frame.groupby("label").speaker.unique().explode().groupby(level=0).head(arguments.limit)
        frame = frame[frame.speaker.isin(set(kept))].reset_index(drop=True)
    test_features = representation_features(arguments.target_cache, frame.uid.tolist())

    train, train_features, extras = training_table(arguments)
    generators = available_generators(train, arguments.generators)
    arms = arms_for(generators)
    needed = {REAL, coded(REAL)} | {source for generator in generators for source in (generator, coded(generator))}
    sources_of_key = train[train.cle_source != ""].groupby("cle_source").source.agg(set)
    complete = np.array(sorted(key for key, present in sources_of_key.items() if needed <= present))
    if len(complete) < 2:
        raise SystemExit(f"Trop peu de cibles complètes : {len(complete)}")
    doses = sorted({min(dose, len(complete)) for dose in arguments.doses})
    main_dose = doses[-1]
    base_rows = np.flatnonzero((train.cle_source == "").to_numpy())
    source_array, key_array = train.source.to_numpy(), train.cle_source.to_numpy()
    print(f"ML-ITW : {len(frame)} extraits, {frame.speaker.nunique()} locuteurs ; base de labo {len(base_rows)} extraits ; "
          f"générateurs {generators} ; cibles complètes {len(complete)} ; doses {doses} | {timer}", flush=True)

    tasks, keys, sizes = [], [], []
    for dose in doses:
        for draw in range(arguments.draws):
            generator = np.random.default_rng([arguments.seed, 25, dose, draw])
            drawn = np.isin(key_array, generator.choice(complete, dose, replace=False))
            for arm, sources in arms.items():
                rows = base_rows if sources is None else np.sort(np.concatenate(
                    [base_rows, np.flatnonzero(drawn & (source_array == sources[0])),
                     np.flatnonzero(drawn & (source_array == sources[1]))]))
                labels = train.label.to_numpy()[rows]
                tasks.append((train_features[rows], labels, test_features))
                keys.append((arm, dose, draw))
                sizes.append({"bras": arm, "dose": dose, "tirage": draw, "vrais": int((labels == 1).sum()),
                              "faux": int((labels == 0).sum())})
    print(f"{len(tasks)} sondes à entraîner ({len(doses)} doses x {arguments.draws} tirages x {len(arms)} bras) | {timer}",
          flush=True)
    results = Parallel(n_jobs=arguments.jobs)(delayed(fit_and_score)(task) for task in tasks)
    print(f"Sondes faites | {timer}", flush=True)

    labels = frame.label.to_numpy().astype(int)
    scores = dict(zip(keys, results))
    draw_eers = pd.DataFrame([{"bras": arm, "dose": dose, "tirage": draw, "eer": common.compute_eer(labels, value)}
                              for (arm, dose, draw), value in scores.items()])
    wide = frame.copy()
    columns = []
    for dose in doses:
        for arm in arms:
            column = f"{arm}@{dose}"
            wide[column] = np.mean([scores[(arm, dose, draw)] for draw in range(arguments.draws)], axis=0)
            columns.append(column)
    model_scores = parse_named(arguments.model_scores, "--model-scores")
    if model_scores:
        from etape20_adaptation import model_scores_frame
        wide = pd.concat([wide, model_scores_frame(wide, model_scores)], axis=1)
    point, bootstrap = finetune_eval.eer_draws(wide, columns + list(model_scores), arguments.n_boot, arguments.seed)

    table = []
    for column in columns + list(model_scores):
        arm, _, dose = column.partition("@")
        arm_draws = draw_eers[(draw_eers.bras == arm) & (draw_eers.dose == int(dose))].eer if dose else pd.Series(dtype=float)
        rates = threshold_rates(labels, wide[column].to_numpy(), PROBABILITY_THRESHOLD) if dose else \
            {"vrais_rejetes": np.nan, "faux_acceptes": np.nan}
        table.append({"bras": arm, "dose": int(dose) if dose else np.nan, "eer": point[column],
                      **dict(zip(("ic_bas", "ic_haut"), finetune_eval.interval(bootstrap[column]))),
                      "eer_tirage_min": arm_draws.min() if len(arm_draws) else np.nan,
                      "eer_tirage_max": arm_draws.max() if len(arm_draws) else np.nan, **rates})
    table = pd.DataFrame(table)
    rejected = table[table.dose == main_dose].set_index("bras").vrais_rejetes

    comparisons = []
    for first, second, rule in comparisons_for(generators):
        a, b = f"{first}@{main_dose}", f"{second}@{main_dose}"
        difference = point[a] - point[b]
        bounds = finetune_eval.interval(bootstrap[a] - bootstrap[b])
        first_draws = draw_eers[(draw_eers.bras == first) & (draw_eers.dose == main_dose)].set_index("tirage").eer
        second_draws = draw_eers[(draw_eers.bras == second) & (draw_eers.dose == main_dose)].set_index("tirage").eer
        draw_differences = first_draws - second_draws
        comparisons.append({"regle": rule, "comparaison": f"{first} − {second}", "difference": difference,
                            "ic_bas": bounds[0], "ic_haut": bounds[1], "tirage_min": draw_differences.min(),
                            "tirage_max": draw_differences.max(),
                            "vrais_rejetes_difference": rejected[first] - rejected[second],
                            "verdict": verdict(rule, difference, bounds, arguments.seed_gap,
                                               rejected[first] < rejected[second])})
    comparisons = pd.DataFrame(comparisons)

    main_columns = [f"{arm}@{main_dose}" for arm in arms]
    languages = language_table(wide, main_columns + list(model_scores))
    platforms = platform_table(wide, main_columns + list(model_scores), MIN_PER_CLASS_PLATFORM)
    levels = (extras.groupby("source").agg(extraits=("duree", "size"), duree_mediane=("duree", "median"),
                                           niveau_median=("niveau", "median")).reset_index())

    common.write_csv(table, output_directory / "eer_bras.csv", index=False)
    common.write_csv(comparisons, output_directory / "comparaisons.csv", index=False)
    common.write_csv(draw_eers, output_directory / "eer_tirages.csv", index=False)
    common.write_csv(pd.DataFrame(sizes), output_directory / "tailles.csv", index=False)
    common.write_csv(languages, output_directory / "eer_langue.csv", index=False)
    common.write_csv(platforms, output_directory / "eer_plateforme.csv", index=False)
    common.write_csv(levels, output_directory / "durees_niveaux.csv", index=False)
    common.write_parquet(wide[["uid"] + columns], output_directory / "scores_bras.parquet")
    write_summary(arguments, frame, len(base_rows), len(complete), doses, generators, table, comparisons, languages,
                  platforms, levels, pd.DataFrame(sizes), list(model_scores))
    print("Écrit :", output_directory, "|", timer)


def write_summary(arguments, frame, base_size, complete, doses, generators, table, comparisons, languages, platforms,
                  levels, sizes, model_names) -> None:
    main_dose = doses[-1]
    lines = ["## Étape 25 : générateurs commerciaux et canal AAC 32 kb/s (sonde sur la couche 8 figée de c8_mlp_temoin)", "",
             f"- ML-ITW diagnostic : {len(frame)} extraits, {frame.speaker.nunique()} locuteurs. Partie finale non lue.",
             f"- Base de labo commune à tous les bras : {base_size} extraits (ASVspoof eval et SpoofCeleb eval, autant de "
             "vrais que de faux par corpus, comme à l'étape 21).",
             f"- Cibles : groupe A du plan de l'étape 21, {complete} cibles complètes (vraie voix, F5, "
             + ", ".join(g for g in generators if g != "f5") + ", et la version AAC de chacun). Générateurs : "
             + ", ".join(generators) + ".",
             f"- Doses {', '.join(str(d) for d in doses)} cibles par tirage, {arguments.draws} tirages par dose, les mêmes "
             "cibles pour tous les bras d'un tirage ; score d'un bras = probabilité moyenne des tirages.",
             "- Bras : g_p = V + g, g_r = V + g en AAC, g_rv = V en AAC + g en AAC, g_vr = V en AAC + g.",
             f"- IC 95 % par bootstrap sur les locuteurs ({arguments.n_boot} tirages, appariés). Vrais rejetés et faux "
             f"acceptés au seuil {PROBABILITY_THRESHOLD} de probabilité de bona fide.", "",
             f"### Verdicts (règles fixées avant les résultats, dose {main_dose})", ""]
    for row in comparisons[comparisons.regle != ""].itertuples():
        lines.append(f"- **{row.regle}, {row.comparaison}** : "
                     f"{with_interval(row.difference, (row.ic_bas, row.ic_haut), sign=True)} point, vrais rejetés "
                     f"{100 * row.vrais_rejetes_difference:+.1f} points → **{row.verdict}**.")
    lines += ["", "### EER (%) par bras", "",
              "| Bras | Dose | EER % [IC 95 %] | Tirages (plus bas – plus haut) | Vrais rejetés % | Faux acceptés % | "
              "Vrais / faux à l'entraînement (tirage 0) |", "|---|---|---|---|---|---|---|"]
    first_draw = sizes[sizes.tirage == 0].set_index(["bras", "dose"])
    for row in table.itertuples():
        if np.isfinite(row.dose):
            size = first_draw.loc[(row.bras, int(row.dose))]
            spread = f"{percent(row.eer_tirage_min)} – {percent(row.eer_tirage_max)}"
            lines.append(f"| {row.bras} | {int(row.dose)} | {with_interval(row.eer, (row.ic_bas, row.ic_haut))} | {spread} | "
                         f"{percent(row.vrais_rejetes)} | {percent(row.faux_acceptes)} | {size.vrais} / {size.faux} |")
        else:
            lines.append(f"| {row.bras} | — | {with_interval(row.eer, (row.ic_bas, row.ic_haut))} | tête du modèle | — | — | — |")
    lines += ["", f"### Différences appariées, dose {main_dose} (points d'EER, négatif = le premier bras fait mieux)", "",
              "| Règle | Comparaison | Différence [IC 95 %] | Tirages | Vrais rejetés (points) | Verdict |",
              "|---|---|---|---|---|---|"]
    for row in comparisons.itertuples():
        lines.append(f"| {row.regle or '—'} | {row.comparaison} | "
                     f"{with_interval(row.difference, (row.ic_bas, row.ic_haut), sign=True)} | "
                     f"{100 * row.tirage_min:+.1f} – {100 * row.tirage_max:+.1f} | {100 * row.vrais_rejetes_difference:+.1f} | "
                     f"{row.verdict or 'sans verdict'} |")
    shown = [column for column in languages.columns if column != "groupe"]
    lines += ["", f"### EER (%) par groupe de langue, dose {main_dose}", "",
              "| Groupe | " + " | ".join(c.split("@")[0] for c in shown) + " |", "|---|" + "---|" * len(shown)]
    for _, row in languages.iterrows():
        lines.append(f"| {row['groupe']} | " + " | ".join(percent(row[c]) for c in shown) + " |")
    if len(platforms):
        shown = [c for c in platforms.columns if c not in ("platform", "vrais", "faux", "locuteurs")]
        lines += ["", f"### EER (%) par plateforme (au moins {MIN_PER_CLASS_PLATFORM} extraits par classe), dose {main_dose}",
                  "", "| Plateforme | Vrais / faux (locuteurs) | " + " | ".join(c.split("@")[0] for c in shown) + " |",
                  "|---|---|" + "---|" * len(shown)]
        for _, row in platforms.iterrows():
            lines.append(f"| {row['platform']} | {row['vrais']} / {row['faux']} ({row['locuteurs']}) | "
                         + " | ".join(percent(row[c]) for c in shown) + " |")
    lines += ["", "### Durée et niveau des extraits d'entraînement par source (avant la coupe de 64 600 échantillons)", "",
              "| Source | Extraits | Durée médiane (s) | Niveau médian (dBFS) |", "|---|---|---|---|"]
    lines += [f"| {row.source} | {row.extraits} | {row.duree_mediane:.2f} | {row.niveau_median:.1f} |"
              for row in levels.itertuples()]
    folder = OUTPUT_DIRECTORY + arguments.tag
    lines += ["", f"- Tableaux : `{folder}/*.csv`, scores par bras : `{folder}/scores_bras.parquet`."]
    common.write_summary_fragment(arguments, SUMMARY_NAME + arguments.tag, "\n".join(lines))
    print("\n".join(lines))



def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    real_parser = common.add_common_arguments(commands.add_parser("vrais"))
    real_parser.add_argument("--plan", required=True, help="etape21/plan.csv")
    real_parser.add_argument("--spoofceleb-drive", required=True, help="dossier des zips et de manifeste.csv")
    real_parser.add_argument("--audio-root", required=True)

    codec_parser = common.add_common_arguments(commands.add_parser("recompress"))
    codec_parser.add_argument("--plan", required=True)
    codec_parser.add_argument("--audio-root", required=True)
    codec_parser.add_argument("--f5-dir", required=True, help="etape10/clones_c2")
    codec_parser.add_argument("--clone-dir", action="append", default=[], help="nom=dossier de clones (eleven, openai)")
    codec_parser.add_argument("--jobs", type=int, default=1)

    extract_parser = common.add_common_arguments(commands.add_parser("extract"), with_model_options=True)
    extract_parser.add_argument("--clone-dir", action="append", default=[], help="nom=dossier de clones (eleven, openai)")
    extract_parser.add_argument("--truncated-model", action="append", required=True, help="nom=retenu.pth")
    extract_parser.add_argument("--truncated-layers", type=int, default=8)
    extract_parser.add_argument("--save-every", type=int, default=1000)

    probe_parser = common.add_common_arguments(commands.add_parser("probes"))
    probe_parser.add_argument("--plan", required=True)
    probe_parser.add_argument("--step21-cache", required=True, help="etape21/plongements/c8_mlp_temoin (vrai, f5)")
    probe_parser.add_argument("--train-cache", required=True, help="plongements de extract (clones commerciaux, AAC)")
    probe_parser.add_argument("--source-cache", required=True, help="etape20/plongements/c8_source")
    probe_parser.add_argument("--clips", required=True, help="extraits.parquet de la partie diagnostic")
    probe_parser.add_argument("--platforms", required=True)
    probe_parser.add_argument("--target-cache", required=True, help="couche 8 du même réseau sur ML-ITW diagnostic")
    probe_parser.add_argument("--model-scores", action="append", help="nom=scores du modèle (référence)")
    probe_parser.add_argument("--doses", type=int, nargs="+", default=[300, 800])
    probe_parser.add_argument("--generators", nargs="+", choices=COMMERCIAL, default=None,
                              help="générateurs commerciaux inclus (défaut : tous ceux présents ; f5 toujours inclus)")
    probe_parser.add_argument("--tag", default="", help="suffixe du dossier de sorties et du rapport (ex. _sans_fish)")
    probe_parser.add_argument("--draws", type=int, default=5)
    probe_parser.add_argument("--seed-gap", type=float, default=0.014, help="seuil des règles, en fraction (0,014 = 1,4 point)")
    probe_parser.add_argument("--n-boot", type=int, default=1000)
    probe_parser.add_argument("--jobs", type=int, default=1)

    arguments = parser.parse_args()
    common.seed_everything(arguments.seed)
    {"vrais": vrais, "recompress": recompress, "extract": extract, "probes": probes}[arguments.command](arguments)


if __name__ == "__main__":
    main()
