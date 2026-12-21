"""Étape 8. Linear head on the frozen fine-tuned model, scored like the runs of step 7 (no training of the network).

The detector is Best_LA_model_for_DF.pth cut at one representation (default l8, the output of XLS-R transformer
layer 8 averaged over time), with a linear probe in place of AASIST and its output layer.

Training data of the heads (the clips of step 4, read from the per-clip cache of extract_embeddings.py, so the
clean heads need no GPU). The index of E4_plongements/finetune_complet is rebuilt from <out>/resultats/E2_echantillons.
  <rep>_asv          ASVspoof train only (the S1 probe of step 4h, 5 580 clips)
  <rep>_scl<f>       ASVspoof train plus a fraction f of the SpoofCeleb train, the fractions of step 4h
                     (025 = 0.25 %, five draws, scores averaged; 05 = 0.5 %, five draws; 1 = 1 %, bucket 0, the
                     SpoofCeleb files of run C1; 2 = 2 %, buckets 0 and 1, the files of run C2)
  <name>_aug         the same clips, plus --copies augmented copies of each (the augmentation of David's
                     train_aug.py: simulated RIR p 0.3, MUSAN noise and music at 0 to 20 dB SNR p 0.5, MP3 or Opus
                     p 0.3, no RawBoost, training halves of the banks), from extract-augmented
  <rep>_asv_<extra>, <rep>_scl<f>_<extra>
                     (étape 10, fit --extra-manifest) the clips of <rep>_asv and <rep>_scl<f> (f = --extra-fraction),
                     plus spoofed clips that are not in the cache of step 4 (F5-TTS clones of
                     scripts/build_spoofceleb_clones.py), from extract-extra. A clone belongs to draw d when its
                     source bona fide clip is in draw d of fraction f; draw d of both heads gets the clones of draw d
                     (the single ASVspoof set is repeated for each draw), so both heads see the same clones.
Each probe is make_probe() of probes.py (StandardScaler, then logistic regression with balanced classes).

Commands:
  fit                (CPU) fits the heads and writes --heads-file (default <out>/E8_tete_lineaire/tetes.joblib)
                     and its .json; prints the EER of each head on the ML-ITW and In-the-Wild clips of step 4, as
                     a check against the 4h table (l8: asv 40.8 and 15.0 %, 0.25 % 26.8 and 8.4 %, 1 % 29.1 and
                     10.5 %, 2 % 28.7 and 11.4 %). With --augmented, also the _aug heads.
  extract-augmented  (GPU) runs the frozen model on --copies augmented copies of every training clip of the
                     requested fractions and caches the representations in <out>/cache/<AUGMENTED_CACHE> (keys
                     "<uid>#<copy>"; each copy has its own fixed seed, so a cut run resumes with the same audio).
                     ASVspoof train is read from --la-root, SpoofCeleb from --spoofceleb-root with the paths of the
                     run list --spoofceleb-list (listes/C2.csv holds every file up to 2 %).
  extract-train      (GPU) runs the model of --weights (e.g. the Tak-format export of a run of truncated_model.py)
                     on the training clips of the requested fractions (ASVspoof train and SpoofCeleb, read as in
                     extract-augmented, no augmentation) and caches their representations in <out>/cache/<--cache-name>,
                     with the code and input of step 4. Then fit --embedding-cache <that folder> --train-only fits heads
                     on that network, frozen (étape 11).
                     Étape 13: with --level-dbfs, every clip is set to that RMS level before the crop (as score).
  targets            (CPU) writes the bona fide SpoofCeleb clips of the draws of --fraction (columns uid,
                     cle_segment, speaker, tirages) to --targets-file, the input of build_spoofceleb_clones.py.
  extract-extra      (GPU) runs the frozen model on every clip of --extra-manifest (clones.csv: uid, chemin relative
                     to the folder of the manifest) and caches its representations in <out>/cache/<EXTRA_CACHE>,
                     with the code and input of step 4 (extract_embeddings.extract_into_cache, 64 600 samples).
  report-extra       (CPU) the heads of --pairs next to their reference on the scores of score (same clips, same
                     bootstrap over speakers as finetune_eval.py report, so the differences are paired), the
                     rates at each head's EER threshold on ASVspoof eval, and the counts of the clones. Numbers
                     only. Fragment resume/80_<extra-name>.md.
  score              runs the frozen model once per clip of --list and caches its representations in
                     <out>/E8_tete_lineaire/plongements/<list name>/ (later heads are then scored without GPU), and
                     writes the bona fide probability of each head as a model named lin_<head> in
                     <out>/E7_finetuning/scores/<list name>/, the folder of finetune_eval.py; finetune_eval.py report
                     then puts the heads next to the runs of step 7 (same clips, same paired bootstrap over
                     speakers). Same input as eval_eer.py (64 600 samples, repeated if shorter).
                     Étape 13: with --level-dbfs, every clip is set to that RMS level (degrade_itw.niveau_rms, as
                     finetune_eval.py score --level-dbfs) before the crop; representations and scores then go to
                     plongements/<list name>_niveau/ and scores/<list name>_niveau/. --feature-folder reads the
                     representations of an earlier run (read only: missing clips stop the run instead of being
                     extracted), e.g. those of step 9 for the heads of head_ablation.py capacity on the network of
                     coupe8_C2. --model-prefix replaces lin_ in the model names (c8_ for heads on that network).

The layer is fixed before scoring (l8: lowest EER of the 4h probes on ML-ITW diagnostic and on In-the-Wild).
The final part of ML-ITW stays reserved: score evaluation_finale.parquet only for the head kept at the very end.

Example (Colab, see outputs/colab/etape8_tete_lineaire_colab.ipynb and etape8b_tetes_dose_augmentation_colab.ipynb):
  python analysis/linear_head.py fit --out <drive>/analyse_corpus --fractions 0.25,1,2
  python analysis/linear_head.py score --out <drive>/etape7/evaluation --heads-file <heads> --list ... --limit 20
  python analysis/linear_head.py extract-augmented --out <drive>/analyse_corpus --fractions 0.25,1,2 \
      --la-root /content/etape7_paquet/LA --spoofceleb-list <drive>/etape7/protocoles/listes/C2.csv \
      --spoofceleb-root /content/spoofceleb_audio --noise-bank <drive>/bruits/musan.npy \
      --rir-bank <drive>/bruits/simulated_rirs.npy
  python analysis/linear_head.py fit --out <drive>/analyse_corpus --fractions 0.25,1,2 --augmented
  python analysis/finetune_eval.py report --out <drive>/etape7/evaluation --runs <drive>/etape7/runs
Étape 10 (outputs/colab/etape10_f5_spoofceleb_colab.ipynb):
  python analysis/linear_head.py targets --out <drive>/analyse_corpus --fraction 0.25 --targets-file <drive>/etape10/cibles.csv
  python analysis/linear_head.py extract-extra --out <drive>/analyse_corpus --extra-manifest <drive>/etape10/clones/clones.csv
  python analysis/linear_head.py fit --out <drive>/analyse_corpus --heads-file <heads_f5> \
      --extra-manifest <drive>/etape10/clones/clones.csv --extra-name f5 --extra-fraction 0.25
  python analysis/linear_head.py report-extra --out <drive>/etape7/evaluation --heads-file <heads_f5> \
      --extra-manifest <drive>/etape10/clones/clones.csv --extra-name f5 --pairs l8_scl025_f5:l8_scl025,l8_asv_f5:l8_asv
"""
from __future__ import annotations

import argparse
import json
import random
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import common
from probes import bona_fide_probability, make_probe


HEAD_DIRECTORY = "E8_tete_lineaire"
EMBEDDING_CACHE = "embeddings_Best_LA_model_for_DF"
AUGMENTED_CACHE = "embeddings_aug_Best_LA_model_for_DF"
EXTRA_CACHE = "embeddings_{name}_Best_LA_model_for_DF"
MODEL_PREFIX = "lin_"
CHECK_CORPORA = ["mlitw", "itw"]
# Samples of step 2 whose union is the index of E4_plongements/finetune_complet
SAMPLE_FILES = ["analyse.parquet", "complets.parquet", "dose.parquet"]
FRACTION_TAG = {0.1: "01", 0.25: "025", 0.5: "05", 1.0: "1", 2.0: "2"}



# ================================================================ data of step 4


# The heads live in the real output folder, so a --limit trial of score uses the real heads.
def head_file(arguments: argparse.Namespace) -> Path:
    return Path(arguments.heads_file) if arguments.heads_file else Path(arguments.out) / HEAD_DIRECTORY / "tetes.joblib"


def samples_directory(arguments: argparse.Namespace) -> Path:
    return Path(arguments.samples) if arguments.samples else Path(arguments.out) / "resultats" / "E2_echantillons"


# Index of E4_plongements/finetune_complet rebuilt from the samples of step 2 (same rows, sorted by uid as there).
def step4_index(directory: Path) -> pd.DataFrame:
    wanted = set(common.read_uid_list(directory / "extraction_finetune.parquet"))
    samples = pd.concat([pd.read_parquet(directory / name) for name in SAMPLE_FILES], ignore_index=True)
    index = samples.drop_duplicates("uid")
    index = index[index.uid.isin(wanted)].sort_values("uid").reset_index(drop=True)
    if len(index) != len(wanted):
        raise SystemExit(f"{len(wanted) - len(index)} extraits de l'étape 4 absents des échantillons de {directory}")
    return index


def parse_fractions(text: str) -> list[float]:
    fractions = [float(value) for value in text.split(",") if value.strip()]
    unknown = [fraction for fraction in fractions if fraction not in FRACTION_TAG]
    if unknown:
        raise SystemExit(f"Fractions inconnues {unknown} : celles de l'étape 4h sont {sorted(FRACTION_TAG)}")
    return fractions


# Training positions (rows of the step 4 index) of every head: {name suffix: [positions of each draw]}.
def training_sets(index: pd.DataFrame, fractions: list[float], seed: int, bucket_count: int) -> dict[str, list[np.ndarray]]:
    from speaker_dose_probes import dose_sets

    position_of_uid = pd.Series(np.arange(len(index)), index=index.uid)
    asvspoof_positions = np.flatnonzero((index.corpus == "asv19_train").to_numpy())
    draws_of_fraction = dose_sets(index, seed, bucket_count)
    sets = {"asv": [asvspoof_positions]}
    for fraction in fractions:
        if fraction not in draws_of_fraction:
            raise SystemExit(f"Fraction {fraction:g} % absente avec --buckets {bucket_count}")
        sets[f"scl{FRACTION_TAG[fraction]}"] = [np.concatenate([asvspoof_positions, position_of_uid[rows.uid].to_numpy()])
                                                for rows in draws_of_fraction[fraction]]
    return sets


# Representations of the given keys, from the .npz parts of an embedding cache (rows in the order of keys).
def cached_features(cache_folder: Path, keys: pd.Series | list[str], representation: str) -> np.ndarray:
    keys = list(keys)
    row_of_key = {key: row for row, key in enumerate(keys)}
    features: np.ndarray | None = None
    for part_file in sorted(Path(cache_folder).glob("part_*.npz")):
        part = np.load(part_file, allow_pickle=True)
        if representation not in part.files:
            continue
        rows = np.array([row_of_key.get(key, -1) for key in part["uid"].tolist()])
        kept = rows >= 0
        if not kept.any():
            continue
        values = part[representation]
        if features is None:
            features = np.full((len(keys), values.shape[1]), np.nan, dtype=np.float32)
        features[rows[kept]] = values[kept]
    missing = len(keys) if features is None else int(np.isnan(features).any(axis=1).sum())
    if missing:
        raise SystemExit(f"{representation} : {missing} extraits sur {len(keys)} absents du cache {cache_folder}")
    return features


# Bona fide probability of a head, averaged over its probes (one probe per draw).
def head_probability(head: dict[str, Any], features: np.ndarray) -> np.ndarray:
    return np.mean([bona_fide_probability(probe, features.astype(np.float64)) for probe in head["probes"]], axis=0)


def copy_key(uid: str, copy: int) -> str:
    return f"{uid}#{copy}"


def extra_cache_folder(arguments: argparse.Namespace) -> Path:
    return Path(arguments.out) / "cache" / EXTRA_CACHE.format(name=arguments.extra_name)


# Clips of an extra manifest (clones.csv of build_spoofceleb_clones.py), paths made absolute: chemin is
# relative to the folder of the manifest.
def load_extra_clips(manifest_path: str | Path) -> pd.DataFrame:
    clips = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    clips["label"] = clips.label.astype(int)
    clips["chemin"] = [str(Path(manifest_path).parent / path) for path in clips.chemin]
    if clips.uid.duplicated().any():
        raise SystemExit(f"uid en double dans {manifest_path}")
    return clips.reset_index(drop=True)


# Rows of the extra clips of each draw of the fraction: those whose source bona fide clip is in the draw.
def extra_draws(index: pd.DataFrame, clips: pd.DataFrame, fraction: float, seed: int, bucket_count: int) -> list[np.ndarray]:
    from speaker_dose_probes import dose_sets

    return [np.flatnonzero(clips.uid_source.isin(set(rows.uid[rows.label == 1])).to_numpy())
            for rows in dose_sets(index, seed, bucket_count)[fraction]]



# ================================================================ fit


def fit(arguments: argparse.Namespace) -> None:
    import joblib

    if arguments.limit:
        raise SystemExit("fit n'a pas d'essai --limit : il ne prend que quelques minutes")

    timer = common.Timer()
    out = Path(arguments.out)
    cache_folder = Path(arguments.embedding_cache) if arguments.embedding_cache else out / "cache" / EMBEDDING_CACHE
    augmented_folder = out / "cache" / AUGMENTED_CACHE
    index = step4_index(samples_directory(arguments))
    labels = index.label.to_numpy()
    sets = training_sets(index, parse_fractions(arguments.fractions), arguments.seed, arguments.buckets)
    print(f"Index de l'étape 4 : {len(index)} extraits ; têtes : "
          + ", ".join(f"{name} ({len(draws)} tirage(s), {len(draws[0])} extraits)" for name, draws in sets.items()) + f" | {timer}")

    augmentation: dict[str, Any] | None = None
    if arguments.augmented:
        settings_file = augmented_folder / "augmentation.json"
        if not settings_file.exists():
            raise SystemExit(f"{settings_file} absent : lance d'abord extract-augmented")
        augmentation = json.loads(settings_file.read_text())

    # Clips outside the cache of step 4 (étape 10), never mixed with augmentation
    extra: dict[str, Any] | None = None
    if arguments.extra_manifest:
        if arguments.augmented:
            raise SystemExit("--extra-manifest et --augmented ne se combinent pas : aucune augmentation à l'étape 10")
        extra_fraction = float(arguments.extra_fraction)
        if extra_fraction not in parse_fractions(arguments.fractions):
            raise SystemExit(f"--extra-fraction {extra_fraction:g} doit être dans --fractions")
        clips = load_extra_clips(arguments.extra_manifest)
        extra = {"clips": clips, "labels": clips.label.to_numpy(), "cache": extra_cache_folder(arguments),
                 "draws": extra_draws(index, clips, extra_fraction, arguments.seed, arguments.buckets),
                 "sets": ["asv", f"scl{FRACTION_TAG[extra_fraction]}"]}
        orphans = len(clips) - len(np.unique(np.concatenate(extra["draws"])))
        if orphans:
            raise SystemExit(f"{orphans} extraits de {arguments.extra_manifest} sans vrai source dans un tirage de {extra_fraction:g} %")
        print(f"Extraits {arguments.extra_name} : {len(clips)}, par tirage "
              + ", ".join(str(len(rows)) for rows in extra["draws"]) + f" | {timer}")

    heads: dict[str, dict[str, Any]] = {}
    description: dict[str, dict[str, Any]] = {}
    prefix = arguments.head_prefix or ""
    trained_positions = np.unique(np.concatenate([positions for draws in sets.values() for positions in draws]))
    for representation in arguments.reps.split(","):
        if arguments.train_only:
            # A cache of extract-train holds the training clips only: the other rows stay empty, no check EER
            trained_features = cached_features(cache_folder, index.uid.iloc[trained_positions], representation)
            features = np.full((len(index), trained_features.shape[1]), np.nan, dtype=np.float32)
            features[trained_positions] = trained_features
        else:
            features = cached_features(cache_folder, index.uid, representation)
        print(f"{representation} lu du cache : {features.shape} | {timer}")

        # Augmented copies of the training clips, rows in the order of needed_positions
        augmented_copies: list[np.ndarray] = []
        row_in_needed = pd.Series(dtype=int)
        if augmentation is not None:
            needed_positions = np.unique(np.concatenate([positions for draws in sets.values() for positions in draws]))
            row_in_needed = pd.Series(np.arange(len(needed_positions)), index=needed_positions)
            for copy in range(augmentation["copies"]):
                keys = [copy_key(uid, copy) for uid in index.uid.to_numpy()[needed_positions]]
                augmented_copies.append(cached_features(augmented_folder, keys, representation))
            print(f"{representation} augmenté lu du cache : {len(augmented_copies)} copie(s) de {len(needed_positions)} extraits | {timer}")

        # Training examples of every head, one (features, labels) pair per draw, and what the draws hold
        head_examples: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        head_details: dict[str, dict[str, Any]] = {}
        variants = [("", False)] + ([("_aug", True)] if augmentation is not None else [])
        for suffix, with_copies in variants:
            for set_name, position_sets in sets.items():
                name = f"{prefix}{representation}_{set_name}{suffix}"
                head_examples[name] = []
                for positions in position_sets:
                    blocks = [features[positions]]
                    if with_copies:
                        blocks += [copies[row_in_needed[positions].to_numpy()] for copies in augmented_copies]
                    head_examples[name].append((np.concatenate(blocks), np.tile(labels[positions], len(blocks))))
                head_details[name] = {"extraits_entrainement": [int(len(positions)) for positions in position_sets],
                                      "vrais_entrainement": [int(labels[positions].sum()) for positions in position_sets],
                                      "augmentation": augmentation if with_copies else None, "hors_etape4": None}

        # Heads with the clips outside the cache of step 4: draw d gets the extra clips of draw d
        if extra is not None:
            extra_features = cached_features(extra["cache"], extra["clips"].uid, representation)
            print(f"{representation} des extraits {arguments.extra_name} lu du cache : {extra_features.shape} | {timer}")
            for set_name in extra["sets"]:
                position_sets = sets[set_name]
                if len(position_sets) not in (1, len(extra["draws"])):
                    raise SystemExit(f"{set_name} a {len(position_sets)} tirages, les extraits {arguments.extra_name} {len(extra['draws'])}")
                name = f"{prefix}{representation}_{set_name}_{arguments.extra_name}"
                draw_positions = [position_sets[draw if len(position_sets) > 1 else 0] for draw in range(len(extra["draws"]))]
                head_examples[name] = [(np.concatenate([features[positions], extra_features[rows]]),
                                        np.concatenate([labels[positions], extra["labels"][rows]]))
                                       for positions, rows in zip(draw_positions, extra["draws"])]
                head_details[name] = {"extraits_entrainement": [int(len(positions)) for positions in draw_positions],
                                      "vrais_entrainement": [int(labels[positions].sum()) for positions in draw_positions],
                                      "augmentation": None,
                                      "hors_etape4": {"nom": arguments.extra_name, "manifeste": str(arguments.extra_manifest),
                                                      "fraction": arguments.extra_fraction,
                                                      "extraits_par_tirage": [int(len(rows)) for rows in extra["draws"]],
                                                      "vrais_par_tirage": [int(extra["labels"][rows].sum()) for rows in extra["draws"]]}}

        for name, draws in head_examples.items():
            probes = [make_probe().fit(training_features.astype(np.float64), training_labels)
                      for training_features, training_labels in draws]
            counts = [int(len(training_labels)) for _, training_labels in draws]
            heads[name] = {"representation": representation, "probes": probes}
            description[name] = {"representation": representation, "tirages": len(probes),
                                 "exemples_entrainement": counts, **head_details[name]}
            checks = []
            for corpus in ([] if arguments.train_only else CHECK_CORPORA):
                rows = np.flatnonzero((index.corpus == corpus).to_numpy())
                probability = head_probability(heads[name], features[rows])
                checks.append(f"{corpus} {100 * common.compute_eer(labels[rows], probability):.1f} %")
            print(f"{name} : {len(probes)} sonde(s), {counts[0]} exemples, "
                  f"EER sur les extraits de l'étape 4 : {', '.join(checks) or '— (--train-only)'} | {timer}")

    path = head_file(arguments)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(heads, path)
    common.save_json(description, path.with_suffix(".json"))
    print("Écrit :", path, "|", timer)



# ================================================================ extract-augmented


# Waveform of eval_eer (64 600 samples, repeated), then David's Augmenter with a seed fixed per (clip, copy).
class AugmentedClips:
    def __init__(self, paths: list[str], keys: list[str], augmenter: Any, seed: int) -> None:
        self.paths, self.keys, self.augmenter, self.seed = paths, keys, augmenter, seed

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, position: int) -> tuple[Any, int]:
        import torch

        waveform = common.model_input_waveform(self.paths[position])
        state = random.getstate()
        random.seed(zlib.crc32(f"{self.seed}:{self.keys[position]}".encode()))
        waveform = self.augmenter(waveform)
        random.setstate(state)
        return torch.tensor(np.asarray(waveform, dtype=np.float32)), position


def training_paths(index: pd.DataFrame, positions: np.ndarray, arguments: argparse.Namespace) -> list[str]:
    rows = index.iloc[positions]
    spoofceleb_list = pd.read_csv(arguments.spoofceleb_list, dtype=str, keep_default_na=False)
    spoofceleb_list = spoofceleb_list[spoofceleb_list.racine == "spoofceleb"]
    spoofceleb_path = dict(zip("scl_train/" + spoofceleb_list.attaque + "/" + spoofceleb_list.cle,
                               [str(Path(arguments.spoofceleb_root) / path) for path in spoofceleb_list.chemin]))
    asvspoof_directory = Path(arguments.la_root) / "ASVspoof2019_LA_train" / "flac"
    paths, unknown = [], []
    for uid, corpus in zip(rows.uid, rows.corpus):
        if corpus == "asv19_train":
            paths.append(str(asvspoof_directory / f"{uid.split('/', 1)[1]}.flac"))
        elif uid in spoofceleb_path:
            paths.append(spoofceleb_path[uid])
        else:
            unknown.append(uid)
            paths.append("")
    if unknown:
        raise SystemExit(f"{len(unknown)} extraits SpoofCeleb absents de {arguments.spoofceleb_list}, par exemple {unknown[0]}")
    missing = [path for path in paths if not Path(path).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} fichiers audio absents, par exemple {missing[0]}")
    return paths


def extract_augmented(arguments: argparse.Namespace) -> None:
    import torch
    from torch.utils.data import DataLoader
    from augment import Augmenter, noise_bank, rir_bank
    from extract_embeddings import ActivationRecorder, cached_uids, save_embedding_part

    timer = common.Timer()
    index = step4_index(samples_directory(arguments))
    sets = training_sets(index, parse_fractions(arguments.fractions), arguments.seed, arguments.buckets)
    positions = np.unique(np.concatenate([draw for draws in sets.values() for draw in draws]))
    if arguments.limit:
        positions = np.concatenate([positions[index.corpus.to_numpy()[positions] == corpus][:arguments.limit]
                                    for corpus in ("asv19_train", "scl_train")])
    paths = training_paths(index, positions, arguments)
    print(f"Extraits d'entraînement : {len(positions)} | {timer}")

    # One augmentation setting per cache folder, so heads never mix two settings
    settings = {"copies": arguments.copies, "graine": arguments.seed, "bruits": str(arguments.noise_bank),
                "rir": str(arguments.rir_bank), "p_rir": arguments.p_rir, "p_bruit": arguments.p_noise,
                "p_codec": arguments.p_codec, "rsb_db": [arguments.snr_min, arguments.snr_max], "rawboost": "désactivé",
                "reference": "scripts/train_aug.py de David (bancs coupés par split(), moitié entraînement)"}
    cache_folder = common.cache_directory(arguments, AUGMENTED_CACHE)
    settings_file = cache_folder / "augmentation.json"
    if settings_file.exists():
        previous = json.loads(settings_file.read_text())
        if {key: value for key, value in previous.items() if key not in ("bruits", "rir")} != \
           {key: value for key, value in settings.items() if key not in ("bruits", "rir")}:
            raise SystemExit(f"{settings_file} a d'autres réglages : change de dossier --out ou efface ce cache")
    else:
        settings_file.write_text(json.dumps(settings, indent=2, ensure_ascii=False) + "\n")

    noises, _ = noise_bank(arguments.noise_bank).split()
    rirs, _ = rir_bank(arguments.rir_bank).split()
    augmenter = Augmenter(noises, rirs, p_rir=arguments.p_rir, p_noise=arguments.p_noise, p_codec=arguments.p_codec,
                          snr_db=(arguments.snr_min, arguments.snr_max))
    print(f"Bancs d'entraînement : {len(noises)} bruits, {len(rirs)} RIR ; ffmpeg {augmenter.ffmpeg}")

    done = cached_uids(cache_folder)
    uids = index.uid.to_numpy()[positions]
    items = [(copy_key(uid, copy), path) for copy in range(arguments.copies) for uid, path in zip(uids, paths)
             if copy_key(uid, copy) not in done]
    print(f"Copies augmentées : {len(uids) * arguments.copies}, dont {len(items)} à calculer | {timer}")
    if not items:
        return

    model, device = common.load_model(arguments)
    recorder = ActivationRecorder(model.ssl_model.model, model)
    representations = arguments.save_reps.split(",")
    keys = [key for key, _ in items]
    loader = DataLoader(AugmentedClips([path for _, path in items], keys, augmenter, arguments.seed),
                        batch_size=arguments.batch, shuffle=False, num_workers=arguments.workers)
    part_number = len(list(cache_folder.glob("part_*.npz")))
    buffer: dict[str, list] = {"uid": []}
    with torch.no_grad():
        for batch_number, (waveforms, item_positions) in enumerate(loader, start=1):
            model(waveforms.to(device))
            activations = recorder.pop()
            buffer["uid"] += [keys[position] for position in item_positions.numpy()]
            for representation in representations:
                buffer.setdefault(representation, []).append(activations[representation])
            if len(buffer["uid"]) >= arguments.save_every:
                save_embedding_part(cache_folder, part_number, buffer)
                part_number, buffer = part_number + 1, {"uid": []}
                print(f"{batch_number * arguments.batch}/{len(items)} | {timer}", flush=True)
    if buffer["uid"]:
        save_embedding_part(cache_folder, part_number, buffer)
    print("Écrit :", cache_folder, "|", timer)



# ================================================================ targets and extract-extra (étape 10)


# Bona fide SpoofCeleb clips of the draws of a fraction, with the draws that hold each of them.
def targets(arguments: argparse.Namespace) -> None:
    from speaker_dose_probes import dose_sets

    fraction = parse_fractions(arguments.fraction)[0]
    index = step4_index(samples_directory(arguments))
    draws_of_fraction = dose_sets(index, arguments.seed, arguments.buckets)
    if fraction not in draws_of_fraction:
        raise SystemExit(f"Fraction {fraction:g} % absente avec --buckets {arguments.buckets}")
    draws_of_uid: dict[str, list[int]] = {}
    for draw, rows in enumerate(draws_of_fraction[fraction]):
        for uid in rows.uid[rows.label == 1]:
            draws_of_uid.setdefault(uid, []).append(draw)
    bona_fide = index[index.uid.isin(draws_of_uid)].sort_values("uid")
    table = pd.DataFrame({"uid": bona_fide.uid.to_numpy(), "cle_segment": bona_fide.cle_segment.to_numpy(),
                          "speaker": bona_fide.speaker.to_numpy(),
                          "tirages": [";".join(str(draw) for draw in draws_of_uid[uid]) for uid in bona_fide.uid]})
    path = Path(arguments.targets_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    common.write_csv(table, path, index=False)
    per_draw = [int((rows.label == 1).sum()) for rows in draws_of_fraction[fraction]]
    print(f"Vrais de SpoofCeleb à {fraction:g} % : {len(table)} (union des {len(per_draw)} tirages : "
          f"{', '.join(map(str, per_draw))}), {table.speaker.nunique()} locuteurs")
    print("Écrit :", path)


def extract_extra(arguments: argparse.Namespace) -> None:
    from extract_embeddings import cached_uids, extract_into_cache

    timer = common.Timer()
    clips = load_extra_clips(arguments.extra_manifest)
    cache_folder = common.cache_directory(arguments, EXTRA_CACHE.format(name=arguments.extra_name))
    todo = clips[~clips.uid.isin(cached_uids(cache_folder))]
    if arguments.limit:
        todo = todo.head(arguments.limit)
    print(f"Extraits {arguments.extra_name} : {len(clips)}, dont {len(todo)} à passer dans le réseau | {timer}")
    if todo.empty:
        return
    missing = [path for path in todo.chemin if not Path(path).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} fichiers audio absents, par exemple {missing[0]}")
    # Same code and input as the cache of step 4 (fine-tuned model, 64 600 samples, repeated)
    arguments.model = "finetune"
    extract_into_cache(todo.reset_index(drop=True), cache_folder, arguments)
    print("Écrit :", cache_folder, "|", timer)



# Representations of the training clips of the requested fractions, by the model of --weights, no augmentation.
def extract_train(arguments: argparse.Namespace) -> None:
    from extract_embeddings import cached_uids, extract_into_cache
    from finetune_eval import check_normalization, level_transform

    timer = common.Timer()
    index = step4_index(samples_directory(arguments))
    sets = training_sets(index, parse_fractions(arguments.fractions), arguments.seed, arguments.buckets)
    positions = np.unique(np.concatenate([draw for draws in sets.values() for draw in draws]))
    cache_folder = common.cache_directory(arguments, arguments.cache_name)
    # Étape 13: a cache holds a single level (normalisation.json, refused if another level was written)
    check_normalization(cache_folder, arguments.level_dbfs)
    if arguments.level_dbfs is not None:
        print(f"Niveau RMS imposé : {arguments.level_dbfs} dBFS (avant la coupe)")
    done = cached_uids(cache_folder)
    positions = positions[~index.uid.iloc[positions].isin(done).to_numpy()]
    if arguments.limit:
        positions = np.concatenate([positions[index.corpus.to_numpy()[positions] == corpus][:arguments.limit]
                                    for corpus in ("asv19_train", "scl_train")])
    print(f"Extraits d'entraînement à passer dans le réseau ({arguments.weights}) : {len(positions)} | {timer}")
    if not len(positions):
        return
    clips = pd.DataFrame({"uid": index.uid.to_numpy()[positions], "chemin": training_paths(index, positions, arguments)})
    # Same code and input as the cache of step 4 (64 600 samples, repeated)
    arguments.model = "finetune"
    extract_into_cache(clips, cache_folder, arguments, level_transform(arguments))
    print("Écrit :", cache_folder, "|", timer)


# ================================================================ report-extra (étape 10)


def distribution(values: pd.Series, digits: int = 2) -> str:
    values = pd.to_numeric(values, errors="coerce").dropna()
    if values.empty:
        return "—"
    return (f"{values.mean():.{digits}f} / {values.median():.{digits}f} / "
            f"{values.quantile(0.1):.{digits}f} / {values.quantile(0.9):.{digits}f}")


def report_extra(arguments: argparse.Namespace) -> None:
    from finetune_eval import GROUPS, eer_draws, group_rows, interval, threshold_rates, with_interval

    pairs = [tuple(pair.split(":")) for pair in arguments.pairs.split(",")]
    names = list(dict.fromkeys(name for pair in pairs for name in pair))
    models = [MODEL_PREFIX + name for name in names]
    scores_directory = Path(arguments.out) / "E7_finetuning" / "scores" / arguments.list_name
    clips = pd.read_parquet(scores_directory / "extraits.parquet")
    for model in models:
        model_scores = common.read_cached_parts(scores_directory / model)
        if model_scores is None:
            raise SystemExit(f"Pas de scores pour {model} dans {scores_directory} : lance score d'abord")
        clips[model] = clips.uid.map(model_scores.drop_duplicates("uid").set_index("uid").score)
    complete = clips[models].notna().all(axis=1)
    if not complete.all():
        print(f"{int((~complete).sum())} extraits sans score pour au moins une tête : écartés")
    clips = clips[complete].reset_index(drop=True)

    eer_rows, difference_rows = [], []
    for group, _ in GROUPS:
        frame = group_rows(clips, group)
        if frame.empty or frame.label.nunique() < 2:
            continue
        point, draws = eer_draws(frame, models, arguments.n_boot, arguments.seed)
        for model in models:
            lower, upper = interval(draws[model])
            eer_rows.append({"modele": model, "groupe": group, "extraits": len(frame), "vrais": int(frame.label.sum()),
                             "locuteurs": frame.speaker.nunique(), "eer": point[model], "eer_ic_bas": lower,
                             "eer_ic_haut": upper, "tirages": len(draws)})
        for new_name, reference_name in pairs:
            new_model, reference_model = MODEL_PREFIX + new_name, MODEL_PREFIX + reference_name
            lower, upper = interval(draws[new_model] - draws[reference_model])
            difference_rows.append({"difference": f"{new_model} − {reference_model}", "groupe": group,
                                    "points": point[new_model] - point[reference_model], "ic_bas": lower, "ic_haut": upper})
    eers, differences, rates = pd.DataFrame(eer_rows), pd.DataFrame(difference_rows), threshold_rates(clips, models)
    output_directory = common.output_subdirectory(arguments, f"E10_{arguments.extra_name}")
    for name, frame in (("eer", eers), ("differences", differences), ("seuils", rates)):
        common.write_csv(frame, output_directory / f"{name}.csv", index=False)

    # ---- clones and training sets
    manifest_path = Path(arguments.extra_manifest)
    clones = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    failure_path = manifest_path.parent / "echecs.csv"
    failures = pd.read_csv(failure_path, dtype=str, keep_default_na=False) if failure_path.exists() else pd.DataFrame(columns=["cle", "raison"])
    failures = failures.drop_duplicates("cle", keep="last")
    failures = failures[~failures.cle.isin(clones.cle_source)]
    target_count = len(pd.read_csv(arguments.targets_file)) if arguments.targets_file else None
    reason_counts = failures.raison.where(~failures.raison.str.startswith("langue"), "langue non anglaise").value_counts()
    language_counts = failures.raison[failures.raison.str.startswith("langue")].str.replace("langue ", "").value_counts()
    description_file = head_file(arguments).with_suffix(".json")
    description = json.loads(description_file.read_text()) if description_file.exists() else {}

    titles = dict(GROUPS)
    groups = [group for group, _ in GROUPS if group in set(eers.groupe)]
    eer_of = eers.set_index(["modele", "groupe"])
    eer_lines = ["| Tête | " + " | ".join(titles[group] for group in groups) + " |", "|---" * (len(groups) + 1) + "|"]
    for model in models:
        eer_lines.append(f"| {model} | " + " | ".join(with_interval(eer_of.loc[(model, group), "eer"],
                         (eer_of.loc[(model, group), "eer_ic_bas"], eer_of.loc[(model, group), "eer_ic_haut"])) for group in groups) + " |")
    sizes = ", ".join(f"{titles[group]} {int(eer_of.loc[(models[0], group), 'extraits'])} extraits "
                      f"({int(eer_of.loc[(models[0], group), 'vrais'])} vrais) / {int(eer_of.loc[(models[0], group), 'locuteurs'])} locuteurs"
                      for group in groups)
    difference_of = differences.set_index(["difference", "groupe"])
    difference_names = list(dict.fromkeys(differences.difference))
    difference_lines = ["| Différence | " + " | ".join(titles[group] for group in groups) + " |", "|---" * (len(groups) + 1) + "|"]
    for difference in difference_names:
        difference_lines.append(f"| {difference} | " + " | ".join(with_interval(difference_of.loc[(difference, group), "points"],
                                (difference_of.loc[(difference, group), "ic_bas"], difference_of.loc[(difference, group), "ic_haut"]), sign=True)
                                for group in groups) + " |")
    rate_lines = [f"| {row.modele} | {titles[row.groupe]} | {row.seuil:.3f} | {100 * row.vrais_rejetes:.1f} | {100 * row.faux_acceptes:.1f} |"
                  for row in rates.itertuples()]
    training_lines = []
    for name in names:
        head = description.get(name)
        if head is None:
            continue
        extra_part = head.get("hors_etape4") or {}
        training_lines.append(f"| {MODEL_PREFIX}{name} | {head['tirages']} | {np.mean(head['extraits_entrainement']):.0f} | "
                              f"{np.mean(head['vrais_entrainement']):.0f} | "
                              f"{', '.join(map(str, extra_part.get('extraits_par_tirage', []))) or '—'} | "
                              f"{np.mean(head['exemples_entrainement']):.0f} |")
    clipped = pd.to_numeric(clones.echantillons_ecretes, errors="coerce").fillna(0)

    text = f"""
## Étape 10, clones F5-TTS des vrais de SpoofCeleb sur les têtes linéaires ({arguments.extra_name})

- Clones : {len(clones)} générés{f' sur {target_count} vrais visés' if target_count is not None else ''}
  ({manifest_path}). Sans clone : {len(failures)}
  ({', '.join(f'{reason} {count}' for reason, count in reason_counts.items()) or 'aucun'}).
  Langues des vrais sautés : {', '.join(f'{language} {count}' for language, count in language_counts.items()) or '—'}.
- Génération : F5TTS_v1_Base, vitesse naturelle, nfe_step {', '.join(sorted(set(clones.nfe_step))) or '—'},
  graine {', '.join(sorted(set(clones.seed))) or '—'} ; texte : {', '.join(f'{source} {count}' for source, count in clones.source_texte.value_counts().items()) or '—'} ;
  soxr VHQ 24 → 16 kHz, silences de début et de fin retirés par Silero (speech_pad_ms=0), FLAC 16 bits ; aucune augmentation.
- Entrée des têtes : couche 8 du modèle figé, 64 600 échantillons (même code que l'étape 4).
- ML-ITW : partie diagnostic seulement. Extraits : {sizes}.
- IC 95 % par bootstrap sur les locuteurs ({arguments.n_boot} tirages, graine {arguments.seed}), les mêmes tirages pour
  toutes les têtes : les différences sont appariées.

### Clones (moyenne / médiane / p10 / p90)

| Mesure | Valeur |
|---|---|
| Taux d'erreur de mots du clone (Whisper) | {distribution(clones.taux_erreur_mots, 3)} |
| Similarité ECAPA clone / vrai | {distribution(clones.similarite_clone, 3)} |
| Similarité ECAPA référence / vrai | {distribution(clones.similarite_reference, 3)} |
| Durée du vrai (s) | {distribution(clones.duree_vrai_s)} |
| Parole du vrai, sans silences de bord (s) | {distribution(clones.parole_vrai_s)} |
| Durée du clone écrit (s) | {distribution(clones.duree_clone_s)} |
| Silence de début retiré du clone (s) | {distribution(clones.silence_debut_s)} |
| Silence de fin retiré du clone (s) | {distribution(clones.silence_fin_s)} |
| Durée de la référence (s) | {distribution(clones.reference_s)} |
| Crête du clone (dBFS) | {distribution(clones.crete_db)} |
| Clones avec échantillons écrêtés | {int((clipped > 0).sum())} |

### Données d'entraînement (moyenne sur les tirages)

| Tête | Tirages | Extraits de l'étape 4 | dont vrais | Clones par tirage | Exemples |
|---|---|---|---|---|---|
{chr(10).join(training_lines) or '| — | — | — | — | — | — |'}

### EER (%)

{chr(10).join(eer_lines)}

### Différences appariées (points d'EER, négatif = la tête avec clones a un EER plus bas)

{chr(10).join(difference_lines)}

### Au seuil d'EER de chaque tête sur ASVspoof eval

| Tête | Groupe | Seuil | Vrais rejetés % | Faux acceptés % |
|---|---|---|---|---|
{chr(10).join(rate_lines)}
"""
    common.write_summary_fragment(arguments, f"80_{arguments.extra_name}", text)
    print(text)
    print("Écrit :", output_directory)



# ================================================================ score


def score(arguments: argparse.Namespace) -> None:
    import joblib
    from extract_embeddings import ActivationRecorder, cached_uids
    from finetune_eval import PART_SIZE, check_mlitw_order, check_normalization, level_transform, load_evaluation_list

    timer = common.Timer()
    heads = joblib.load(head_file(arguments))
    names = arguments.names.split(",") if arguments.names else list(heads)
    unknown = [name for name in names if name not in heads]
    if unknown:
        raise SystemExit(f"Têtes inconnues : {', '.join(unknown)} (disponibles : {', '.join(heads)})")
    representations = sorted({heads[name]["representation"] for name in names})

    clips = load_evaluation_list(arguments)
    if arguments.limit:
        clips = clips.groupby("corpus", group_keys=False).head(arguments.limit).reset_index(drop=True)

    # The clip list of finetune_eval.py is kept as is when it exists (it may hold more corpora than --list)
    if arguments.feature_folder and arguments.level_dbfs is not None:
        raise SystemExit("--feature-folder et --level-dbfs : les plongements normalisés sont extraits par ce run, pas relus")
    list_name = Path(arguments.list).stem + ("" if arguments.level_dbfs is None else "_niveau")
    scores_directory = common.output_subdirectory(arguments, "E7_finetuning", "scores", list_name)
    check_normalization(scores_directory, arguments.level_dbfs)
    clip_file = scores_directory / "extraits.parquet"
    if not clip_file.exists():
        common.write_parquet(clips.drop(columns="chemin_complet"), clip_file)

    model_directories = {name: scores_directory / f"{arguments.model_prefix}{name}" for name in names}
    done: set[str] | None = None
    for model_directory in model_directories.values():
        model_directory.mkdir(parents=True, exist_ok=True)
        cached = common.read_cached_parts(model_directory)
        cached_scores = set() if cached is None else set(cached.uid)
        done = cached_scores if done is None else done & cached_scores
    todo = clips[~clips.uid.isin(done or set())].reset_index(drop=True)
    print(f"Têtes {', '.join(names)} : {len(clips) - len(todo)} extraits en cache, {len(todo)} à calculer", flush=True)
    if todo.empty:
        return

    # ---- representations of the evaluation clips: cached, or computed once and cached
    if arguments.feature_folder:
        feature_folder = Path(arguments.feature_folder)
    else:
        feature_folder = common.output_subdirectory(arguments, HEAD_DIRECTORY, "plongements", list_name)
        check_normalization(feature_folder, arguments.level_dbfs)
    to_extract = todo[~todo.uid.isin(cached_uids(feature_folder))]
    if len(to_extract) and arguments.feature_folder:
        raise SystemExit(f"{len(to_extract)} extraits absents de {feature_folder} (--feature-folder est lu, jamais complété)")
    if len(to_extract):
        import torch

        check_mlitw_order(to_extract, arguments.seed)
        missing = [path for root, path in zip(to_extract.racine, to_extract.chemin_complet)
                   if root != "mlitw" and not Path(path).exists()]
        if missing:
            raise SystemExit(f"{len(missing)} fichiers audio absents, par exemple {missing[0]}")
        model, device = common.load_model(arguments)
        recorder = ActivationRecorder(model.ssl_model.model, model)
        saved_representations = sorted(set(representations) | set(arguments.save_reps.split(",")))
        print(f"Appareil : {device} ; {len(to_extract)} extraits à passer dans le réseau")
        part_number = len(list(feature_folder.glob("part_*.npz")))
        for start in range(0, len(to_extract), PART_SIZE):
            part = to_extract.iloc[start:start + PART_SIZE]
            features = {}
            with torch.no_grad():
                for waveforms, positions in common.make_audio_loader(part.chemin_complet.tolist(), arguments.batch,
                                                                     arguments.workers, level_transform(arguments)):
                    model(waveforms.to(device))
                    activations = recorder.pop()
                    for representation in saved_representations:
                        if representation not in features:
                            features[representation] = np.full((len(part), activations[representation].shape[1]), np.nan, dtype=np.float32)
                        features[representation][positions.numpy()] = activations[representation]
            temporary_path = feature_folder / f"part_{part_number:05d}.tmp.npz"
            np.savez(temporary_path, uid=np.array(part.uid.tolist(), dtype=object), **features)
            temporary_path.rename(feature_folder / f"part_{part_number:05d}.npz")
            part_number += 1
            print(f"{min(start + PART_SIZE, len(to_extract))}/{len(to_extract)} | {timer}", flush=True)
    else:
        print("Plongements d'évaluation déjà en cache : pas de GPU nécessaire")

    # ---- scores of every head
    features = {representation: cached_features(feature_folder, todo.uid, representation) for representation in representations}
    for name, model_directory in model_directories.items():
        for start in range(0, len(todo), PART_SIZE):
            part = todo.iloc[start:start + PART_SIZE]
            probability = head_probability(heads[name], features[heads[name]["representation"]][start:start + PART_SIZE])
            common.write_parquet(pd.DataFrame({"uid": part.uid.to_numpy(), "score": probability.astype(np.float32)}),
                                 common.next_part_path(model_directory))
        print(f"{arguments.model_prefix}{name} : {len(todo)} scores | {timer}")
    print("Écrit :", scores_directory, "|", timer)



# ================================================================ main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def add_step4_options(command_parser: argparse.ArgumentParser) -> None:
        command_parser.add_argument("--fractions", default="0.25", help="fractions de SpoofCeleb de l'étape 4h, en %%")
        command_parser.add_argument("--buckets", type=int, default=2, help="seaux de SpoofCeleb, comme speaker_dose_probes.py")
        command_parser.add_argument("--samples", default=None, help="défaut : <out>/resultats/E2_echantillons")

    fit_parser = common.add_common_arguments(commands.add_parser("fit"))
    add_step4_options(fit_parser)
    fit_parser.add_argument("--reps", default="l8", help="représentations, séparées par des virgules")
    fit_parser.add_argument("--embedding-cache", default=None, help=f"défaut : <out>/cache/{EMBEDDING_CACHE}")
    fit_parser.add_argument("--heads-file", default=None, help="défaut : <out>/E8_tete_lineaire/tetes.joblib")
    fit_parser.add_argument("--augmented", action="store_true", help="ajoute les têtes _aug (après extract-augmented)")
    fit_parser.add_argument("--extra-manifest", default=None, help="clones.csv : ajoute les têtes _<extra-name> (après extract-extra)")
    fit_parser.add_argument("--extra-name", default="f5", help="suffixe des têtes et nom du cache des extraits hors étape 4")
    fit_parser.add_argument("--extra-fraction", default="0.25", help="fraction dont les tirages reçoivent les extraits")
    fit_parser.add_argument("--train-only", action="store_true",
                            help="cache de extract-train : seulement les extraits d'entraînement, sans EER de vérification")
    fit_parser.add_argument("--head-prefix", default="", help="préfixe des noms de têtes (ex. c8_ pour le réseau de coupe8_C2)")

    train_parser = common.add_common_arguments(commands.add_parser("extract-train"), with_model_options=True)
    add_step4_options(train_parser)
    train_parser.add_argument("--la-root", required=True, help="dossier LA (ASVspoof2019_LA_train/flac)")
    train_parser.add_argument("--spoofceleb-list", required=True, help="liste d'un run de l'étape 7 (listes/C2.csv)")
    train_parser.add_argument("--spoofceleb-root", required=True)
    train_parser.add_argument("--cache-name", required=True, help="dossier du cache dans <out>/cache")
    train_parser.add_argument("--save-every", type=int, default=400)
    train_parser.add_argument("--level-dbfs", type=float, default=None,
                              help="niveau RMS imposé à chaque extrait avant la coupe (étape 13 : -23)")

    targets_parser = common.add_common_arguments(commands.add_parser("targets"))
    targets_parser.add_argument("--fraction", default="0.25", help="fraction de SpoofCeleb de l'étape 4h, en %%")
    targets_parser.add_argument("--buckets", type=int, default=2, help="seaux de SpoofCeleb, comme speaker_dose_probes.py")
    targets_parser.add_argument("--samples", default=None, help="défaut : <out>/resultats/E2_echantillons")
    targets_parser.add_argument("--targets-file", required=True, help="CSV écrit (cibles.csv)")

    extra_parser = common.add_common_arguments(commands.add_parser("extract-extra"), with_model_options=True)
    extra_parser.add_argument("--extra-manifest", required=True, help="clones.csv de build_spoofceleb_clones.py")
    extra_parser.add_argument("--extra-name", default="f5")
    extra_parser.add_argument("--save-every", type=int, default=200)

    report_parser = common.add_common_arguments(commands.add_parser("report-extra"))
    report_parser.add_argument("--extra-manifest", required=True, help="clones.csv (echecs.csv lu dans le même dossier)")
    report_parser.add_argument("--extra-name", default="f5")
    report_parser.add_argument("--pairs", default="l8_scl025_f5:l8_scl025,l8_asv_f5:l8_asv",
                               help="tête:référence, séparées par des virgules")
    report_parser.add_argument("--list-name", default="evaluation", help="dossier de scores (evaluation = ML-ITW diagnostic)")
    report_parser.add_argument("--heads-file", default=None, help="tetes .joblib de fit (son .json donne les effectifs)")
    report_parser.add_argument("--targets-file", default=None, help="cibles.csv, pour le nombre de vrais visés")
    report_parser.add_argument("--n-boot", type=int, default=1000)

    augment_parser = common.add_common_arguments(commands.add_parser("extract-augmented"), with_model_options=True)
    add_step4_options(augment_parser)
    augment_parser.add_argument("--la-root", required=True, help="dossier LA (ASVspoof2019_LA_train/flac)")
    augment_parser.add_argument("--spoofceleb-list", required=True, help="liste d'un run de l'étape 7 (listes/C2.csv)")
    augment_parser.add_argument("--spoofceleb-root", required=True)
    augment_parser.add_argument("--noise-bank", required=True, help="musan.npy de David (scripts/pack_audio.py)")
    augment_parser.add_argument("--rir-bank", required=True, help="simulated_rirs.npy de David")
    augment_parser.add_argument("--copies", type=int, default=1, help="copies augmentées par extrait")
    augment_parser.add_argument("--p-rir", type=float, default=0.3)
    augment_parser.add_argument("--p-noise", type=float, default=0.5)
    augment_parser.add_argument("--p-codec", type=float, default=0.3)
    augment_parser.add_argument("--snr-min", type=float, default=0.0)
    augment_parser.add_argument("--snr-max", type=float, default=20.0)
    augment_parser.add_argument("--save-reps", default="l8", help="représentations gardées en cache")
    augment_parser.add_argument("--save-every", type=int, default=400)

    score_parser = common.add_common_arguments(commands.add_parser("score"), with_model_options=True)
    score_parser.add_argument("--list", required=True, help="evaluation.parquet ou evaluation_finale.parquet")
    score_parser.add_argument("--spoofceleb-list", help="evaluation_spoofceleb.csv (build_spoofceleb_protocol.py)")
    score_parser.add_argument("--la-root", default="data/LA")
    score_parser.add_argument("--itw-root", default="data/release_in_the_wild")
    score_parser.add_argument("--spoofceleb-root", default="data/spoofceleb")
    score_parser.add_argument("--heads-file", default=None, help="tetes.joblib de fit (défaut : <out>/E8_tete_lineaire/tetes.joblib)")
    score_parser.add_argument("--names", default=None, help="têtes à scorer, séparées par des virgules (défaut : toutes)")
    score_parser.add_argument("--save-reps", default="l8", help="représentations gardées en cache en plus de celles des têtes")
    score_parser.add_argument("--level-dbfs", type=float, default=None,
                              help="niveau RMS imposé à chaque extrait avant la coupe (étape 13 : -23)")
    score_parser.add_argument("--feature-folder", default=None,
                              help="plongements d'évaluation déjà extraits, relus sans être complétés (étape 13, sans normalisation)")
    score_parser.add_argument("--model-prefix", default=MODEL_PREFIX,
                              help="préfixe des noms de modèles dans les scores (défaut lin_ ; étape 13 : c8_ pour le réseau de coupe8_C2)")

    arguments = parser.parse_args()
    common.seed_everything(arguments.seed)
    {"fit": fit, "extract-augmented": extract_augmented, "score": score, "targets": targets,
     "extract-extra": extract_extra, "report-extra": report_extra, "extract-train": extract_train}[arguments.command](arguments)


if __name__ == "__main__":
    main()
