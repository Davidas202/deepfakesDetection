"""Étape 10. F5-TTS clones of SpoofCeleb bona fide segments, for the linear heads of analysis/linear_head.py.

Runs in its own environment (f5-tts, transformers, silero-vad, speechbrain, soxr), apart from the one of
Tak's model (Python 3.10, fairseq). The generation follows scripts/build_mirror_pairs.py (branch
f5-paire-miroir-sans-silences), whose functions it imports, with the post-processing of the step reduced to:
F5-TTS output resampled 24 -> 16 kHz by soxr VHQ, leading and trailing silences removed by Silero VAD
(scripts/remove_silences.py, speech_pad_ms=0), mono 16-bit FLAC. No noise added, no loudness or peak change,
no augmentation.

Per target (a bona fide segment of --targets, written by linear_head.py targets):
  1. Language of the target detected by Whisper (large-v3-turbo, transformers). A segment not in English is
     skipped: F5TTS_v1_Base was trained on English and Chinese only.
  2. Text: the target's text in --texts (columns cle, texte) when given, otherwise its Whisper transcription
     in English.
  3. Reference voice: another bona fide segment of the same speaker in SpoofCeleb train (the zips on Drive:
     buckets kept by spoofceleb_buckets.py and complete speakers), never the target itself. Same rules as
     build_mirror_pairs.py: 3 to 12 s, no pause longer than 1 s between speech segments, plus English
     speech; uniform draw among the usable ones, seeded by --seed and the target key, so a resumed run
     draws the same reference. Its text is its Whisper transcription.
  4. F5TTS_v1_Base clone at its natural rate (no fix_duration: F5-TTS does not slow its speech down, see
     notes/handoff_paires_miroir.md), nfe_step 32, seed 7030, whole text in one pass.
  5. Measurements: word error rate of the clone (Whisper), ECAPA similarity of the clone and of the
     reference to the target (all three without their edge silences), durations and removed silences.

Outputs (--out-dir):
  audio/<speaker>/<segment>.flac   the clones
  clones.csv                       one row per clone (uid f5/<speaker>/<segment>, uid_source, chemin
                                   relative to --out-dir, measurements)
  echecs.csv                       one row per target without a clone, with its reason
  runs.jsonl                       code, environment, parameters and counts of each run (run_log.py)
  ecoute/                          --listen pairs (target, clone, reference) to listen to
A target already in clones.csv, or in echecs.csv for any reason other than an exception, is skipped, so a
cut run resumes where it stopped; targets that raised an exception are tried again.

Example (Colab, F5 environment):
  python scripts/build_spoofceleb_clones.py --targets <drive>/etape10/cibles.csv \
      --spoofceleb-drive <drive>/spoofceleb --audio-root /content/spoofceleb_audio \
      --out-dir <drive>/etape10/essai_limit20 --limit 20 --listen 5
  python scripts/build_spoofceleb_clones.py --targets <drive>/etape10/cibles.csv \
      --spoofceleb-drive <drive>/spoofceleb --audio-root /content/spoofceleb_audio --out-dir <drive>/etape10/clones
"""
from __future__ import annotations

import argparse
import csv
import random
import shutil
import sys
import time
import traceback
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import soxr
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_mirror_pairs as mirror  # noqa: E402  (imported for its F5-TTS settings and helpers)
import run_log  # noqa: E402
from remove_silences import trim_edge_silences  # noqa: E402

SAMPLE_RATE = mirror.OUTPUT_SAMPLE_RATE
TARGET_LANGUAGE = "en"
CLONE_COLUMNS = [
    "run_id", "uid", "uid_source", "cle_source", "locuteur", "chemin", "label", "langue", "source_texte",
    "texte", "texte_clone", "taux_erreur_mots", "reference_cle", "reference_s", "texte_reference",
    "similarite_clone", "similarite_reference", "duree_vrai_s", "parole_vrai_s", "duree_clone_brute_s",
    "silence_debut_s", "silence_fin_s", "duree_clone_s", "crete_db", "echantillons_ecretes", "duree_generation_s",
    "nfe_step", "seed",
]
FAILURE_COLUMNS = ["run_id", "cle", "uid_source", "locuteur", "raison", "detail"]
EXCEPTION_REASON = "exception"



# ================================================================ audio and archives


# Mono 16 kHz waveform of a file (soxr VHQ when the file has another rate).
def read_mono_16k(path: Path) -> np.ndarray:
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sample_rate != SAMPLE_RATE:
        audio = soxr.resample(audio, sample_rate, SAMPLE_RATE, quality="VHQ")
    return np.ascontiguousarray(audio, dtype=np.float32)


# Bona fide SpoofCeleb files read from the zips on Drive, copied on first use under --audio-root with their
# path in the archive (the layout of build_spoofceleb_protocol.py extract, whose files are reused).
class SpoofCelebArchives:
    def __init__(self, drive_directory: Path, audio_root: Path) -> None:
        self.drive_directory, self.audio_root = drive_directory, audio_root
        self.open_archives: dict[str, zipfile.ZipFile] = {}

    def local_path(self, row: pd.Series) -> Path:
        path = self.audio_root / row.chemin
        if path.exists():
            return path
        zip_name = row.zip or row.zip_complet
        if zip_name not in self.open_archives:
            self.open_archives[zip_name] = zipfile.ZipFile(self.drive_directory / zip_name)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_name(path.name + ".tmp")
        with self.open_archives[zip_name].open(row.chemin) as source, open(temporary_path, "wb") as target:
            shutil.copyfileobj(source, target)
        temporary_path.rename(path)
        return path


# Bona fide train segments of SpoofCeleb that have a zip on Drive, indexed by key (speaker/segment).
def load_bona_fide_segments(drive_directory: Path) -> pd.DataFrame:
    manifest = pd.read_csv(drive_directory / "manifeste.csv", dtype=str, keep_default_na=False)
    bona_fide = manifest[(manifest.partie == "train") & (manifest.attaque == "bonafide")
                         & ((manifest.zip != "") | (manifest.zip_complet != ""))]
    return bona_fide.drop_duplicates("cle").set_index("cle", drop=False)



# ================================================================ Whisper


# Language Whisper detects on the first 30 s of the audio (its most likely language token), e.g. "en".
def detect_language(transcriber: mirror.Transcriber, audio: np.ndarray) -> str:
    recognizer = transcriber.speech_recognizer
    features = recognizer.feature_extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
    features = features.to(recognizer.model.device, dtype=recognizer.model.dtype)
    with torch.no_grad():
        language_token_ids = recognizer.model.detect_language(features)
    return recognizer.tokenizer.convert_ids_to_tokens(language_token_ids.reshape(-1).tolist())[0].strip("<|>")


# Longest pause between two speech segments (same VAD settings as the trimming).
def longest_internal_pause_seconds(audio: np.ndarray, vad_model) -> float:
    from silero_vad import get_speech_timestamps

    segments = get_speech_timestamps(torch.from_numpy(audio), vad_model, sampling_rate=SAMPLE_RATE, speech_pad_ms=0)
    return max(((following["start"] - segment["end"]) / SAMPLE_RATE for segment, following in zip(segments, segments[1:])),
               default=0.0)



# ================================================================ reference


# Everything needed about a candidate reference, computed once per run.
class ReferenceChecker:
    def __init__(self, archives: SpoofCelebArchives, transcriber: mirror.Transcriber, vad_model) -> None:
        self.archives, self.transcriber, self.vad_model = archives, transcriber, vad_model
        self.checked: dict[str, dict | None] = {}

    # Path, duration and text of a usable candidate; None when it breaks a rule.
    def check(self, row: pd.Series) -> dict | None:
        if row.cle not in self.checked:
            path = self.archives.local_path(row)
            audio = read_mono_16k(path)
            duration = len(audio) / SAMPLE_RATE
            usable = (mirror.MINIMUM_REFERENCE_SECONDS <= duration <= mirror.MAXIMUM_REFERENCE_SECONDS
                      and longest_internal_pause_seconds(audio, self.vad_model) <= mirror.MAXIMUM_REFERENCE_PAUSE_SECONDS
                      and detect_language(self.transcriber, audio) == TARGET_LANGUAGE)
            self.checked[row.cle] = ({"cle": row.cle, "path": path, "duration": duration,
                                      "text": self.transcriber.transcribe(path)} if usable else None)
        return self.checked[row.cle]


# Uniform draw among the usable other segments of the speaker, seeded by the target key.
def choose_reference(target_key: str, speaker_segments: pd.DataFrame, checker: ReferenceChecker, seed: int) -> dict | None:
    candidates = sorted(key for key in speaker_segments.cle if key != target_key)
    random.Random(f"{seed}:{target_key}").shuffle(candidates)
    for key in candidates:
        reference = checker.check(speaker_segments.loc[key])
        if reference is not None:
            return reference
    return None



# ================================================================ run


def read_done_keys(clone_path: Path, failure_path: Path) -> set[str]:
    done: set[str] = set()
    if clone_path.exists():
        done |= set(pd.read_csv(clone_path, dtype=str, keep_default_na=False).cle_source)
    if failure_path.exists():
        failures = pd.read_csv(failure_path, dtype=str, keep_default_na=False)
        done |= set(failures[failures.raison != EXCEPTION_REASON].cle)
    return done


def open_csv_writer(path: Path, columns: list[str]) -> tuple[csv.DictWriter, object]:
    write_header = not path.exists()
    file = path.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(file, fieldnames=columns)
    if write_header:
        writer.writeheader()
    return writer, file


# Targets of the run: sorted by key, or a seeded shuffle cut to --limit (spread over speakers) for a trial.
def select_targets(arguments: argparse.Namespace) -> pd.DataFrame:
    targets = pd.read_csv(arguments.targets, dtype=str, keep_default_na=False).sort_values("cle_segment")
    if arguments.limit:
        targets = targets.sample(frac=1.0, random_state=arguments.seed).head(arguments.limit)
    return targets.reset_index(drop=True)


# One clone: returns its clones.csv row, or (reason, detail) when the target gets no clone.
def make_clone(target: pd.Series, segments: pd.DataFrame, texts: dict[str, str], models: dict, archives: SpoofCelebArchives,
               checker: ReferenceChecker, arguments: argparse.Namespace, run_id: str) -> dict | tuple[str, str]:
    key = target.cle_segment
    if key not in segments.index:
        return "segment absent des zips", key
    target_path = archives.local_path(segments.loc[key])
    target_audio = read_mono_16k(target_path)
    language = detect_language(models["transcriber"], target_audio)
    if language != TARGET_LANGUAGE:
        return f"langue {language}", ""

    speaker_segments = segments[segments.locuteur == target.speaker]
    reference = choose_reference(key, speaker_segments, checker, arguments.seed)
    if reference is None:
        return "aucune référence utilisable", f"{len(speaker_segments) - 1} autres segments du locuteur"

    text_source = "metadonnees" if key in texts else "whisper"
    text = texts.get(key) or models["transcriber"].transcribe(target_path)
    if not mirror.normalize_words(text):
        return "texte vide", ""

    generation_start = time.perf_counter()
    reference_recording = mirror.BonafideRecording("train", target.speaker, reference["cle"], reference["path"],
                                                   reference["duration"])
    raw_clone = mirror.generate_clone(models["tts"], reference_recording, reference["text"], text, arguments)
    generation_seconds = time.perf_counter() - generation_start
    trimmed = trim_edge_silences(raw_clone, models["vad"])
    if not trimmed.speech_found:
        return "pas de parole dans le clone", ""

    clone_relative_path = Path("audio") / f"{key}.flac"
    clone_path = Path(arguments.out_dir) / clone_relative_path
    clone_path.parent.mkdir(parents=True, exist_ok=True)
    clipped_sample_count = int((np.abs(trimmed.trimmed_audio) > 1.0).sum())
    sf.write(clone_path, np.clip(trimmed.trimmed_audio, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16", format="FLAC")

    written_clone = read_mono_16k(clone_path)
    trimmed_target = trim_edge_silences(target_audio, models["vad"]).trimmed_audio
    trimmed_reference = trim_edge_silences(read_mono_16k(reference["path"]), models["vad"]).trimmed_audio
    target_embedding = mirror.speaker_embedding(models["speaker"], trimmed_target)
    clone_text = models["transcriber"].transcribe(clone_path)
    return {
        "run_id": run_id, "uid": f"f5/{key}", "uid_source": target.uid, "cle_source": key, "locuteur": target.speaker,
        "chemin": str(clone_relative_path), "label": 0, "langue": language, "source_texte": text_source,
        "texte": text, "texte_clone": clone_text,
        "taux_erreur_mots": f"{mirror.word_error_rate(text, clone_text):.3f}",
        "reference_cle": reference["cle"], "reference_s": f"{reference['duration']:.3f}", "texte_reference": reference["text"],
        "similarite_clone": f"{mirror.cosine_similarity(mirror.speaker_embedding(models['speaker'], written_clone), target_embedding):.4f}",
        "similarite_reference": f"{mirror.cosine_similarity(mirror.speaker_embedding(models['speaker'], trimmed_reference), target_embedding):.4f}",
        "duree_vrai_s": f"{len(target_audio) / SAMPLE_RATE:.3f}", "parole_vrai_s": f"{len(trimmed_target) / SAMPLE_RATE:.3f}",
        "duree_clone_brute_s": f"{len(raw_clone) / SAMPLE_RATE:.3f}",
        "silence_debut_s": f"{trimmed.speech_start_sample / SAMPLE_RATE:.3f}",
        "silence_fin_s": f"{(len(raw_clone) - trimmed.speech_end_sample) / SAMPLE_RATE:.3f}",
        "duree_clone_s": f"{len(written_clone) / SAMPLE_RATE:.3f}",
        "crete_db": f"{mirror.to_decibels(float(np.abs(written_clone).max())):.2f}",
        "echantillons_ecretes": clipped_sample_count, "duree_generation_s": f"{generation_seconds:.2f}",
        "nfe_step": arguments.nfe_step, "seed": arguments.seed,
    }


# Copies the first --listen clones of the folder with their target and reference, for listening.
def copy_listening_pairs(arguments: argparse.Namespace, segments: pd.DataFrame, archives: SpoofCelebArchives) -> None:
    clone_path = Path(arguments.out_dir) / "clones.csv"
    if not arguments.listen or not clone_path.exists():
        return
    listening_directory = Path(arguments.out_dir) / "ecoute"
    listening_directory.mkdir(exist_ok=True)
    clones = pd.read_csv(clone_path, dtype=str, keep_default_na=False).head(arguments.listen)
    lines = []
    for number, clone in enumerate(clones.itertuples(), start=1):
        shutil.copyfile(archives.local_path(segments.loc[clone.cle_source]), listening_directory / f"{number:02d}_vrai.flac")
        shutil.copyfile(Path(arguments.out_dir) / clone.chemin, listening_directory / f"{number:02d}_clone.flac")
        shutil.copyfile(archives.local_path(segments.loc[clone.reference_cle]), listening_directory / f"{number:02d}_reference.flac")
        lines.append(f"{number:02d}  {clone.cle_source}  référence {clone.reference_cle}\n    texte : {clone.texte}\n"
                     f"    clone : {clone.texte_clone}\n    erreur de mots {clone.taux_erreur_mots}, similarité clone "
                     f"{clone.similarite_clone} (référence {clone.similarite_reference})")
    (listening_directory / "paires.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(clones)} paires à écouter dans {listening_directory}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--targets", required=True, help="cibles.csv de linear_head.py targets")
    parser.add_argument("--spoofceleb-drive", required=True, help="dossier des zips et de manifeste.csv")
    parser.add_argument("--audio-root", required=True, help="copie locale des fichiers SpoofCeleb lus")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--texts", default=None, help="CSV cle,texte si les métadonnées de SpoofCeleb donnent le texte")
    parser.add_argument("--limit", type=int, default=None, help="essai : N cibles tirées au hasard (graine --seed)")
    parser.add_argument("--listen", type=int, default=0, help="paires copiées dans <out-dir>/ecoute à la fin")
    parser.add_argument("--nfe-step", type=int, default=32)
    parser.add_argument("--seed", type=int, default=7030)
    parser.add_argument("--note", default="", help="pourquoi ce run, gardé dans runs.jsonl")
    arguments = parser.parse_args()

    run_id = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    run_start = time.perf_counter()
    code = run_log.code_state([Path(__file__), Path(mirror.__file__), HERE / "remove_silences.py", Path(run_log.__file__)])
    out_directory = Path(arguments.out_dir)
    out_directory.mkdir(parents=True, exist_ok=True)
    clone_path, failure_path = out_directory / "clones.csv", out_directory / "echecs.csv"

    drive_directory = Path(arguments.spoofceleb_drive)
    segments = load_bona_fide_segments(drive_directory)
    archives = SpoofCelebArchives(drive_directory, Path(arguments.audio_root))
    texts = {}
    if arguments.texts:
        text_table = pd.read_csv(arguments.texts, dtype=str, keep_default_na=False)
        texts = dict(zip(text_table.cle, text_table.texte))
    targets = select_targets(arguments)
    done = read_done_keys(clone_path, failure_path)
    pending = targets[~targets.cle_segment.isin(done)].reset_index(drop=True)
    print(f"Cibles : {len(targets)}, dont {len(pending)} à traiter ; {len(segments)} vrais de SpoofCeleb train dans les zips")

    from f5_tts.api import F5TTS
    from silero_vad import load_silero_vad
    from speechbrain.inference.speaker import EncoderClassifier

    compute_device = "cuda" if torch.cuda.is_available() else "cpu"
    models = {"tts": F5TTS(model=mirror.TTS_MODEL, device=compute_device),
              "transcriber": mirror.Transcriber(compute_device),
              "vad": load_silero_vad(),
              "speaker": EncoderClassifier.from_hparams(source=mirror.SPEAKER_MODEL,
                                                        savedir=Path.home() / ".cache" / "speechbrain" / "spkrec-ecapa-voxceleb")}
    checker = ReferenceChecker(archives, models["transcriber"], models["vad"])
    counts = {"clones": 0, "echecs": {}}

    # Settings of the run, logged before generating so a killed run still leaves a trace
    def run_record(status: str) -> dict:
        tts_parameters = run_log.function_defaults(models["tts"].infer)
        tts_parameters.update(nfe_step=arguments.nfe_step, seed=arguments.seed, fix_duration=None)
        return {"kind": "spoofceleb_clones", "run_id": run_id, "status": status, "note": arguments.note,
                "command": " ".join(sys.argv), "code": code,
                "arguments": vars(arguments), "environment": {**run_log.environment(), "compute_device": compute_device},
                "generation": {"tts_model": mirror.TTS_MODEL, "tts_parameters": tts_parameters,
                               "tts_text_chunking": "disabled, whole text generated in one pass",
                               "whisper_model": models["transcriber"].model_name, "language": TARGET_LANGUAGE,
                               "reference": (f"other bona fide segment of the speaker in SpoofCeleb train, "
                                             f"{mirror.MINIMUM_REFERENCE_SECONDS} to {mirror.MAXIMUM_REFERENCE_SECONDS} s, "
                                             f"no pause over {mirror.MAXIMUM_REFERENCE_PAUSE_SECONDS} s, English, "
                                             "uniform draw seeded by --seed and the target key")},
                "post_processing": {"resampling": "soxr VHQ, 24 kHz -> 16 kHz",
                                    "silences": "Silero VAD, leading and trailing, speech_pad_ms=0 (remove_silences.py)",
                                    "noise": "none", "loudness": "unchanged", "output_format": "FLAC, mono, PCM 16-bit"},
                "results": {**counts, "elapsed_seconds": round(time.perf_counter() - run_start, 1)}}

    run_log.append_record(out_directory / "runs.jsonl", run_record("started"))
    status = "interrupted"
    clone_writer, clone_file = open_csv_writer(clone_path, CLONE_COLUMNS)
    failure_writer, failure_file = open_csv_writer(failure_path, FAILURE_COLUMNS)
    try:
        for position, target in pending.iterrows():
            try:
                result = make_clone(target, segments, texts, models, archives, checker, arguments, run_id)
            except Exception as error:  # logged and retried on the next run
                result = (EXCEPTION_REASON, f"{type(error).__name__}: {error} | {traceback.format_exc(limit=2)[-300:]}")
            if isinstance(result, dict):
                clone_writer.writerow(result)
                clone_file.flush()
                counts["clones"] += 1
                summary = f"erreur de mots {result['taux_erreur_mots']}, similarité {result['similarite_clone']}"
            else:
                reason, detail = result
                failure_writer.writerow({"run_id": run_id, "cle": target.cle_segment, "uid_source": target.uid,
                                         "locuteur": target.speaker, "raison": reason, "detail": detail})
                failure_file.flush()
                counted_reason = "langue non anglaise" if reason.startswith("langue") else reason
                counts["echecs"][counted_reason] = counts["echecs"].get(counted_reason, 0) + 1
                summary = f"sauté : {reason} {detail}"
            print(f"[{position + 1}/{len(pending)}] {target.cle_segment} : {summary} | "
                  f"{time.perf_counter() - run_start:.0f} s", flush=True)
        status = "completed"
    finally:
        clone_file.close()
        failure_file.close()
        run_log.append_record(out_directory / "runs.jsonl", run_record(status))
        print(f"Run {run_id} ({status}) : {counts['clones']} clones, échecs {counts['echecs']}")
    copy_listening_pairs(arguments, segments, archives)


if __name__ == "__main__":
    main()
