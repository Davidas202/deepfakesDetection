"""Remove the leading and trailing silences of a corpus with Silero VAD, the same way
for every file, and write the trimmed copies once (no trimming on the fly).

Method (the `vad` condition of piste B, scripts/degrade_itw.py): silero-vad with its
default thresholds and speech_pad_ms=0; the audio is kept from the first speech start
to the last speech end, so the pauses inside the speech stay. A file where no speech is
detected is written unchanged and flagged (speech_found = 0) rather than dropped, so
every corpus keeps all its files.

Every file is read the way eval_eer.py reads it (mono, 16 kHz: librosa.load for files,
soundfile + librosa.resample for the ML-ITW bytes), then written as mono 16-bit FLAC at
16 kHz. trim_edge_silences() is the single entry point, to be imported by any other
script (F5-TTS clones included) so that every file goes through the same code.

Corpora and output layout:
  asvspoof  <out>/LA/ASVspoof2019_LA_<split>/flac/<key>.flac, protocols copied to
            <out>/LA/ASVspoof2019_LA_cm_protocols/, so the existing scripts run unchanged:
              train_aug.py --database_path <out>/LA
              eval_eer.py --corpus asv19 --root <out>/LA
  itw       <out>/release_in_the_wild/<id>.flac and meta.csv (file, speaker, label):
              eval_eer.py --corpus itw --root <out>/release_in_the_wild
  mlitw     <out>/mlitw/<id>.flac and meta.csv (file, speaker, label, language,
            platform), same format as In-the-Wild:
              eval_eer.py --corpus itw --root <out>/mlitw
  mirror    mirror pairs of build_mirror_pairs.py, all splits, written as a copy of the
            manifest (<out>/mirror_pairs/manifest.csv) for
              build_protocol.py --la-root <out>/LA --manifest <out>/mirror_pairs/manifest.csv
            build_mirror_pairs.py had cut both files of a pair with 30 ms of padding and a
            10 ms fade. The bonafide of a pair is an ASVspoof recording, so its path now
            points to that recording trimmed by --corpus asvspoof (run it first): exactly
            the cut of every other file. The clone, whose untrimmed audio was not kept, is
            trimmed again here, into <out>/mirror_pairs/<split>/<recording>_clone.flac.

Each corpus gets a table <out>/<corpus>_durations.csv (one line per file: duration
before and after, leading and trailing silence removed, speech_found) and the settings
of the run in <out>/runs.jsonl. A file already in the table is skipped, so an
interrupted run resumes where it stopped.

Examples:
  python scripts/remove_silences.py --corpus asvspoof --limit 20 --out-dir outputs/no_silence_test
  python scripts/remove_silences.py --corpus asvspoof --splits train dev
  python scripts/remove_silences.py --corpus itw
  python scripts/remove_silences.py --corpus mlitw
  python scripts/remove_silences.py --corpus mirror
"""

import argparse
import csv
import io
import multiprocessing
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_log  # noqa: E402

SAMPLE_RATE = 16000
VAD_SETTINGS = {"sampling_rate": SAMPLE_RATE, "speech_pad_ms": 0}

ASVSPOOF_PROTOCOL_DIRECTORY = "ASVspoof2019_LA_cm_protocols"
ASVSPOOF_PROTOCOL_BY_SPLIT = {
    "train": "ASVspoof2019.LA.cm.train.trn.txt",
    "dev": "ASVspoof2019.LA.cm.dev.trl.txt",
    "eval": "ASVspoof2019.LA.cm.eval.trl.txt",
}

TABLE_COLUMNS = [
    "file", "source_file", "split", "speaker", "label", "attack", "language", "platform",
    "duration_before_seconds", "duration_after_seconds",
    "leading_silence_seconds", "trailing_silence_seconds", "speech_found",
]


@dataclass
class TrimResult:
    trimmed_audio: np.ndarray
    speech_start_sample: int
    speech_end_sample: int
    speech_found: bool


@dataclass
class AudioSource:
    output_name: str  # file name written in the output folder, also its key in the table
    source_file: str  # original file name, to join with earlier scores
    audio_path: str | None  # file to read, or None for an ML-ITW clip
    mlitw_index: int | None  # row of the ML-ITW Hugging Face dataset, read in the worker
    metadata: dict


_VAD_MODEL = None
_MLITW_DATASET = None


# Silero VAD, loaded once per process, on one CPU thread (one process per core does the rest).
def load_vad_model():
    global _VAD_MODEL
    if _VAD_MODEL is None:
        import torch
        from silero_vad import load_silero_vad

        torch.set_num_threads(1)
        _VAD_MODEL = load_silero_vad()
    return _VAD_MODEL


# Keeps the audio from the first speech start to the last speech end (16 kHz, mono).
# Without detected speech, the audio is returned unchanged with speech_found = False.
def trim_edge_silences(audio: np.ndarray, vad_model=None) -> TrimResult:
    import torch
    from silero_vad import get_speech_timestamps

    if vad_model is None:
        vad_model = load_vad_model()
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    speech_segments = get_speech_timestamps(torch.from_numpy(audio), vad_model, **VAD_SETTINGS)
    if not speech_segments:
        return TrimResult(audio, 0, len(audio), False)
    speech_start_sample = speech_segments[0]["start"]
    speech_end_sample = speech_segments[-1]["end"]
    return TrimResult(audio[speech_start_sample:speech_end_sample], speech_start_sample, speech_end_sample, True)


# ML-ITW eval split, audio not decoded, opened once per process (memory-mapped Arrow files).
def load_mlitw_dataset():
    global _MLITW_DATASET
    if _MLITW_DATASET is None:
        from datasets import Audio, load_dataset

        _MLITW_DATASET = load_dataset("nccm2p2/ML-ITW", split="eval").cast_column("file", Audio(decode=False))
    return _MLITW_DATASET


# Mono 16 kHz waveform, decoded exactly as eval_eer.py does (FileSet for files, HFSet for ML-ITW).
def read_audio(source: AudioSource) -> np.ndarray:
    import librosa
    import soundfile

    if source.mlitw_index is None:
        audio, _ = librosa.load(source.audio_path, sr=SAMPLE_RATE)
        return audio.astype(np.float32)

    audio_entry = load_mlitw_dataset()[source.mlitw_index]["file"]
    if audio_entry.get("bytes"):
        audio, native_sample_rate = soundfile.read(io.BytesIO(audio_entry["bytes"]), dtype="float32", always_2d=False)
    else:
        audio, native_sample_rate = soundfile.read(audio_entry["path"], dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if native_sample_rate != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=native_sample_rate, target_sr=SAMPLE_RATE)
    return audio.astype(np.float32)


# Mono 16-bit FLAC at 16 kHz, clipped to full scale before quantization.
def write_flac(audio: np.ndarray, output_path: Path) -> None:
    import soundfile

    output_path.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(output_path, np.clip(audio, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")


# Worker: read, trim, write; returns the table line of the file.
def process_source(task: tuple[AudioSource, Path]) -> dict:
    source, output_path = task
    audio = read_audio(source)
    trim_result = trim_edge_silences(audio)
    write_flac(trim_result.trimmed_audio, output_path)
    return {
        "file": source.output_name,
        "source_file": source.source_file,
        **source.metadata,
        "duration_before_seconds": round(len(audio) / SAMPLE_RATE, 4),
        "duration_after_seconds": round(len(trim_result.trimmed_audio) / SAMPLE_RATE, 4),
        "leading_silence_seconds": round(trim_result.speech_start_sample / SAMPLE_RATE, 4),
        "trailing_silence_seconds": round((len(audio) - trim_result.speech_end_sample) / SAMPLE_RATE, 4),
        "speech_found": int(trim_result.speech_found),
    }



# ================================================================ corpora


# ASVspoof 2019 LA: every line of each split's protocol ("speaker key - attack label").
def asvspoof_sources(la_root: Path, splits: list[str], output_root: Path) -> list[tuple[AudioSource, Path]]:
    tasks = []
    for split in splits:
        protocol_path = la_root / ASVSPOOF_PROTOCOL_DIRECTORY / ASVSPOOF_PROTOCOL_BY_SPLIT[split]
        for protocol_line in protocol_path.read_text().splitlines():
            speaker, key, _, attack, label = protocol_line.split()
            source = AudioSource(
                output_name=f"{key}.flac",
                source_file=f"{key}.flac",
                audio_path=str(la_root / f"ASVspoof2019_LA_{split}" / "flac" / f"{key}.flac"),
                mlitw_index=None,
                metadata={"split": split, "speaker": speaker, "label": label, "attack": attack},
            )
            tasks.append((source, output_root / "LA" / f"ASVspoof2019_LA_{split}" / "flac" / source.output_name))
    return tasks


# In-the-Wild: every line of meta.csv (file, speaker, label).
def itw_sources(itw_root: Path, output_root: Path) -> list[tuple[AudioSource, Path]]:
    tasks = []
    with open(itw_root / "meta.csv") as meta_file:
        for row in csv.DictReader(meta_file):
            source = AudioSource(
                output_name=f"{Path(row['file']).stem}.flac",
                source_file=row["file"],
                audio_path=str(itw_root / row["file"]),
                mlitw_index=None,
                metadata={"speaker": row["speaker"], "label": row["label"]},
            )
            tasks.append((source, output_root / "release_in_the_wild" / source.output_name))
    return tasks


# ML-ITW: the whole eval split of the Hugging Face dataset; the audio is read in the workers.
def mlitw_sources(output_root: Path) -> list[tuple[AudioSource, Path]]:
    mlitw = load_mlitw_dataset()
    metadata_columns = mlitw.select_columns(["speaker", "label", "language", "platform"]).to_dict()
    source_files = [Path(audio_entry["path"]).name for audio_entry in mlitw.select_columns(["file"])["file"]]
    tasks = []
    for mlitw_index, source_file in enumerate(source_files):
        source = AudioSource(
            output_name=f"{Path(source_file).stem}.flac",
            source_file=source_file,
            audio_path=None,
            mlitw_index=mlitw_index,
            metadata={column: values[mlitw_index] for column, values in metadata_columns.items()},
        )
        tasks.append((source, output_root / "mlitw" / source.output_name))
    return tasks


# Mirror pairs: the clone of every pair in the manifest, whatever its split.
def mirror_sources(manifest_path: Path, output_root: Path) -> list[tuple[AudioSource, Path]]:
    tasks = []
    with open(manifest_path) as manifest_file:
        for row in csv.DictReader(manifest_file):
            clone_path = Path(row["clone_path"])
            source = AudioSource(
                output_name=clone_path.name,
                source_file=str(clone_path),
                audio_path=str(clone_path),
                mlitw_index=None,
                metadata={"split": row["split"], "speaker": row["speaker_id"], "label": "spoof", "attack": "F5"},
            )
            tasks.append((source, output_root / "mirror_pairs" / row["split"] / source.output_name))
    return tasks


# Copy of the mirror-pair manifest: clone_path to the trimmed clone, bonafide_path to the
# ASVspoof recording of the pair trimmed by --corpus asvspoof.
def write_trimmed_manifest(manifest_path: Path, output_root: Path) -> None:
    trimmed_manifest_path = output_root / "mirror_pairs" / "manifest.csv"
    with open(manifest_path) as manifest_file, open(trimmed_manifest_path, "w", newline="") as trimmed_file:
        manifest_reader = csv.DictReader(manifest_file)
        manifest_writer = csv.DictWriter(trimmed_file, fieldnames=manifest_reader.fieldnames)
        manifest_writer.writeheader()
        for row in manifest_reader:
            split = row["split"]
            trimmed_bonafide_path = output_root / "LA" / f"ASVspoof2019_LA_{split}" / "flac" / f"{row['recording_id']}.flac"
            if not trimmed_bonafide_path.exists():
                raise FileNotFoundError(f"{trimmed_bonafide_path} missing: run --corpus asvspoof first")
            row["bonafide_path"] = str(trimmed_bonafide_path)
            row["clone_path"] = str(output_root / "mirror_pairs" / split / Path(row["clone_path"]).name)
            manifest_writer.writerow(row)


# meta.csv in the In-the-Wild format, so eval_eer.py --corpus itw reads the trimmed copy.
def write_meta_csv(table_path: Path, meta_path: Path, columns: list[str]) -> None:
    with open(table_path) as table_file, open(meta_path, "w", newline="") as meta_file:
        meta_writer = csv.writer(meta_file)
        meta_writer.writerow(columns)
        for row in csv.DictReader(table_file):
            meta_writer.writerow([row[column] for column in columns])



# ================================================================ main


def parse_arguments() -> argparse.Namespace:
    argument_parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    argument_parser.add_argument("--corpus", required=True, choices=["asvspoof", "itw", "mlitw", "mirror"])
    argument_parser.add_argument("--la-root", type=Path, default=Path("data/LA"))
    argument_parser.add_argument("--itw-root", type=Path, default=Path("data/release_in_the_wild"))
    argument_parser.add_argument("--mirror-manifest", type=Path,
                                 default=Path("outputs/mirror_pairs_v2_longest/manifest.csv"))
    argument_parser.add_argument("--splits", nargs="+", default=list(ASVSPOOF_PROTOCOL_BY_SPLIT),
                                 choices=list(ASVSPOOF_PROTOCOL_BY_SPLIT), help="asvspoof: splits to trim")
    argument_parser.add_argument("--out-dir", type=Path, default=Path("data/no_silence"))
    argument_parser.add_argument("--workers", type=int, default=max(1, multiprocessing.cpu_count() - 2))
    argument_parser.add_argument("--limit", type=int, default=0,
                                 help="first N files of each split only, for a trial (0 = all)")
    return argument_parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    output_root = arguments.out_dir
    output_root.mkdir(parents=True, exist_ok=True)

    # ---- files to trim
    if arguments.corpus == "asvspoof":
        tasks = []
        for split in arguments.splits:
            split_tasks = asvspoof_sources(arguments.la_root, [split], output_root)
            tasks += split_tasks[:arguments.limit] if arguments.limit else split_tasks
        protocol_copy = output_root / "LA" / ASVSPOOF_PROTOCOL_DIRECTORY
        if not protocol_copy.exists():
            shutil.copytree(arguments.la_root / ASVSPOOF_PROTOCOL_DIRECTORY, protocol_copy)
    elif arguments.corpus == "itw":
        tasks = itw_sources(arguments.itw_root, output_root)
    elif arguments.corpus == "mirror":
        tasks = mirror_sources(arguments.mirror_manifest, output_root)
    else:
        tasks = mlitw_sources(output_root)
    if arguments.limit and arguments.corpus != "asvspoof":
        tasks = tasks[:arguments.limit]

    # ---- resume: skip the files already in the table
    table_path = output_root / f"{arguments.corpus}_durations.csv"
    done_files = set()
    if table_path.exists():
        with open(table_path) as table_file:
            done_files = {row["file"] for row in csv.DictReader(table_file)}
    remaining_tasks = [task for task in tasks if task[0].output_name not in done_files]
    print(f"{arguments.corpus}: {len(tasks)} files, {len(tasks) - len(remaining_tasks)} already done, "
          f"{len(remaining_tasks)} to trim with {arguments.workers} processes")

    # ---- settings of the run, logged before trimming
    from silero_vad import get_speech_timestamps

    run_id = datetime.now().isoformat(timespec="seconds")
    vad_parameters = run_log.function_defaults(get_speech_timestamps)
    vad_parameters.update(VAD_SETTINGS)
    run_record = {
        "kind": "remove_silences",
        "run_id": run_id,
        "status": "started",
        "command": " ".join(sys.argv),
        "arguments": {key: str(value) for key, value in vars(arguments).items()},
        "code": run_log.code_state([Path(__file__)]),
        "environment": run_log.environment(),
        "vad": {"model": "silero-vad", "bounds": "first speech start, last speech end", **vad_parameters},
        "output": {"format": "mono FLAC, 16-bit PCM, 16 kHz", "no_speech": "file written unchanged, speech_found = 0"},
    }
    run_log_path = output_root / "runs.jsonl"
    run_log.append_record(run_log_path, run_record)

    # ---- trimming, one table line written as soon as a file is done
    start_time = time.time()
    write_header = not table_path.exists()
    with open(table_path, "a", newline="") as table_file:
        table_writer = csv.DictWriter(table_file, fieldnames=TABLE_COLUMNS, restval="")
        if write_header:
            table_writer.writeheader()
        with multiprocessing.get_context("spawn").Pool(arguments.workers) as worker_pool:
            for done_count, table_row in enumerate(
                worker_pool.imap_unordered(process_source, remaining_tasks, chunksize=16), 1
            ):
                table_writer.writerow(table_row)
                if done_count % 1000 == 0 or done_count == len(remaining_tasks):
                    table_file.flush()
                    elapsed_seconds = time.time() - start_time
                    print(f"  {done_count}/{len(remaining_tasks)}  {elapsed_seconds / 60:.1f} min  "
                          f"{1000 * elapsed_seconds / done_count:.0f} ms per file", flush=True)

    # ---- meta.csv for the corpora read through eval_eer.py --corpus itw
    if arguments.corpus == "itw":
        write_meta_csv(table_path, output_root / "release_in_the_wild" / "meta.csv", ["file", "speaker", "label"])
    elif arguments.corpus == "mirror":
        write_trimmed_manifest(arguments.mirror_manifest, output_root)
    elif arguments.corpus == "mlitw":
        write_meta_csv(table_path, output_root / "mlitw" / "meta.csv",
                       ["file", "speaker", "label", "language", "platform"])

    # ---- summary
    with open(table_path) as table_file:
        table_rows = list(csv.DictReader(table_file))
    leading_silences = np.array([float(row["leading_silence_seconds"]) for row in table_rows])
    trailing_silences = np.array([float(row["trailing_silence_seconds"]) for row in table_rows])
    no_speech_count = sum(row["speech_found"] == "0" for row in table_rows)
    summary = {
        "files": len(table_rows),
        "files_without_speech": no_speech_count,
        "mean_leading_silence_seconds": round(float(leading_silences.mean()), 4) if table_rows else None,
        "mean_trailing_silence_seconds": round(float(trailing_silences.mean()), 4) if table_rows else None,
        "elapsed_seconds": round(time.time() - start_time, 1),
    }
    run_log.append_record(run_log_path, {**run_record, "status": "completed", "results": summary})
    print(summary)


if __name__ == "__main__":
    main()
