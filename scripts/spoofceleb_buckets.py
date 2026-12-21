"""Read the SpoofCeleb archive once, as a stream, and rewrite it as zip files with direct access.

The archive (Hugging Face jungjee/spoofceleb, gated) is one tar.gz of about 134 GB cut into 27 pieces
(spoofceleb.tar.gzaa ... spoofceleb.tar.gzba). A piece cannot be decompressed alone, so the pieces are
read one after the other as a single gzip + tar stream: the next piece downloads while the current one
is read, and each piece is deleted once read. The local disk holds at most two pieces, the zips being
filled and the zips waiting to be copied to Drive.

Every FLAC goes into a zip without compression (FLAC is already compressed) of about --zip-mb:
  train_bXX_NNN.zip  train segment whose key falls into bucket XX (0 to 99; only buckets below
                     --keep-buckets are kept, the others are listed in the manifest with an empty zip).
                     The key is the speaker and the file name without the attack folder
                     (id10580/VR8MUnB_MTI-00007-003), so a bona fide and its mirrors fall into the same
                     bucket. A bucket is 1 % of train: buckets 0 and 1 give 2 %, and every fraction
                     contains the smaller ones.
  complets_NNN.zip   a second copy of every train file of the "complete speakers", the speakers whose
                     id falls under --complete-percent (about 47 of 1 171 at 4 %)
  dev_NNN.zip, eval_NNN.zip
  autres_NNN.zip     FLAC whose path could not be parsed (see parse_member_path)
Every other file (protocols, metadata) is copied as is under <drive>/meta/. Inside a zip, a file keeps
its path in the archive.

Outputs on Drive (--drive): the zips, meta/, index_archive.csv (every member of the archive, name and
size, in stream order), manifeste.csv (one row per FLAC: path in the archive, zip, zip_complet, partie,
attaque, locuteur, video, cle, label, taille, seau) and etat.json (throughput per piece, counts).

A cut forces the stream to be read again from the start: the zip boundaries depend only on the stream
order and the file sizes, so the zips already complete on Drive are recognised and not written again.

Commands:
  probe   reads the first piece only, writes the zips on the local disk only (deleted at the end), and
          prints the first member names, how they were parsed, the throughput and an estimate of the
          total time. Nothing is written on Drive.
  run     full pass.
  checks  controls from manifeste.csv and a few zips: counts against the expected ones, mirror structure,
          bucket sizes, complete speakers, sample rate, channels and durations, and 5 mirror sets
          (one bona fide and its fakes) copied to <drive>/ecoute/ for listening. Writes controles.md.

The Hugging Face token is read by huggingface_hub from the HF_TOKEN environment variable (on Colab, from
the notebook secrets); it is never passed on the command line nor written anywhere.

Example (Colab, CPU runtime):
  python scripts/spoofceleb_buckets.py probe --drive /content/drive/MyDrive/deepfakesDetection/spoofceleb
  python scripts/spoofceleb_buckets.py run --drive /content/drive/MyDrive/deepfakesDetection/spoofceleb
  python scripts/spoofceleb_buckets.py checks --drive /content/drive/MyDrive/deepfakesDetection/spoofceleb
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tarfile
import threading
import time
import zipfile
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

REPOSITORY_ID = "jungjee/spoofceleb"
PIECE_PREFIX = "spoofceleb.tar.gz"
BUCKET_COUNT = 100
SEED = 7030

# Published counts (SpoofCeleb paper and dataset card), checked by the checks command
EXPECTED_COUNTS = {
    "train": {"extraits": 2_540_421, "vrais": 230_948, "faux": 2_309_473, "locuteurs": 1_171},
    "dev": {"extraits": 55_741, "vrais": 7_963, "faux": 47_778, "locuteurs": 40},
    "eval": {"extraits": 91_130, "vrais": 9_113, "faux": 82_017, "locuteurs": 40},
}
TRAIN_ATTACKS = [f"A{number:02d}" for number in range(1, 11)]

PART_NAMES = {"train": "train", "training": "train", "dev": "dev", "development": "dev", "valid": "dev",
              "validation": "dev", "eval": "eval", "evaluation": "eval", "test": "eval"}
BONA_FIDE_NAMES = {"bonafide", "bona_fide", "bona-fide", "real", "genuine", "a00"}
ATTACK_PATTERN = re.compile(r"^a(\d{2})$", re.IGNORECASE)
SPEAKER_PATTERN = re.compile(r"^id\d{5}$")
SPEAKER_IN_NAME_PATTERN = re.compile(r"(id\d{5})[_/-]?")
# VoxCeleb segment name: <YouTube id>-<utterance>-<segment>; the YouTube id may itself contain "-"
SEGMENT_PATTERN = re.compile(r"^(?P<video>.+)-(?P<utterance>\d{5})-(?P<segment>\d{3})$")

MANIFEST_COLUMNS = ["chemin", "zip", "zip_complet", "partie", "attaque", "locuteur", "video", "cle",
                    "label", "taille", "seau"]



# ================================================================ parsing and hashing


@dataclass
class ParsedMember:
    part: str | None
    attack: str | None
    speaker: str | None
    video: str | None
    key: str | None
    label: int | None


# Reads the part, the attack, the speaker and the segment from a member path such as
# spoofceleb/flac/train/a01/id10580/VR8MUnB_MTI-00007-003.flac. Any field not found stays None.
def parse_member_path(member_name: str) -> ParsedMember:
    path = PurePosixPath(member_name)
    folders = [folder.lower() for folder in path.parts[:-1]]
    stem = path.stem

    part = next((PART_NAMES[folder] for folder in folders if folder in PART_NAMES), None)

    attack = None
    for folder in folders:
        attack_match = ATTACK_PATTERN.match(folder)
        if folder in BONA_FIDE_NAMES:
            attack = "bonafide"
        elif attack_match and attack_match.group(1) != "00":
            attack = f"A{attack_match.group(1)}"

    speaker = next((folder for folder in path.parts[:-1] if SPEAKER_PATTERN.match(folder)), None)
    if speaker is None:
        speaker_match = SPEAKER_IN_NAME_PATTERN.match(stem)
        if speaker_match:
            speaker = speaker_match.group(1)
            stem = stem[speaker_match.end():]

    segment_match = SEGMENT_PATTERN.match(stem)
    video = segment_match.group("video") if segment_match else None
    key = f"{speaker}/{stem}" if speaker else None
    label = None if attack is None else int(attack == "bonafide")
    return ParsedMember(part, attack, speaker, video, key, label)


# Stable hash (Python's own hash() changes from one process to the next).
def stable_hash(text: str, seed: int) -> int:
    return int(hashlib.sha256(f"{seed}:{text}".encode()).hexdigest()[:16], 16)


def bucket_of(key: str, seed: int) -> int:
    return stable_hash(f"segment:{key}", seed) % BUCKET_COUNT


def is_complete_speaker(speaker: str, seed: int, complete_percent: float) -> bool:
    return stable_hash(f"locuteur:{speaker}", seed) % 10_000 < complete_percent * 100



# ================================================================ stream of pieces


# Names and sizes of the archive pieces, in order.
def list_pieces(arguments: argparse.Namespace) -> list[tuple[str, int]]:
    if arguments.local_pieces:
        paths = sorted(Path(arguments.local_pieces).glob(f"{PIECE_PREFIX}*"))
        return [(path.name, path.stat().st_size) for path in paths]

    from huggingface_hub import HfApi

    information = HfApi().dataset_info(REPOSITORY_ID, files_metadata=True)
    pieces = [(sibling.rfilename, sibling.size) for sibling in information.siblings
              if sibling.rfilename.startswith(PIECE_PREFIX)]
    return sorted(pieces)


# Puts one piece on the local disk and returns its path (Hugging Face, or a local folder for tests).
def download_piece(piece_name: str, arguments: argparse.Namespace, pieces_directory: Path) -> Path:
    destination = pieces_directory / piece_name
    if arguments.local_pieces:
        shutil.copyfile(Path(arguments.local_pieces) / piece_name, destination)
        return destination

    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(REPOSITORY_ID, piece_name, repo_type="dataset", local_dir=pieces_directory))


# Raw byte stream over the pieces in order. Two pieces at most are on the disk: the one being read
# and the next one, which downloads in the background. A piece is deleted once read.
class PieceStream(io.RawIOBase):
    def __init__(self, pieces: list[tuple[str, int]], arguments: argparse.Namespace, pieces_directory: Path,
                 piece_log: list[dict]) -> None:
        self.pieces = pieces
        self.arguments = arguments
        self.pieces_directory = pieces_directory
        self.piece_log = piece_log
        self.downloader = ThreadPoolExecutor(max_workers=1)
        self.downloads: dict[int, Future] = {}
        self.download_seconds: dict[int, float] = {}
        self.current_number = -1
        self.current_file = None
        self.current_started_at = 0.0
        self.bytes_read = 0
        for number in range(min(2, len(pieces))):
            self._start_download(number)
        self._open_next_piece()

    def _start_download(self, number: int) -> None:
        def timed_download() -> Path:
            started_at = time.time()
            path = download_piece(self.pieces[number][0], self.arguments, self.pieces_directory)
            self.download_seconds[number] = time.time() - started_at
            return path
        self.downloads[number] = self.downloader.submit(timed_download)

    def _open_next_piece(self) -> bool:
        if self.current_file is not None:
            self.current_file.close()
            self._log_finished_piece()
            os.remove(self.pieces_directory / self.pieces[self.current_number][0])
        self.current_number += 1
        if self.current_number >= len(self.pieces):
            self.current_file = None
            return False

        waited_from = time.time()
        path = self.downloads.pop(self.current_number).result()
        self.waited_seconds = time.time() - waited_from
        if self.current_number + 1 < len(self.pieces) and self.current_number + 1 not in self.downloads:
            self._start_download(self.current_number + 1)
        self.current_file = open(path, "rb")
        self.current_started_at = time.time()
        return True

    def _log_finished_piece(self) -> None:
        name, size = self.pieces[self.current_number]
        read_seconds = time.time() - self.current_started_at
        download_seconds = self.download_seconds.get(self.current_number, float("nan"))
        entry = {
            "morceau": name, "taille_mo": round(size / 1e6),
            "telechargement_s": round(download_seconds, 1),
            "telechargement_mo_s": round(size / 1e6 / download_seconds, 1) if download_seconds else None,
            "attente_telechargement_s": round(self.waited_seconds, 1),
            "lecture_s": round(read_seconds, 1),
            "lecture_mo_s": round(size / 1e6 / read_seconds, 1) if read_seconds else None,
        }
        self.piece_log.append(entry)
        print(f"[morceau {self.current_number + 1}/{len(self.pieces)}] {name} : "
              f"téléchargé à {entry['telechargement_mo_s']} Mo/s, lu à {entry['lecture_mo_s']} Mo/s "
              f"(attente {entry['attente_telechargement_s']} s)", flush=True)

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        while self.current_file is not None:
            count = self.current_file.readinto(buffer)
            if count:
                self.bytes_read += count
                return count
            self._open_next_piece()
        return 0

    def close(self) -> None:
        if self.current_file is not None:
            self.current_file.close()
            self.current_file = None
        self.downloader.shutdown(wait=False, cancel_futures=True)
        super().close()



# ================================================================ zips and copies to Drive


# Copies finished files to Drive in the background (temporary name, then rename, so a file on Drive
# under its final name is always complete). At most max_pending copies wait, to bound the local disk.
class DriveCopier:
    def __init__(self, enabled: bool, max_pending: int = 20) -> None:
        self.enabled = enabled
        self.executor = ThreadPoolExecutor(max_workers=2)
        self.slots = threading.BoundedSemaphore(max_pending)
        self.futures: list[Future] = []

    def copy_then_delete(self, local_path: Path, drive_path: Path) -> None:
        if not self.enabled:
            local_path.unlink()
            return
        self.slots.acquire()

        def copy() -> None:
            try:
                drive_path.parent.mkdir(parents=True, exist_ok=True)
                temporary_path = drive_path.with_name(drive_path.name + ".tmp")
                shutil.copyfile(local_path, temporary_path)
                os.replace(temporary_path, drive_path)
                local_path.unlink()
            finally:
                self.slots.release()

        self.futures.append(self.executor.submit(copy))

    # Waits for every copy and raises the first error, if any.
    def wait(self) -> None:
        for future in self.futures:
            future.result()
        self.futures = []


# Series of zips sharing a prefix (train_b07, dev, ...). A new zip starts when the next file would make
# the current one exceed the size limit; the boundaries therefore depend only on the stream. A zip that
# is already complete on Drive is not written again (its files are only counted).
class ZipSeries:
    def __init__(self, prefix: str, work_directory: Path, drive_directory: Path | None, limit_bytes: int,
                 copier: DriveCopier) -> None:
        self.prefix = prefix
        self.work_directory = work_directory
        self.drive_directory = drive_directory
        self.limit_bytes = limit_bytes
        self.copier = copier
        self.number = 0
        self.size = 0
        self.writer: zipfile.ZipFile | None = None
        self.skipping = False
        self.started = False
        self.skipped_zip_count = 0
        self.written_zip_count = 0

    def zip_name(self) -> str:
        return f"{self.prefix}_{self.number:03d}.zip"

    def _start_zip(self) -> None:
        self.started = True
        self.size = 0
        on_drive = self.drive_directory is not None and (self.drive_directory / self.zip_name()).exists()
        self.skipping = on_drive
        if on_drive:
            self.skipped_zip_count += 1
        else:
            self.writer = zipfile.ZipFile(self.work_directory / self.zip_name(), "w", zipfile.ZIP_STORED)

    def _finish_zip(self) -> None:
        if self.writer is not None:
            self.writer.close()
            self.writer = None
            self.written_zip_count += 1
            local_path = self.work_directory / self.zip_name()
            drive_path = (self.drive_directory or self.work_directory) / self.zip_name()
            self.copier.copy_then_delete(local_path, drive_path)

    # Adds one file and returns the name of the zip that holds it.
    def add(self, member_name: str, content: bytes) -> str:
        if self.started and self.size > 0 and self.size + len(content) > self.limit_bytes:
            self._finish_zip()
            self.number += 1
            self.started = False
        if not self.started:
            self._start_zip()
        if not self.skipping:
            self.writer.writestr(member_name, content)
        self.size += len(content)
        return self.zip_name()

    def close(self) -> None:
        self._finish_zip()



# ================================================================ pass over the archive


# Reads the stream and fills the zips, the index and the manifest. In probe mode, stops after the
# first piece and keeps everything on the local disk. Returns the counts.
def process_archive(arguments: argparse.Namespace, probe: bool) -> dict:
    work_directory = Path(arguments.work)
    pieces_directory = work_directory / "morceaux"
    zips_directory = work_directory / "zips"
    for directory in (pieces_directory, zips_directory):
        directory.mkdir(parents=True, exist_ok=True)
    drive_directory = None if probe else Path(arguments.drive)
    if drive_directory is not None:
        drive_directory.mkdir(parents=True, exist_ok=True)

    pieces = list_pieces(arguments)
    if not pieces:
        raise SystemExit("aucun morceau trouvé")
    total_bytes = sum(size for _, size in pieces)
    print(f"{len(pieces)} morceaux, {total_bytes / 1e9:.1f} Go", flush=True)
    if probe:
        pieces = pieces[:1]

    copier = DriveCopier(enabled=not probe)
    limit_bytes = int(arguments.zip_mb * 1e6)
    series: dict[str, ZipSeries] = {}

    def series_for(prefix: str) -> ZipSeries:
        if prefix not in series:
            series[prefix] = ZipSeries(prefix, zips_directory, drive_directory, limit_bytes, copier)
        return series[prefix]

    index_path = work_directory / "index_archive.csv"
    manifest_path = work_directory / "manifeste.csv"
    index_file = open(index_path, "w", newline="")
    manifest_file = open(manifest_path, "w", newline="")
    index_writer = csv.writer(index_file)
    index_writer.writerow(["nom", "taille", "type"])
    manifest_writer = csv.DictWriter(manifest_file, fieldnames=MANIFEST_COLUMNS)
    manifest_writer.writeheader()

    piece_log: list[dict] = []
    counts = {"flac": 0, "autres_fichiers": 0, "non_analyses": 0, "complets": 0, "seaux_non_gardes": 0,
              "macos_ignores": 0}
    examples: list[tuple[str, ParsedMember]] = []
    other_file_names: list[str] = []
    started_at = time.time()

    raw_stream = PieceStream(pieces, arguments, pieces_directory, piece_log)
    buffered_stream = io.BufferedReader(raw_stream, buffer_size=8 * 2**20)
    try:
        with tarfile.open(fileobj=buffered_stream, mode="r|gz") as archive:
            for member in archive:
                # tarfile keeps every member read in archive.members (about 3 million here): emptied
                # at each step so the memory stays flat over the whole stream
                archive.members = []
                if not member.isfile():
                    continue
                # macOS metadata files (._name), added when an archive is made on a Mac: indexed, not kept
                if PurePosixPath(member.name).name.startswith("._"):
                    index_writer.writerow([member.name, member.size, "macos"])
                    counts["macos_ignores"] += 1
                    continue
                content = archive.extractfile(member).read()
                is_flac = member.name.lower().endswith(".flac")
                index_writer.writerow([member.name, member.size, "flac" if is_flac else "autre"])

                if not is_flac:
                    counts["autres_fichiers"] += 1
                    other_file_names.append(member.name)
                    local_path = work_directory / "meta" / member.name
                    local_path.parent.mkdir(parents=True, exist_ok=True)
                    local_path.write_bytes(content)
                    if drive_directory is not None:
                        copier.copy_then_delete(local_path, drive_directory / "meta" / member.name)
                    continue

                counts["flac"] += 1
                parsed = parse_member_path(member.name)
                if len(examples) < arguments.examples:
                    examples.append((member.name, parsed))

                bucket, complete_zip = None, ""
                if parsed.part == "train" and parsed.key and parsed.attack:
                    bucket = bucket_of(parsed.key, arguments.seed)
                    if bucket < arguments.keep_buckets:
                        zip_name = series_for(f"train_b{bucket:02d}").add(member.name, content)
                    else:
                        zip_name = ""  # indexed in the manifest, not kept
                        counts["seaux_non_gardes"] += 1
                    if is_complete_speaker(parsed.speaker, arguments.seed, arguments.complete_percent):
                        complete_zip = series_for("complets").add(member.name, content)
                        counts["complets"] += 1
                elif parsed.part in ("dev", "eval") and parsed.attack:
                    zip_name = series_for(parsed.part).add(member.name, content)
                else:
                    zip_name = series_for("autres").add(member.name, content)
                    counts["non_analyses"] += 1

                manifest_writer.writerow({
                    "chemin": member.name, "zip": zip_name, "zip_complet": complete_zip,
                    "partie": parsed.part, "attaque": parsed.attack, "locuteur": parsed.speaker,
                    "video": parsed.video, "cle": parsed.key, "label": parsed.label,
                    "taille": member.size, "seau": bucket,
                })
                if counts["flac"] % 50_000 == 0:
                    elapsed_seconds = time.time() - started_at
                    share_read = raw_stream.bytes_read / total_bytes
                    print(f"{counts['flac']} FLAC, {100 * share_read:.1f} % de l'archive, "
                          f"{elapsed_seconds / 60:.0f} min écoulées, "
                          f"reste environ {elapsed_seconds / max(share_read, 1e-9) / 60 * (1 - share_read):.0f} min",
                          flush=True)
    except (tarfile.ReadError, EOFError) as error:
        if not probe:
            raise
        print(f"Fin du premier morceau (flux coupé au milieu d'un fichier, attendu en sonde) : {error}")
    finally:
        buffered_stream.close()

    for zip_series in series.values():
        zip_series.close()
    copier.wait()
    index_file.close()
    manifest_file.close()

    elapsed_seconds = time.time() - started_at
    state = {
        "commande": "probe" if probe else "run",
        "fini_le": time.strftime("%Y-%m-%d %H:%M:%S"),
        "duree_min": round(elapsed_seconds / 60, 1),
        "graine": arguments.seed,
        "taille_zip_mo": arguments.zip_mb,
        "part_locuteurs_complets_pct": arguments.complete_percent,
        "seaux_gardes": arguments.keep_buckets,
        "comptes": counts,
        "zips_ecrits": sum(zip_series.written_zip_count for zip_series in series.values()),
        "zips_deja_sur_drive": sum(zip_series.skipped_zip_count for zip_series in series.values()),
        "morceaux": piece_log,
    }

    if probe:
        report_probe(state, examples, other_file_names, total_bytes, elapsed_seconds, raw_stream.bytes_read)
        shutil.rmtree(zips_directory)
    else:
        for local_path in (index_path, manifest_path):
            shutil.copyfile(local_path, drive_directory / local_path.name)
        (drive_directory / "etat.json").write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps({key: state[key] for key in ("duree_min", "comptes", "zips_ecrits", "zips_deja_sur_drive")},
                         ensure_ascii=False))
    return state


def report_probe(state: dict, examples: list[tuple[str, ParsedMember]], other_file_names: list[str],
                 total_bytes: int, elapsed_seconds: float, bytes_read: int) -> None:
    print("\n=== Premiers fichiers FLAC et lecture de leur chemin ===")
    for member_name, parsed in examples:
        print(f"{member_name}\n    partie={parsed.part} attaque={parsed.attack} locuteur={parsed.speaker} "
              f"video={parsed.video} cle={parsed.key} label={parsed.label}")
    print(f"\n=== Autres fichiers ({len(other_file_names)}) ===")
    for name in other_file_names[:50]:
        print(name)

    print("\n=== Comptes du premier morceau ===")
    print(json.dumps(state["comptes"], ensure_ascii=False))
    piece = state["morceaux"][0] if state["morceaux"] else {}
    download_seconds = piece.get("telechargement_s") or 0
    read_seconds = piece.get("lecture_s", elapsed_seconds)
    # The next piece downloads while the current one is read: the slower of the two sets the pace
    seconds_per_byte = max(download_seconds, read_seconds) / max(bytes_read, 1)
    print(f"\nTéléchargement : {piece.get('telechargement_mo_s')} Mo/s ; lecture et écriture des zips : "
          f"{piece.get('lecture_mo_s')} Mo/s (archive compressée)")
    print(f"Estimation du temps total pour {total_bytes / 1e9:.1f} Go : {total_bytes * seconds_per_byte / 3600:.1f} h, "
          f"sans compter la copie vers Drive (faite en parallèle ; la surveiller pendant le run)")



# ================================================================ checks


# Controls on the manifest and a sample of the zips, printed and written to <drive>/controles.md.
def run_checks(arguments: argparse.Namespace) -> None:
    import numpy as np
    import pandas as pd
    import soundfile

    drive_directory = Path(arguments.drive)
    manifest = pd.read_csv(drive_directory / "manifeste.csv", dtype={"seau": "Int64", "label": "Int64", "zip": str, "zip_complet": str},
                           keep_default_na=False, na_values=[""])
    random_generator = np.random.default_rng(arguments.seed)
    lines = ["# Contrôles de l'extraction de SpoofCeleb", "",
             f"- Manifeste : {len(manifest)} FLAC. Graine {arguments.seed}.", ""]

    # ---- counts against the expected ones
    lines += ["## Effectifs", "", "| Partie | Extraits | Attendus | Vrais | Attendus | Faux | Attendus "
              "| Locuteurs | Attendus |", "|---|---|---|---|---|---|---|---|---|"]
    for part, expected in EXPECTED_COUNTS.items():
        part_rows = manifest[manifest.partie == part]
        lines.append(f"| {part} | {len(part_rows)} | {expected['extraits']} | {int((part_rows.label == 1).sum())} | "
                     f"{expected['vrais']} | {int((part_rows.label == 0).sum())} | {expected['faux']} | "
                     f"{part_rows.locuteur.nunique()} | {expected['locuteurs']} |")
    unparsed_count = int((manifest.partie.isna() | manifest.attaque.isna()).sum())
    lines += ["", f"- FLAC dont le chemin n'a pas été lu (partie ou attaque absente) : {unparsed_count}.", ""]

    attack_counts = manifest.groupby(["partie", "attaque"]).size().unstack(fill_value=0)
    lines += ["### Fichiers par partie et attaque", "", "```", attack_counts.to_string(), "```", ""]

    # ---- mirror structure of train
    train = manifest[manifest.partie == "train"]
    attacks_per_key = train[train.label == 0].groupby("cle").attaque.agg(set)
    bona_fide_keys = set(train[train.label == 1].cle)
    lines += ["## Structure miroir (train)", "",
              f"- Clés de vrais : {len(bona_fide_keys)}. Clés de faux : {len(attacks_per_key)}. "
              f"Clés de faux sans vrai : {len(set(attacks_per_key.index) - bona_fide_keys)}.", "",
              "| Attaque | Part des vrais qui ont un fichier de cette attaque (%) |", "|---|---|"]
    for attack in TRAIN_ATTACKS:
        with_attack = sum(1 for key in bona_fide_keys if attack in attacks_per_key.get(key, set()))
        lines.append(f"| {attack} | {100 * with_attack / max(len(bona_fide_keys), 1):.2f} |")
    with_all_attacks = sum(1 for key in bona_fide_keys if set(TRAIN_ATTACKS) <= attacks_per_key.get(key, set()))
    lines += ["", f"- Vrais avec les 10 attaques : {100 * with_all_attacks / max(len(bona_fide_keys), 1):.2f} %.", ""]

    # ---- buckets
    bucket_sizes = train.groupby("seau").agg(fichiers=("chemin", "size"), mo=("taille", lambda sizes: sizes.sum() / 1e6),
                                             vrais=("label", "sum"), locuteurs=("locuteur", "nunique"))
    lines += ["## Seaux du train", "", "| | Fichiers | Mo | Vrais | Locuteurs |", "|---|---|---|---|---|"]
    for statistic in ("min", "median", "max"):
        values = bucket_sizes.agg(statistic)
        lines.append(f"| {statistic} | {values.fichiers:.0f} | {values.mo:.0f} | {values.vrais:.0f} | {values.locuteurs:.0f} |")
    lines.append("")
    for bucket_limit in (1, 2, 10):
        first_buckets = train[train.seau < bucket_limit]
        lines.append(f"- Seaux 0 à {bucket_limit - 1} ({bucket_limit} %) : {len(first_buckets)} fichiers "
                     f"({int((first_buckets.label == 1).sum())} vrais), {first_buckets.locuteur.nunique()} locuteurs, "
                     f"{first_buckets.taille.sum() / 1e9:.1f} Go.")
    lines.append("")

    # ---- complete speakers
    complete = train[train.zip_complet.notna()]
    per_speaker = complete.groupby("locuteur").agg(segments=("cle", "nunique"), videos=("video", "nunique"),
                                                   fichiers=("chemin", "size"))
    lines += ["## Locuteurs complets", "",
              f"- {len(per_speaker)} locuteurs, {len(complete)} fichiers, {complete.taille.sum() / 1e9:.1f} Go.", "",
              "| | Segments (vrais) | Vidéos | Fichiers |", "|---|---|---|---|"]
    for statistic in ("min", "median", "max"):
        values = per_speaker.agg(statistic)
        lines.append(f"| {statistic} | {values.segments:.0f} | {values.videos:.0f} | {values.fichiers:.0f} |")
    lines.append("")

    # ---- audio format on a sample, read from the zips
    kept = manifest[manifest.zip.notna()]
    sample = kept.sample(min(arguments.audio_sample, len(kept)), random_state=arguments.seed)
    audio_rows = []
    open_zips: dict[str, zipfile.ZipFile] = {}
    for row in sample.itertuples():
        if row.zip not in open_zips:
            open_zips[row.zip] = zipfile.ZipFile(drive_directory / row.zip)
        information = soundfile.info(io.BytesIO(open_zips[row.zip].read(row.chemin)))
        audio_rows.append({"partie": row.partie, "label": row.label, "sr": information.samplerate,
                           "canaux": information.channels, "duree_s": information.duration})
    audio = pd.DataFrame(audio_rows)
    lines += [f"## Format audio ({len(audio)} fichiers tirés au hasard)", "",
              f"- Fréquences d'échantillonnage : {audio.sr.value_counts().to_dict()}.",
              f"- Canaux : {audio.canaux.value_counts().to_dict()}.", "",
              "| Partie | Classe | n | Durée médiane (s) | Q1 | Q3 | Min | Max |", "|---|---|---|---|---|---|---|---|"]
    for (part, label), group in audio.groupby(["partie", "label"]):
        first_quartile, median, third_quartile = group.duree_s.quantile([0.25, 0.5, 0.75])
        lines.append(f"| {part} | {'vrai' if label == 1 else 'faux'} | {len(group)} | {median:.2f} | "
                     f"{first_quartile:.2f} | {third_quartile:.2f} | {group.duree_s.min():.2f} | {group.duree_s.max():.2f} |")
    lines.append("")

    # ---- mirror sets to listen to
    listening_directory = drive_directory / "ecoute"
    bucket_zero_keys = sorted(set(train[(train.seau == 0) & (train.label == 1)].cle))
    chosen_keys = random_generator.choice(bucket_zero_keys, size=min(5, len(bucket_zero_keys)), replace=False)
    for key in chosen_keys:
        key_directory = listening_directory / key.replace("/", "_")
        key_directory.mkdir(parents=True, exist_ok=True)
        for row in train[train.cle == key].itertuples():
            if row.zip not in open_zips:
                open_zips[row.zip] = zipfile.ZipFile(drive_directory / row.zip)
            (key_directory / f"{row.attaque}.flac").write_bytes(open_zips[row.zip].read(row.chemin))
    lines += ["## Écoute", "", f"- {len(chosen_keys)} ensembles miroir du seau 0 dans `ecoute/` : "
              + ", ".join(str(key) for key in chosen_keys) + "."]

    report = "\n".join(lines) + "\n"
    (drive_directory / "controles.md").write_text(report, encoding="utf-8")
    print(report)



# ================================================================ main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["probe", "run", "checks"])
    parser.add_argument("--drive", required=True, help="dossier de sortie sur Drive")
    parser.add_argument("--work", default="/content/spoofceleb_travail", help="dossier de travail sur le disque local")
    parser.add_argument("--zip-mb", type=float, default=200)
    parser.add_argument("--keep-buckets", type=int, default=BUCKET_COUNT,
                        help="seaux du train gardés : 0 à N-1 (10 = 10 %%) ; les autres sont seulement indexés")
    parser.add_argument("--complete-percent", type=float, default=4.0,
                        help="part des locuteurs du train gardés en entier (en %%)")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--examples", type=int, default=40, help="probe : nombre de chemins affichés")
    parser.add_argument("--audio-sample", type=int, default=1000, help="checks : fichiers lus pour le format audio")
    parser.add_argument("--local-pieces", default=None, help="tests : morceaux lus dans un dossier local")
    arguments = parser.parse_args()

    if arguments.command == "checks":
        run_checks(arguments)
    else:
        process_archive(arguments, probe=arguments.command == "probe")


if __name__ == "__main__":
    sys.exit(main())
