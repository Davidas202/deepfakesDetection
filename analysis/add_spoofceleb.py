"""SpoofCeleb (written to Drive by scripts/spoofceleb_buckets.py) added to the analysis manifest.

Runs where the other corpora are not on disk (Colab): it starts from the manifest of the diagnostic
analysis (<out>/manifest.parquet, from analyse_cache.zip), saved once as <out>/manifest_base.parquet;
every run rebuilds manifest.parquet from that base, so the script can be rerun.

1. Extracts the zips of the train buckets 0 .. --buckets - 1 (default 2, i.e. 2 % of the train) and of
   the complete speakers into --audio-root, keeping the archive paths. A zip already extracted is skipped.
2. Adds one row per extracted file: corpus scl_train, uid "scl_train/<attack>/<speaker>/<segment>",
   label 1 = bona fide, speaker, duree_s and sr_natif read from the file, and the SpoofCeleb columns
   video, cle_segment (speaker/segment, shared by a bona fide clip and its mirrors), seau,
   locuteur_complet and famille (generator family of the attack).
3. With --audio-pack (pack_audio.py, made on the Mac), points the rows of the other corpora found in the
   pack at their copy, so the scripts that read audio work without the full corpora.

Example:
  python analysis/add_spoofceleb.py --out <drive>/analyse_corpus --spoofceleb-drive <drive>/spoofceleb \
      --audio-root /content/spoofceleb_audio --audio-pack /content/paquet_audio
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import soundfile

import common


SPOOFCELEB_COLUMNS = ["video", "cle_segment", "seau", "locuteur_complet", "famille"]



# ================================================================ audio


# Zips to extract: the kept train buckets below bucket_count, and every complete-speaker zip.
def zips_to_extract(drive_directory: Path, bucket_count: int) -> list[Path]:
    bucket_zips = [path for bucket in range(bucket_count)
                   for path in sorted(drive_directory.glob(f"train_b{bucket:02d}_*.zip"))]
    return bucket_zips + sorted(drive_directory.glob("complets_*.zip"))


# Copies each zip to the local disk (faster than reading Drive member by member), extracts it and
# leaves a marker, so an interrupted run resumes with the next zip.
def extract_zips(zip_paths: list[Path], audio_root: Path) -> None:
    marker_directory = audio_root / ".extraits"
    marker_directory.mkdir(parents=True, exist_ok=True)
    for position, zip_path in enumerate(zip_paths, start=1):
        marker = marker_directory / (zip_path.name + ".ok")
        if marker.exists():
            continue
        with tempfile.TemporaryDirectory() as temporary_directory:
            local_zip = Path(temporary_directory) / zip_path.name
            shutil.copyfile(zip_path, local_zip)
            with zipfile.ZipFile(local_zip) as archive:
                archive.extractall(audio_root)
        marker.touch()
        print(f"[{position}/{len(zip_paths)}] {zip_path.name} extrait", flush=True)


# (duration in seconds, native sample rate) of each file, read in threads.
def audio_durations(paths: list[str]) -> tuple[list[float], list[int]]:
    def read_info(path: str) -> tuple[float, int]:
        info = soundfile.info(path)
        return info.frames / info.samplerate, info.samplerate

    with ThreadPoolExecutor(max_workers=16) as executor:
        infos = list(executor.map(read_info, paths, chunksize=256))
    return [duration for duration, _ in infos], [sample_rate for _, sample_rate in infos]



# ================================================================ manifest rows


# Rows of the extracted files, from the manifest written on Drive by spoofceleb_buckets.py.
def spoofceleb_manifest_rows(drive_directory: Path, extracted_zip_names: set[str], audio_root: Path) -> pd.DataFrame:
    drive_manifest = pd.read_csv(drive_directory / "manifeste.csv",
                                 dtype={"zip": str, "zip_complet": str, "locuteur": str, "video": str,
                                        "cle": str, "attaque": str, "partie": str},
                                 keep_default_na=False, na_values={"seau": [""], "label": [""]})
    is_extracted = (drive_manifest.partie == "train") & (
        drive_manifest.zip.isin(extracted_zip_names) | drive_manifest.zip_complet.isin(extracted_zip_names))
    files = drive_manifest[is_extracted].reset_index(drop=True)

    rows = pd.DataFrame({
        "uid": "scl_train/" + files.attaque + "/" + files.cle,
        "chemin": [str(audio_root / member_path) for member_path in files.chemin],
        "corpus": "scl_train",
        "label": files.label.astype(int),
        "label_txt": files.label.map({1: "bonafide", 0: "spoof"}),
        "speaker": files.locuteur,
        "language": "english",
        "platform": None,
        "attack": files.attaque,
        "fichier": files.chemin,
        "partie": None,
        "video": files.video,
        "cle_segment": files.cle,
        "seau": files.seau.astype("Int64"),
        "locuteur_complet": files.zip_complet != "",
        "famille": files.attaque.map(common.SPOOFCELEB_FAMILY).fillna("vrai"),
    })
    rows["duree_s"], rows["sr_natif"] = audio_durations(rows.chemin.tolist())
    assert rows.uid.is_unique
    return rows


# Points the rows of the other corpora found in the audio pack at their copy in the pack.
def point_at_audio_pack(manifest: pd.DataFrame, pack_root: Path) -> pd.DataFrame:
    pack_index = pd.read_csv(pack_root / "index.csv")
    pack_path_of_uid = dict(zip(pack_index.uid, pack_index.fichier))
    in_pack = manifest.uid.isin(pack_path_of_uid.keys())
    manifest.loc[in_pack, "chemin"] = [str(pack_root / pack_path_of_uid[uid]) for uid in manifest.uid[in_pack]]
    print(f"Paquet audio : {int(in_pack.sum())} extraits des autres corpus pointent vers {pack_root}")
    return manifest



# ================================================================ main


def main() -> None:
    parser = common.add_common_arguments(argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--spoofceleb-drive", required=True, help="dossier spoofceleb/ de l'étape 1 (zip et manifeste)")
    parser.add_argument("--audio-root", required=True, help="où extraire les FLAC de SpoofCeleb (disque local)")
    parser.add_argument("--buckets", type=int, default=2, help="seaux du train à extraire (0 .. N-1)")
    parser.add_argument("--audio-pack", default=None, help="paquet audio des autres corpus (pack_audio.py)")
    arguments = parser.parse_args()

    timer = common.Timer()
    output_root = common.output_root(arguments)
    base_path = output_root / "manifest_base.parquet"
    if not base_path.exists():
        shutil.copyfile(common.manifest_path(arguments), base_path)
    manifest = pd.read_parquet(base_path)
    manifest = manifest[~manifest.corpus.str.startswith("scl_")]

    drive_directory, audio_root = Path(arguments.spoofceleb_drive), Path(arguments.audio_root)
    zip_paths = zips_to_extract(drive_directory, arguments.buckets)
    print(f"{len(zip_paths)} zip à extraire (seaux 0 à {arguments.buckets - 1} et locuteurs complets)")
    extract_zips(zip_paths, audio_root)

    spoofceleb_rows = spoofceleb_manifest_rows(drive_directory, {path.name for path in zip_paths}, audio_root)
    if arguments.audio_pack:
        manifest = point_at_audio_pack(manifest, Path(arguments.audio_pack))
    for column in SPOOFCELEB_COLUMNS:
        if column not in manifest:
            manifest[column] = None
    manifest = pd.concat([manifest, spoofceleb_rows[manifest.columns.intersection(spoofceleb_rows.columns)]],
                         ignore_index=True)
    manifest["seau"] = manifest.seau.astype("Int64")
    manifest["locuteur_complet"] = manifest.locuteur_complet.astype("boolean")
    manifest = manifest.sort_values("uid").reset_index(drop=True)
    assert manifest.uid.is_unique
    common.write_parquet(manifest, common.manifest_path(arguments))

    counts = spoofceleb_rows.groupby(["locuteur_complet", "label"]).size().unstack(fill_value=0)
    print(counts.to_string())
    print(f"SpoofCeleb : {len(spoofceleb_rows)} extraits, {spoofceleb_rows.speaker.nunique()} locuteurs | {timer}")


if __name__ == "__main__":
    main()
