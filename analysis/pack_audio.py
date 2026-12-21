"""Copies the audio of a list of clips into one folder (the "audio pack"), with an index.csv (uid, fichier).

Made on the machine that holds ASVspoof, In-the-Wild and ML-ITW, so that a machine without them
(Colab) can read the few clips it needs: add_spoofceleb.py --audio-pack points the manifest at the pack.
Files are copied as they are (FLAC or WAV); ML-ITW clips are written from the bytes of the Hugging Face
cache. The decoding stays the one of common.read_waveform.

Example:
  python analysis/pack_audio.py --out outputs/analyse_corpus --uids-files A.parquet B.parquet \
      --pack outputs/analyse_corpus/paquet_audio
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd
from tqdm import tqdm

import common


# Path of a clip inside the pack: <corpus>/<name of the original file>.
def pack_file_name(row: pd.Series) -> str:
    if common.is_huggingface_path(row.chemin):
        return f"{row.corpus}/{common.huggingface_index(row.chemin)}_{Path(str(row.fichier)).name}"
    return f"{row.corpus}/{Path(row.chemin).name}"


def main() -> None:
    parser = common.add_common_arguments(argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--uids-files", nargs="+", required=True)
    parser.add_argument("--pack", required=True)
    arguments = parser.parse_args()

    manifest = common.load_manifest(arguments)
    wanted_uids = set()
    for uids_file in arguments.uids_files:
        wanted_uids.update(common.read_uid_list(uids_file))
    clips = manifest[manifest.uid.isin(wanted_uids) & ~manifest.corpus.str.startswith("scl_")].copy()
    clips["fichier_paquet"] = clips.apply(pack_file_name, axis=1)
    assert clips.fichier_paquet.is_unique

    pack_root = Path(arguments.pack)
    for row in tqdm(clips.itertuples(), total=len(clips), desc="Paquet audio"):
        destination = pack_root / row.fichier_paquet
        if destination.exists():
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        if common.is_huggingface_path(row.chemin):
            audio_entry = common.mlitw_dataset()[common.huggingface_index(row.chemin)]["file"]
            if audio_entry.get("bytes"):
                destination.write_bytes(audio_entry["bytes"])
            else:
                shutil.copyfile(audio_entry["path"], destination)
        else:
            shutil.copyfile(row.chemin, destination)

    index = clips[["uid", "fichier_paquet"]].rename(columns={"fichier_paquet": "fichier"})
    common.write_csv(index, pack_root / "index.csv", index=False)
    print(f"{len(index)} extraits dans {pack_root} :", clips.corpus.value_counts().to_dict())


if __name__ == "__main__":
    main()
