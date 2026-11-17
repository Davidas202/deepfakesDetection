"""Keeps the diagnostic and/or final part of ML-ITW, from the saved speaker split.

The split file (splits/mlitw_speaker_split.csv) lists each of the 180 speakers and its part.
It is a versioned copy, with English column names, of the decoupage_mlitw_locuteurs.csv written
by build_manifest.py. The audio is not transformed: clips are only filtered on the speaker column
of the Hugging Face dataset. Expected counts: 17 050 diagnostic clips, 7 479 final clips.

Without --part, both parts are processed, and --save-to is a parent folder holding one
subfolder per part (<save-to>/diagnostic, <save-to>/final). With --part, --save-to is the
folder of that part. A part already saved is reused, never overwritten.

Example:
  python analysis/split_mlitw.py --save-to outputs/mlitw
  python analysis/split_mlitw.py --part diagnostic
  python analysis/split_mlitw.py --part final --save-to outputs/mlitw_final

From Python:
  from split_mlitw import DEFAULT_SPLIT_FILE, load_mlitw_part
  mlitw_diagnostic = load_mlitw_part(DEFAULT_SPLIT_FILE, "diagnostic")
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from datasets import Dataset


REPOSITORY = Path(__file__).resolve().parents[1]
DEFAULT_SPLIT_FILE = REPOSITORY / "splits" / "mlitw_speaker_split.csv"
PARTS = ["diagnostic", "final"]



# ================================================================ loading


# Returns the speakers of one part and the whole split table, read from the split file.
def read_part_speakers(split_file: str | Path, part: str) -> tuple[set[str], pd.DataFrame]:
    speaker_split = pd.read_csv(split_file)
    part_speakers = set(speaker_split.loc[speaker_split.part == part, "speaker"])
    return part_speakers, speaker_split


# Whole ML-ITW (Hugging Face dataset, downloaded on first use).
def load_mlitw() -> Dataset:
    from datasets import Dataset, load_dataset

    mlitw = load_dataset("nccm2p2/ML-ITW", split="eval")
    assert isinstance(mlitw, Dataset)
    return mlitw


def filter_part(mlitw: Dataset, split_file: str | Path, part: str) -> Dataset:
    part_speakers, _ = read_part_speakers(split_file, part)
    return mlitw.filter(lambda row: row["speaker"] in part_speakers)


# Returns the ML-ITW clips (Hugging Face dataset) whose speaker belongs to the requested part.
def load_mlitw_part(split_file: str | Path, part: str) -> Dataset:
    return filter_part(load_mlitw(), split_file, part)


def is_saved_dataset(directory: Path | None) -> bool:
    return directory is not None and (directory / "dataset_info.json").exists()



# ================================================================ one part


# Loads one part (from its save if there is one), checks its clip count, then saves it
# unless it was already saved or this is a --limit trial. Returns the full ML-ITW, loaded
# at most once and only when a part has to be filtered.
def process_part(
    part: str,
    save_directory: Path | None,
    arguments: argparse.Namespace,
    mlitw: Dataset | None,
) -> Dataset | None:
    # ---- load the part, from a previous save if there is one
    already_saved = is_saved_dataset(save_directory)
    if already_saved:
        from datasets import load_from_disk

        part_dataset = load_from_disk(str(save_directory))
        print(f"Part {part} already saved, reused:", save_directory)
    else:
        if mlitw is None:
            mlitw = load_mlitw()
        part_dataset = filter_part(mlitw, arguments.split_file, part)

    # ---- check the clip count against the split file
    part_speakers, speaker_split = read_part_speakers(arguments.split_file, part)
    expected_clip_count = int(speaker_split.loc[speaker_split.part == part, "clip_count"].sum())
    label_counts = pd.Series(part_dataset["label"]).value_counts().to_dict()
    print(f"Part {part}: {len(part_speakers)} speakers, {len(part_dataset)} clips "
          f"(expected {expected_clip_count}), {label_counts}")
    if len(part_dataset) != expected_clip_count:
        print("Warning: the clip count differs from the split file (different ML-ITW version?)")

    # ---- trial subset or save
    if arguments.limit:
        # a trial subset is never saved, so a later full run cannot reuse it by mistake
        part_dataset = part_dataset.select(range(min(arguments.limit, len(part_dataset))))
        print(f"Trial: first {len(part_dataset)} clips of {part} kept, nothing is saved")
    elif save_directory is not None and not already_saved:
        part_dataset.save_to_disk(str(save_directory))
        print(f"Part {part} saved:", save_directory)

    return mlitw



# ================================================================ main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split-file", default=str(DEFAULT_SPLIT_FILE),
                        help="speaker split file (default: splits/mlitw_speaker_split.csv)")
    parser.add_argument("--part", default=None, choices=PARTS, help="only this part (default: both)")
    parser.add_argument("--save-to", default=None,
                        help="where the parts are saved (datasets.save_to_disk): one subfolder per part without "
                             "--part, the folder of the part with --part; reused if it already exists")
    parser.add_argument("--limit", type=int, default=None, help="quick trial: keep the first N clips of each part")
    arguments = parser.parse_args()

    parts = [arguments.part] if arguments.part else PARTS
    mlitw = None
    for part in parts:
        if arguments.save_to is None:
            save_directory = None
        elif arguments.part:
            save_directory = Path(arguments.save_to)
        else:
            save_directory = Path(arguments.save_to) / part
        mlitw = process_part(part, save_directory, arguments, mlitw)


if __name__ == "__main__":
    main()
