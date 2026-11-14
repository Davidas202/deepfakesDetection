"""Keeps the diagnostic or final part of ML-ITW, from the saved speaker split.

The split file (splits/mlitw_speaker_split.csv) lists each of the 180 speakers and its part.
It is a versioned copy, with English column names, of the decoupage_mlitw_locuteurs.csv written
by build_manifest.py. The audio is not transformed: clips are only filtered on the speaker column
of the Hugging Face dataset. Expected counts: 17 050 diagnostic clips, 7 479 final clips.

Example:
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



# Returns the speakers of one part and the whole split table, read from the split file.
def read_part_speakers(split_file: str | Path, part: str) -> tuple[set[str], pd.DataFrame]:
    speaker_split = pd.read_csv(split_file)
    part_speakers = set(speaker_split.loc[speaker_split.part == part, "speaker"])
    return part_speakers, speaker_split


# Returns the ML-ITW clips (Hugging Face dataset) whose speaker belongs to the requested part.
def load_mlitw_part(split_file: str | Path, part: str) -> Dataset:
    from datasets import Dataset, load_dataset

    part_speakers, _ = read_part_speakers(split_file, part)
    mlitw = load_dataset("nccm2p2/ML-ITW", split="eval")
    assert isinstance(mlitw, Dataset)
    return mlitw.filter(lambda row: row["speaker"] in part_speakers)


def is_saved_dataset(directory: str | None) -> bool:
    return bool(directory) and (Path(directory) / "dataset_info.json").exists()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split-file", default=str(DEFAULT_SPLIT_FILE),
                        help="speaker split file (default: splits/mlitw_speaker_split.csv)")
    parser.add_argument("--part", required=True, choices=PARTS)
    parser.add_argument("--save-to", default=None,
                        help="folder where the part is saved (datasets.save_to_disk); reused if it already exists")
    parser.add_argument("--limit", type=int, default=None, help="quick trial: keep the first N clips")
    arguments = parser.parse_args()

    # ---- load the part, from a previous save if there is one
    if is_saved_dataset(arguments.save_to):
        from datasets import load_from_disk

        part_dataset = load_from_disk(arguments.save_to)
        print("Part already saved, reused:", arguments.save_to)
    else:
        part_dataset = load_mlitw_part(arguments.split_file, arguments.part)

    # ---- check the clip count against the split file
    part_speakers, speaker_split = read_part_speakers(arguments.split_file, arguments.part)
    expected_clip_count = int(speaker_split.loc[speaker_split.part == arguments.part, "clip_count"].sum())
    label_counts = pd.Series(part_dataset["label"]).value_counts().to_dict()
    print(f"Part {arguments.part}: {len(part_speakers)} speakers, {len(part_dataset)} clips "
          f"(expected {expected_clip_count}), {label_counts}")
    if len(part_dataset) != expected_clip_count:
        print("Warning: the clip count differs from the split file (different ML-ITW version?)")

    # ---- trial subset or save
    if arguments.limit:
        # a trial subset is never saved, so a later full run cannot reuse it by mistake
        part_dataset = part_dataset.select(range(min(arguments.limit, len(part_dataset))))
        print(f"Trial: first {len(part_dataset)} clips kept, nothing is saved")
    elif arguments.save_to and not is_saved_dataset(arguments.save_to):
        part_dataset.save_to_disk(arguments.save_to)
        print("Saved:", arguments.save_to)


if __name__ == "__main__":
    main()
