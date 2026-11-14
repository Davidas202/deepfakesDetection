"""Keeps the diagnostic or final part of ML-ITW, from the saved speaker split.

The split file (splits/mlitw_speaker_split.csv, versioned copy of the decoupage_mlitw_locuteurs.csv
written by build_manifest.py) lists each of the 180 speakers and its part. The audio is not transformed: clips are only filtered on the
speaker column of the Hugging Face dataset. Expected counts: 17 050 diagnostic clips,
7 479 final clips.

Example:
  python analysis/split_mlitw.py --part diagnostic
  python analysis/split_mlitw.py --part finale --save-to outputs/mlitw_finale

From Python:
  from split_mlitw import DEFAULT_SPLIT_FILE, load_mlitw_part
  mlitw_diagnostic = load_mlitw_part(DEFAULT_SPLIT_FILE, "diagnostic")
"""
import argparse
from pathlib import Path

import pandas as pd

REPOSITORY = Path(__file__).resolve().parents[1]
DEFAULT_SPLIT_FILE = REPOSITORY / "splits" / "mlitw_speaker_split.csv"
PARTS = ["diagnostic", "finale"]


# Returns the speakers of one part, read from the split file.
def read_part_speakers(split_file, part):
    speaker_split = pd.read_csv(split_file)
    return set(speaker_split.loc[speaker_split.partie == part, "speaker"]), speaker_split


# Returns the ML-ITW clips (Hugging Face dataset) whose speaker belongs to the requested part.
def load_mlitw_part(split_file, part):
    from datasets import load_dataset
    part_speakers, _ = read_part_speakers(split_file, part)
    mlitw = load_dataset("nccm2p2/ML-ITW", split="eval")
    return mlitw.filter(lambda row: row["speaker"] in part_speakers)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split-file", default=str(DEFAULT_SPLIT_FILE), help="fichier de découpage (défaut : splits/mlitw_speaker_split.csv)")
    parser.add_argument("--part", required=True, choices=PARTS)
    parser.add_argument("--save-to", default=None,
                        help="dossier où sauvegarder la partie (datasets.save_to_disk) ; réutilisé s'il existe")
    parser.add_argument("--limit", type=int, default=None, help="essai rapide : garder les N premiers extraits")
    arguments = parser.parse_args()

    if arguments.save_to and (Path(arguments.save_to) / "dataset_info.json").exists():
        from datasets import load_from_disk
        part_dataset = load_from_disk(arguments.save_to)
        print("Partie déjà sauvegardée, réutilisée :", arguments.save_to)
    else:
        part_dataset = load_mlitw_part(arguments.split_file, arguments.part)

    part_speakers, speaker_split = read_part_speakers(arguments.split_file, arguments.part)
    expected_clips = int(speaker_split.loc[speaker_split.partie == arguments.part, "n_extraits"].sum())
    labels = pd.Series(part_dataset["label"]).value_counts().to_dict()
    print(f"Partie {arguments.part} : {len(part_speakers)} locuteurs, {len(part_dataset)} extraits "
          f"(attendu {expected_clips}), {labels}")
    if len(part_dataset) != expected_clips:
        print("Attention : le nombre d'extraits diffère du fichier de découpage (version d'ML-ITW différente ?)")

    if arguments.limit:
        # a trial subset is never saved, so a later full run cannot reuse it by mistake
        part_dataset = part_dataset.select(range(min(arguments.limit, len(part_dataset))))
        print(f"Essai : {len(part_dataset)} premiers extraits gardés, rien n'est sauvegardé")
    elif arguments.save_to and not (Path(arguments.save_to) / "dataset_info.json").exists():
        part_dataset.save_to_disk(arguments.save_to)
        print("Sauvegardé :", arguments.save_to)


if __name__ == "__main__":
    main()
