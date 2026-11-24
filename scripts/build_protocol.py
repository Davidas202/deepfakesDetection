"""Build the training corpus of the detector: ASVspoof 2019 LA plus the mirror pairs,
in the layout main_SSL_LA.py (Tak et al., SSL_Anti-spoofing) expects, so its
training code runs unchanged.

main_SSL_LA.py reads, with --database_path DB/ and --protocols_path PR/:
  PR/ASVspoof_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt
  PR/ASVspoof_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt
  DB/ASVspoof2019_LA_train/flac/<key>.flac
  DB/ASVspoof2019_LA_dev/flac/<key>.flac
and parses each protocol line as "speaker key - attack label".

The home directory on ICE allows 250,000 files, and data/LA already holds about
122,000, so the original audio is not linked again: --database_path stays data/LA/.
This script only
  - links each mirror pair file of the split into data/LA/ASVspoof2019_LA_<split>/flac/,
    as <recording_id>_pair_bonafide.flac (label bonafide, attack "-") and
    <recording_id>_pair_clone.flac (label spoof, attack --clone-attack); the pair's
    bonafide is the trimmed copy written with the clone, not the original, so the pair
    differs only by the synthesis;
  - writes the protocols under --out/protocols/: every original line of the split,
    then the pair lines.
The links are relative, so a corpus built on one machine can be copied (rsync -a) to another.
The links do not change the original protocols, so data/LA stays usable as before;
they can be removed with: find data/LA -name '*_pair_*.flac' -delete
Pairs of the eval split are never added: they stay for the final test.

Example:
    python scripts/build_protocol.py --manifest outputs/mirror_pairs_v2_longest/manifest.csv \
        --out data/LA_mirror
Small corpus to test GPU memory and the pipeline (first N original lines and N pairs):
    python scripts/build_protocol.py --manifest outputs/mirror_pairs_v2_longest/manifest.csv \
        --out data/LA_mirror_test --limit 200
Control run (same layout, ASVspoof only):
    python scripts/build_protocol.py --no-pairs --out data/LA_control
"""

import argparse
import csv
import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path

PROTOCOL_DIRECTORY = "ASVspoof_LA_cm_protocols"
PROTOCOL_FILE_BY_SPLIT = {
    "train": "ASVspoof2019.LA.cm.train.trn.txt",
    "dev": "ASVspoof2019.LA.cm.dev.trl.txt",
}
SPLITS = list(PROTOCOL_FILE_BY_SPLIT)


# Relative link, so a corpus built on the Mac stays valid once copied with rsync -a to ICE
# (same layout under the repository).
def link(target: Path, link_path: Path) -> None:
    if not target.exists():
        raise FileNotFoundError(f"missing audio file: {target}")
    if link_path.is_symlink():
        if link_path.resolve() == target.resolve():
            return  # already linked by an earlier build
        raise FileExistsError(f"{link_path} already points to {os.readlink(link_path)}")
    os.symlink(os.path.relpath(target, link_path.parent), link_path)


# Original protocol lines of a split, kept as they are, with the audio they point to.
def original_entries(la_root: Path, split: str) -> list[tuple[str, Path]]:
    protocol_path = la_root / "ASVspoof2019_LA_cm_protocols" / PROTOCOL_FILE_BY_SPLIT[split]
    audio_directory = la_root / f"ASVspoof2019_LA_{split}" / "flac"
    entries = []
    with open(protocol_path) as protocol_file:
        for line in protocol_file:
            fields = line.split()
            entries.append((" ".join(fields), audio_directory / f"{fields[1]}.flac"))
    return entries


# Two protocol lines per mirror pair of the split (bonafide copy and clone).
def pair_entries(manifest_path: Path, split: str, clone_attack: str, max_wer: float | None) -> list[tuple[str, Path]]:
    entries = []
    with open(manifest_path) as manifest_file:
        for row in csv.DictReader(manifest_file):
            if row["split"] != split:
                continue
            if max_wer is not None and float(row["word_error_rate"]) > max_wer:
                continue
            recording_id, speaker_id = row["recording_id"], row["speaker_id"]
            entries.append((
                f"{speaker_id} {recording_id}_pair_bonafide - - bonafide",
                Path(row["bonafide_path"]).resolve(),
            ))
            entries.append((
                f"{speaker_id} {recording_id}_pair_clone - {clone_attack} spoof",
                Path(row["clone_path"]).resolve(),
            ))
    return entries


def main() -> None:
    argument_parser = argparse.ArgumentParser(description="ASVspoof 2019 LA + mirror pairs, in the layout of main_SSL_LA.py.")
    argument_parser.add_argument("--la-root", type=Path, default=Path("data/LA"))
    argument_parser.add_argument("--manifest", type=Path, default=Path("outputs/mirror_pairs_v2_longest/manifest.csv"))
    argument_parser.add_argument("--out", type=Path, required=True, help="new directory, must not exist")
    argument_parser.add_argument("--clone-attack", default="F5", help="attack id written for the clones")
    argument_parser.add_argument("--max-wer", type=float, help="drop pairs whose clone has a higher word error rate")
    argument_parser.add_argument("--no-pairs", action="store_true", help="ASVspoof only (control run)")
    argument_parser.add_argument("--limit", type=int, help="keep the first N original lines and N pairs per split (tests)")
    arguments = argument_parser.parse_args()

    if arguments.out.exists():
        raise SystemExit(f"{arguments.out} already exists: remove it or choose another --out")
    la_root = arguments.la_root.resolve()
    protocol_directory = arguments.out / "protocols" / PROTOCOL_DIRECTORY
    protocol_directory.mkdir(parents=True)

    counts: dict[str, dict] = {}
    for split in SPLITS:
        audio_directory = la_root / f"ASVspoof2019_LA_{split}" / "flac"
        originals = original_entries(la_root, split)
        pairs = [] if arguments.no_pairs else pair_entries(
            arguments.manifest, split, arguments.clone_attack, arguments.max_wer
        )
        if arguments.limit is not None:
            originals, pairs = originals[: arguments.limit], pairs[: 2 * arguments.limit]

        with open(protocol_directory / PROTOCOL_FILE_BY_SPLIT[split], "w") as protocol_file:
            for protocol_line, audio_path in originals:
                if not audio_path.exists():
                    raise FileNotFoundError(f"missing audio file: {audio_path}")
                protocol_file.write(protocol_line + "\n")
            for protocol_line, audio_path in pairs:
                key = protocol_line.split()[1]
                link(audio_path, audio_directory / f"{key}.flac")
                protocol_file.write(protocol_line + "\n")

        labels = Counter(line.split()[4] for line, _ in originals + pairs)
        counts[split] = {
            "original_lines": len(originals),
            "pair_lines": len(pairs),
            "bonafide": labels["bonafide"],
            "spoof": labels["spoof"],
        }
        print(f"[{split}] {len(originals)} original + {len(pairs)} pair files "
              f"({labels['bonafide']} bonafide, {labels['spoof']} spoof)")

    build_info = {
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "arguments": {name: str(value) for name, value in vars(arguments).items()},
        "counts": counts,
    }
    (arguments.out / "build_info.json").write_text(json.dumps(build_info, indent=2) + "\n")
    print(f"Corpus written in {arguments.out}")
    print(f"  --database_path {la_root}/  --protocols_path {(arguments.out / 'protocols').resolve()}/")


if __name__ == "__main__":
    main()
