"""Apply the quality filter to the mirror pairs and report the bonafide/clone gaps
of every pair and their mean.

Quality filter (computed here so thresholds can change without regenerating):
  - word error rate of the clone transcription <= --max-wer
  - clone/bonafide speaker similarity >= the --similarity-percentile of the
    similarity between two real utterances of the same speaker (bonafide vs reference)
The similarity threshold is computed once, on the train pairs of the manifest,
and applied to every split: a threshold per split would filter each split
differently, and computing it on eval would tune the filter on test data.

Gaps are clone minus bonafide, measured by build_mirror_pairs.py on the written files.
Synthesis traces, kept on purpose and reported: speech duration (F5-TTS speaking
rate) and speech RMS (the clone's peak is normalized to full scale like the corpus,
so its loudness follows the synthetic voice's peak-to-RMS ratio). Recording-chain
cues, which should stay close to zero: file length, peak and background noise.
The noise gap is blank when a file's edge silences are too short to measure, and
those pairs are left out of its stats. The peak gap is blank in v1 manifests.

With --log, the thresholds and results are appended to runs.jsonl (next to the
manifest), so the filter used for a delivery can be traced like the generation.

Example:
    uv run python scripts/summarize_mirror_pairs.py
    uv run python scripts/summarize_mirror_pairs.py --split train --per-pair
    uv run python scripts/summarize_mirror_pairs.py --log --note "filter for delivery v2"
"""

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

import run_log

GAP_COLUMNS = {
    "speech_duration_gap_ms": "speech duration (ms)",
    "speech_rms_gap_db": "speech RMS (dB)",
    "length_gap_ms": "file length (ms)",
    "peak_gap_db": "peak (dB)",
    "noise_gap_db": "background noise (dB)",
}


def gap_statistics(pairs: list[dict[str, str]]) -> dict:
    statistics = {}
    for column in GAP_COLUMNS:
        gaps = np.array([float(pair[column]) for pair in pairs if pair.get(column, "") != ""])
        if len(gaps) == 0:
            continue
        statistics[column] = {
            "mean": round(float(gaps.mean()), 3),
            "mean_absolute": round(float(np.abs(gaps).mean()), 3),
            "std": round(float(gaps.std()), 3),
            "max_absolute": round(float(np.abs(gaps).max()), 3),
            "measurable_pairs": len(gaps),
        }
    return statistics


def print_gap_table(pairs: list[dict[str, str]], title: str) -> None:
    print(f"\n{title}: {len(pairs)} pairs")
    if not pairs:
        return
    print(f"{'gap (clone - bonafide)':24}{'mean':>9}{'mean |gap|':>12}{'std':>9}{'max |gap|':>11}")
    for column, label in GAP_COLUMNS.items():
        gaps = np.array([float(pair[column]) for pair in pairs if pair.get(column, "") != ""])
        if len(gaps) == 0:
            print(f"{label:24}{'not measurable':>41}")
            continue
        print(
            f"{label:24}{gaps.mean():>9.2f}{np.abs(gaps).mean():>12.2f}"
            f"{gaps.std():>9.2f}{np.abs(gaps).max():>11.2f}"
            + (f"   ({len(gaps)} measurable)" if len(gaps) < len(pairs) else "")
        )
    speech_ratios = np.array(
        [float(pair["clone_speech_seconds"]) / float(pair["bonafide_speech_seconds"]) for pair in pairs]
    )
    print(f"{'speech duration ratio':24}{speech_ratios.mean():>9.2f}{'':>12}{speech_ratios.std():>9.2f}")


def main() -> None:
    argument_parser = argparse.ArgumentParser(description="Summarize mirror pair quality and gaps.")
    argument_parser.add_argument("--manifest", type=Path, default=Path("outputs/mirror_pairs_v2/manifest.csv"))
    argument_parser.add_argument("--split", help="only this split")
    argument_parser.add_argument("--per-pair", action="store_true", help="print every pair")
    argument_parser.add_argument("--max-wer", type=float, default=0.1)
    argument_parser.add_argument("--similarity-percentile", type=float, default=5)
    argument_parser.add_argument("--log", action="store_true", help="append thresholds and results to runs.jsonl")
    argument_parser.add_argument("--note", default="", help="why this summary was made, saved with --log")
    arguments = argument_parser.parse_args()

    with arguments.manifest.open(newline="") as manifest_file:
        all_pairs = list(csv.DictReader(manifest_file))
    pairs = [pair for pair in all_pairs if arguments.split in (None, pair["split"])]
    if not pairs:
        print("No pairs.")
        return
    train_pairs = [pair for pair in all_pairs if pair["split"] == "train"]
    if not train_pairs:
        sys.exit("No train pairs in the manifest: the similarity threshold is computed on train.")

    real_similarities = np.array([float(pair["bonafide_reference_similarity"]) for pair in pairs])
    clone_similarities = np.array([float(pair["clone_similarity"]) for pair in pairs])
    train_real_similarities = np.array([float(pair["bonafide_reference_similarity"]) for pair in train_pairs])
    similarity_threshold = float(np.percentile(train_real_similarities, arguments.similarity_percentile))
    for pair in pairs:
        pair["passes_wer"] = str(float(pair["word_error_rate"]) <= arguments.max_wer)
        pair["passes_similarity"] = str(float(pair["clone_similarity"]) >= similarity_threshold)
        pair["accepted"] = str(pair["passes_wer"] == pair["passes_similarity"] == "True")
    accepted_pairs = [pair for pair in pairs if pair["accepted"] == "True"]

    if arguments.per_pair:
        print(
            f"{'utterance_id':14}"
            + "".join(f"{label:>22}" for label in GAP_COLUMNS.values())
            + f"{'WER':>7}{'sim clone':>11}{'sim real':>10}{'accepted':>10}"
        )
        for pair in pairs:
            print(
                f"{pair['utterance_id']:14}"
                + "".join(
                    f"{float(pair[column]):>22.2f}" if pair.get(column, "") != "" else f"{'-':>22}"
                    for column in GAP_COLUMNS
                )
                + f"{float(pair['word_error_rate']):>7.2f}{float(pair['clone_similarity']):>11.3f}"
                f"{float(pair['bonafide_reference_similarity']):>10.3f}{pair['accepted']:>10}"
            )

    word_error_rates = np.array([float(pair["word_error_rate"]) for pair in pairs])
    print(f"\nWord error rate of the clone (Whisper, clone vs bonafide transcription)")
    print(
        f"  mean {word_error_rates.mean():.3f}, median {np.median(word_error_rates):.3f}, "
        f"max {word_error_rates.max():.3f}"
    )
    print(
        f"  exact (WER = 0): {int((word_error_rates == 0).sum())}/{len(pairs)}, "
        f"WER > {arguments.max_wer:g}: {int((word_error_rates > arguments.max_wer).sum())}/{len(pairs)}"
    )

    print(f"\nSpeaker similarity to the bonafide (ECAPA cosine)")
    print(f"  real (reference vs bonafide): mean {real_similarities.mean():.3f}, std {real_similarities.std():.3f}")
    print(f"  clone vs bonafide           : mean {clone_similarities.mean():.3f}, std {clone_similarities.std():.3f}")
    print(
        f"  threshold (p{arguments.similarity_percentile:g} of real, {len(train_pairs)} train pairs): "
        f"{similarity_threshold:.3f}"
    )
    print(f"Quality filter")
    print(f"  WER <= {arguments.max_wer:g}            : {sum(p['passes_wer'] == 'True' for p in pairs)}/{len(pairs)}")
    print(f"  similarity >= threshold : {sum(p['passes_similarity'] == 'True' for p in pairs)}/{len(pairs)}")
    print(f"  accepted                : {len(accepted_pairs)}/{len(pairs)}")

    print_gap_table(pairs, "All pairs")
    print_gap_table(accepted_pairs, "Accepted pairs")

    if arguments.log:
        log_path = arguments.manifest.parent / "runs.jsonl"
        run_log.append_record(
            log_path,
            {
                "kind": "summary",
                "run_id": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
                "note": arguments.note,
                "command": " ".join(sys.argv),
                "code": run_log.code_state([Path(__file__)]),
                "manifest": str(arguments.manifest),
                "manifest_sha256": run_log.file_sha256(arguments.manifest),
                "split": arguments.split,
                "build_run_ids": sorted({pair["run_id"] for pair in pairs}),
                "quality_filter": {
                    "max_word_error_rate": arguments.max_wer,
                    "similarity_percentile": arguments.similarity_percentile,
                    "similarity_threshold": round(similarity_threshold, 4),
                    "similarity_rule": "clone vs bonafide >= percentile of reference vs bonafide (real/real)",
                    "similarity_threshold_source": "train pairs of the manifest, applied to every split",
                    "similarity_threshold_train_pairs": len(train_pairs),
                },
                "results": {
                    "pairs": len(pairs),
                    "passes_word_error_rate": sum(pair["passes_wer"] == "True" for pair in pairs),
                    "passes_similarity": sum(pair["passes_similarity"] == "True" for pair in pairs),
                    "accepted": len(accepted_pairs),
                    "mean_word_error_rate": round(float(word_error_rates.mean()), 4),
                    "mean_clone_similarity": round(float(clone_similarities.mean()), 4),
                    "mean_real_similarity": round(float(real_similarities.mean()), 4),
                    "gaps_all_pairs": gap_statistics(pairs),
                    "gaps_accepted_pairs": gap_statistics(accepted_pairs),
                },
            },
        )
        print(f"\nSummary logged in {log_path}")


if __name__ == "__main__":
    main()
