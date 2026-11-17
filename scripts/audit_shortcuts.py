"""Measure how well simple file-level features separate clones from bonafide in the
mirror pairs, i.e. what a shortcut could reach without learning synthesis traces.

Each file is one example (label 1 = clone), as a detector sees it. Features:
  - speaking rate: words of the bonafide transcription per second of speech
  - speech duration (seconds of speech, from the manifest)
  - file length (seconds)
  - peak (dBFS)
  - RMS of the whole file (dBFS)
  - noise floor: 10th percentile of the RMS of 20 ms frames (dBFS)
File length, peak, RMS and noise floor are measured on the written files, so the
audit works the same on every dataset version.

Models, evaluated by cross-validation grouped by speaker (no speaker in both the
training and the test folds), metric: out-of-fold ROC AUC (0.5 = no shortcut):
  - a logistic regression on each feature alone
  - a logistic regression on all features together (linear combination of weak cues)
  - gradient boosting on all features together (non-linear combination)

With --log, the results are appended to runs.jsonl next to the manifest.

Example:
    uv run python scripts/audit_shortcuts.py --manifest outputs/mirror_pairs/manifest.csv --log --note "v1 baseline"
    uv run python scripts/audit_shortcuts.py --log --note "v2"
"""

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import run_log

NOISE_FRAME_SECONDS = 0.02
NOISE_FLOOR_PERCENTILE = 10
FEATURE_NAMES = {
    "speaking_rate_words_per_second": "speaking rate (words/s)",
    "speech_duration_seconds": "speech duration (s)",
    "file_length_seconds": "file length (s)",
    "peak_dbfs": "peak (dBFS)",
    "rms_dbfs": "RMS (dBFS)",
    "noise_floor_dbfs": "noise floor (dBFS)",
}


def to_decibels(amplitude: float) -> float:
    return float(20 * np.log10(amplitude + 1e-12))


# Features of one written file; speech duration and word count come from the manifest.
def file_features(audio_path: Path, speech_seconds: float, word_count: int) -> dict[str, float]:
    audio, sample_rate = sf.read(audio_path, dtype="float32")
    frame_length = int(NOISE_FRAME_SECONDS * sample_rate)
    frames = audio[: len(audio) // frame_length * frame_length].reshape(-1, frame_length)
    frame_rms = np.sqrt((frames**2).mean(axis=1))
    return {
        "speaking_rate_words_per_second": word_count / speech_seconds,
        "speech_duration_seconds": speech_seconds,
        "file_length_seconds": len(audio) / sample_rate,
        "peak_dbfs": to_decibels(float(np.abs(audio).max())),
        "rms_dbfs": to_decibels(float(np.sqrt((audio**2).mean()))),
        "noise_floor_dbfs": to_decibels(float(np.percentile(frame_rms, NOISE_FLOOR_PERCENTILE))),
    }


# Out-of-fold AUC of a model: each file is scored by a model that never saw its speaker.
def cross_validated_auc(model, features: np.ndarray, labels: np.ndarray, speakers: np.ndarray, folds: int) -> dict:
    out_of_fold_scores = np.zeros(len(labels))
    fold_aucs = []
    for train_indices, test_indices in GroupKFold(n_splits=folds).split(features, labels, speakers):
        model.fit(features[train_indices], labels[train_indices])
        fold_scores = model.predict_proba(features[test_indices])[:, 1]
        out_of_fold_scores[test_indices] = fold_scores
        fold_aucs.append(roc_auc_score(labels[test_indices], fold_scores))
    return {
        "auc": round(float(roc_auc_score(labels, out_of_fold_scores)), 4),
        "fold_auc_std": round(float(np.std(fold_aucs)), 4),
    }


def main() -> None:
    argument_parser = argparse.ArgumentParser(description="Audit the shortcuts that separate clones from bonafide.")
    argument_parser.add_argument("--manifest", type=Path, default=Path("outputs/mirror_pairs_v2/manifest.csv"))
    argument_parser.add_argument("--split", default="train", help="split to audit")
    argument_parser.add_argument("--folds", type=int, default=5, help="cross-validation folds, grouped by speaker")
    argument_parser.add_argument("--seed", type=int, default=7030, help="seed of the gradient boosting")
    argument_parser.add_argument("--log", action="store_true", help="append the results to runs.jsonl")
    argument_parser.add_argument("--note", default="", help="why this audit was made, saved with --log")
    arguments = argument_parser.parse_args()

    with arguments.manifest.open(newline="") as manifest_file:
        pairs = [pair for pair in csv.DictReader(manifest_file) if pair["split"] == arguments.split]
    if not pairs:
        sys.exit(f"No {arguments.split} pairs in {arguments.manifest}.")

    feature_rows, labels, speakers = [], [], []
    for pair in pairs:
        word_count = len(pair["transcription"].split())
        for audio_column, speech_column, label in (
            ("bonafide_path", "bonafide_speech_seconds", 0),
            ("clone_path", "clone_speech_seconds", 1),
        ):
            features = file_features(Path(pair[audio_column]), float(pair[speech_column]), word_count)
            feature_rows.append([features[name] for name in FEATURE_NAMES])
            labels.append(label)
            speakers.append(pair["speaker_id"])
    features = np.array(feature_rows)
    labels = np.array(labels)
    speakers = np.array(speakers)
    folds = min(arguments.folds, len(set(speakers)))

    results: dict[str, dict] = {}
    for feature_index, feature_name in enumerate(FEATURE_NAMES):
        results[feature_name] = cross_validated_auc(
            make_pipeline(StandardScaler(), LogisticRegression()),
            features[:, [feature_index]], labels, speakers, folds,
        )
    results["all_features_logistic_regression"] = cross_validated_auc(
        make_pipeline(StandardScaler(), LogisticRegression()), features, labels, speakers, folds
    )
    results["all_features_gradient_boosting"] = cross_validated_auc(
        HistGradientBoostingClassifier(random_state=arguments.seed), features, labels, speakers, folds
    )

    feature_means = {
        feature_name: {
            "bonafide": round(float(features[labels == 0, feature_index].mean()), 3),
            "clone": round(float(features[labels == 1, feature_index].mean()), 3),
        }
        for feature_index, feature_name in enumerate(FEATURE_NAMES)
    }

    print(
        f"{arguments.manifest} [{arguments.split}]: {len(pairs)} pairs, "
        f"{len(set(speakers))} speakers, {folds} folds grouped by speaker"
    )
    print(f"\n{'model':34}{'AUC':>8}{'fold std':>10}{'bonafide':>11}{'clone':>9}")
    for feature_name, label in FEATURE_NAMES.items():
        print(
            f"{label:34}{results[feature_name]['auc']:>8.3f}{results[feature_name]['fold_auc_std']:>10.3f}"
            f"{feature_means[feature_name]['bonafide']:>11.2f}{feature_means[feature_name]['clone']:>9.2f}"
        )
    for model_name, label in (
        ("all_features_logistic_regression", "all, logistic regression"),
        ("all_features_gradient_boosting", "all, gradient boosting"),
    ):
        print(f"{label:34}{results[model_name]['auc']:>8.3f}{results[model_name]['fold_auc_std']:>10.3f}")

    if arguments.log:
        log_path = arguments.manifest.parent / "runs.jsonl"
        run_log.append_record(
            log_path,
            {
                "kind": "shortcut_audit",
                "run_id": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
                "note": arguments.note,
                "command": " ".join(sys.argv),
                "code": run_log.code_state([Path(__file__), Path(run_log.__file__)]),
                "manifest": str(arguments.manifest),
                "manifest_sha256": run_log.file_sha256(arguments.manifest),
                "split": arguments.split,
                "build_run_ids": sorted({pair["run_id"] for pair in pairs}),
                "pairs": len(pairs),
                "speakers": len(set(speakers)),
                "cross_validation": f"GroupKFold by speaker, {folds} folds, out-of-fold ROC AUC",
                "noise_floor": f"p{NOISE_FLOOR_PERCENTILE} of {NOISE_FRAME_SECONDS * 1000:.0f} ms frame RMS",
                "gradient_boosting_seed": arguments.seed,
                "feature_means": feature_means,
                "results": results,
            },
        )
        print(f"\nAudit logged in {log_path}")


if __name__ == "__main__":
    main()
