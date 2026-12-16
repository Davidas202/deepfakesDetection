#!/bin/bash
#SBATCH --job-name=eval_no_silence
#SBATCH --partition=batch_gpu
#SBATCH --gres=shard:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=0-04:00:00
#SBATCH --output=logs/%x_%j.out

# Test suite of one checkpoint for the silence test: the corpora as they are (with their
# silences, the real-world figure, comparable to earlier results) and the same corpora
# trimmed by scripts/remove_silences.py and copied to data/no_silence/ (same layout as on the Mac).
# Usage (from ~/deepfakesDetection, logs/ must exist):
#   sbatch slurm/eval_no_silence.sh runs/mirror_no_silence/epoch_0.pth mirror_no_silence
#   sbatch slurm/eval_no_silence.sh runs/mirror/epoch_0.pth mirror mlitw mlitw_trimmed
# Corpora after the tag, in order (default: mlitw itw mlitw_trimmed pairs_trimmed):
#   mlitw          ML-ITW as distributed (Hugging Face), all 24,529 clips, language in the scores
#   itw            In-the-Wild as distributed (data/release_in_the_wild)
#   mlitw_trimmed  ML-ITW trimmed (data/no_silence/mlitw, read as In-the-Wild; language in its meta.csv)
#   itw_trimmed    In-the-Wild trimmed (data/no_silence/release_in_the_wild)
#   pairs_trimmed  mirror pairs of the eval split (trimmed clone, trimmed ASVspoof bonafide)
#   asv19_trimmed  ASVspoof 2019 LA eval trimmed (data/no_silence/LA)
# Scores in scores/silence_test/<tag>_<corpus>.csv; a corpus already scored is skipped.

set -euo pipefail
cd ~/deepfakesDetection
source ~/activer_deepfake.sh
export PYTHONUNBUFFERED=1

S=external/SSL_Anti-spoofing
NO_SILENCE=data/no_silence
WEIGHTS=${1:?checkpoint}
TAG=${2:?tag of the model}
shift 2
CORPORA=("$@")
if [ ${#CORPORA[@]} -eq 0 ]; then
    CORPORA=(mlitw itw mlitw_trimmed pairs_trimmed)
fi
mkdir -p scores/silence_test

for CORPUS in "${CORPORA[@]}"; do
    OUT=scores/silence_test/${TAG}_${CORPUS}.csv
    if [ -s "$OUT" ]; then
        echo "=== $CORPUS: $OUT already exists, skipped ==="
        continue
    fi
    echo "=== $CORPUS ==="
    case $CORPUS in
        mlitw)         CORPUS_ARGUMENTS=(--corpus mlitw) ;;
        itw)           CORPUS_ARGUMENTS=(--corpus itw --root data/release_in_the_wild) ;;
        mlitw_trimmed) CORPUS_ARGUMENTS=(--corpus itw --root $NO_SILENCE/mlitw) ;;
        itw_trimmed)   CORPUS_ARGUMENTS=(--corpus itw --root $NO_SILENCE/release_in_the_wild) ;;
        pairs_trimmed) CORPUS_ARGUMENTS=(--corpus mirror --manifest $NO_SILENCE/mirror_pairs/manifest.csv --split eval) ;;
        asv19_trimmed) CORPUS_ARGUMENTS=(--corpus asv19 --root $NO_SILENCE/LA) ;;
        *) echo "unknown corpus: $CORPUS"; exit 1 ;;
    esac
    python scripts/eval_eer.py "${CORPUS_ARGUMENTS[@]}" --repo $S --weights "$WEIGHTS" \
        --batch 16 --workers 8 --out "$OUT"
done
