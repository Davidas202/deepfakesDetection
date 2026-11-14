#!/bin/bash
#SBATCH --job-name=analyze_mlitw
#SBATCH --partition=batch_gpu
#SBATCH --gres=shard:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=0-03:00:00
#SBATCH --output=logs/%x_%j.out

# Per-clip ML-ITW scores (with platform, language, speaker, duration) for the starting
# checkpoint and one fine-tuned checkpoint, then the error analysis of both.
# Usage (from ~/deepfakesDetection): sbatch slurm/analyze_mlitw.sh runs/mirror/epoch_0.pth mirror [english]
# Third argument: a language to keep (english), empty = full ML-ITW.

set -euo pipefail
cd ~/deepfakesDetection
source ~/activer_deepfake.sh
export PYTHONUNBUFFERED=1

S=external/SSL_Anti-spoofing
BASE=poids/Best_LA_model_for_DF.pth
W=${1:?checkpoint}
TAG=${2:-mirror}
LANG_FILTER=${3:-}
SUFFIX=mlitw${LANG_FILTER:+_$LANG_FILTER}
LANG_ARG=${LANG_FILTER:+--lang $LANG_FILTER}
mkdir -p scores analyses

echo "=== Départ ($SUFFIX) ==="
[ -f scores/base_${SUFFIX}.csv ] || python scripts/eval_eer.py --corpus mlitw $LANG_ARG --repo $S --weights $BASE --out scores/base_${SUFFIX}.csv
echo "=== $TAG ($SUFFIX) ==="
python scripts/eval_eer.py --corpus mlitw $LANG_ARG --repo $S --weights $W --out scores/${TAG}_${SUFFIX}.csv
echo "=== Analyse ==="
python scripts/analyze_errors.py scores/base_${SUFFIX}.csv scores/${TAG}_${SUFFIX}.csv \
    --names depart $TAG --out_dir analyses/${TAG}_${SUFFIX}
