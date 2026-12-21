#!/bin/bash
#SBATCH --job-name=select_mirror
#SBATCH --partition=batch_gpu
#SBATCH --gres=shard:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=0-03:00:00
#SBATCH --output=logs/%x_%j.out

# EER of every checkpoint of a run on the two dev sets, to choose the epoch:
#   - ASVspoof 2019 LA dev (clean, 24,844 files): must stay near 0 % (no forgetting)
#   - mirror pairs dev (296 pairs, 592 files): the harder set, used to choose
# Never choose on In-the-Wild, ML-ITW or the eval sets: they are the tests.
# Usage (from ~/deepfakesDetection): sbatch slurm/select_mirror.sh runs/mirror
# Optional 2nd and 3rd arguments: the LA root of the dev set and the mirror-pair manifest,
# e.g. the corpus without silences (scripts/remove_silences.py):
#   sbatch slurm/select_mirror.sh runs/mirror_no_silence data/no_silence/LA data/no_silence/mirror_pairs/manifest.csv
# Scores in scores/<run>_epoch<N>_{dev,pairs_dev}.csv; an epoch whose two score files
# already exist is skipped, so a job cut by the time limit is resumed by submitting it again.

set -euo pipefail
cd ~/deepfakesDetection
source ~/activer_deepfake.sh
export PYTHONUNBUFFERED=1

RUN=${1:-runs/mirror}
TAG=$(basename "$RUN")
S=external/SSL_Anti-spoofing
LA_ROOT=${2:-data/LA}
MANIFEST=${3:-outputs/mirror_pairs_v2_longest/manifest.csv}
mkdir -p scores

for W in "$RUN"/epoch_*.pth; do
    N=$(basename "$W" .pth)
    if [ -f scores/${TAG}_${N}_dev.csv ] && [ -f scores/${TAG}_${N}_pairs_dev.csv ]; then
        echo "=== $N : already evaluated (scores/${TAG}_${N}_*.csv), skipped ==="
        continue
    fi
    echo "=== $N : ASVspoof 2019 LA dev ==="
    python scripts/eval_eer.py --corpus protocol \
        --protocol $LA_ROOT/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt \
        --audio_dir $LA_ROOT/ASVspoof2019_LA_dev/flac \
        --repo $S --weights "$W" --batch 16 --workers 8 --out scores/${TAG}_${N}_dev.csv 2>&1 | grep -E "EER|AUC|Extraits"
    echo "=== $N : paires miroir dev ==="
    python scripts/eval_eer.py --corpus mirror --manifest $MANIFEST --split dev \
        --repo $S --weights "$W" --batch 16 --workers 8 --out scores/${TAG}_${N}_pairs_dev.csv 2>&1 | grep -E "EER|AUC|Extraits"
done
