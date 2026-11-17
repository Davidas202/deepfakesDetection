#!/bin/bash
#SBATCH --job-name=train_mirror
#SBATCH --partition=batch_gpu
#SBATCH --gres=shard:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x_%j.out

# Fine-tunes Best_LA_model_for_DF.pth (Tak et al.) with scripts/train_mirror.py.
# Arguments are passed to the script, e.g. (from ~/deepfakesDetection, logs/ must exist):
#   test: sbatch --time=0-00:30:00 slurm/train_mirror.sh --corpus data/LA_mirror_test --out runs/test \
#           --num-epochs 1 --log-every 10 --adam-8bit --freeze-feature-extractor --bf16
#   full: sbatch slurm/train_mirror.sh --corpus data/LA_mirror --out runs/mirror \
#           --num-epochs 5 --adam-8bit --freeze-feature-extractor --bf16
# Checkpoints and run.json in --out (about 1.2 GB per epoch).

source ~/activer_deepfake.sh
export PYTHONUNBUFFERED=1
cd ~/deepfakesDetection
python scripts/train_mirror.py "$@"
