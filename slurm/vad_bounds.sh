#!/bin/bash
#SBATCH --job-name=vad_bounds
#SBATCH --partition=batch_gpu
#SBATCH --gres=shard:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=0-02:00:00
#SBATCH --output=logs/%x_%j.out

# Bornes de parole (Silero VAD) du train et du dev d'ASVspoof 2019 LA, pour train_aug.py --vad.
# CPU seulement ; la partition GPU est gardée pour rester dans les mêmes files que les autres jobs.
# Usage : sbatch slurm/vad_bounds.sh

set -euo pipefail
cd ~/deepfakesDetection

module --force purge
module load StdEnv/2023 python/3.10.13 arrow/15.0.1
source ~/env_deepfake/bin/activate
export TMPDIR=~/tmp
mkdir -p logs

python scripts/vad_bounds.py --database_path data/LA --out data/vad_asv19.json \
    --workers ${SLURM_CPUS_PER_TASK:-8} "$@"