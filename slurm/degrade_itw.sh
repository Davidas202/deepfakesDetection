#!/bin/bash
#SBATCH --job-name=degrade_itw
#SBATCH --partition=batch_gpu
#SBATCH --gres=shard:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-06:00:00
#SBATCH --output=logs/%x_%j.out

# Piste B : dégradation contrôlée d'In-the-Wild.
#
# Usage :
#   sbatch slurm/degrade_itw.sh poids/Best_LA_model_for_DF.pth tak
#   sbatch slurm/degrade_itw.sh runs/aug/best.pth aug
#   sbatch slurm/degrade_itw.sh runs/aug/best.pth aug --conditions ref vad   # quelques conditions
#   sbatch slurm/degrade_itw.sh poids/Best_LA_model_for_DF.pth tak --subset 0  # tout In-the-Wild
# Le dev (scores/<tag>_dev.csv) doit exister : il vient de eval_scores.sh.

set -euo pipefail
cd ~/deepfakesDetection

module --force purge
module load StdEnv/2023 python/3.10.13 arrow/15.0.1 ffmpeg/7.1.1
source ~/env_deepfake/bin/activate
export TMPDIR=~/tmp

W=${1:?"chemin des poids (.pth) requis"}
TAG=${2:?"nom du modèle requis (tak, aug, noaug)"}
shift 2
mkdir -p logs scores/piste_b

python scripts/degrade_itw.py \
    --root data/release_in_the_wild \
    --repo external/SSL_Anti-spoofing \
    --weights "$W" --tag "$TAG" \
    --dev scores/${TAG}_dev.csv \
    --workers ${SLURM_CPUS_PER_TASK:-4} \
    "$@"