#!/bin/bash
#SBATCH --job-name=train_aug
#SBATCH --partition=batch_gpu
#SBATCH --gres=shard:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
cd ~/deepfakesDetection

module --force purge
module load StdEnv/2023 python/3.10.13 arrow/15.0.1 ffmpeg/7.1.1
source ~/env_deepfake/bin/activate
export TMPDIR=~/tmp

DATA=data
INIT=poids/Best_LA_model_for_DF.pth
NOISE=$DATA/bruits/musan.npy
RIR=$DATA/bruits/simulated_rirs.npy

python scripts/train_aug.py \
    --database_path $DATA/LA \
    --init_model $INIT \
    --noise_dir $NOISE \
    --rir_dir $RIR \
    --batch_size 4 --accum 4 --amp bf16 \
    --max_dev 5000 \
    --num_workers ${SLURM_CPUS_PER_TASK:-4} \
    --out_dir runs/aug \
    "$@"