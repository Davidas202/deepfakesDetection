#!/bin/bash
#SBATCH --job-name=vad_sc
#SBATCH --partition=batch_gpu
#SBATCH --gres=shard:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=0-02:00:00
#SBATCH --output=logs/%x_%j.out

# Bornes de parole (Silero VAD) du train et du dev de SpoofCeleb, et tableau des silences
# de début et de fin par classe. CPU seulement.
# Usage : sbatch slurm/vad_spoofceleb.sh

set -euo pipefail
cd ~/deepfakesDetection

module --force purge
module load StdEnv/2023 python/3.10.13 arrow/15.0.1
source ~/env_deepfake/bin/activate
export TMPDIR=~/tmp
mkdir -p logs

D=/project/ens-a26-ift7030-eq02/data
python scripts/vad_bounds.py --csv $D/spoofceleb/subset_train.csv $D/spoofceleb/subset_development.csv \
    --audio_root $D --out $D/spoofceleb/vad_spoofceleb.json --workers ${SLURM_CPUS_PER_TASK:-8}