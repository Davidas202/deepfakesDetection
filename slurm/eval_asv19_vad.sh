#!/bin/bash
#SBATCH --job-name=eval_asv19_vad
#SBATCH --partition=batch_gpu
#SBATCH --gres=shard:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=0-04:00:00
#SBATCH --output=logs/%x_%j.out

# ASVspoof 2019 LA eval avec les silences de début et de fin retirés (Silero VAD).
# Sert à départager, pour aug_vad (0,40 -> 9,73 % sur l'eval brute) :
#   - l'eval brute le déroute (silences jamais vus à l'entraînement), ou
#   - le 0,15 % de Tak reposait sur le raccourci des silences.
# Les modèles évalués sont donnés en paires poids:nom.
#
# Usage :
#   sbatch slurm/eval_asv19_vad.sh poids/Best_LA_model_for_DF.pth:tak runs/aug/best.pth:aug runs/aug_vad/best.pth:aug_vad

set -euo pipefail
cd ~/deepfakesDetection

module --force purge
module load StdEnv/2023 python/3.10.13 arrow/15.0.1
source ~/env_deepfake/bin/activate
export TMPDIR=~/tmp
mkdir -p scores logs

S=external/SSL_Anti-spoofing
B=data/vad_asv19_eval.json

# 1. Bornes de parole de l'eval (CPU, ~10 min), une seule fois
if [ ! -s "$B" ]; then
    python scripts/vad_bounds.py --database_path data/LA --parts eval --out "$B" \
        --workers ${SLURM_CPUS_PER_TASK:-8}
fi

# 2. Chaque modèle sur l'eval coupée (~45 min par modèle)
for pair in "$@"; do
    W=${pair%%:*}; TAG=${pair##*:}
    f=scores/${TAG}_asv19_vad.csv
    if [ -s "$f" ]; then echo "=== $TAG : $f existe, réutilisé ==="; continue; fi
    echo "=== $TAG / asv19 sans silences ==="
    python scripts/eval_eer.py --corpus asv19 --root data/LA --vad "$B" \
        --repo $S --weights "$W" --workers ${SLURM_CPUS_PER_TASK:-8} --out "$f"
done