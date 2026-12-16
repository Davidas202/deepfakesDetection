#!/bin/bash
#SBATCH --job-name=eval_mirror
#SBATCH --partition=batch_gpu
#SBATCH --gres=shard:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=0-04:00:00
#SBATCH --output=logs/%x_%j.out

# Test suite of one checkpoint, the same as slurm/eval_aug.sh (branch david) so the
# results go next to his in resultats/papier/00_depart_augmentation_spoofceleb.md, plus the mirror pairs of the eval split.
# Usage (from ~/deepfakesDetection): sbatch slurm/eval_mirror.sh runs/mirror/epoch_0.pth mirror
# Needs data/LA, data/release_in_the_wild and ML-ITW (downloaded by eval_eer.py on first use,
# run it once from a Jupyter terminal in case the GPU nodes have no Internet).

set -euo pipefail
cd ~/deepfakesDetection
source ~/activer_deepfake.sh
export PYTHONUNBUFFERED=1

S=external/SSL_Anti-spoofing
W=${1:?checkpoint}
TAG=${2:-mirror}
MANIFEST=outputs/mirror_pairs_v2_longest/manifest.csv
mkdir -p scores

echo "=== Paires miroir eval ==="
python scripts/eval_eer.py --corpus mirror --manifest $MANIFEST --split eval --repo $S --weights $W --out scores/${TAG}_pairs_eval.csv
echo "=== ASVspoof 2019 LA eval ==="
python scripts/eval_eer.py --corpus asv19 --root data/LA --repo $S --weights $W --out scores/${TAG}_asv19.csv
echo "=== In-the-Wild ==="
python scripts/eval_eer.py --corpus itw --root data/release_in_the_wild --repo $S --weights $W --out scores/${TAG}_itw.csv
echo "=== ML-ITW complet ==="
python scripts/eval_eer.py --corpus mlitw --repo $S --weights $W --out scores/${TAG}_mlitw.csv
echo "=== ML-ITW anglais ==="
python scripts/eval_eer.py --corpus mlitw --lang english --repo $S --weights $W --out scores/${TAG}_mlitw_en.csv
for d in 1 2; do
    echo "=== ML-ITW anglais, ${d} s ==="
    python scripts/eval_eer.py --corpus mlitw --lang english --duration $d --crop center --repo $S --weights $W
done
