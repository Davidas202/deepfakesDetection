#!/bin/bash
#SBATCH --job-name=eval_aug
#SBATCH --partition=batch_gpu
#SBATCH --gres=shard:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-04:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
cd ~/deepfakesDetection

module --force purge
module load StdEnv/2023 python/3.10.13 arrow/15.0.1
source ~/env_deepfake/bin/activate
export TMPDIR=~/tmp

S=external/SSL_Anti-spoofing
W=${1:-runs/aug/best.pth}
TAG=${2:-aug}
mkdir -p scores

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