#!/bin/bash
#SBATCH --job-name=eval_scores
#SBATCH --partition=batch_gpu
#SBATCH --gres=shard:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-04:00:00
#SBATCH --output=logs/%x_%j.out

# Scores du dev ASVspoof 2019 (pour fixer le seuil), corpus de test manquants,
# puis taux de vrais rejetés / faux acceptés à seuil fixe.
# Les CSV déjà présents dans scores/ (écrits par eval_aug.sh) sont réutilisés.
#
# Usage :
#   sbatch slurm/eval_scores.sh runs/aug/best.pth aug
#   sbatch slurm/eval_scores.sh runs/noaug/best.pth noaug
#   sbatch slurm/eval_scores.sh chemin/vers/Best_LA_model_for_DF.pth tak
# Un job à la fois, pas pendant un entraînement.

set -euo pipefail
cd ~/deepfakesDetection

module --force purge
module load StdEnv/2023 python/3.10.13 arrow/15.0.1
source ~/env_deepfake/bin/activate
export TMPDIR=~/tmp

S=external/SSL_Anti-spoofing
W=${1:?"chemin des poids (.pth) requis"}
TAG=${2:?"nom du modèle requis (aug, noaug, tak)"}
mkdir -p scores logs

run() {
    local nom=$1; shift
    local f=scores/${TAG}_${nom}.csv
    if [ -s "$f" ]; then
        echo "=== $TAG / $nom : $f existe, réutilisé ==="
        return
    fi
    echo "=== $TAG / $nom ==="
    python scripts/eval_eer.py --repo $S --weights $W --out "$f" "$@"
}

run dev      --corpus protocol \
             --protocol data/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt \
             --audio_dir data/LA/ASVspoof2019_LA_dev/flac
run asv19    --corpus asv19 --root data/LA
run itw      --corpus itw   --root data/release_in_the_wild
run mlitw    --corpus mlitw
run mlitw_en --corpus mlitw --lang english

echo "=== $TAG / taux à seuil fixe ==="
python scripts/seuil_fixe.py --dev scores/${TAG}_dev.csv \
    --test scores/${TAG}_asv19.csv scores/${TAG}_itw.csv \
           scores/${TAG}_mlitw.csv scores/${TAG}_mlitw_en.csv