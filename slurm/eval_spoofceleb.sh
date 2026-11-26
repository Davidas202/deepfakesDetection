#!/bin/bash
#SBATCH --job-name=eval_sc
#SBATCH --partition=batch_gpu
#SBATCH --gres=shard:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=0-06:00:00
#SBATCH --output=logs/%x_%j.out

# Évaluation de SpoofCeleb (partition evaluation, 91 130 extraits, attaques a15 à a23
# jamais vues), puis EER par attaque. Modèles en paires poids:nom.
#
# Usage :
#   sbatch slurm/eval_spoofceleb.sh poids/Best_LA_model_for_DF.pth:tak runs/aug/best.pth:aug runs/aug_vad/best.pth:aug_vad
# Un modèle déjà fait (scores/<nom>_sc_eval.csv) est réutilisé.

set -euo pipefail
cd ~/deepfakesDetection

module --force purge
module load StdEnv/2023 python/3.10.13 arrow/15.0.1
source ~/env_deepfake/bin/activate
export TMPDIR=~/tmp
mkdir -p scores logs

S=external/SSL_Anti-spoofing
D=/project/ens-a26-ift7030-eq02/data
done_csv=()

for pair in "$@"; do
    W=${pair%%:*}; TAG=${pair##*:}
    f=scores/${TAG}_sc_eval.csv
    if [ -s "$f" ]; then
        echo "=== $TAG : $f existe, réutilisé ==="
    else
        echo "=== $TAG / SpoofCeleb evaluation ==="
        python scripts/eval_eer.py --corpus csv --csv $D/spoofceleb/subset_evaluation.csv --audio_root $D \
            --repo $S --weights "$W" --workers ${SLURM_CPUS_PER_TASK:-8} --out "$f"
    fi
    done_csv+=("$f")
done

echo "=== EER par attaque ==="
python scripts/eer_par_attaque.py "${done_csv[@]}" --dev_dir scores --out scores/sc_eval_par_attaque.csv