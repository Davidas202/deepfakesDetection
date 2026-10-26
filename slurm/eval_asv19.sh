#!/bin/bash
#SBATCH --job-name=eval_asv19
#SBATCH --partition=batch_gpu
#SBATCH --gres=shard:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-01:00:00
#SBATCH --output=logs/%x_%j.out

source ~/activer_deepfake.sh
cd ~/deepfakesDetection
python scripts/eval_eer.py --corpus asv19 --root data/LA \
  --repo external/SSL_Anti-spoofing --weights poids/Best_LA_model_for_DF.pth \
  --batch 8 --workers 4 --out scores/asv19.csv