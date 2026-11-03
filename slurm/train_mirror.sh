#!/bin/bash
#SBATCH --job-name=train_mirror
#SBATCH --partition=batch_gpu
#SBATCH --gres=shard:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x_%j.out

# Fine-tunes Best_LA_model_for_DF.pth (Tak et al.) on a corpus built by
# scripts/build_protocol.py: audio from data/LA (with the pair links), protocols from
# <corpus>/protocols/. Arguments are passed to main_SSL_LA.py, e.g.
#   sbatch slurm/train_mirror.sh --corpus data/LA_mirror --batch_size 4 --num_epochs 5 --algo 3 --comment mirror
# --corpus is read here; everything else goes to main_SSL_LA.py.
# Checkpoints: external/SSL_Anti-spoofing/models/<tag>/epoch_N.pth (about 1.2 GB each).
# Submit from ~/deepfakesDetection (logs/ must exist there).
# The authors' checkpoint was saved from nn.DataParallel (keys prefixed with "module."),
# which main_SSL_LA.py cannot load; make the unprefixed copy once, on the login node:
#   python -c "import torch; s = torch.load('poids/Best_LA_model_for_DF.pth', map_location='cpu'); \
#     torch.save({k.removeprefix('module.'): v for k, v in s.items()}, 'poids/Best_LA_model_for_DF_nomodule.pth')"

REPO=~/deepfakesDetection
CORPUS=""
MAIN_ARGUMENTS=()
while [ $# -gt 0 ]; do
  if [ "$1" = "--corpus" ]; then CORPUS="$2"; shift 2; else MAIN_ARGUMENTS+=("$1"); shift; fi
done
if [ -z "$CORPUS" ]; then echo "missing --corpus"; exit 1; fi
CORPUS=$(realpath "$REPO/$CORPUS")

source ~/activer_deepfake.sh
export PYTHONUNBUFFERED=1
# model.py loads xlsr2_300m.pt from the current directory
cd "$REPO/external/SSL_Anti-spoofing"
python main_SSL_LA.py --track LA --loss WCE --lr 0.000001 \
  --database_path "$REPO/data/LA/" --protocols_path "$CORPUS/protocols/" \
  --model_path "$REPO/poids/Best_LA_model_for_DF_nomodule.pth" \
  "${MAIN_ARGUMENTS[@]}"
