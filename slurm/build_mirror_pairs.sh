#!/bin/bash
#SBATCH --job-name=build_mirror_pairs
#SBATCH --partition=batch_gpu
#SBATCH --gres=shard:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x_%j.out

# Every v2 pair is generated here, so they all share the same Whisper backend and numerics.
# Arguments are passed to the script; already generated pairs are skipped, so a job cut by
# the time limit is resumed by submitting it again with the same arguments.
#
# Once, on the login node (it has Internet), from ~/deepfakesDetection:
#   mkdir -p logs        Slurm opens the --output file before this script runs, so the job
#                        fails without a message if logs/ is missing
#   uv sync --frozen
#   uv run --frozen python -c "import sys; sys.path.insert(0, 'scripts'); import pathlib, build_mirror_pairs as b; \
#     b.F5TTS(model=b.TTS_MODEL, device='cpu'); b.Transcriber('cpu'); \
#     b.EncoderClassifier.from_hparams(source=b.SPEAKER_MODEL, \
#     savedir=pathlib.Path.home() / '.cache' / 'speechbrain' / 'spkrec-ecapa-voxceleb')"
#                        downloads F5-TTS, Whisper and ECAPA (silero-vad ships with its package)
#
#   test:  sbatch slurm/build_mirror_pairs.sh --splits dev --limit 10 --note "ICE environment test"
#   full:  sbatch slurm/build_mirror_pairs.sh --note "mirror pairs v2"

cd ~/deepfakesDetection
# GPU nodes may have no Internet: no environment sync, models from the local cache only
export HF_HUB_OFFLINE=1
uv run --frozen --offline python scripts/build_mirror_pairs.py "$@"
