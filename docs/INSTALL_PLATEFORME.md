# Installation on the course computing platform (ICE, Université Laval)

These commands replace `setup.sh`, which is meant for a personal computer (WSL2/Linux with conda).


## 0. Connecting

- **Jupyter** (no VPN): https://jupyter.ice.ulaval.ca, then *File → New → Terminal*.

## 1. Access to the private repository (once)

```bash
ssh-keygen -t ed25519 -C "plateforme-ulaval"   # press Enter 3 times, without typing anything
cat ~/.ssh/id_ed25519.pub                      # copy the whole line
```

On GitHub: profile picture → *Settings* → *SSH and GPG keys* → *New SSH key* → paste → *Add SSH key*.

```bash
ssh -T git@github.com    # answer yes; should display "Hi <user>!"
```

## 2. Cloning the repository

```bash
cd ~
git clone --recursive git@github.com:Davidas202/deepfakesDetection.git
cd deepfakesDetection
git checkout <branch>             # e.g. main or david
git submodule update --init       # required, otherwise external/SSL_Anti-spoofing is empty
ls external/SSL_Anti-spoofing     # should show model.py, main_SSL_LA.py, fairseq-a5402.../
```

## 3. Python environment (once)

```bash
module --force purge
module load StdEnv/2023 python/3.10.13 arrow/15.0.1
python -m venv ~/env_deepfake
source ~/env_deepfake/bin/activate
mkdir -p ~/tmp && export TMPDIR=~/tmp          # /tmp is only 4 GB on the nodes

# PyTorch provided by the platform (compiled for the H100)
pip install --no-index torch==2.5.1 torchaudio==2.5.1

# Project libraries
pip install "numpy==1.22.4" cython wheel setuptools
pip install librosa soundfile scikit-learn tqdm gdown "numpy==1.22.4" "datasets==2.21.0"

# fairseq from Tak et al. (2021 version included in the submodule)
cd ~/deepfakesDetection/external/SSL_Anti-spoofing/fairseq-a54021305d6b3c4c5959ac9395135f63202db8f1
pip install --no-build-isolation --editable ./
cd ~/deepfakesDetection
```

Check:

```bash
python -c "import torch, numpy, pyarrow, datasets, fairseq; print('torch', torch.__version__, '| numpy', numpy.__version__, '| pyarrow', pyarrow.__version__, '| datasets', datasets.__version__, '| fairseq OK')"
python -c "import torch; x=torch.randn(512,512,device='cuda'); print(torch.cuda.get_device_name(0), (x@x).sum().item())"
```

Expected: `torch 2.5.1 | numpy 1.22.4 | pyarrow 15.0.1 | datasets 2.21.0 | fairseq OK`, then the GPU name and a number, **without** a "not compatible" warning.

## 4. Activation script (once)

```bash
cat > ~/activer_deepfake.sh <<'EOF'
module --force purge
module load StdEnv/2023 python/3.10.13 arrow/15.0.1
source ~/env_deepfake/bin/activate
export TMPDIR=~/tmp
EOF
```

**In each new session** (Jupyter terminal, SSH or Slurm script):

```bash
source ~/activer_deepfake.sh
```

The order matters: the `arrow` module must be loaded **before** activating the environment.

## 5. Model weights

```bash
cd ~/deepfakesDetection
wget -O external/SSL_Anti-spoofing/xlsr2_300m.pt https://dl.fbaipublicfiles.com/fairseq/wav2vec/xlsr2_300m.pt
mkdir -p poids
gdown --folder https://drive.google.com/drive/folders/1c4ywztEVlYVijfwbGLl9OEa1SNtFKppB -O poids
ls -lh poids external/SSL_Anti-spoofing/xlsr2_300m.pt   # 3 files of about 1.2 GB
```

If `gdown` fails (Google Drive limit), download `LA_model.pth` and `Best_LA_model_for_DF.pth`
with a browser, then upload them to `deepfakesDetection/poids/` with the Jupyter *Upload* button.

Loading test:

```bash
cd ~/deepfakesDetection/external/SSL_Anti-spoofing
python -c "
import torch
from model import Model
m = Model(None, 'cuda')
s = torch.load('$HOME/deepfakesDetection/poids/Best_LA_model_for_DF.pth', map_location='cuda')
s = {k.replace('module.', '', 1): v for k, v in s.items()}
m.load_state_dict(s); m = m.to('cuda').eval()
with torch.no_grad(): print('Output:', m(torch.randn(1, 64600, device='cuda')))
"
cd ~/deepfakesDetection
```

Expected: `Output: tensor([[..., ...]], device='cuda:0')`.

## 6. Data

Until a shared team space is available, in `~/deepfakesDetection/data/` (personal quota: 50 GB).

```bash
mkdir -p ~/deepfakesDetection/data && cd ~/deepfakesDetection/data

# In-the-Wild (8.2 GB)
wget https://huggingface.co/datasets/mueller91/In-The-Wild/resolve/main/release_in_the_wild.zip
unzip -q release_in_the_wild.zip && rm release_in_the_wild.zip

# ASVspoof 2019 LA (7.1 GB): the Edinburgh server is very slow.
# The simplest way is to upload LA.zip with Jupyter, then:
unzip -q LA.zip && rm LA.zip
cd ~/deepfakesDetection
```

ML-ITW is downloaded automatically by `eval_eer.py` on the first run (3.3 GB, in `~/.cache/huggingface`).
**Do this first run in a Jupyter terminal** (e.g. with `--limit 200`), in case the Slurm nodes have no Internet access.

## 7. Running an evaluation with Slurm

File `eval_asv19.sh`:

```bash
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
```

```bash
mkdir -p logs scores
sbatch eval_asv19.sh
sq                         # follow your jobs
cat logs/eval_asv19_*.out  # result; expected: EER ≈ 0.15%
```

To cancel a job: `scancel <JobID>`.

## Platform rules to follow

- **At most 8 GB of GPU memory per job**: use `--batch 8` (or less) for evaluation.
- **1 GPU per job**, in *shards* (1 to 4); start with 2.
- Long computations go through **Slurm** (48 h max), not Jupyter (24 h max sessions, closed after 2 h of inactivity).
- **No backups**: copy your results and trained models back.
- 50 GB per person; more space on request at `sse.aide@ulaval.ca`.