# Installation and evaluation of the baseline model

All commands are run from the root of the repository.

## Installation (Linux or WSL2)

Requirements: an up-to-date NVIDIA GPU, [Miniconda](https://docs.conda.io/en/latest/miniconda.html), Git.

```bash
git clone --recursive https://github.com/Davidas202/deepfakesDetection.git
cd deepfakesDetection
conda create -n deepfake python=3.9 -y
conda activate deepfake
bash setup.sh
```

`setup.sh` installs PyTorch, the XLS-R + AASIST code (submodule `external/SSL_Anti-spoofing`)
and the dependencies, then downloads the weights: `xlsr2_300m.pt`, as well as `LA_model.pth` and
`Best_LA_model_for_DF.pth` in `poids/`.
If `gdown` fails (Google Drive limit for large files), download the two `.pth` files
with a browser from the [authors' Drive](https://drive.google.com/drive/folders/1c4ywztEVlYVijfwbGLl9OEa1SNtFKppB)
and place them in `poids/`.
The weights and data are **not** in the repository (see `.gitignore` at the root).

## Data

To be placed in `data/` (not versioned):

| Corpus | Source | Size |
|---|---|---|
| ASVspoof 2019 LA | https://datashare.ed.ac.uk/handle/10283/3336 (`LA.zip`, to be downloaded with a browser) | 7.1 GB |
| In-the-Wild | https://huggingface.co/datasets/mueller91/In-The-Wild | 8.2 GB |
| ML-ITW | https://huggingface.co/datasets/nccm2p2/ML-ITW (downloaded automatically by `eval_eer.py` on the first run) | 3.3 GB |

```bash
mkdir -p data && cd data
unzip -q LA.zip
wget https://huggingface.co/datasets/mueller91/In-The-Wild/resolve/main/release_in_the_wild.zip && unzip -q release_in_the_wild.zip
cd ..
```

## Step 1: evaluate XLS-R + AASIST

Chosen starting point: `Best_LA_model_for_DF.pth`.

```bash
S=external/SSL_Anti-spoofing ; W=poids/Best_LA_model_for_DF.pth
mkdir -p scores

python scripts/eval_eer.py --corpus asv19 --root data/LA --repo $S --weights $W --out scores/asv19.csv
python scripts/eval_eer.py --corpus itw --root data/release_in_the_wild --repo $S --weights $W --out scores/itw.csv
python scripts/eval_eer.py --corpus mlitw --repo $S --weights $W --out scores/mlitw.csv
python scripts/eval_eer.py --corpus mlitw --lang english --repo $S --weights $W --out scores/mlitw_en.csv
for d in 1 2; do python scripts/eval_eer.py --corpus mlitw --lang english --duration $d --repo $S --weights $W; done
```

Without `--duration`, each clip is brought to ~4 s (cut or repeated), as in Li et al. (2026).
Add `--limit 200` for a quick test.

### Expected results (EER / AUC, `Best_LA_model_for_DF.pth`)

| Corpus | Our results | Li et al. (2026), Table 3 |
|---|---|---|
| ASVspoof 2019 LA eval | 0.15% / 99.99 | 0.15% / 99.99 |
| In-the-Wild | 10.48% / 95.54 | 7.25% / 97.30 |
| ML-ITW (full) | 43.59% / 58.37 | 49.40% / 51.37 |
| ML-ITW (English) | 43.30% / 58.40 | not reported |

Validate ASVspoof 2019 first: an EER close to 50% on ML-ITW does not prove that the code works.
All the results (two weight files, 1 s and 2 s durations) and their analysis are in [`1_understanding_mlitw/a_baseline_ice/00_depart_augmentation_spoofceleb.md`](../1_understanding_mlitw/a_baseline_ice/00_depart_augmentation_spoofceleb.md) (in French).
