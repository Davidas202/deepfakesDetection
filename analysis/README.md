# Diagnosis of XLS-R + AASIST on ML-ITW

Analysis scripts, without training the network, to understand why XLS-R + AASIST
(`Best_LA_model_for_DF.pth`, Tak et al., 2022) goes from 0.15% EER on ASVspoof 2019 LA
to about 43% on ML-ITW. Detailed results (in French): [`1_understanding_mlitw/a_baseline_ice/01_diagnostic_mlitw.md`](../1_understanding_mlitw/a_baseline_ice/01_diagnostic_mlitw.md).

Model loading, preprocessing (16 kHz, 64,600 samples, repeated if shorter)
and the score (`out[:, 1]`, high = genuine) are imported from `scripts/eval_eer.py`.

## Only splitting ML-ITW (diagnostic / final)

Neither the model nor the fairseq environment is needed: `datasets` and `pandas` are enough, and the project's
`.venv` already has them (`uv sync`). The split by speaker is versioned in
[`splits/mlitw_speaker_split.csv`](../splits/mlitw_speaker_split.csv) (110 speakers in the
diagnostic part, 70 in the final part, seed 7030). Columns: `speaker`, `majority_language`, `clip_count`,
`bona_fide_count`, `spoof_count`, `part` (`diagnostic` or `final`).

```bash
uv sync    # or, in another environment: pip install pandas datasets
.venv/bin/python analysis/split_mlitw.py --save-to outputs/mlitw
```

Both parts are written to `outputs/mlitw/diagnostic/` and `outputs/mlitw/final/`. For a single
part, use `--part diagnostic` or `--part final`, and `--save-to` is then the folder of that part
(e.g. `--part final --save-to outputs/mlitw_final`). `--limit 5` does a trial without saving anything.

On the first run, ML-ITW (`nccm2p2/ML-ITW`, 3.3 GB) is downloaded to the Hugging Face cache.
Each part is then saved as `.arrow` files of about 500 MB (5 for diagnostic, 2.1 GB;
2 for final, 1 GB). A part that is already saved is read back and never overwritten.

Expected counts: 17,050 clips in diagnostic (13,287 real, 3,763 fake), 7,479 in final
(4,881 real, 2,598 fake). Any other number displays a warning (different version of ML-ITW).

Then, in the code:

```python
from datasets import load_from_disk
mlitw_diagnostic = load_from_disk("outputs/mlitw/diagnostic")
```

Without `--save-to`, a part can also be filtered directly, on each run:

```python
import sys
sys.path.insert(0, "analysis")
from split_mlitw import DEFAULT_SPLIT_FILE, load_mlitw_part
mlitw_diagnostic = load_mlitw_part(DEFAULT_SPLIT_FILE, "diagnostic")
```

**The final part is reserved for the final test**: no analysis, and no choice of model or threshold on it.

## Installation

The 2021 fairseq provided with SSL_Anti-spoofing requires Python 3.10 and numpy < 1.24, which are incompatible
with the project's `.venv` (Python 3.11, F5-TTS). A separate environment is therefore needed.
Everything below goes into `outputs/analyse_diagnostic/`, ignored by git.

### On ICE

The environment of [`docs/INSTALL_PLATEFORME.md`](../docs/INSTALL_PLATEFORME.md) already has fairseq, torch and the checkpoint.
Only the following is missing:

```bash
source ~/activer_deepfake.sh
pip install pandas pyarrow matplotlib
```

Then pass to each script that loads the model (`check_setup`, `score`, `extract_embeddings`):
`--ssl-repo external/SSL_Anti-spoofing --weights poids/Best_LA_model_for_DF.pth --workers 4`.
These scripts were only tested on Mac (MPS), so start with a trial using `--limit 50`.

### On an Apple Silicon Mac (tested on M2 Pro, 16 GB)

From the root of the repository, with [uv](https://docs.astral.sh/uv/):

```bash
D=outputs/analyse_diagnostic
mkdir -p $D/external $D/poids

# Code of Tak et al., at the same commit as the submodule of the david branch
git clone https://github.com/TakHemlata/SSL_Anti-spoofing.git $D/external/SSL_Anti-spoofing
git -C $D/external/SSL_Anti-spoofing checkout 4acaa61dcef5f7610f43aa4d0b29c4559b970cd2

# Python 3.10 environment (same configuration as on ICE)
uv venv --no-project --python 3.10 $D/env
VIRTUAL_ENV=$PWD/$D/env uv pip install "pip<24.1" "numpy==1.23.5" cython wheel "setuptools<70" \
    "torch==2.5.1" "torchaudio==2.5.1"

# 2021 fairseq; the flag works around the recent Xcode clang rejecting the torch 2.5.1 headers
cd $D/external/SSL_Anti-spoofing/fairseq-a54021305d6b3c4c5959ac9395135f63202db8f1
CFLAGS="-Wno-invalid-specialization" CXXFLAGS="-Wno-invalid-specialization" \
    ../../../env/bin/python -m pip install --no-build-isolation --editable ./
cd -

# Analysis libraries
VIRTUAL_ENV=$PWD/$D/env uv pip install "numpy==1.23.5" "pandas<2.3" pyarrow "scikit-learn<1.7" \
    "librosa==0.10.2.post1" "matplotlib<3.10" soundfile tqdm "datasets==2.21.0" gdown

# Weights: XLS-R 300M without fine-tuning (3.8 GB, required by model.py) and checkpoint (1.3 GB)
curl -L -o $D/external/SSL_Anti-spoofing/xlsr2_300m.pt https://dl.fbaipublicfiles.com/fairseq/wav2vec/xlsr2_300m.pt
$D/env/bin/gdown --no-cookies 1JHBClArVdM-Cr1b8In1iakTV_TvC3HvG -O $D/poids/Best_LA_model_for_DF.pth
```

### Data

| Corpus | Where | How |
|---|---|---|
| ASVspoof 2019 LA | `data/LA` | `unzip data/LA.zip -d data/` (`LA.zip` from Edinburgh DataShare, 7.6 GB) |
| In-the-Wild | `data/release_in_the_wild` | `release_in_the_wild.zip` from Hugging Face `mueller91/In-The-Wild` (8.2 GB), to be unzipped in `data/` |
| ML-ITW | Hugging Face cache | downloaded on first use (`nccm2p2/ML-ITW`, 3.3 GB) |

## Running

All scripts are run from the root of the repository, with the interpreter of the environment:

```bash
P=outputs/analyse_diagnostic/env/bin/python
```

Order, with the duration measured on M2 Pro (MPS, 21 clips/s):

| Step | Command | Duration |
|---|---|---|
| 0. Sanity check (EER ≈ 0.15 to 0.3% expected) | `$P analysis/check_setup.py` | 2 min |
| A1. Manifest and split | `$P analysis/build_manifest.py --itw-root data/release_in_the_wild` | 1 min |
| A2. Model scores | `$P analysis/score.py` | 1 h 40 |
| A3. EER by corpus, language, platform, duration | `$P analysis/eer_breakdown.py` | 1 min |
| A4. Acoustic measures (without the model) | `$P analysis/acoustic_inventory.py` | 1 min |
| C1. Embeddings | `$P analysis/extract_embeddings.py --model finetune` then `--model pretrained` | 2 × 20 min |
| C2. PCA and t-SNE | `$P analysis/pca_tsne.py --model finetune` (then `pretrained`) | 2 min |
| C3. Linear probes | `$P analysis/probes.py --model finetune` (then `pretrained`) | 10 min |
| C4. Error clusters | `$P analysis/cluster_errors.py --model finetune` (then `pretrained`) | < 1 min |
| Summary | `$P analysis/make_summary.py` | < 1 s |

Each script describes its options with `--help`. All the common options:

- `--limit 50`: quick trial, 50 clips per group, outputs in `outputs/analyse_diagnostic/essai_limit50/`.
  Run the whole chain this way before the real runs.
- `--out`: output folder (default `outputs/analyse_diagnostic`).
- `--seed`: seed (default 7030).
- Per-clip computations (scores, measures, embeddings) are cached in `outputs/analyse_diagnostic/cache/`.
  An interrupted script resumes where it stopped, and a `--limit` trial already fills this cache.

On Mac, keep `--workers 0` (default): with loading processes, the throughput drops from 21 to 9 clips/s.
On a CUDA GPU, `--workers 4` is preferable.

The ML-ITW split is written only once to `outputs/analyse_diagnostic/decoupage_mlitw_locuteurs.csv`,
then reused. `splits/mlitw_speaker_split.csv` contains the same split with English column
names: `build_manifest.py` does not read it, and it must not be copied as is in place of its own file.

## Outputs

In `outputs/analyse_diagnostic/`: `resume.md` (figures, 95% intervals by bootstrap over speakers,
counts, cells with fewer than 100 clips per class flagged), then one folder per analysis with the tables
in CSV and the figures in PNG (`A3_eer/`, `A4_acoustique/`, `C2_pca_tsne/`, `C3_sondes/`, `C4_groupes/`).

## Other steps

The scripts of steps 2 to 30 are linked to their notebooks and reports in the [main README](../README.md#from-the-paper-to-the-code) and in the README of each section folder (`1_understanding_mlitw/`, `2_model/`, `3_generators/`).

## Step 19, tests on the final model

Final model: `c8_mlp_temoin` (step 14), network of Tak et al. truncated after layer 8 of XLS-R, committee head of MLPs.
Nothing in this step changes the final model. Blocks A and B only read the diagnostic part of ML-ITW; the final
part is only read in block D, once. The scripts run on Colab (notebooks `etape19_AB_colab.ipynb` and
`etape19_D_colab.ipynb`), with outputs in `MyDrive/deepfakesDetection/etape19/{A,B,D}/`.

Common rules: same input as `scripts/eval_eer.py`; 95% CI by bootstrap over speakers (1000 draws, seed
7030), same draws for all the models of a table, hence paired differences (`finetune_eval.eer_draws`); reference training
noise of 1.4 points (difference between the two seeds of coupe8_C2).

| Block | Script | What it measures | Rule set before the results |
|---|---|---|---|
| A, interventions | `analysis/etape19_interventions.py` | Conditions of step 5 (`interventions.py`, same code), same clips from ASVspoof eval, In-the-Wild and ML-ITW; SpoofCeleb eval (list of step 7) instead of SpoofCeleb train, whose clips are all in the C2 list. Δ EER, mean score shift (raw and divided by the standard deviation of the ref scores), errors at the model's threshold. Scores of step 5 reused with `--reuse-scores`. | On ML-ITW, a model reacts to an intervention if \|Δ\| > 1.4 points and the CI of Δ does not touch 0. Δ(model) − Δ(baseline) reported without a verdict. |
| B, language | `analysis/etape19_langue.py extract`, then `probes` | Linear probes (recipe of `probes.py`) on the averaged layer 8 of the network of Tak et al. (cache of step 16) and of c8_mlp_temoin: English → English and others → others (5 folds grouped by speaker), English → others and others → English. All the probes of a scope are trained on the same number of real and fake clips (the smallest training set), 5 draws written to `tirages.parquet`. Secondary analysis on the platforms where both groups have at least 3 speakers. | The transfer gap (crossed EER − same-language EER, same tested group) counts if it exceeds the difference between draws and if its CI does not touch 0. No model choice depends on it. |
| D, final part | `analysis/finetune_eval.py score` then `analysis/etape15_finale.py` | EER on the final part alone (7,479 clips, 70 speakers) and on the full ML-ITW (24,529 clips, 180 speakers), overall, English and other languages, paired differences against the baseline and against C2. | List of models confirmed before the reading; report written only once. |

Quick local trials (outputs in an `essai_limit<n>` folder):

```bash
P=outputs/analyse_diagnostic/env/bin/python
$P analysis/etape19_interventions.py --out <folder> --limit 3 --n-boot 20 --clips <intervention.parquet> \
    --pack outputs/analyse_corpus/paquet_audio --manifest outputs/analyse_corpus/manifest.parquet \
    --ssl-repo <SSL_Anti-spoofing> --weights <Best_LA_model_for_DF.pth> \
    --model Best_LA_model_for_DF=<Best_LA_model_for_DF.pth> --truncated-model <name>=<retenu.pth>
$P analysis/etape19_langue.py extract --out <folder> --limit 3 --clips <extraits.parquet> \
    --ssl-repo <SSL_Anti-spoofing> --weights <Best_LA_model_for_DF.pth> --truncated-model <name>=<retenu.pth>
$P analysis/etape19_langue.py probes --out <folder> --limit 6 --n-boot 20 --clips <extraits.parquet> \
    --platforms <mlitw_plateformes.csv> --representation tak=<plongements/diagnostic> --jobs 8
```

Reports: `resume/190_interventions.md` (A), `resume/191_langue.md` (B), `resume/150_finale.md` (D). Blocks A and B were run, not block D.
