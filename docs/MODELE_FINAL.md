# Final model, `c8_mlp_temoin` (step 14)

> **This is no longer the best model.** The best one is now `f5eleven` (18.9% on the full ML-ITW against 25.4% for this one). The list of released models, their results and their links are in [MODELES.md](MODELES.md). Everything below (loading, script, embeddings, threshold) also applies to them, since they have the same architecture.

This was the model selected in step 14, and it is the one studied in the analyses of [`2_model/`](../2_model/README.md). It keeps the convolutional front-end and layers 1 to 8 of XLS-R from the detector of Tak et al. (`Best_LA_model_for_DF.pth`, the starting point of the training). AASIST and layers 9 to 24 are replaced by a time average of the layer-8 output, followed by a committee head, that is, 25 small MLPs (one hidden layer of 256 units) placed side by side, whose probabilities are averaged.

It replaces `coupe8_C2` (step 9, linear head). It gains about 4 points on ML-ITW diagnostic and 2 points on In-the-Wild.

## How it was obtained

- Starting point, `c8_mlp_comite`, that is, the network of `coupe8_C2` with the committee head trained on its frozen layer 8.
- Fine-tuning of the whole model (122 M parameters) with the recipe of `coupe8_C2`, that is, ASVspoof 2019 LA train and 2% of SpoofCeleb train (C2 list of step 7), RawBoost algorithm 3, lr 1e-6, 6,376 updates, seed 1234.
- Checkpoint chosen on `selection.csv` (EER 0.36%, third quarter of the training), without looking at the test sets.

## Results (EER in %)

| Model | ML-ITW diagnostic | English | Other languages | In-the-Wild | SpoofCeleb eval | ASVspoof eval |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline model (Tak et al.) | 42.6 | 42.7 | 41.5 | 13.5 | 32.9 | 0.1 |
| `coupe8_C2` (linear head) | 26.1 | 28.0 | 25.4 | 6.9 | 1.0 | 1.0 |
| **`c8_mlp_temoin`** | **21.8** | **20.7** | **22.4** | **5.1** | 1.1 | 0.4 |

ML-ITW diagnostic has 17,050 clips and 110 speakers. The 95% confidence interval of `c8_mlp_temoin` (bootstrap over speakers) goes from 17.0 to 27.4%. The final part of ML-ITW was read only once for this model, in step 26 ([report](../3_generators/c_final_part/etape26_partie_finale.md)), with 28.9% on the final part and 25.4% on the full ML-ITW.

## Files to download

A single weight file, `retenu.pth` (490 MB), [on Google Drive](https://drive.google.com/file/d/1ARAzIxVhuIr_1lDfdePA5Zt-N7Dul-34/view) (public copy of `etape14/runs/c8_mlp_temoin/retenu.pth`) or on Hugging Face under the name [`xlsr-l8-mlp-seed1234.pth`](https://huggingface.co/lab-to-wild-deepfakes/xlsr-l8-detectors/blob/main/xlsr-l8-mlp-seed1234.pth) (private repository for now). It contains all the weights of the model, from the front-end to the head. The model of Tak et al. is not needed.

You also need the repository of Tak et al., which provides the architecture, and the pretrained XLS-R, which their code reads to build the model.

```bash
git clone https://github.com/TakHemlata/SSL_Anti-spoofing.git
git -C SSL_Anti-spoofing checkout 4acaa61dcef5f7610f43aa4d0b29c4559b970cd2
pip install --no-build-isolation --editable SSL_Anti-spoofing/fairseq-a54021305d6b3c4c5959ac9395135f63202db8f1
wget -O SSL_Anti-spoofing/xlsr2_300m.pt https://dl.fbaipublicfiles.com/fairseq/wav2vec/xlsr2_300m.pt
pip install librosa soundfile scikit-learn
```

The environment of our notebooks works as is (Python 3.10, `torch==2.5.1`, `numpy==1.23.5`, `pip<24.1`, `setuptools<70`). The installation cells of the Colab notebooks of steps 7 to 22 install it.

## Scoring audio files (script)

```bash
python analysis/score_audio.py --tak-repo SSL_Anti-spoofing --weights retenu.pth --out scores.csv my_clips/
```

The inputs can be files, folders (searched recursively) or lists (`.txt`, one path per line, or `.csv` with a `path` column). The output CSV has one row per file, with `path`, `duree_s` (duration in seconds), `logit`, `probabilite_vrai` (probability of being real) and `erreur` (error). An unreadable file is reported in `erreur`, and the others are still scored. `--device` selects `cuda`, `mps` or `cpu` (by default, the fastest available), and `--batch` sets the batch size.

The logit is that of the "real voice" class. The higher it is, the more likely the clip is real. For the committee head, `probabilite_vrai` is the mean of the probabilities of the 25 MLPs.

## Loading the model in Python

From the root of this repository.

```python
import sys, torch
sys.path[:0] = ["analysis", "scripts"]
from truncated_model import load_run
import eval_eer, librosa

model = load_run("SSL_Anti-spoofing", "retenu.pth", device="cuda")

waveform, _ = librosa.load("clip.flac", sr=16000)
batch = torch.tensor(eval_eer.pad(waveform), dtype=torch.float32)[None].to("cuda")
with torch.no_grad():
    logit = model(batch)[:, 1]           # "real voice" logit
    probability = torch.sigmoid(logit)
```

The model expects the same input as that of Tak et al., 16 kHz audio brought to 64,600 samples (about 4 s). `eval_eer.pad` keeps the beginning of the clip and repeats it if it is shorter. The rest of a longer clip is not used. All our figures were obtained this way.

## Representation for a meta-classifier

`model.embed` returns the vector of 1,024 numbers received by the head, that is, the layer-8 output averaged over time. The script writes it with `--embeddings embeddings.npz` (keys `path` and `l8`).

```python
with torch.no_grad():
    features = model.embed(batch)        # batch x 1024
    logit = model.head(features)[:, 0]   # same logit as model(batch)[:, 1]
```

Our analyses (steps 20 and 22, diagnostic part of ML-ITW) show that this representation contains much more than what the lab-trained head extracts from it. A head retrained with labels from the target domain goes down to between 11 and 16% EER on ML-ITW, against 21.8% for the model's own head, and 16 to 32 labeled speakers per class are enough to go below 20%. A meta-classifier trained on data close to the target domain therefore has room for improvement. These probes were trained and tested within ML-ITW diagnostic (different speakers), so they are bounds and not detectors.

## Choosing a threshold

The script does not make a decision, it returns a score. The threshold learned on lab data transfers poorly. At the EER threshold on ASVspoof eval (logit 2.48), the model rejects 7.7% of the real voices of ML-ITW diagnostic, but accepts 52.3% of the fakes. Choose the threshold on labeled data close to those you want to process, never on the test set.

## Warnings

- **Do not train or tune on ML-ITW or In-the-Wild.** They are our test sets. The final part of ML-ITW was not used for any choice up to step 26. Steps 29 and 30 were done after it had been read (see [MODELES.md](MODELES.md)).
- **A single run.** Between two seeds of `coupe8_C2`, the difference was 1.4 points on ML-ITW. A similar run (`c8_mlp_f5c2x10`, same settings with additional F5-TTS clones) gives 21.4%, which points in the same direction.
- **Only the first 4 seconds.** The score of a long recording only looks at its beginning.
- **David's augmentations.** Using them instead of RawBoost during this fine-tuning hurt performance on ML-ITW (28.5% against 21.8%). This model uses RawBoost.

## Retraining

Loading and scoring only require `analysis/truncated_model.py`, `analysis/score_audio.py` and `scripts/eval_eer.py`. Retraining goes through `analysis/truncated_model.py train`, which reuses `scripts/train_mirror.py` (options `--extra-list`, `--selection-list`), with the additional options `--start-weights` (network of `coupe8_C2`), `--committee-heads-file` and `--committee-names` (the initial committee head). The exact command is in the notebook [`etape14_augmentation_colab.ipynb`](../2_model/b_truncated_model/etape14_augmentation_colab.ipynb).
