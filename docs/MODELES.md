# Released models

All the models below, except `coupe8_C2` (linear head), have the same architecture as `c8_mlp_temoin` (see [MODELE_FINAL.md](MODELE_FINAL.md)), that is, the front-end and layers 1 to 8 of XLS-R from the detector of Tak et al., followed by a committee head of 25 MLPs. Only the fine-tuning data change. Each `.pth` file (490 MB) contains all the weights and is loaded in the same way, with `load_run` or `analysis/score_audio.py`.

**The best model is `f5eleven`.** The first four models correspond to the rows of the model truncated at layer 8 in Table 3 of the paper, in the same order.

The weights of the five models are on Hugging Face, https://huggingface.co/lab-to-wild-deepfakes/xlsr-l8-detectors. This repository is private for now, and an invitation to the organization is required. In the meantime, all of them except `coupe8_C2` are also in a public Google Drive folder (read access with the link), https://drive.google.com/drive/folders/1sBqj85J5ZVbHTG2ElcLdAxx-znj-odvz

## Results (EER in %, ML-ITW)

| Model | Fine-tuning data | Full | Final part | Diagnostic | Weights |
|---|---|---|---|---|---|
| `coupe8_C2` | C2, linear head instead of the committee head (step 9) | 28.3 | 31.1 | 26.1 | [`xlsr-l8-linear.pth`](https://huggingface.co/lab-to-wild-deepfakes/xlsr-l8-detectors/blob/main/xlsr-l8-linear.pth) |
| `temoin` | C2 only (recipe of `c8_mlp_temoin`) | 24.6 | 27.9 | 21.9 | [temoin_s1235.pth](https://drive.google.com/file/d/1EBxei4MzGzl4SmIvnmCvY1gn6rVzZS_k/view), [`xlsr-l8-mlp.pth`](https://huggingface.co/lab-to-wild-deepfakes/xlsr-l8-detectors/blob/main/xlsr-l8-mlp.pth) |
| `f5` | C2 + F5-TTS clones ×10 (recipe of `c8_mlp_f5c2x10`) | 21.9 | 23.1 | 20.6 | [f5_s1235.pth](https://drive.google.com/file/d/1pIhN1xacjuTwZ5Lg3R9cnKQmWtmoWJIR/view), [`xlsr-l8-mlp-f5.pth`](https://huggingface.co/lab-to-wild-deepfakes/xlsr-l8-detectors/blob/main/xlsr-l8-mlp-f5.pth) |
| **`f5eleven`** (best) | C2 + F5-TTS clones ×10 + ElevenLabs and its real voices in AAC | **18.9** | **21.4** | **16.7** | [f5eleven_s1235_MEILLEUR.pth](https://drive.google.com/file/d/1QxGWKcMUSIWqGi80VXr-JKMsw8q75PZG/view), [`xlsr-l8-mlp-f5-elevenlabs.pth`](https://huggingface.co/lab-to-wild-deepfakes/xlsr-l8-detectors/blob/main/xlsr-l8-mlp-f5-elevenlabs.pth) |
| `c8_mlp_temoin` | C2 only, seed 1234 (step 14) | 25.4 | 28.9 | 21.8 | [c8_mlp_temoin.pth](https://drive.google.com/file/d/1ARAzIxVhuIr_1lDfdePA5Zt-N7Dul-34/view), [`xlsr-l8-mlp-seed1234.pth`](https://huggingface.co/lab-to-wild-deepfakes/xlsr-l8-detectors/blob/main/xlsr-l8-mlp-seed1234.pth) |

- Full ML-ITW = diagnostic + final, 24,529 clips and 180 speakers, the figure comparable to Li et al. The 95% confidence intervals (bootstrap over speakers) are in the reports of [step 26](../3_generators/c_final_part/etape26_partie_finale.md), [step 29](../3_generators/b_commercial/etape29_f5_et_elevenlabs.md) and [step 30](../3_generators/b_commercial/etape30_controles_elevenlabs.md).
- C2 = ASVspoof 2019 LA train and 2% of SpoofCeleb train (C2 list of step 7). All models use the same fine-tuning recipe as `c8_mlp_temoin` (RawBoost algorithm 3), and only the data lists and the seed change.
- The released `f5eleven`, `f5` and `temoin` models are those of seed 1235. Seed 1236 gives almost the same figures (`f5eleven` 19.0% on the full set), and averaging the scores of the two seeds brings nothing. Table 3 of the paper reports the mean of seeds 1235 and 1236 (25.2, 21.7 and 19.0% on the full set), hence the small differences with this table.

## What each model does

- **`coupe8_C2`**. Same network truncated at layer 8, with a simple linear head.
- **`temoin` and `c8_mlp_temoin`**. The committee head of MLPs, lab data only. `c8_mlp_temoin` is the model analyzed in section 4.2 of the paper (probes, Figure 1).
- **`f5`**. Adds F5-TTS clones of real SpoofCeleb voices (mirror pairs), that is, 4,498 clones repeated 10 times in the training list so that they carry enough weight next to C2. Gain of about 3.5 points over `temoin`.
- **`f5eleven`**. Also adds 420 ElevenLabs fakes and the corresponding real voices, all recompressed in AAC at 32 kb/s and oversampled to make up about 15% of the fakes seen in training. Gain of about 6 points over `temoin` and 2.7 points over `f5`. Replacing ElevenLabs with the same number of F5 clones of other voices brings nothing, so the gain comes from the generator and not simply from adding fakes.

## Caveat on `f5eleven`, `f5` and `temoin` (steps 29 and 30)

These models were trained after the final part of ML-ITW had been read in step 26, and were evaluated on the same speakers. No ML-ITW clip was used for training, but the team already knew the results on this part when choosing these variants. Their EER on the final part is therefore less independent than that of `c8_mlp_temoin` and `c8_mlp_f5c2x10`, which were measured only once. The idea of adding ElevenLabs comes from step 27, done on the diagnostic part only, and the gain is also visible on that part.

## Licenses

The F5-TTS clones come from weights under a non-commercial license (CC-BY-NC). Check the licenses of F5-TTS, SpoofCeleb and the checkpoint of Tak et al., as well as the ElevenLabs terms, before any distribution or use outside research.
