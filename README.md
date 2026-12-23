# Audio Deepfake Detection in Real-World Conditions

IFT-7030 course project (Université Laval, fall 2026). David Dionne-Pelletier, Alexandre Laflamme and Victor Fourel.

The XLS-R + AASIST detector of Tak et al. (2022) reaches 0.15% EER on ASVspoof 2019, a studio corpus, but 43.6% on ML-ITW, which is collected from social media. This repository contains the code, notebooks and reports that look for the causes of this gap and for ways to reduce it.

This README and the guides in `docs/` are in English. The section READMEs are too, but the reports and notebooks are in French.

## Key findings

- **The audio conditions we tested explain only a small part of the gap.** Silence, codecs and loudness are not enough to account for the failure on ML-ITW.
- **The choice of generators seems to matter more than the amount of data.** 0.25% of SpoofCeleb already gives 89% of the gain obtained with 2%, and F5-TTS and ElevenLabs do better together than either one alone.
- **A model with about a third of the parameters remains comparable to the full one.** XLS-R truncated at layer 8 with an MLP head, trained with SpoofCeleb, F5-TTS and ElevenLabs, lowers the EER on ML-ITW from 43.6% to 19.0%.
- **Pause, breathing and transcription cues bring diminishing gains as the detector improves.** In the meta-classifier, they lower the EER from 50.4% to 35.0% on the LA model of Tak et al., but only from 18.9% to 18.8% on our best model.
- **Sliding windows and an in-domain probe help our best model the most.** Sliding windows lower the EER on clips longer than 6 s from 21.8% to 19.1%, and a linear probe trained on ML-ITW lowers it on the final part from 21.5% to 14.8%.

## Reproducing the results

1. Install the environment and download the data with [`docs/INSTALLATION.md`](docs/INSTALLATION.md).
2. Reproduce the baseline (43.6% EER on ML-ITW):

   ```bash
   python scripts/eval_eer.py --corpus mlitw --repo external/SSL_Anti-spoofing --weights poids/Best_LA_model_for_DF.pth --out scores/mlitw.csv
   ```

3. Download our best model, `f5eleven`, from [`docs/MODELES.md`](docs/MODELES.md), then score your own files as explained in [`docs/MODELE_FINAL.md`](docs/MODELE_FINAL.md).
4. For any other result, use the table [From the paper to the code](#from-the-paper-to-the-code).

## Where to start

1. Experiments are grouped by question, in the order of the paper. Each folder has a README that gives, for each experiment, the question, the short answer, the report and the notebook.

   | Folder | Paper section | Question |
   |---|---|---|
   | [`1_understanding_mlitw/`](1_understanding_mlitw/README.md) | 4.1 | Why is ML-ITW so difficult? (starting point, corpora, SpoofCeleb data) |
   | [`2_model/`](2_model/README.md) | 4.2 | What does the model already know, and which part of the network should be kept? |
   | [`3_generators/`](3_generators/README.md) | 4.3, Table 3 | Which generators should be added to the training data? |
   | [`4_meta_classifier/`](4_meta_classifier/README.md) | 4.4 (meta-classifier) | Combining several experts (`E1`, pauses, Whisper), sliding windows and probes |
   | [`appendix/`](appendix/README.md) | | Notebooks that were written but never run |

2. The table [From the paper to the code](#from-the-paper-to-the-code) links each result in the paper to its report and code.
3. The model weights are on [Hugging Face](https://huggingface.co/lab-to-wild-deepfakes/xlsr-l8-detectors). [`docs/MODELES.md`](docs/MODELES.md) describes each model, and [`docs/MODELE_FINAL.md`](docs/MODELE_FINAL.md) explains how to load them and score your own audio files.

## Main results

Table 3 of the paper, EER in % on ML-ITW (lower is better). The full ML-ITW has 24,529 clips and 180 speakers, and the final part has 7,479 clips and 70 held-out speakers.

| Model | Change | Full | Final |
|---|---|---|---|
| **Full XLS-R + AASIST** | | | |
| Baseline (Tak et al.) | — | 43.6 | — |
| SpoofCeleb 1% (`C1`) | data | 38.2 | 39.2 |
| SpoofCeleb 2% + augmentation, silence trimmed | data | 29.9 | 27.7 |
| **XLS-R truncated at layer 8, SpoofCeleb 2%** | | | |
| Linear head (`coupe8_C2`) | model | 28.3 | 31.1 |
| MLP head † (`temoin`) | model | 25.2 | 28.1 |
| MLP head + F5-TTS † (`f5`) | data | 21.7 | 22.6 |
| **MLP head + F5-TTS + ElevenLabs † (`f5eleven`)** | data | **19.0** | **21.2** |

† Mean of two seeds. The models with F5-TTS and ElevenLabs were evaluated after a first reading of the final part, so these results are exploratory. In a first training run done before that reading, F5-TTS already lowered the EER on the final part from 28.9 to 22.7 ([step 26](3_generators/c_final_part/etape26_partie_finale.md)).

## From the paper to the code

| Section | Result | Report | Code and notebook |
|---|---|---|---|
| 3 | EER of the baseline model (43.6% and 50.4%) | [`00`](1_understanding_mlitw/a_baseline_ice/00_depart_augmentation_spoofceleb.md) | `scripts/eval_eer.py`, `slurm/eval_scores.sh` |
| 3 | Mean silence per corpus (0.92 s and 0.60 s) | [`03`](1_understanding_mlitw/a_baseline_ice/03_silences_par_corpus.md) | `analysis/silences_corpus.py` |
| 4.1 | 97.8% of real voices rejected | [`01`](1_understanding_mlitw/a_baseline_ice/01_diagnostic_mlitw.md) | `analysis/score.py`, `analysis/eer_breakdown.py` |
| 4.1 | Silences measured by VAD (1.07 s) and retraining without silences | [`00`, track D](1_understanding_mlitw/a_baseline_ice/00_depart_augmentation_spoofceleb.md) | `scripts/vad_bounds.py`, `scripts/train_aug.py`, `slurm/vad_bounds.sh`, `slurm/train_aug.sh` |
| 4.1 | Codec, bandwidth, noise and loudness | [`step 5`](1_understanding_mlitw/b_corpora/etape05_interventions.md) | `analysis/interventions.py`, notebook `etape02-05_analyse_corpus_colab` |
| 4.1 | Augmentation and SpoofCeleb (29.9%) | [`00`, step 3](1_understanding_mlitw/a_baseline_ice/00_depart_augmentation_spoofceleb.md) | `scripts/augment.py`, `scripts/train_aug.py`, `scripts/spoofceleb_select.py`, `slurm/train_aug.sh` |
| 4.1 | F5-TTS mirror pairs on ASVspoof | [`02`](1_understanding_mlitw/a_baseline_ice/02_paires_miroir_asvspoof.md) | `scripts/build_mirror_pairs.py`, `scripts/train_mirror.py`, `slurm/train_mirror.sh` |
| 4.1 | **Table 2**, dose, composition and speakers | [`step 7`](1_understanding_mlitw/c_spoofceleb_data/etape07_finetuning.md), [`composition`](1_understanding_mlitw/c_spoofceleb_data/etape07_composition_des_runs.md) | `scripts/build_spoofceleb_protocol.py`, `scripts/train_mirror.py`, `analysis/finetune_eval.py`, notebooks `etape07_colab`, `etape07_suite_colab` |
| 4.1 | Final part, 46.9% against 39.2% | [`step 7, final part`](1_understanding_mlitw/c_spoofceleb_data/etape07_partie_finale.md) | `analysis/finetune_eval.py` |
| 4.1 | Errors by language, 123 fakes of one speaker, threshold transfer | [`04`](1_understanding_mlitw/a_baseline_ice/04_erreurs_par_langue.md) | `analysis/erreurs_par_langue.py`, `slurm/eval_scores.sh` |
| 4.1 | Effect of language | [`step 19`](2_model/c_final_model_on_mlitw/etape19_langue.md) | `analysis/etape19_langue.py`, notebook `etape19_AB_colab` |
| 4.2 | Probe trained on ML-ITW (about 15%) | [`step 20`](2_model/c_final_model_on_mlitw/etape20_sondes_mlitw.md) | `analysis/etape20_adaptation.py`, notebook `etape20_adaptation_colab` |
| 4.2 | EER by number of speakers k (12 to 13%) | [`step 22`](2_model/c_final_model_on_mlitw/etape22_sondes_mlitw_non_lineaires.md) | `analysis/etape22_fewshot_mlp.py`, notebook `etape22_fewshot_mlp_colab` |
| 4.2 | **Figure 1**, EER per layer | [`16`](2_model/a_layer_probes/etape16_couches_8_10_12.md), [`16b`](2_model/a_layer_probes/etape16b_couches_2_4_6.md), [`16c`](2_model/a_layer_probes/etape16c_couches_16_20_24.md), [`16d`](2_model/a_layer_probes/etape16d_couches_14_18_22.md) (without ML-ITW), [`29b`](2_model/a_layer_probes/etape29b_couches_dans_mlitw.md) (within ML-ITW) | `analysis/etape16_couches.py`, `analysis/etape29_couches_domaine.py`, notebooks `etape16_couches_colab`, `etape17_profondeur_aasist_colab`, `etape29b_couches_domaine_colab` |
| 4.2 | Truncation at layer 8 and removal of AASIST | [`step 7`](1_understanding_mlitw/c_spoofceleb_data/etape07_finetuning.md), [`step 17`](2_model/a_layer_probes/etape17_profondeur_ou_aasist.md) | `analysis/truncated_model.py`, `analysis/etape17_profondeur.py` |
| 4.2 | MLP head, `c8_mlp_temoin` (21.8% on the diagnostic part) | [`step 14`](2_model/b_truncated_model/etape14_modele_final_et_augmentation.md) | `analysis/truncated_model.py`, `analysis/augmentation_finetune.py`, notebook `etape14_augmentation_colab` |
| 4.3 | F5-TTS clones of SpoofCeleb | [`step 10`](3_generators/a_f5/etape10_clones_f5_spoofceleb.md), [`step 14c`](3_generators/a_f5/etape14c_clones_f5_forte_dose.md) | `scripts/build_spoofceleb_clones.py`, `analysis/linear_head.py` |
| 4.3 | **Table 3**, final part | [`step 26`](3_generators/c_final_part/etape26_partie_finale.md) | `analysis/etape15_finale.py`, notebook `etape26_finale_colab` |
| 4.3 | **Table 3**, F5-TTS and ElevenLabs | [`step 29`](3_generators/b_commercial/etape29_f5_et_elevenlabs.md), [`step 30`](3_generators/b_commercial/etape30_controles_elevenlabs.md) | `analysis/etape29_f5_eleven.py`, `analysis/etape30_controles.py`, notebooks `etape29_f5_elevenlabs_colab`, `etape30_controles_colab` |
| 4.4 | Meta-classifier, pauses, Whisper, sliding windows and layer-8 probes | [`4_meta_classifier/README`](4_meta_classifier/README.md) | `4_meta_classifier/scripts/` |

## Repository layout

```
1_understanding_mlitw/   section 4.1, notebooks, reports and figures
2_model/                 section 4.2
3_generators/            section 4.3 and Table 3
4_meta_classifier/       section 4.4, reproduction scripts, results and figures
appendix/                notebooks that were never run
analysis/                analysis and evaluation code (probes, interventions, truncated model, step reports)
scripts/                 data preparation, clone generation, training, evaluation
slurm/                   jobs run on ICE, the course computing platform
docs/                    installation, released models and model guide
splits/                  ML-ITW split by speaker, diagnostic and final parts
external/                code of Tak et al. (submodule, unmodified)
```

The scripts stay flat in `analysis/` and `scripts/` because they import each other and the notebooks call them by path.

The notebooks keep their outputs. They read from and write to the team's Google Drive space (`MyDrive/deepfakesDetection/`), so they can be read as they are but cannot be rerun without the data. In each notebook, the file `etapeN_code.zip` corresponds to the `analysis/` and `scripts/` folders of this repository at that time. The notebooks of steps 27 to 30 write their own script in a cell, which is also copied into `analysis/` and `scripts/`.

The weights, audio, embeddings and per-clip scores are not in the repository, because of their size and the licenses of the corpora. The weights of the released models are described in [`docs/MODELES.md`](docs/MODELES.md).

## Vocabulary

| Term | Meaning |
|---|---|
| ML-ITW diagnostic, final, full | the 110 speakers used for the analyses, the 70 held-out speakers, and both together |
| `T` | baseline retrained on ASVspoof only |
| `C0_25`, `C1`, `C2` | ASVspoof plus 0.25%, 1% or 2% of SpoofCeleb |
| `V`, `F` | `C1` with only its real clips, or only its fake clips |
| `G1`, `G1b`, `G3mix` | `C1` limited to 3 generators, namely GradTTS, MatchaTTS, or one from each of 3 families |
| `L20` | same dose as `C0_25`, with 20 speakers instead of 589 |
| `coupe8_C2` | `C2` data, network truncated after layer 8, linear head |
| `c8_mlp_temoin` | layers 1 to 8 and a committee of 25 MLPs, `C2` data, step 14 |
| `c8_mlp_f5c2x10` | same recipe, with 4,498 F5-TTS clones repeated 10 times |
| `temoin`, `f5`, `f5eleven` | the same recipes rerun in steps 29 and 30 with seeds 1235 and 1236, where `f5eleven` adds ElevenLabs |
| `eleven`, `f5voix` | controls of step 30, ElevenLabs without F5, and F5 with other voices instead of ElevenLabs |
| seed, suffix `_s2`, `_s1235` | same run with different training randomness (clip order, RawBoost transformations) |
| `sc_aug`, `aug_vad` | models of the 00 series, with SpoofCeleb and augmentation, or without silences |

Most file and model names are in French. `etape` means step, `temoin` means control, `coupe` means truncated, and `couche` means layer.

Two numbering schemes coexist. Report `00` has its own steps 1 to 3 and its tracks B and D. Everywhere else, "step N" (`etapeN`) follows the notebook series (1 to 30). Step 29b (per-layer probes within ML-ITW) is called "étape 29" in its notebook, report and script, but is unrelated to step 29 on F5-TTS and ElevenLabs.

## Use of LLMs

All the code in this repository was written with the help of large language models (LLMs), including Claude (Anthropic), which we used as research assistants. The experiments, results and interpretations are our own.

## Installation

Several environments were used, because the 2021 version of fairseq required by the code of Tak et al. is incompatible with F5-TTS.

| Use | Environment | Guide |
|---|---|---|
| Evaluation and training on a computer with an NVIDIA GPU | conda, `setup.sh` | [`docs/INSTALLATION.md`](docs/INSTALLATION.md) |
| Training on ICE | Python 3.10, platform modules | [`docs/INSTALL_PLATEFORME.md`](docs/INSTALL_PLATEFORME.md) |
| Analyses on Mac or Colab | Python 3.10, torch 2.5.1 | [`analysis/README.md`](analysis/README.md) and the first cells of the notebooks |
| Generation of the F5-TTS clones | Python 3.11, `uv sync` | `pyproject.toml` |
