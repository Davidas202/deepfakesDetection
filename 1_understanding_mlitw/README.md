# 1. Understanding ML-ITW (section 4.1 of the paper)

Why does a model that is almost perfect on ASVspoof 2019 fail on ML-ITW? We first test the baseline model and the audio (silences, codecs, loudness), then the corpora themselves, then what has to be added from SpoofCeleb to reduce the gap.

EER in %, 95% CI by bootstrap over speakers. Model names are explained in the [main README](../README.md#vocabulary). The code is in `analysis/`, `scripts/` and `slurm/`, at the root. The reports and notebooks are in French.

## a. Starting point, on ICE ([`a_baseline_ice/`](a_baseline_ice/))

The work of October and early November, done on ICE with Slurm jobs, before the Colab notebooks. It therefore has no notebook, except for the rerun of the mirror pairs without silences. The commands are in `slurm/` and the scripts in `scripts/`.

| Report | Question | Short answer | Code |
|---|---|---|---|
| [00](a_baseline_ice/00_depart_augmentation_spoofceleb.md) | How good are the baseline model, augmentation, silence removal and SpoofCeleb? | The full ML-ITW goes from 43.6 to 29.9 with SpoofCeleb and augmentation | `scripts/eval_eer.py`, `scripts/augment.py`, `scripts/train_aug.py`, `slurm/train_aug.sh`, `slurm/eval_scores.sh` |
| [01](a_baseline_ice/01_diagnostic_mlitw.md) | Where does the baseline model fail on ML-ITW? | At the ASVspoof threshold, it rejects 97.8% of real voices | `analysis/score.py`, `analysis/eer_breakdown.py` |
| [02](a_baseline_ice/02_paires_miroir_asvspoof.md) | Do F5-TTS clones of ASVspoof (mirror pairs) help? | Small gain on the full ML-ITW (43.6 to 41.9), none in English | `scripts/build_mirror_pairs.py`, `scripts/train_mirror.py`, `slurm/train_mirror.sh` |
| [Pairs without silences](a_baseline_ice/paires_miroir_sans_silences.md) | And once the silences are removed? | 42.1 on the full ML-ITW, as with silences | `scripts/remove_silences.py`, [notebook](a_baseline_ice/paires_miroir_sans_silences_colab.ipynb) |
| [03](a_baseline_ice/03_silences_par_corpus.md) | How much silence is there in each corpus? | 0.92 s at the start of the real clips of ASVspoof, almost nothing elsewhere | `analysis/silences_corpus.py` |
| [04](a_baseline_ice/04_erreurs_par_langue.md) | How do the errors of `sc_aug` vary by language? | EER from 21.6% (Chinese) to 42.7% (Portuguese), and recalibrating by language barely helps | `analysis/erreurs_par_langue.py` |

## b. The corpora ([`b_corpora/`](b_corpora/))

Steps 2 to 6 and 13, with the notebook [`etape02-05_analyse_corpus_colab`](b_corpora/etape02-05_analyse_corpus_colab.ipynb).

| Report | Question | Short answer |
|---|---|---|
| [Step 2](b_corpora/etape02_echantillons.md) | Which clips are used to compare the corpora? | Counts and seeds |
| [Step 3](b_corpora/etape03_acoustique.md) | Which acoustic measures distinguish the corpora? | Mostly silence, loudness and peak level |
| [Step 4, fine-tuned network](b_corpora/etape04_representations_finetune.md), [pretrained](b_corpora/etape04_representations_pretrained.md) | Where do the corpora lie in the layers? | Transfer between corpora, per layer |
| [Step 4, speakers and dose](b_corpora/etape04_locuteurs_et_dose.md) | How many speakers and clips are needed, according to the probes? | Used to set the runs of step 7 |
| [Step 5](b_corpora/etape05_interventions.md) | What does a transformation of the input change (codec, bandwidth, noise, loudness)? | Only loudness clearly helps the baseline model on ML-ITW (−6.3 points) |
| [Step 6](b_corpora/etape06_synthese.md), [predictions](b_corpora/etape06_predictions.md) | Which measures explain the gap? | Verdicts and predictions written before step 7 |
| [Step 13](b_corpora/etape13_niveau_au_test.md), [13b](b_corpora/etape13b_niveau_a_l_entrainement.md) | Does loudness normalization help the retrained models? | No clear effect in training ([notebook 13](b_corpora/etape13_niveau_colab.ipynb), [13b](b_corpora/etape13b_niveau_entrainement_colab.ipynb)) |

## c. The SpoofCeleb data ([`c_spoofceleb_data/`](c_spoofceleb_data/))

Steps 1 and 7. Extraction of SpoofCeleb ([notebook](c_spoofceleb_data/etape01_spoofceleb_colab.ipynb)), then fine-tuning of the full model with AASIST ([notebook](c_spoofceleb_data/etape07_colab.ipynb), [continued](c_spoofceleb_data/etape07_suite_colab.ipynb)).

| Report | Question | Short answer |
|---|---|---|
| [Step 7](c_spoofceleb_data/etape07_finetuning.md) | Which part of SpoofCeleb gives the gain? (Table 2 of the paper) | 0.25% gives 89% of the gain of 2%, and both real and fake clips are needed |
| [Step 7, composition](c_spoofceleb_data/etape07_composition_des_runs.md) | What does each run contain? | Number of files, speakers and attacks |
| [Step 7, final part](c_spoofceleb_data/etape07_partie_finale.md) | T and C1 on the 70 held-out speakers? | 46.9 against 39.2 |
| [Step 7, platforms](c_spoofceleb_data/etape07_decoupage_par_plateforme.md) | Where are the errors, by platform? | EER per platform for each run |
| [Step 7, continued](c_spoofceleb_data/etape07_suite_generateurs_et_graines.md) | Does the effect of the generators hold with another seed? | 3 points of difference between two seeds of `G1b` |
