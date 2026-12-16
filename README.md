# Détection de deepfakes audio en conditions réelles

Projet de session IFT-7030 (Université Laval, automne 2026). David Dionne-Pelletier, Alexandre Laflamme et Victor Fourel.

Le détecteur XLS-R + AASIST de Tak et al. (2022) fait 0,15 % d'EER sur ASVspoof 2019, un corpus de studio, mais 43,6 % sur ML-ITW, tiré des réseaux sociaux. Ce dépôt contient le code, les carnets et les rapports qui cherchent d'où vient cet écart et comment le réduire.

## Par où commencer

1. Le tableau [Du papier au code](#du-papier-au-code) relie chaque résultat du papier à son rapport, à son script et à son carnet.
2. [`resultats/README.md`](resultats/README.md) liste toutes les expériences. Celles du papier sont dans `resultats/papier/`, les autres dans `resultats/explorations/`.
3. [`docs/MODELE_FINAL.md`](docs/MODELE_FINAL.md) explique comment télécharger le modèle final et noter ses propres fichiers audio.

## Résultats principaux

EER en %, plus bas est mieux. ML-ITW diagnostic compte 17 050 extraits et 110 locuteurs.

| Modèle | Ce que c'est | ML-ITW diagnostic | In-the-Wild | ASVspoof eval |
|---|---|---|---|---|
| Départ | XLS-R + AASIST de Tak, sans réentraînement | 42,6 | 13,5 | 0,1 |
| `C2` | départ réentraîné avec 2 % de SpoofCeleb | 36,2 | 6,3 | 1,5 |
| `coupe8_C2` | même recette, couches 1 à 8 seulement et tête linéaire | 26,1 | 6,9 | 1,0 |
| **`c8_mlp_temoin`** | couches 1 à 8 et comité de MLP, modèle final | **21,8** | **5,1** | 0,4 |

Source, [étape 7](resultats/papier/etape07_finetuning.md) et [étape 14](resultats/papier/etape14_modele_final_et_augmentation.md). In-the-Wild et ASVspoof sont mesurés ici sur des sous-ensembles de 10 000 et 5 000 extraits, donc les chiffres diffèrent un peu de ceux du corpus complet (10,48 % et 0,15 % pour le modèle de départ).

## Du papier au code

Les chemins de rapport partent de `resultats/papier/`, ceux des carnets de `notebooks/papier/`.

| Section | Résultat | Rapport | Scripts | Carnet ou tâche |
|---|---|---|---|---|
| 3 | EER du modèle de départ (43,6 % et 50,4 %) | [`00`](resultats/papier/00_depart_augmentation_spoofceleb.md) | `scripts/eval_eer.py` | `slurm/eval_scores.sh` |
| 3 | Silence moyen par corpus (0,92 s et 0,60 s) | [`03`](resultats/papier/03_silences_par_corpus.md) | `analysis/silences_corpus.py` | |
| 4.1 | 97,8 % des vraies voix rejetées | [`01`](resultats/papier/01_diagnostic_mlitw.md) | `analysis/score.py`, `analysis/eer_breakdown.py` | |
| 4.1 | Silences mesurés par VAD (1,07 s) et réentraînement sans silences | [`00`, piste D](resultats/papier/00_depart_augmentation_spoofceleb.md) | `scripts/vad_bounds.py`, `scripts/train_aug.py` | `slurm/vad_bounds.sh`, `slurm/train_aug.sh` |
| 4.1 | Codec, bande passante, bruit et niveau sonore | [`étape 5`](resultats/papier/etape05_interventions.md) | `analysis/interventions.py` | `etape02-05_analyse_corpus_colab` |
| 4.1 | Augmentation et SpoofCeleb (29,9 %) | [`00`, étape 3](resultats/papier/00_depart_augmentation_spoofceleb.md) | `scripts/augment.py`, `scripts/train_aug.py`, `scripts/spoofceleb_select.py` | `slurm/train_aug.sh` |
| 4.1 | Paires miroir F5-TTS sur ASVspoof | [`02`](resultats/papier/02_paires_miroir_asvspoof.md) | `scripts/build_mirror_pairs.py`, `scripts/train_mirror.py` | `slurm/train_mirror.sh` |
| 4.1 | Paires miroir F5-TTS sur SpoofCeleb | [`étape 10`](resultats/papier/etape10_clones_f5_spoofceleb.md), [`étape 14c`](resultats/papier/etape14c_clones_f5_forte_dose.md) | `scripts/build_spoofceleb_clones.py`, `analysis/linear_head.py` | `etape10_…`, `etape14_…` |
| 4.1 | Effet de la langue | [`étape 19`](resultats/papier/etape19_langue.md) | `analysis/etape19_langue.py` | `etape19_AB_colab` |
| 4.1 | **Tableau 1**, dose, composition et locuteurs | [`étape 7`](resultats/papier/etape07_finetuning.md), [`composition`](resultats/papier/etape07_composition_des_runs.md) | `scripts/build_spoofceleb_protocol.py`, `scripts/train_mirror.py`, `analysis/finetune_eval.py` | `etape07_colab`, `etape07_suite_colab` |
| 4.1 | Partie finale, 46,9 % contre 39,2 % | [`étape 7, finale`](resultats/papier/etape07_partie_finale.md) | `analysis/finetune_eval.py` | `etape07_colab` |
| 4.2 | Sonde entraînée sur ML-ITW (environ 15 %) | [`étape 20`](resultats/papier/etape20_sondes_mlitw.md) | `analysis/etape20_adaptation.py` | `etape20_adaptation_colab` |
| 4.1 | EER selon le nombre de locuteurs k (12 à 13 %) | [`étape 22`](resultats/papier/etape22_sondes_mlitw_non_lineaires.md) | `analysis/etape22_fewshot_mlp.py` | `etape22_fewshot_mlp_colab` |
| 4.2 | **Figure 1**, EER par couche | [`16`](resultats/papier/etape16_couches_8_10_12.md), [`16b`](resultats/papier/etape16b_couches_2_4_6.md), [`16c`](resultats/papier/etape16c_couches_16_20_24.md), [`16d`](resultats/papier/etape16d_couches_14_18_22.md) | `analysis/etape16_couches.py` | `etape16_couches_colab`, `etape17_profondeur_aasist_colab` |
| Résumé, 4.2 | Modèle coupé à la couche 8 | [`étape 7`](resultats/papier/etape07_finetuning.md), [`étape 17`](resultats/papier/etape17_profondeur_ou_aasist.md) | `analysis/truncated_model.py`, `analysis/etape17_profondeur.py` | `etape08b_…`, `etape17_…` |
| 4.2 | Témoin, le modèle final (21,8 %) | [`étape 14`](resultats/papier/etape14_modele_final_et_augmentation.md) | `analysis/truncated_model.py`, `analysis/augmentation_finetune.py` | `etape14_augmentation_colab` |
| 4.1 | Vrais dupliqués en faux dans ML-ITW | **À AJOUTER** | **À AJOUTER** | |
| Résumé | Méta-classifieur, pauses et indices Whisper | **À AJOUTER** | **À AJOUTER** | |

## Organisation du dépôt

```
analysis/     analyses et évaluations (sondes, interventions, modèle coupé, rapports d'étape)
scripts/      préparation des données, génération des clones, entraînement, évaluation
slurm/        tâches lancées sur ICE, la plateforme de calcul du cours
notebooks/    carnets Colab avec leurs sorties (papier/ et explorations/)
resultats/    rapports et figures (papier/, explorations/ et figures/)
docs/         installation et guide du modèle final
splits/       découpage d'ML-ITW par locuteur, diagnostic et finale
external/     code de Tak et al. (sous-module, non modifié)
```

Les scripts restent à plat dans `analysis/` et `scripts/`, parce qu'ils s'importent entre eux et que les carnets les appellent par leur chemin.

Les poids, l'audio, les plongements et les scores par extrait ne sont pas dans le dépôt, à cause de leur taille et des licences des corpus. Les rapports mentionnent des chemins `MyDrive/deepfakesDetection/…`, qui renvoient à l'espace Google Drive de l'équipe.

## Vocabulaire

| Terme | Sens |
|---|---|
| ML-ITW diagnostic, finale | les 110 locuteurs qui ont servi aux analyses, et les 70 gardés à part |
| `T` | départ réentraîné sur ASVspoof seul, la référence du tableau 1 |
| `C0_25`, `C1`, `C2` | ASVspoof plus 0,25 %, 1 % ou 2 % de SpoofCeleb |
| `V`, `F` | `C1` avec seulement ses vrais, ou seulement ses faux |
| `G1`, `G1b`, `G3mix` | `C1` limité à 3 générateurs, soit GradTTS, MatchaTTS, ou un de chacune de 3 familles |
| `L20` | même dose que `C0_25`, avec 20 locuteurs au lieu de 589 |
| `coupe8_C2` | données de `C2`, réseau coupé après la couche 8, tête linéaire |
| `c8_mlp_temoin` | le modèle final, couches 1 à 8 et comité de 25 MLP |
| suffixe `_s2` | même run, autre graine d'entraînement |
| `sc_aug`, `aug_vad` | modèles de la série 00, avec SpoofCeleb et augmentation, ou sans silences |

Deux numérotations coexistent. Le rapport `00` a ses propres étapes 1 à 3 et ses pistes B et D. Partout ailleurs, « étape N » suit la série des carnets (1 à 25).

## Installation

Trois environnements ont servi, parce que le fairseq de 2021 exigé par le code de Tak est incompatible avec F5-TTS.

| Usage | Environnement | Guide |
|---|---|---|
| Évaluation et entraînement sur un ordinateur avec GPU NVIDIA | conda, `setup.sh` | [`docs/INSTALLATION.md`](docs/INSTALLATION.md) |
| Entraînement sur ICE | Python 3.10, modules de la plateforme | [`docs/INSTALL_PLATEFORME.md`](docs/INSTALL_PLATEFORME.md) |
| Analyses sur Mac ou Colab | Python 3.10, torch 2.5.1 | [`analysis/README.md`](analysis/README.md) et premières cellules des carnets |
| Génération des clones F5-TTS | Python 3.11, `uv sync` | `pyproject.toml` |
