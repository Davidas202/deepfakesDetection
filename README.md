# Détection de deepfakes audio en conditions réelles

Projet de session IFT-7030 (Université Laval, automne 2026). David Dionne-Pelletier, Alexandre Laflamme et Victor Fourel.

Le détecteur XLS-R + AASIST de Tak et al. (2022) fait 0,15 % d'EER sur ASVspoof 2019, un corpus de studio, mais 43,6 % sur ML-ITW, tiré des réseaux sociaux. Ce dépôt contient le code, les carnets et les rapports qui cherchent d'où vient cet écart et comment le réduire.

## Par où commencer

1. Les expériences sont rangées par question, dans l'ordre du papier. Chaque dossier a un README qui donne, pour chaque expérience, la question, la réponse courte, le rapport et le carnet.

   | Dossier | Section du papier | Question |
   |---|---|---|
   | [`1_comprendre_mlitw/`](1_comprendre_mlitw/README.md) | 4.1 | Pourquoi ML-ITW est-il si difficile ? (départ, corpus, données de SpoofCeleb) |
   | [`2_le_modele/`](2_le_modele/README.md) | 4.2 | Que sait déjà le modèle, et quelle partie du réseau garder ? |
   | [`3_generateurs/`](3_generateurs/README.md) | 4.3, tableau 3 | Quels générateurs ajouter à l'entraînement ? |
   | [`4_meta_classifieur/`](4_meta_classifieur/README.md) | 4.4 (méta-classifieur) | Combiner plusieurs experts (`E1`, pauses, Whisper), fenêtres glissantes et sondes |
   | [`annexes/`](annexes/README.md) | | Carnets écrits mais jamais lancés |

2. Le tableau [Du papier au code](#du-papier-au-code) relie chaque résultat du papier à son rapport et à son code.
3. Les poids des modèles sont sur [Hugging Face](https://huggingface.co/lab-to-wild-deepfakes/xlsr-l8-detectors) (dépôt privé pour l'instant, sur invitation). [`docs/MODELES.md`](docs/MODELES.md) décrit chaque modèle et donne aussi un lien Google Drive public, et [`docs/MODELE_FINAL.md`](docs/MODELE_FINAL.md) explique comment les charger et noter ses propres fichiers audio.

## Résultats principaux

Tableau 3 du papier, EER en % sur ML-ITW (plus bas est mieux). ML-ITW complet compte 24 529 extraits et 180 locuteurs, la partie finale 7 479 extraits et 70 locuteurs gardés à part.

| Modèle | Changement | Complet | Finale |
|---|---|---|---|
| **XLS-R complet + AASIST** | | | |
| Départ (Tak et al.) | — | 43,6 | — |
| SpoofCeleb 1 % (`C1`) | données | 38,2 | 39,2 |
| SpoofCeleb 2 % + augmentation | données | 29,9 | 27,7 |
| **XLS-R coupé à la couche 8, SpoofCeleb 2 %** | | | |
| Tête linéaire (`coupe8_C2`) | modèle | 28,3 | 31,1 |
| Tête MLP † (`temoin`) | modèle | 25,2 | 28,1 |
| Tête MLP + F5-TTS † (`f5`) | données | 21,7 | 22,6 |
| **Tête MLP + F5-TTS + ElevenLabs † (`f5eleven`)** | données | **19,0** | **21,2** |

† Moyenne de deux graines. Les modèles avec F5-TTS et ElevenLabs ont été évalués après une première lecture de la partie finale, ces résultats sont donc exploratoires. Lors d'un premier entraînement fait avant cette lecture, F5-TTS faisait déjà passer la partie finale de 28,9 à 22,7 ([étape 26](3_generateurs/c_partie_finale/etape26_partie_finale.md)).

## Du papier au code

| Section | Résultat | Rapport | Code et carnet |
|---|---|---|---|
| 3 | EER du modèle de départ (43,6 % et 50,4 %) | [`00`](1_comprendre_mlitw/a_depart_ice/00_depart_augmentation_spoofceleb.md) | `scripts/eval_eer.py`, `slurm/eval_scores.sh` |
| 3 | Silence moyen par corpus (0,92 s et 0,60 s) | [`03`](1_comprendre_mlitw/a_depart_ice/03_silences_par_corpus.md) | `analysis/silences_corpus.py` |
| 4.1 | 97,8 % des vraies voix rejetées | [`01`](1_comprendre_mlitw/a_depart_ice/01_diagnostic_mlitw.md) | `analysis/score.py`, `analysis/eer_breakdown.py` |
| 4.1 | Silences mesurés par VAD (1,07 s) et réentraînement sans silences | [`00`, piste D](1_comprendre_mlitw/a_depart_ice/00_depart_augmentation_spoofceleb.md) | `scripts/vad_bounds.py`, `scripts/train_aug.py`, `slurm/vad_bounds.sh`, `slurm/train_aug.sh` |
| 4.1 | Codec, bande passante, bruit et niveau sonore | [`étape 5`](1_comprendre_mlitw/b_corpus/etape05_interventions.md) | `analysis/interventions.py`, carnet `etape02-05_analyse_corpus_colab` |
| 4.1 | Augmentation et SpoofCeleb (29,9 %) | [`00`, étape 3](1_comprendre_mlitw/a_depart_ice/00_depart_augmentation_spoofceleb.md) | `scripts/augment.py`, `scripts/train_aug.py`, `scripts/spoofceleb_select.py`, `slurm/train_aug.sh` |
| 4.1 | Paires miroir F5-TTS sur ASVspoof | [`02`](1_comprendre_mlitw/a_depart_ice/02_paires_miroir_asvspoof.md) | `scripts/build_mirror_pairs.py`, `scripts/train_mirror.py`, `slurm/train_mirror.sh` |
| 4.1 | **Tableau 2**, dose, composition et locuteurs | [`étape 7`](1_comprendre_mlitw/c_donnees_spoofceleb/etape07_finetuning.md), [`composition`](1_comprendre_mlitw/c_donnees_spoofceleb/etape07_composition_des_runs.md) | `scripts/build_spoofceleb_protocol.py`, `scripts/train_mirror.py`, `analysis/finetune_eval.py`, carnets `etape07_colab`, `etape07_suite_colab` |
| 4.1 | Partie finale, 46,9 % contre 39,2 % | [`étape 7, finale`](1_comprendre_mlitw/c_donnees_spoofceleb/etape07_partie_finale.md) | `analysis/finetune_eval.py` |
| 4.1 | Effet de la langue | [`étape 19`](2_le_modele/c_modele_final_sur_mlitw/etape19_langue.md) | `analysis/etape19_langue.py`, carnet `etape19_AB_colab` |
| 4.2 | Sonde entraînée sur ML-ITW (environ 15 %) | [`étape 20`](2_le_modele/c_modele_final_sur_mlitw/etape20_sondes_mlitw.md) | `analysis/etape20_adaptation.py`, carnet `etape20_adaptation_colab` |
| 4.2 | EER selon le nombre de locuteurs k (12 à 13 %) | [`étape 22`](2_le_modele/c_modele_final_sur_mlitw/etape22_sondes_mlitw_non_lineaires.md) | `analysis/etape22_fewshot_mlp.py`, carnet `etape22_fewshot_mlp_colab` |
| 4.2 | **Figure 1**, EER par couche | [`16`](2_le_modele/a_sondes_par_couche/etape16_couches_8_10_12.md), [`16b`](2_le_modele/a_sondes_par_couche/etape16b_couches_2_4_6.md), [`16c`](2_le_modele/a_sondes_par_couche/etape16c_couches_16_20_24.md), [`16d`](2_le_modele/a_sondes_par_couche/etape16d_couches_14_18_22.md) (sans ML-ITW), [`29b`](2_le_modele/a_sondes_par_couche/etape29b_couches_dans_mlitw.md) (dans ML-ITW) | `analysis/etape16_couches.py`, `analysis/etape29_couches_domaine.py`, carnets `etape16_couches_colab`, `etape17_profondeur_aasist_colab`, `etape29b_couches_domaine_colab` |
| 4.2 | Coupe à la couche 8 et retrait d'AASIST | [`étape 7`](1_comprendre_mlitw/c_donnees_spoofceleb/etape07_finetuning.md), [`étape 17`](2_le_modele/a_sondes_par_couche/etape17_profondeur_ou_aasist.md) | `analysis/truncated_model.py`, `analysis/etape17_profondeur.py` |
| 4.2 | Tête MLP, `c8_mlp_temoin` (21,8 % sur la partie diagnostic) | [`étape 14`](2_le_modele/b_modele_coupe/etape14_modele_final_et_augmentation.md) | `analysis/truncated_model.py`, `analysis/augmentation_finetune.py`, carnet `etape14_augmentation_colab` |
| 4.3 | Clones F5-TTS de SpoofCeleb | [`étape 10`](3_generateurs/a_f5/etape10_clones_f5_spoofceleb.md), [`étape 14c`](3_generateurs/a_f5/etape14c_clones_f5_forte_dose.md) | `scripts/build_spoofceleb_clones.py`, `analysis/linear_head.py` |
| 4.3 | **Tableau 3**, partie finale | [`étape 26`](3_generateurs/c_partie_finale/etape26_partie_finale.md) | `analysis/etape15_finale.py`, carnet `etape26_finale_colab` |
| 4.3 | **Tableau 3**, F5-TTS et ElevenLabs | [`étape 29`](3_generateurs/b_commerciaux/etape29_f5_et_elevenlabs.md), [`étape 30`](3_generateurs/b_commerciaux/etape30_controles_elevenlabs.md) | `analysis/etape29_f5_eleven.py`, `analysis/etape30_controles.py`, carnets `etape29_f5_elevenlabs_colab`, `etape30_controles_colab` |
| 4.4 | Méta-classifieur, pauses, Whisper, fenêtres glissantes et sondes C8 | [`4_meta_classifieur/README`](4_meta_classifieur/README.md) | `4_meta_classifieur/scripts/` |

## Organisation du dépôt

```
1_comprendre_mlitw/   section 4.1, carnets, rapports et figures
2_le_modele/          section 4.2
3_generateurs/        section 4.3 et tableau 3
4_meta_classifieur/   section 4.4, scripts de reproduction, résultats et figures
annexes/              carnets jamais lancés
analysis/             code des analyses et des évaluations (sondes, interventions, modèle coupé, rapports d'étape)
scripts/              préparation des données, génération des clones, entraînement, évaluation
slurm/                tâches lancées sur ICE, la plateforme de calcul du cours
docs/                 installation, modèles fournis et guide du modèle
splits/               découpage d'ML-ITW par locuteur, diagnostic et finale
external/             code de Tak et al. (sous-module, non modifié)
```

Les scripts restent à plat dans `analysis/` et `scripts/`, parce qu'ils s'importent entre eux et que les carnets les appellent par leur chemin.

Les carnets gardent leurs sorties. Ils lisent et écrivent dans l'espace Google Drive de l'équipe (`MyDrive/deepfakesDetection/`), donc ils se lisent tels quels, mais ne se relancent pas sans les données. Dans chaque carnet, le fichier `etapeN_code.zip` correspond aux dossiers `analysis/` et `scripts/` de ce dépôt à ce moment-là. Les carnets des étapes 27 à 30 écrivent leur propre script dans une cellule, copié aussi dans `analysis/` et `scripts/`.

Les poids, l'audio, les plongements et les scores par extrait ne sont pas dans le dépôt, à cause de leur taille et des licences des corpus. Les poids des modèles fournis sont décrits dans [`docs/MODELES.md`](docs/MODELES.md).

## Vocabulaire

| Terme | Sens |
|---|---|
| ML-ITW diagnostic, finale, complet | les 110 locuteurs qui ont servi aux analyses, les 70 gardés à part, et les deux ensemble |
| `T` | départ réentraîné sur ASVspoof seul |
| `C0_25`, `C1`, `C2` | ASVspoof plus 0,25 %, 1 % ou 2 % de SpoofCeleb |
| `V`, `F` | `C1` avec seulement ses vrais, ou seulement ses faux |
| `G1`, `G1b`, `G3mix` | `C1` limité à 3 générateurs, soit GradTTS, MatchaTTS, ou un de chacune de 3 familles |
| `L20` | même dose que `C0_25`, avec 20 locuteurs au lieu de 589 |
| `coupe8_C2` | données de `C2`, réseau coupé après la couche 8, tête linéaire |
| `c8_mlp_temoin` | couches 1 à 8 et comité de 25 MLP, données de `C2`, étape 14 |
| `c8_mlp_f5c2x10` | même recette, avec 4 498 clones F5-TTS répétés 10 fois |
| `temoin`, `f5`, `f5eleven` | les mêmes recettes refaites aux étapes 29 et 30 avec les graines 1235 et 1236, `f5eleven` ajoutant ElevenLabs |
| `eleven`, `f5voix` | contrôles de l'étape 30, ElevenLabs sans F5, et F5 avec d'autres voix à la place d'ElevenLabs |
| graine, suffixe `_s2`, `_s1235` | même run avec un autre hasard d'entraînement (ordre des extraits, transformations de RawBoost) |
| `sc_aug`, `aug_vad` | modèles de la série 00, avec SpoofCeleb et augmentation, ou sans silences |

Deux numérotations coexistent. Le rapport `00` a ses propres étapes 1 à 3 et ses pistes B et D. Partout ailleurs, « étape N » suit la série des carnets (1 à 30). L'étape 29b (sondes par couche dans ML-ITW) s'appelle « étape 29 » dans son carnet, son rapport et son script, mais n'a pas de lien avec l'étape 29 sur F5-TTS et ElevenLabs.

## Utilisation des LLM

Tout le code de ce dépôt a été écrit avec l'aide de grands modèles de langage (LLM), dont Claude (Anthropic), que nous avons utilisés comme assistants de recherche. Les expériences, les résultats et les interprétations sont les nôtres.

## Installation

Trois environnements ont servi, parce que le fairseq de 2021 exigé par le code de Tak est incompatible avec F5-TTS.

| Usage | Environnement | Guide |
|---|---|---|
| Évaluation et entraînement sur un ordinateur avec GPU NVIDIA | conda, `setup.sh` | [`docs/INSTALLATION.md`](docs/INSTALLATION.md) |
| Entraînement sur ICE | Python 3.10, modules de la plateforme | [`docs/INSTALL_PLATEFORME.md`](docs/INSTALL_PLATEFORME.md) |
| Analyses sur Mac ou Colab | Python 3.10, torch 2.5.1 | [`analysis/README.md`](analysis/README.md) et premières cellules des carnets |
| Génération des clones F5-TTS | Python 3.11, `uv sync` | `pyproject.toml` |
