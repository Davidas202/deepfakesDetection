# 1. Comprendre ML-ITW (section 4.1 du papier)

Pourquoi un modèle presque parfait sur ASVspoof 2019 échoue-t-il sur ML-ITW ? On teste d'abord le modèle de départ et l'audio (silences, codecs, niveau), puis les corpus eux-mêmes, puis ce qu'il faut ajouter de SpoofCeleb pour combler l'écart.

EER en %, IC à 95 % par bootstrap sur les locuteurs. Les noms de modèles sont expliqués dans le [README principal](../README.md#vocabulaire). Le code est dans `analysis/`, `scripts/` et `slurm/`, à la racine.

## a. Point de départ, sur ICE ([`a_depart_ice/`](a_depart_ice/))

Le travail d'octobre et du début de novembre, fait sur ICE avec des tâches Slurm, avant les carnets Colab. Il n'a donc pas de carnet, sauf la reprise des paires miroir sans silences. Les commandes sont dans `slurm/` et les scripts dans `scripts/`.

| Rapport | Question | Réponse courte | Code |
|---|---|---|---|
| [00](a_depart_ice/00_depart_augmentation_spoofceleb.md) | Que valent le modèle de départ, l'augmentation, le retrait des silences et SpoofCeleb ? | ML-ITW complet passe de 43,6 à 29,9 avec SpoofCeleb et l'augmentation | `scripts/eval_eer.py`, `scripts/augment.py`, `scripts/train_aug.py`, `slurm/train_aug.sh`, `slurm/eval_scores.sh` |
| [01](a_depart_ice/01_diagnostic_mlitw.md) | Où le modèle de départ se trompe-t-il sur ML-ITW ? | Au seuil d'ASVspoof, il rejette 97,8 % des vraies voix | `analysis/score.py`, `analysis/eer_breakdown.py` |
| [02](a_depart_ice/02_paires_miroir_asvspoof.md) | Des clones F5-TTS d'ASVspoof (paires miroir) aident-ils ? | Petit gain sur ML-ITW complet (43,6 à 41,9), pas en anglais | `scripts/build_mirror_pairs.py`, `scripts/train_mirror.py`, `slurm/train_mirror.sh` |
| [Paires sans silences](a_depart_ice/paires_miroir_sans_silences.md) | Et une fois les silences retirés ? | 42,1 sur ML-ITW complet, comme avec silences | `scripts/remove_silences.py`, [carnet](a_depart_ice/paires_miroir_sans_silences_colab.ipynb) |
| [03](a_depart_ice/03_silences_par_corpus.md) | Combien de silence dans chaque corpus ? | 0,92 s au début des vrais d'ASVspoof, presque rien ailleurs | `analysis/silences_corpus.py` |

## b. Les corpus ([`b_corpus/`](b_corpus/))

Étapes 2 à 6 et 13, avec le carnet [`etape02-05_analyse_corpus_colab`](b_corpus/etape02-05_analyse_corpus_colab.ipynb).

| Rapport | Question | Réponse courte |
|---|---|---|
| [Étape 2](b_corpus/etape02_echantillons.md) | Quels extraits servent à comparer les corpus ? | Effectifs et graines |
| [Étape 3](b_corpus/etape03_acoustique.md) | Quelles mesures acoustiques distinguent les corpus ? | Silence, niveau sonore et crête surtout |
| [Étape 4, réseau affiné](b_corpus/etape04_representations_finetune.md), [pré-entraîné](b_corpus/etape04_representations_pretrained.md) | Comment les corpus se placent-ils dans les couches ? | Transfert entre corpus, par couche |
| [Étape 4, locuteurs et dose](b_corpus/etape04_locuteurs_et_dose.md) | Combien de locuteurs et d'extraits faut-il, d'après les sondes ? | Sert à fixer les runs de l'étape 7 |
| [Étape 5](b_corpus/etape05_interventions.md) | Que change une transformation de l'entrée (codec, bande, bruit, niveau) ? | Seul le niveau sonore aide nettement le modèle de départ sur ML-ITW (−6,3 points) |
| [Étape 6](b_corpus/etape06_synthese.md), [prédictions](b_corpus/etape06_predictions.md) | Quelles mesures expliquent l'écart ? | Verdicts et prédictions écrits avant l'étape 7 |
| [Étape 13](b_corpus/etape13_niveau_au_test.md), [13b](b_corpus/etape13b_niveau_a_l_entrainement.md) | Normaliser le niveau sonore aide-t-il les modèles réentraînés ? | Pas d'effet net à l'entraînement ([carnet 13](b_corpus/etape13_niveau_colab.ipynb), [13b](b_corpus/etape13b_niveau_entrainement_colab.ipynb)) |

## c. Les données de SpoofCeleb ([`c_donnees_spoofceleb/`](c_donnees_spoofceleb/))

Étapes 1 et 7. Extraction de SpoofCeleb ([carnet](c_donnees_spoofceleb/etape01_spoofceleb_colab.ipynb)), puis fine-tunings du modèle complet avec AASIST ([carnet](c_donnees_spoofceleb/etape07_colab.ipynb), [suite](c_donnees_spoofceleb/etape07_suite_colab.ipynb)).

| Rapport | Question | Réponse courte |
|---|---|---|
| [Étape 7](c_donnees_spoofceleb/etape07_finetuning.md) | Quelle part de SpoofCeleb donne le gain ? (tableau 2 du papier) | 0,25 % donne 89 % du gain de 2 %, il faut des vrais et des faux |
| [Étape 7, composition](c_donnees_spoofceleb/etape07_composition_des_runs.md) | Que contient chaque run ? | Nombre de fichiers, de locuteurs et d'attaques |
| [Étape 7, partie finale](c_donnees_spoofceleb/etape07_partie_finale.md) | T et C1 sur les 70 locuteurs gardés à part ? | 46,9 contre 39,2 |
| [Étape 7, plateformes](c_donnees_spoofceleb/etape07_decoupage_par_plateforme.md) | Où sont les erreurs par plateforme ? | EER par plateforme de chaque run |
| [Étape 7, suite](c_donnees_spoofceleb/etape07_suite_generateurs_et_graines.md) | L'effet des générateurs tient-il avec une autre graine ? | 3 points d'écart entre deux graines de `G1b` |
