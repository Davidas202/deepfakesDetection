# Résultats

Un rapport par expérience. `papier/` contient ce que le papier utilise, `explorations/` le reste. Les rapports « étape N » sont écrits par les scripts, avec la règle de décision fixée avant la lecture des résultats quand il y en a une.

EER en %, IC à 95 % par bootstrap sur les locuteurs. Le détail des noms de modèles est dans le [README principal](../README.md#vocabulaire).

## Utilisés dans le papier

| Rapport | Question | Réponse courte |
|---|---|---|
| [00](papier/00_depart_augmentation_spoofceleb.md) | Que valent le modèle de départ, l'augmentation, le retrait des silences et SpoofCeleb ? | ML-ITW complet passe de 43,6 à 29,9 avec SpoofCeleb et l'augmentation |
| [01](papier/01_diagnostic_mlitw.md) | Où le modèle de départ se trompe-t-il sur ML-ITW ? | Au seuil d'ASVspoof, il rejette 97,8 % des vraies voix |
| [02](papier/02_paires_miroir_asvspoof.md) | Des clones F5-TTS d'ASVspoof aident-ils ? | Petit gain sur ML-ITW complet (43,6 à 41,9), pas en anglais |
| [03](papier/03_silences_par_corpus.md) | Combien de silence dans chaque corpus ? | 0,92 s au début des vrais d'ASVspoof, presque rien dans SpoofCeleb |
| [Étape 3](papier/etape03_acoustique.md) | Quelles mesures acoustiques distinguent les corpus ? | Silence, niveau sonore et crête surtout |
| [Étape 5](papier/etape05_interventions.md) | Que change une transformation de l'entrée ? | Seul le niveau sonore aide nettement le modèle de départ sur ML-ITW (−6,3 points) |
| [Étape 7](papier/etape07_finetuning.md) | Quelle part de SpoofCeleb donne le gain ? (tableau 1) | 0,25 % donne 89 % du gain de 2 %, il faut des vrais et des faux |
| [Étape 7, composition](papier/etape07_composition_des_runs.md) | Que contient chaque run ? | Nombre de fichiers, de locuteurs et d'attaques |
| [Étape 7, partie finale](papier/etape07_partie_finale.md) | T et C1 sur les 70 locuteurs gardés à part ? | 46,9 contre 39,2 |
| [Étape 10](papier/etape10_clones_f5_spoofceleb.md) | Des clones F5-TTS de SpoofCeleb aident-ils une tête linéaire ? | 31,7 à 28,2 avec 2 % de SpoofCeleb |
| [Étape 14](papier/etape14_modele_final_et_augmentation.md) | L'augmentation aide-t-elle le modèle coupé ? | Non, 28,5 contre 21,8 pour le témoin, qui devient le modèle final |
| [Étape 14c](papier/etape14c_clones_f5_forte_dose.md) | Et une forte dose de clones F5-TTS ? | Pas d'effet net (−0,4 point) |
| [Étape 16](papier/etape16_couches_8_10_12.md), [16b](papier/etape16b_couches_2_4_6.md), [16c](papier/etape16c_couches_16_20_24.md), [16d](papier/etape16d_couches_14_18_22.md) | Quelle couche de XLS-R sépare le mieux ? (figure 1) | La couche 8, à 26,0 |
| [Étape 17](papier/etape17_profondeur_ou_aasist.md) | Le gain vient-il de la coupe ou du retrait d'AASIST ? | Du retrait d'AASIST |
| [Étape 19, langue](papier/etape19_langue.md) | Une sonde apprise en anglais marche-t-elle ailleurs ? | Oui, aucun écart de transfert net |
| [Étape 20](papier/etape20_sondes_mlitw.md) | Que donne une sonde linéaire apprise sur ML-ITW ? | 15,8 avec tous les locuteurs d'entraînement |
| [Étape 22](papier/etape22_sondes_mlitw_non_lineaires.md) | Et une sonde non linéaire ? | 12,5, et 11,2 en partant de la tête du modèle final |

## Explorations

| Rapport | Question | Réponse courte |
|---|---|---|
| [Paires sans silences](explorations/paires_miroir_sans_silences.md) | Les paires miroir aident-elles une fois les silences retirés ? | 42,1 sur ML-ITW complet, comme avec silences |
| [Étape 2](explorations/etape02_echantillons.md) | Quels extraits servent à comparer les corpus ? | Effectifs et graines |
| [Étape 4, réseau affiné](explorations/etape04_representations_finetune.md), [pré-entraîné](explorations/etape04_representations_pretrained.md) | Comment les corpus se placent-ils dans les couches ? | Transfert entre corpus, par couche |
| [Étape 4, locuteurs et dose](explorations/etape04_locuteurs_et_dose.md) | Combien de locuteurs et d'extraits faut-il, d'après les sondes ? | Sert à fixer les runs de l'étape 7 |
| [Étape 6](explorations/etape06_synthese.md), [prédictions](explorations/etape06_predictions.md) | Quelles mesures expliquent l'écart ? | Verdicts et prédictions écrits avant l'étape 7 |
| [Étape 7, plateformes](explorations/etape07_decoupage_par_plateforme.md) | Où sont les erreurs par plateforme ? | EER par plateforme de chaque run |
| [Étape 7, suite](explorations/etape07_suite_generateurs_et_graines.md) | L'effet des générateurs tient-il avec une autre graine ? | 3 points d'écart entre deux graines de `G1b` |
| [Étape 10, petite dose](explorations/etape10_clones_f5_petite_dose.md), [modèle coupé](explorations/etape10b_clones_f5_modele_coupe.md) | Variantes de l'étape 10 | Voir les tableaux |
| [Étape 11](explorations/etape11_tete_capacite_regroupement.md), [11b](explorations/etape11b_tete_modele_coupe.md) | Une tête plus grande ou un autre regroupement aident-ils ? | Un MLP fait mieux qu'une tête linéaire |
| [Étape 12, comité](explorations/etape12_comite_et_erreurs.md), [graines](explorations/etape12_deux_graines.md), [tête](explorations/etape12_tete_seconde_graine.md) | Quel est le bruit entre deux entraînements ? | 1,4 point entre les deux graines de `coupe8_C2` |
| [Étape 13](explorations/etape13_niveau_au_test.md), [13b](explorations/etape13b_niveau_a_l_entrainement.md) | Normaliser le niveau sonore aide-t-il les modèles réentraînés ? | Pas d'effet net à l'entraînement |
| [Étape 14b](explorations/etape14b_canal_audio.md) | Le canal audio explique-t-il la perte due à l'augmentation ? | Mesures de canal seules, AUC de 0,76 sur ML-ITW |
| [Étape 18](explorations/etape18_24_couches_avec_mlp.md), [têtes](explorations/etape18_tetes_couches_8_24.md) | La recette du modèle final marche-t-elle à 24 couches ? | Non, 31,7 contre 21,8 |
| [Étape 19, interventions](explorations/etape19_interventions_modele_final.md) | Le modèle final dépend-il des mêmes raccourcis ? | Normaliser le niveau lui nuit (+8,2 points) |
| [Étape 20, adaptation](explorations/etape20_adaptation_sans_etiquettes.md), [contrôle](explorations/etape20_controle_extraction.md) | Peut-on s'adapter à ML-ITW sans étiquettes ? | Non, aucun gain au-delà du bruit |
| [Étape 21](explorations/etape21_variete_des_generateurs.md) | La variété des générateurs aide-t-elle, à nombre de faux égal ? | Pas d'effet net (−1,1 point) |
| [Étape 24](explorations/etape24_trois_generateurs_finetuning.md) | Et pendant le réentraînement ? | Pas d'effet net (−0,1 point) |
| [Étape 25](explorations/etape25_generateurs_commerciaux.md), [sans Fish Audio](explorations/etape25_generateurs_commerciaux_sans_fish.md) | Des générateurs commerciaux aident-ils ? | ElevenLabs et OpenAI indéterminés, Fish Audio nuit |

## À savoir pour lire les rapports

- Le rapport [des têtes de l'étape 18](explorations/etape18_tetes_couches_8_24.md) porte l'en-tête de l'étape 16, parce que le même script l'a écrit. Il décrit le réseau `coupe24_C2`, pas le réseau de Tak.
- Les étapes 8 et 9 n'ont pas de rapport séparé. Leurs modèles sont les lignes `lin_l8_…` du rapport de l'étape 7.
- Les étapes 15, 19 (bloc D) et 23 ont un script et un carnet, mais n'ont pas été exécutées.
