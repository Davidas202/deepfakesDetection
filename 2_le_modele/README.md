# 2. Le modèle (section 4.2 du papier)

Le modèle sait-il déjà séparer les vrais et les faux d'ML-ITW, et qu'est-ce qui l'empêche de s'en servir ? On regarde chaque couche de XLS-R, on coupe le réseau à la couche 8 avec une tête simple, puis on teste le modèle obtenu.

EER en %, IC à 95 % par bootstrap sur les locuteurs. Le code est dans `analysis/` (notamment `truncated_model.py`, `linear_head.py`, `probes.py`). Le guide du modèle est dans [`docs/MODELE_FINAL.md`](../docs/MODELE_FINAL.md).

## a. Sondes par couche ([`a_sondes_par_couche/`](a_sondes_par_couche/))

Figure 1 du papier. Carnets [16](a_sondes_par_couche/etape16_couches_colab.ipynb), [17](a_sondes_par_couche/etape17_profondeur_aasist_colab.ipynb), [18](a_sondes_par_couche/etape18_coupe24_mlp_colab.ipynb) et [29b](a_sondes_par_couche/etape29b_couches_domaine_colab.ipynb).

| Rapport | Question | Réponse courte |
|---|---|---|
| [Étape 16](a_sondes_par_couche/etape16_couches_8_10_12.md), [16b](a_sondes_par_couche/etape16b_couches_2_4_6.md), [16c](a_sondes_par_couche/etape16c_couches_16_20_24.md), [16d](a_sondes_par_couche/etape16d_couches_14_18_22.md) | Quelle couche de XLS-R sépare le mieux ? | La couche 8, à 26,0 |
| [Étape 17](a_sondes_par_couche/etape17_profondeur_ou_aasist.md) | Le gain vient-il de la coupe ou du retrait d'AASIST ? | Du retrait d'AASIST |
| [Étape 18](a_sondes_par_couche/etape18_24_couches_avec_mlp.md), [têtes](a_sondes_par_couche/etape18_tetes_couches_8_24.md) | La recette du modèle final marche-t-elle à 24 couches ? | Non, 31,7 contre 21,8 |
| [Étape 29b](a_sondes_par_couche/etape29b_couches_dans_mlitw.md) ([figure](a_sondes_par_couche/figures/etape29b_profil_labo_et_mlitw.png)) | Et si la sonde est entraînée dans ML-ITW ? | Entre 12,0 et 12,7 des couches 8 à 16, l'information y est donc déjà |

Le rapport des têtes de l'étape 18 porte l'en-tête de l'étape 16, parce que le même script l'a écrit. Il décrit le réseau `coupe24_C2`, pas le réseau de Tak.

## b. Le modèle coupé à la couche 8 ([`b_modele_coupe/`](b_modele_coupe/))

De la tête linéaire (`coupe8_C2`, étapes 8 et 9) à la tête comité de MLP (`c8_mlp_temoin`, étape 14). Carnets [8](b_modele_coupe/etape08_tete_lineaire_colab.ipynb), [8b](b_modele_coupe/etape08b_tetes_dose_augmentation_colab.ipynb), [11](b_modele_coupe/etape11_tete_capacite_regroupement_colab.ipynb), [12](b_modele_coupe/etape12_comite_erreurs_graine2_colab.ipynb) et [14](b_modele_coupe/etape14_augmentation_colab.ipynb).

| Rapport | Question | Réponse courte |
|---|---|---|
| [Étape 11](b_modele_coupe/etape11_tete_capacite_regroupement.md), [11b](b_modele_coupe/etape11b_tete_modele_coupe.md) | Une tête plus grande ou un autre regroupement aident-ils ? | Un MLP fait mieux qu'une tête linéaire |
| [Étape 12, comité](b_modele_coupe/etape12_comite_et_erreurs.md), [graines](b_modele_coupe/etape12_deux_graines.md), [tête](b_modele_coupe/etape12_tete_seconde_graine.md) | Quel est le bruit entre deux entraînements ? | 1,4 point entre les deux graines de `coupe8_C2` |
| [Étape 14](b_modele_coupe/etape14_modele_final_et_augmentation.md) | L'augmentation aide-t-elle le modèle coupé ? | Non, 28,5 contre 21,8 pour le témoin, `c8_mlp_temoin` |
| [Étape 14b](b_modele_coupe/etape14b_canal_audio.md) | Le canal audio explique-t-il la perte due à l'augmentation ? | Mesures de canal seules, AUC de 0,76 sur ML-ITW |

Les étapes 8 et 9 n'ont pas de rapport séparé. Leurs modèles sont les lignes `lin_l8_…` du [rapport de l'étape 7](../1_comprendre_mlitw/c_donnees_spoofceleb/etape07_finetuning.md).

## c. Le modèle final face à ML-ITW ([`c_modele_final_sur_mlitw/`](c_modele_final_sur_mlitw/))

Tests sur `c8_mlp_temoin`. Carnets [19 (blocs A et B)](c_modele_final_sur_mlitw/etape19_AB_colab.ipynb), [20](c_modele_final_sur_mlitw/etape20_adaptation_colab.ipynb) et [22](c_modele_final_sur_mlitw/etape22_fewshot_mlp_colab.ipynb).

| Rapport | Question | Réponse courte |
|---|---|---|
| [Étape 19, interventions](c_modele_final_sur_mlitw/etape19_interventions_modele_final.md) | Le modèle final dépend-il des mêmes raccourcis ? | Normaliser le niveau lui nuit (+8,2 points) |
| [Étape 19, langue](c_modele_final_sur_mlitw/etape19_langue.md) | Une sonde apprise en anglais marche-t-elle ailleurs ? | Oui, aucun écart de transfert net |
| [Étape 20](c_modele_final_sur_mlitw/etape20_sondes_mlitw.md) | Que donne une sonde linéaire apprise sur ML-ITW ? | 15,8 avec tous les locuteurs d'entraînement |
| [Étape 20, adaptation](c_modele_final_sur_mlitw/etape20_adaptation_sans_etiquettes.md), [contrôle](c_modele_final_sur_mlitw/etape20_controle_extraction.md) | Peut-on s'adapter à ML-ITW sans étiquettes ? | Non, aucun gain au-delà du bruit |
| [Étape 22](c_modele_final_sur_mlitw/etape22_sondes_mlitw_non_lineaires.md) | Et une sonde non linéaire ? | 12,5, et 11,2 en partant de la tête du modèle final |
