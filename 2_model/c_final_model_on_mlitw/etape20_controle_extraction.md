## Étape 20, contrôle de l'extraction 7a de l'étape 19 (couche 8 de c8_mlp_temoin, ML-ITW diagnostic)

- 17050 extraits. Écart = |score de la tête sur la couche 8 extraite (étape 19) − score du modèle (étape 14)|.

| Médiane | 90 % | 99 % | 99,9 % | Maximum | Extraits > 1e-2 | Extraits > 5e-3 |
|---|---|---|---|---|---|---|
| 1.47e-03 | 3.91e-03 | 6.99e-03 | 1.13e-02 | 2.18e-02 | 34 | 728 |

- Échelle : écart-type des scores du modèle 6.59, l'écart maximal en vaut 0.33 %. EER avec les scores du modèle 21.8 %, avec les scores de la couche 8 extraite 21.8 % (différence +0.00 point).

- Tête recalculée sur CPU à partir de la couche 8 en cache : écart maximal 3.81e-06 avec le score écrit à l'extraction (la tête n'y est pour rien si cet écart est minuscule).

- Corrélation de rang de l'écart avec la durée : -0.04, avec le niveau : -0.24. Écart médian, extraits plus courts que l'entrée (répétés) : 1.50e-03 (10272 extraits), autres : 1.41e-03.

Les 15 extraits les plus éloignés

| uid | label | language | platform | score_modele | score_extrait | ecart | duree_s | niveau_dbfs |
|---|---|---|---|---|---|---|---|---|
| mlitw/360 | 1 | chinese | bilibili | -4.166 | -4.144 | 0.02176 | 3.02 | -20.65 |
| mlitw/19822 | 0 | english | tiktok | -8.182 | -8.163 | 0.01901 | 4.068 | -30.29 |
| mlitw/12980 | 0 | chinese | rednote | -6.347 | -6.33 | 0.0172 | 3.684 | -15.75 |
| mlitw/7720 | 0 | english | x | 2.963 | 2.98 | 0.01635 | 3.044 | -22.98 |
| mlitw/12958 | 0 | english | x | 7.294 | 7.31 | 0.01598 | 3.108 | -22.29 |
| mlitw/21489 | 0 | chinese | rednote | -2.56 | -2.575 | 0.01523 | 2.34 | -16.54 |
| mlitw/1153 | 1 | english | youtube | 10.4 | 10.39 | 0.01357 | 4.132 | -35.4 |
| mlitw/22104 | 1 | japanese | youtube | 12.4 | 12.41 | 0.01286 | 7.872 | -30.57 |
| mlitw/20621 | 1 | chinese | x | 10.69 | 10.68 | 0.01239 | 2.34 | -31.83 |
| mlitw/18160 | 0 | chinese | rednote | -4.118 | -4.105 | 0.01212 | 2.308 | -19.9 |
| mlitw/19757 | 1 | chinese | x | 10.5 | 10.51 | 0.01195 | 3.204 | -29.71 |
| mlitw/13852 | 1 | english | youtube | 2.005 | 2.017 | 0.01179 | 4.708 | -37.55 |
| mlitw/12937 | 0 | english | facebook | 7.751 | 7.763 | 0.01161 | 2.436 | -21.72 |
| mlitw/1977 | 0 | chinese | bilibili | 1.927 | 1.916 | 0.01157 | 3.108 | -22.65 |
| mlitw/16811 | 1 | french | x | 9.263 | 9.275 | 0.01148 | 2.82 | -35.51 |
