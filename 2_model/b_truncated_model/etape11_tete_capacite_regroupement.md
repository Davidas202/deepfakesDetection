## Étape 11, tête de l'étape 8 : capacité du classifieur et regroupement dans le temps

- Modèle figé Best_LA_model_for_DF.pth, couche 8, 64 600 échantillons. Entraînement : extraits de l8_asv et l8_scl025
  (ASVspoof train ; plus 0,25 % de SpoofCeleb, cinq tirages, probabilités moyennées).
- Têtes : `<ensemble>` tête de l'étape 8 refaite (moyenne dans le temps, régression logistique C = 1) ;
  `_c` même régression, C choisi ; `_mlp_s<graine>` une couche cachée
  de 256 unités (ReLU, Adam, taux 0.001, lots de 256, au plus 100 époques, patience 10) ;
  `l8max_` maximum dans le temps (1 024 nombres) ; `l8ms_` moyenne et écart-type dans le temps (2 048 nombres), régression de l'étape 8.
- Réglages (C, alpha, nombre d'époques) choisis par la perte logistique à classes équilibrées sur des locuteurs de l'entraînement mis de côté
  (20 % des locuteurs de chaque corpus),
  aucun corpus d'évaluation. Têtes finales réentraînées sur tous leurs extraits.
- Scores de l'étape 8 contre têtes de référence refaites : l8_asv 37050 extraits, écart max 6.87e-03; l8_scl025 37050 extraits, écart max 3.16e-03.
- l8_mean recalculé contre l8 en cache : entraînement, écart max 3.62e-04 (moyen 4.69e-07, |l8| moyen 1.247) ; évaluation, écart max 4.02e-02 (moyen 2.15e-04) ; extraits d'évaluation {'regroupements': 37050, 'cache_l8': 37050, 'communs': 37050}.
- ML-ITW : partie diagnostic seulement. Extraits : ML-ITW 17050 extraits (13287 vrais) / 110 locuteurs, ML-ITW anglais 5525 extraits (4392 vrais) / 36 locuteurs, ML-ITW autres langues 11525 extraits (8895 vrais) / 82 locuteurs, In-the-Wild 10000 extraits (6282 vrais) / 54 locuteurs, ASVspoof eval 5000 extraits (516 vrais) / 67 locuteurs, SpoofCeleb eval 5000 extraits (500 vrais) / 40 locuteurs.
- IC 95 % par bootstrap sur les locuteurs (1000 tirages, graine 7030), les mêmes tirages pour
  toutes les têtes : les différences sont appariées.

### Réglage sur les locuteurs mis de côté (moyenne sur les tirages)

| Ensemble | Entraînement | Validation | dont vrais | Locuteurs de validation |
|---|---|---|---|---|
| asv | 4450 | 1130 | 513 | 4 |
| scl025 | 9530 | 2529 | 640 | 95 |

| Tête | Valeur retenue | Par valeur (C ou alpha) : perte logistique équilibrée / EER (%) de validation, moyennes |
|---|---|---|
| asv_linear | 10 | 0.0001 : 0.0324 / 0.0, 0.001 : 0.0073 / 0.0, 0.01 : 0.0017 / 0.0, 0.1 : 0.0005 / 0.0, 1 : 0.0001 / 0.0, 10 : 0.0001 / 0.0 |
| asv_mlp | 0.0001 | 0.0001 : 0.0001 / 0.0, 0.001 : 0.0001 / 0.0, 0.01 : 0.0001 / 0.0, 0.1 : 0.0002 / 0.0, 1 : 0.0007 / 0.0 |
| scl025_linear | 0.1 | 0.0001 : 0.1441 / 5.9, 0.001 : 0.0953 / 3.6, 0.01 : 0.0551 / 1.9, 0.1 : 0.0419 / 1.4, 1 : 0.0459 / 1.4, 10 : 0.0968 / 1.7 |
| scl025_mlp | 0.1 | 0.0001 : 0.0387 / 1.3, 0.001 : 0.0387 / 1.3, 0.01 : 0.0377 / 1.3, 0.1 : 0.0326 / 1.1, 1 : 0.0364 / 1.3 |
| l8_asv_mlp_s0, époques | 100 | |
| l8_asv_mlp_s1, époques | 100 | |
| l8_asv_mlp_s2, époques | 100 | |
| l8_asv_mlp_s3, époques | 100 | |
| l8_asv_mlp_s4, époques | 100 | |
| l8_scl025_mlp_s0, époques | 35, 18, 32, 33, 33 | |
| l8_scl025_mlp_s1, époques | 18, 33, 11, 27, 18 | |
| l8_scl025_mlp_s2, époques | 17, 26, 7, 30, 35 | |
| l8_scl025_mlp_s3, époques | 10, 30, 28, 7, 10 | |
| l8_scl025_mlp_s4, époques | 20, 32, 12, 29, 18 | |

### EER (%)

| Tête | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| l8_asv | 38.7 [32.1 ; 45.0] | 42.8 [34.8 ; 51.7] | 35.9 [27.9 ; 44.4] | 14.0 [10.8 ; 17.1] | 0.5 [0.2 ; 1.0] | 35.9 [33.3 ; 38.6] |
| l8_asv_c | 38.8 [32.2 ; 45.0] | 42.6 [34.8 ; 51.7] | 35.9 [27.9 ; 44.3] | 14.1 [10.9 ; 17.2] | 0.6 [0.2 ; 1.0] | 36.6 [33.7 ; 39.0] |
| l8_asv_mlp_s0 | 38.4 [32.1 ; 45.6] | 43.2 [32.6 ; 54.7] | 36.2 [28.0 ; 44.7] | 12.5 [9.5 ; 15.4] | 0.2 [0.0 ; 0.7] | 25.8 [23.8 ; 28.5] |
| l8_asv_mlp_s1 | 37.1 [30.6 ; 43.8] | 40.7 [32.3 ; 50.3] | 34.6 [26.4 ; 43.4] | 12.6 [9.6 ; 15.2] | 0.4 [0.1 ; 0.7] | 25.2 [23.3 ; 27.9] |
| l8_asv_mlp_s2 | 35.7 [29.5 ; 42.5] | 39.9 [30.6 ; 49.4] | 33.3 [25.3 ; 41.4] | 12.9 [9.9 ; 15.8] | 0.2 [0.0 ; 0.6] | 26.4 [24.2 ; 29.0] |
| l8_asv_mlp_s3 | 36.8 [30.4 ; 43.7] | 40.2 [30.8 ; 50.4] | 34.7 [26.7 ; 43.3] | 13.1 [10.0 ; 16.1] | 0.2 [0.0 ; 0.6] | 29.6 [27.1 ; 31.7] |
| l8_asv_mlp_s4 | 37.1 [30.6 ; 43.8] | 41.2 [31.2 ; 51.7] | 34.7 [27.0 ; 43.2] | 13.0 [10.1 ; 15.9] | 0.4 [0.1 ; 0.7] | 26.5 [23.8 ; 29.1] |
| l8max_asv | 39.4 [32.8 ; 45.9] | 41.5 [33.4 ; 50.5] | 37.8 [29.0 ; 46.8] | 12.3 [9.7 ; 14.9] | 0.7 [0.4 ; 1.0] | 29.7 [26.9 ; 32.9] |
| l8ms_asv | 38.5 [32.5 ; 44.8] | 41.5 [35.3 ; 50.4] | 36.3 [29.0 ; 44.9] | 13.2 [10.3 ; 15.9] | 0.8 [0.4 ; 1.2] | 29.2 [27.0 ; 31.8] |
| l8_scl025 | 29.3 [23.3 ; 35.4] | 31.9 [23.6 ; 40.5] | 27.6 [20.4 ; 35.5] | 8.3 [6.0 ; 10.5] | 0.5 [0.1 ; 1.5] | 3.4 [2.7 ; 4.5] |
| l8_scl025_c | 28.0 [22.2 ; 34.1] | 29.7 [22.6 ; 37.6] | 26.4 [19.4 ; 34.8] | 7.1 [5.1 ; 9.1] | 0.8 [0.0 ; 1.2] | 3.6 [2.6 ; 4.4] |
| l8_scl025_mlp_s0 | 26.3 [20.9 ; 31.7] | 25.5 [18.7 ; 33.2] | 25.8 [18.9 ; 34.2] | 5.2 [3.4 ; 7.1] | 0.6 [0.1 ; 1.2] | 2.8 [2.2 ; 3.6] |
| l8_scl025_mlp_s1 | 25.7 [20.2 ; 31.3] | 22.9 [16.6 ; 31.6] | 25.8 [18.6 ; 33.9] | 5.6 [3.8 ; 7.7] | 0.5 [0.0 ; 1.0] | 3.0 [2.4 ; 4.0] |
| l8_scl025_mlp_s2 | 26.3 [20.8 ; 31.7] | 25.0 [18.1 ; 32.2] | 25.3 [18.2 ; 33.4] | 5.6 [3.8 ; 7.5] | 0.6 [0.0 ; 1.2] | 3.4 [2.4 ; 4.0] |
| l8_scl025_mlp_s3 | 25.6 [20.1 ; 31.1] | 23.4 [16.7 ; 32.0] | 25.5 [18.5 ; 33.9] | 5.8 [3.8 ; 7.7] | 0.6 [0.0 ; 1.0] | 3.2 [2.4 ; 4.0] |
| l8_scl025_mlp_s4 | 26.2 [20.9 ; 31.9] | 25.0 [18.4 ; 32.7] | 25.9 [18.8 ; 34.3] | 5.6 [3.8 ; 7.7] | 0.4 [0.0 ; 1.1] | 3.2 [2.4 ; 3.8] |
| l8max_scl025 | 38.1 [31.7 ; 45.1] | 41.0 [31.4 ; 50.2] | 36.8 [29.2 ; 45.9] | 10.9 [8.8 ; 13.3] | 2.0 [1.2 ; 2.7] | 8.8 [7.6 ; 9.9] |
| l8ms_scl025 | 31.6 [25.5 ; 37.6] | 33.3 [25.4 ; 41.4] | 29.8 [22.2 ; 38.9] | 9.0 [6.9 ; 11.2] | 0.4 [0.0 ; 1.3] | 5.2 [3.9 ; 6.1] |

### Différences appariées avec la tête de l'étape 8 du même ensemble (points d'EER, négatif = EER plus bas)

| Différence | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| l8_asv_c − l8_asv | +0.0 [-0.1 ; 0.1] | -0.2 [-0.3 ; 0.3] | -0.1 [-0.2 ; 0.1] | +0.2 [-0.1 ; 0.2] | +0.0 [-0.0 ; 0.1] | +0.7 [-0.0 ; 0.8] |
| l8_asv_mlp_s0 − l8_asv | -0.3 [-1.3 ; 1.1] | +0.4 [-3.6 ; 4.0] | +0.3 [-0.7 ; 1.2] | -1.5 [-2.4 ; -0.8] | -0.3 [-0.7 ; -0.0] | -10.0 [-11.9 ; -7.8] |
| l8_asv_mlp_s1 − l8_asv | -1.7 [-2.5 ; -0.7] | -2.0 [-4.0 ; -0.7] | -1.3 [-2.4 ; -0.1] | -1.4 [-2.6 ; -0.8] | -0.2 [-0.6 ; 0.0] | -10.7 [-12.5 ; -8.4] |
| l8_asv_mlp_s2 − l8_asv | -3.0 [-4.1 ; -1.7] | -2.9 [-5.7 ; -1.5] | -2.6 [-4.2 ; -1.4] | -1.1 [-1.9 ; -0.5] | -0.4 [-0.7 ; -0.0] | -9.5 [-11.2 ; -7.6] |
| l8_asv_mlp_s3 − l8_asv | -1.9 [-3.2 ; -0.5] | -2.6 [-5.9 ; 0.7] | -1.3 [-2.3 ; -0.2] | -0.8 [-1.8 ; -0.3] | -0.4 [-0.8 ; -0.1] | -6.3 [-8.2 ; -4.8] |
| l8_asv_mlp_s4 − l8_asv | -1.7 [-3.1 ; -0.4] | -1.5 [-4.9 ; 1.1] | -1.2 [-2.4 ; 0.1] | -0.9 [-2.1 ; -0.3] | -0.2 [-0.6 ; 0.0] | -9.4 [-11.2 ; -7.8] |
| l8max_asv − l8_asv | +0.6 [-1.3 ; 3.1] | -1.3 [-4.4 ; 1.6] | +1.9 [-0.3 ; 5.0] | -1.7 [-3.3 ; -0.6] | +0.2 [-0.3 ; 0.5] | -6.2 [-8.4 ; -4.1] |
| l8ms_asv − l8_asv | -0.2 [-2.8 ; 2.4] | -1.3 [-7.9 ; 4.2] | +0.4 [-2.3 ; 3.1] | -0.8 [-2.3 ; 0.3] | +0.2 [-0.1 ; 0.6] | -6.6 [-8.5 ; -4.7] |
| l8_scl025_c − l8_scl025 | -1.3 [-2.0 ; -0.5] | -2.2 [-4.2 ; -0.2] | -1.2 [-1.9 ; 0.1] | -1.2 [-1.8 ; -0.6] | +0.3 [-0.5 ; 0.0] | +0.2 [-0.5 ; 0.6] |
| l8_scl025_mlp_s0 − l8_scl025 | -3.1 [-5.2 ; -0.8] | -6.4 [-11.1 ; -0.5] | -1.8 [-3.6 ; 0.4] | -3.2 [-4.6 ; -1.7] | +0.1 [-0.6 ; 0.4] | -0.5 [-1.4 ; 0.1] |
| l8_scl025_mlp_s1 − l8_scl025 | -3.6 [-5.8 ; -1.5] | -8.9 [-13.3 ; -3.1] | -1.9 [-3.6 ; -0.0] | -2.7 [-4.1 ; -1.2] | +0.1 [-0.7 ; 0.2] | -0.4 [-1.2 ; 0.4] |
| l8_scl025_mlp_s2 − l8_scl025 | -3.1 [-5.2 ; -1.2] | -6.9 [-11.2 ; -1.8] | -2.3 [-4.0 ; -0.2] | -2.7 [-4.0 ; -1.3] | +0.1 [-0.6 ; 0.2] | +0.0 [-1.0 ; 0.4] |
| l8_scl025_mlp_s3 − l8_scl025 | -3.8 [-6.4 ; -1.5] | -8.5 [-13.6 ; -1.9] | -2.1 [-3.7 ; -0.1] | -2.6 [-4.2 ; -1.1] | +0.2 [-0.8 ; 0.1] | -0.2 [-1.1 ; 0.4] |
| l8_scl025_mlp_s4 − l8_scl025 | -3.2 [-5.3 ; -1.1] | -6.9 [-11.6 ; -1.1] | -1.8 [-3.4 ; 0.2] | -2.7 [-4.1 ; -1.2] | -0.0 [-0.7 ; 0.0] | -0.1 [-1.1 ; 0.5] |
| l8max_scl025 − l8_scl025 | +8.8 [5.1 ; 13.5] | +9.1 [1.4 ; 16.9] | +9.2 [6.4 ; 13.1] | +2.6 [0.9 ; 4.6] | +1.5 [0.4 ; 1.8] | +5.4 [3.9 ; 6.5] |
| l8ms_scl025 − l8_scl025 | +2.3 [-0.7 ; 5.6] | +1.4 [-4.0 ; 8.3] | +2.1 [-0.0 ; 5.8] | +0.7 [-0.8 ; 2.4] | -0.0 [-0.8 ; 0.4] | +1.8 [0.6 ; 2.5] |

### Réseau, moyenne [min ; max] sur les graines

| Têtes | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| l8_asv_mlp (5 graines), EER | 37.0 [35.7 ; 38.4] | 41.0 [39.9 ; 43.2] | 34.7 [33.3 ; 36.2] | 12.8 [12.5 ; 13.1] | 0.3 [0.2 ; 0.4] | 26.7 [25.2 ; 29.6] |
| l8_asv_mlp (5 graines), différence | -1.7 [-3.0 ; -0.3] | -1.7 [-2.9 ; 0.4] | -1.2 [-2.6 ; 0.3] | -1.2 [-1.5 ; -0.8] | -0.3 [-0.4 ; -0.2] | -9.2 [-10.7 ; -6.3] |
| l8_scl025_mlp (5 graines), EER | 26.0 [25.6 ; 26.3] | 24.4 [22.9 ; 25.5] | 25.7 [25.3 ; 25.9] | 5.6 [5.2 ; 5.8] | 0.6 [0.4 ; 0.6] | 3.1 [2.8 ; 3.4] |
| l8_scl025_mlp (5 graines), différence | -3.3 [-3.8 ; -3.1] | -7.5 [-8.9 ; -6.4] | -2.0 [-2.3 ; -1.8] | -2.8 [-3.2 ; -2.6] | +0.1 [-0.0 ; 0.2] | -0.2 [-0.5 ; 0.0] |
