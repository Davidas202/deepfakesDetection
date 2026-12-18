## Étape 11, tête de l'étape 8 : capacité du classifieur et regroupement dans le temps

- Réseau de coupe8_C2_s2 figé (couches 1 à 8 fine-tunées, graine 2), couche 8, 64 600 échantillons. Entraînement : extraits de l8_asv et l8_scl025
  (ASVspoof train ; plus 0,25 % de SpoofCeleb, cinq tirages, probabilités moyennées).
- Têtes : `<ensemble>` tête de l'étape 8 refaite (moyenne dans le temps, régression logistique C = 1) ;
  `_c` même régression, C choisi ; `_mlp_s<graine>` une couche cachée
  de 256 unités (ReLU, Adam, taux 0.001, lots de 256, au plus 100 époques, patience 10) ;
  `l8max_` maximum dans le temps (1 024 nombres) ; `l8ms_` moyenne et écart-type dans le temps (2 048 nombres), régression de l'étape 8.
- Réglages (C, alpha, nombre d'époques) choisis par la perte logistique à classes équilibrées sur des locuteurs de l'entraînement mis de côté
  (20 % des locuteurs de chaque corpus),
  aucun corpus d'évaluation. Têtes finales réentraînées sur tous leurs extraits.
- Scores de l'étape 8 (lin_l8_*) contre têtes de référence refaites : —.
- l8_mean recalculé contre l8 en cache : —.
- ML-ITW : partie diagnostic seulement. Extraits : ML-ITW 17050 extraits (13287 vrais) / 110 locuteurs, ML-ITW anglais 5525 extraits (4392 vrais) / 36 locuteurs, ML-ITW autres langues 11525 extraits (8895 vrais) / 82 locuteurs, In-the-Wild 10000 extraits (6282 vrais) / 54 locuteurs, ASVspoof eval 5000 extraits (516 vrais) / 67 locuteurs, SpoofCeleb eval 5000 extraits (500 vrais) / 40 locuteurs.
- IC 95 % par bootstrap sur les locuteurs (1000 tirages, graine 7030), les mêmes tirages pour
  toutes les têtes : les différences sont appariées.

### Réglage sur les locuteurs mis de côté (moyenne sur les tirages)

| Ensemble | Entraînement | Validation | dont vrais | Locuteurs de validation |
|---|---|---|---|---|
| scl025 | 9530 | 2529 | 640 | 95 |

| Tête | Valeur retenue | Par valeur (C ou alpha) : perte logistique équilibrée / EER (%) de validation, moyennes |
|---|---|---|
| scl025_linear | 0.1 | 0.1 : 0.0239 / 0.8 |
| scl025_mlp | 0.1 | 0.1 : 0.0182 / 0.6 |
| l8_scl025_mlp_s0, époques | 30, 30, 24, 33, 36 | |
| l8_scl025_mlp_s1, époques | 20, 53, 23, 32, 19 | |
| l8_scl025_mlp_s2, époques | 15, 26, 44, 36, 13 | |
| l8_scl025_mlp_s3, époques | 29, 31, 11, 27, 21 | |
| l8_scl025_mlp_s4, époques | 37, 40, 18, 14, 21 | |

### EER (%)

| Tête | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| l8_scl025 | 26.6 [21.1 ; 32.2] | 26.9 [20.4 ; 35.2] | 26.0 [19.2 ; 34.2] | 6.5 [4.5 ; 8.3] | 0.3 [0.0 ; 1.0] | 1.8 [1.4 ; 2.5] |
| l8_scl025_c | 25.4 [20.1 ; 31.0] | 24.8 [18.7 ; 32.9] | 25.3 [18.8 ; 33.6] | 5.8 [3.9 ; 7.6] | 0.3 [0.0 ; 1.0] | 2.0 [1.6 ; 2.8] |
| l8_scl025_mlp_s0 | 24.8 [19.7 ; 30.5] | 24.1 [18.0 ; 33.7] | 24.6 [17.8 ; 33.2] | 5.6 [3.5 ; 7.6] | 0.5 [0.1 ; 0.8] | 2.4 [1.2 ; 3.0] |
| l8_scl025_mlp_s1 | 23.9 [19.0 ; 29.7] | 22.0 [15.5 ; 31.8] | 24.7 [18.2 ; 33.1] | 5.1 [3.1 ; 7.2] | 0.6 [0.0 ; 1.0] | 1.6 [1.0 ; 1.9] |
| l8_scl025_mlp_s2 | 23.9 [18.9 ; 29.8] | 23.1 [16.3 ; 32.9] | 24.1 [17.8 ; 32.5] | 5.3 [3.3 ; 7.7] | 0.3 [0.0 ; 0.8] | 1.4 [1.0 ; 1.9] |
| l8_scl025_mlp_s3 | 23.6 [18.7 ; 29.2] | 21.8 [15.3 ; 31.3] | 24.1 [17.9 ; 32.8] | 5.2 [3.2 ; 7.5] | 0.4 [0.0 ; 0.8] | 1.5 [1.2 ; 2.3] |
| l8_scl025_mlp_s4 | 24.6 [19.6 ; 30.3] | 23.8 [16.9 ; 34.0] | 24.6 [18.4 ; 33.4] | 5.2 [3.1 ; 7.5] | 0.3 [0.0 ; 0.9] | 1.7 [1.1 ; 1.9] |
| l8_coupe8_C2_s2 | 24.7 [19.5 ; 30.0] | 25.1 [18.6 ; 32.9] | 24.5 [18.1 ; 32.5] | 6.5 [4.4 ; 8.8] | 0.6 [0.4 ; 1.0] | 1.6 [1.0 ; 2.0] |

### Différences appariées avec la tête de l'étape 8 du même ensemble (points d'EER, négatif = EER plus bas)

| Différence | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| l8_scl025 − l8_coupe8_C2_s2 | +1.9 [0.4 ; 3.4] | +1.9 [-1.0 ; 5.1] | +1.5 [-0.3 ; 3.5] | +0.0 [-1.0 ; 0.8] | -0.3 [-0.7 ; 0.2] | +0.2 [-0.1 ; 0.9] |
| l8_scl025_c − l8_scl025 | -1.2 [-2.3 ; -0.2] | -2.1 [-4.2 ; -0.3] | -0.7 [-1.5 ; 0.2] | -0.7 [-1.2 ; -0.2] | +0.0 [-0.1 ; 0.2] | +0.3 [-0.3 ; 0.6] |
| l8_scl025_c − l8_coupe8_C2_s2 | +0.7 [-1.0 ; 2.3] | -0.3 [-3.8 ; 3.4] | +0.8 [-0.9 ; 2.8] | -0.7 [-1.6 ; 0.2] | -0.3 [-0.7 ; 0.3] | +0.4 [0.0 ; 1.2] |
| l8_scl025_mlp_s0 − l8_scl025 | -1.7 [-3.3 ; -0.3] | -2.9 [-5.8 ; 0.9] | -1.4 [-3.3 ; 0.5] | -0.9 [-1.8 ; 0.0] | +0.2 [-0.5 ; 0.4] | +0.6 [-0.6 ; 1.0] |
| l8_scl025_mlp_s0 − l8_coupe8_C2_s2 | +0.1 [-2.0 ; 2.2] | -1.0 [-5.5 ; 3.4] | +0.1 [-1.9 ; 3.0] | -0.9 [-2.6 ; 0.4] | -0.1 [-0.6 ; 0.2] | +0.8 [-0.3 ; 1.5] |
| l8_scl025_mlp_s1 − l8_scl025 | -2.6 [-4.3 ; -0.9] | -5.0 [-8.6 ; -0.7] | -1.3 [-2.8 ; 0.4] | -1.4 [-2.4 ; -0.2] | +0.3 [-0.2 ; 0.3] | -0.2 [-1.0 ; 0.2] |
| l8_scl025_mlp_s1 − l8_coupe8_C2_s2 | -0.8 [-2.9 ; 1.5] | -3.1 [-7.8 ; 1.3] | +0.1 [-1.9 ; 2.9] | -1.4 [-3.2 ; 0.2] | -0.1 [-0.8 ; 0.3] | +0.0 [-0.6 ; 0.6] |
| l8_scl025_mlp_s2 − l8_scl025 | -2.6 [-4.3 ; -0.8] | -3.9 [-7.6 ; 0.4] | -1.9 [-3.7 ; -0.0] | -1.2 [-2.1 ; -0.1] | +0.0 [-0.4 ; 0.2] | -0.4 [-1.0 ; 0.1] |
| l8_scl025_mlp_s2 − l8_coupe8_C2_s2 | -0.8 [-2.8 ; 1.3] | -2.0 [-6.9 ; 2.6] | -0.4 [-2.1 ; 1.5] | -1.2 [-2.9 ; 0.4] | -0.3 [-0.7 ; 0.2] | -0.2 [-0.6 ; 0.6] |
| l8_scl025_mlp_s3 − l8_scl025 | -3.0 [-4.6 ; -1.3] | -5.2 [-8.9 ; -1.0] | -2.0 [-3.3 ; -0.1] | -1.3 [-2.2 ; -0.1] | +0.1 [-0.3 ; 0.3] | -0.2 [-0.8 ; 0.4] |
| l8_scl025_mlp_s3 − l8_coupe8_C2_s2 | -1.2 [-3.1 ; 0.9] | -3.3 [-8.2 ; 1.5] | -0.5 [-1.9 ; 1.7] | -1.3 [-2.9 ; 0.4] | -0.3 [-0.6 ; 0.2] | -0.0 [-0.5 ; 0.9] |
| l8_scl025_mlp_s4 − l8_scl025 | -2.0 [-3.7 ; -0.3] | -3.2 [-7.0 ; 1.5] | -1.4 [-2.9 ; 0.6] | -1.3 [-2.3 ; -0.2] | -0.0 [-0.2 ; 0.1] | -0.1 [-0.9 ; 0.2] |
| l8_scl025_mlp_s4 − l8_coupe8_C2_s2 | -0.1 [-2.2 ; 2.1] | -1.3 [-6.6 ; 3.6] | +0.0 [-1.5 ; 2.6] | -1.3 [-3.1 ; 0.4] | -0.4 [-0.7 ; 0.2] | +0.1 [-0.5 ; 0.7] |

### Réseau, moyenne [min ; max] sur les graines

| Têtes | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| l8_scl025_mlp (5 graines), EER | 24.2 [23.6 ; 24.8] | 22.9 [21.8 ; 24.1] | 24.4 [24.1 ; 24.7] | 5.3 [5.1 ; 5.6] | 0.4 [0.3 ; 0.6] | 1.7 [1.4 ; 2.4] |
| l8_scl025_mlp (5 graines), différence | -2.4 [-3.0 ; -1.7] | -4.0 [-5.2 ; -2.9] | -1.6 [-2.0 ; -1.3] | -1.2 [-1.4 ; -0.9] | +0.1 [-0.0 ; 0.3] | -0.0 [-0.4 ; 0.6] |
