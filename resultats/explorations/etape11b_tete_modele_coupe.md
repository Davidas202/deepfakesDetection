## Étape 11, tête de l'étape 8 : capacité du classifieur et regroupement dans le temps

- Réseau de coupe8_C2 figé (couches 1 à 8 fine-tunées), couche 8, 64 600 échantillons. Entraînement : extraits de l8_asv et l8_scl025
  (ASVspoof train ; plus 0,25 % de SpoofCeleb, cinq tirages, probabilités moyennées).
- Têtes : `<ensemble>` tête de l'étape 8 refaite (moyenne dans le temps, régression logistique C = 1) ;
  `_c` même régression, C choisi ; `_mlp_s<graine>` une couche cachée
  de 256 unités (ReLU, Adam, taux 0.001, lots de 256, au plus 100 époques, patience 10) ;
  `l8max_` maximum dans le temps (1 024 nombres) ; `l8ms_` moyenne et écart-type dans le temps (2 048 nombres), régression de l'étape 8.
- Réglages (C, alpha, nombre d'époques) choisis par la perte logistique à classes équilibrées sur des locuteurs de l'entraînement mis de côté
  (20 % des locuteurs de chaque corpus),
  aucun corpus d'évaluation. Têtes finales réentraînées sur tous leurs extraits.
- Scores de l'étape 8 (lin_c8_l8_*) contre têtes de référence refaites : l8_scl025 37050 extraits, écart max 0.00e+00.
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
| scl025_linear | 0.1 | 0.1 : 0.0202 / 0.6 |
| scl025_mlp | 0.1 | 0.1 : 0.0166 / 0.6 |
| l8_scl025_mlp_s0, époques | 36, 24, 23, 34, 34 | |
| l8_scl025_mlp_s1, époques | 22, 34, 20, 32, 23 | |
| l8_scl025_mlp_s2, époques | 17, 28, 45, 56, 20 | |
| l8_scl025_mlp_s3, époques | 29, 30, 11, 29, 32 | |
| l8_scl025_mlp_s4, époques | 38, 42, 18, 12, 27 | |

### EER (%)

| Tête | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| l8_scl025 | 26.3 [21.1 ; 32.0] | 27.3 [20.6 ; 35.4] | 25.4 [18.9 ; 33.7] | 5.6 [3.9 ; 7.7] | 0.3 [0.1 ; 1.0] | 1.8 [1.2 ; 2.4] |
| l8_scl025_c | 25.1 [19.7 ; 30.6] | 25.3 [19.3 ; 33.3] | 24.9 [18.4 ; 32.9] | 5.2 [3.5 ; 7.3] | 0.4 [0.0 ; 1.0] | 1.8 [1.4 ; 2.6] |
| l8_scl025_mlp_s0 | 24.2 [19.2 ; 29.7] | 22.9 [17.0 ; 32.1] | 24.0 [17.7 ; 32.4] | 4.8 [2.8 ; 7.1] | 0.5 [0.0 ; 0.8] | 1.4 [0.9 ; 2.1] |
| l8_scl025_mlp_s1 | 23.7 [18.8 ; 29.3] | 21.9 [15.9 ; 31.6] | 24.0 [17.9 ; 32.2] | 4.8 [2.9 ; 7.1] | 0.8 [0.0 ; 1.2] | 1.2 [0.9 ; 1.6] |
| l8_scl025_mlp_s2 | 24.0 [19.0 ; 29.7] | 23.6 [17.4 ; 33.4] | 23.9 [17.8 ; 32.4] | 4.9 [3.0 ; 7.1] | 0.5 [0.0 ; 0.7] | 1.2 [0.8 ; 1.6] |
| l8_scl025_mlp_s3 | 24.3 [19.2 ; 30.1] | 23.6 [17.5 ; 32.7] | 24.2 [17.8 ; 32.9] | 4.9 [3.0 ; 7.0] | 0.4 [0.0 ; 0.6] | 1.2 [0.9 ; 2.0] |
| l8_scl025_mlp_s4 | 25.0 [19.9 ; 30.7] | 24.8 [18.6 ; 34.5] | 24.5 [18.3 ; 33.0] | 5.0 [3.0 ; 7.5] | 0.3 [0.0 ; 0.9] | 1.4 [0.9 ; 1.8] |
| l8_coupe8_C2 | 26.1 [20.9 ; 31.5] | 28.0 [21.5 ; 34.7] | 25.4 [19.0 ; 33.6] | 6.9 [4.6 ; 9.3] | 1.0 [0.4 ; 1.9] | 1.0 [0.7 ; 1.6] |

### Différences appariées avec la tête de l'étape 8 du même ensemble (points d'EER, négatif = EER plus bas)

| Différence | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| l8_scl025 − l8_coupe8_C2 | +0.2 [-1.6 ; 1.8] | -0.7 [-3.8 ; 3.0] | +0.1 [-1.7 ; 2.1] | -1.3 [-2.6 ; -0.0] | -0.6 [-1.3 ; -0.2] | +0.8 [0.2 ; 1.2] |
| l8_scl025_c − l8_scl025 | -1.2 [-2.5 ; -0.3] | -2.0 [-4.5 ; -0.1] | -0.6 [-1.5 ; 0.1] | -0.5 [-0.7 ; 0.0] | +0.0 [-0.1 ; 0.2] | -0.1 [-0.4 ; 0.5] |
| l8_scl025_c − l8_coupe8_C2 | -1.0 [-3.0 ; 0.7] | -2.7 [-5.7 ; 1.3] | -0.5 [-2.6 ; 1.3] | -1.7 [-3.0 ; -0.3] | -0.6 [-1.3 ; -0.2] | +0.8 [0.3 ; 1.3] |
| l8_scl025_mlp_s0 − l8_scl025 | -2.1 [-3.7 ; -0.6] | -4.3 [-7.0 ; -0.6] | -1.5 [-3.2 ; 0.2] | -0.9 [-1.7 ; 0.0] | +0.1 [-0.5 ; 0.1] | -0.4 [-1.0 ; 0.2] |
| l8_scl025_mlp_s0 − l8_coupe8_C2 | -1.9 [-4.4 ; 0.2] | -5.0 [-9.3 ; 0.6] | -1.4 [-3.3 ; 0.8] | -2.1 [-4.2 ; -0.1] | -0.5 [-1.4 ; -0.2] | +0.4 [-0.2 ; 0.8] |
| l8_scl025_mlp_s1 − l8_scl025 | -2.7 [-4.2 ; -0.9] | -5.4 [-8.8 ; -1.2] | -1.4 [-3.0 ; 0.4] | -0.8 [-1.7 ; 0.1] | +0.5 [-0.2 ; 0.7] | -0.6 [-1.1 ; -0.1] |
| l8_scl025_mlp_s1 − l8_coupe8_C2 | -2.4 [-5.1 ; 0.1] | -6.1 [-10.8 ; 0.1] | -1.3 [-3.5 ; 1.4] | -2.1 [-4.0 ; -0.1] | -0.1 [-1.1 ; 0.0] | +0.2 [-0.3 ; 0.6] |
| l8_scl025_mlp_s2 − l8_scl025 | -2.3 [-3.7 ; -0.7] | -3.7 [-6.4 ; 0.1] | -1.5 [-3.2 ; 0.1] | -0.8 [-1.5 ; 0.0] | +0.1 [-0.5 ; 0.1] | -0.6 [-1.1 ; -0.1] |
| l8_scl025_mlp_s2 − l8_coupe8_C2 | -2.1 [-4.5 ; 0.2] | -4.4 [-9.1 ; 1.6] | -1.4 [-3.4 ; 0.7] | -2.0 [-4.0 ; -0.2] | -0.5 [-1.4 ; -0.2] | +0.2 [-0.3 ; 0.5] |
| l8_scl025_mlp_s3 − l8_scl025 | -2.1 [-3.4 ; -0.6] | -3.7 [-6.5 ; -0.4] | -1.2 [-2.7 ; 0.3] | -0.8 [-1.6 ; 0.1] | +0.0 [-0.6 ; 0.2] | -0.7 [-1.0 ; 0.2] |
| l8_scl025_mlp_s3 − l8_coupe8_C2 | -1.9 [-4.1 ; 0.2] | -4.3 [-8.9 ; 1.0] | -1.2 [-2.9 ; 1.0] | -2.0 [-4.0 ; -0.1] | -0.6 [-1.4 ; -0.2] | +0.2 [-0.3 ; 1.0] |
| l8_scl025_mlp_s4 − l8_scl025 | -1.3 [-2.9 ; 0.3] | -2.5 [-5.8 ; 1.7] | -0.9 [-2.8 ; 1.0] | -0.6 [-1.4 ; 0.3] | +0.0 [-0.2 ; 0.2] | -0.4 [-1.0 ; 0.1] |
| l8_scl025_mlp_s4 − l8_coupe8_C2 | -1.1 [-3.8 ; 1.3] | -3.2 [-8.2 ; 2.8] | -0.9 [-3.2 ; 2.0] | -1.9 [-3.8 ; 0.1] | -0.6 [-1.3 ; -0.2] | +0.4 [-0.2 ; 0.8] |

### Réseau, moyenne [min ; max] sur les graines

| Têtes | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| l8_scl025_mlp (5 graines), EER | 24.2 [23.7 ; 25.0] | 23.4 [21.9 ; 24.8] | 24.1 [23.9 ; 24.5] | 4.9 [4.8 ; 5.0] | 0.5 [0.3 ; 0.8] | 1.3 [1.2 ; 1.4] |
| l8_scl025_mlp (5 graines), différence | -2.1 [-2.7 ; -1.3] | -3.9 [-5.4 ; -2.5] | -1.3 [-1.5 ; -0.9] | -0.8 [-0.9 ; -0.6] | +0.2 [0.0 ; 0.5] | -0.6 [-0.7 ; -0.4] |
