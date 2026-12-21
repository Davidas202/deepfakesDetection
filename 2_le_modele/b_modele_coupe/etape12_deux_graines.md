## Étape 12, deux graines de coupe8_C2

- ML-ITW : partie diagnostic seulement (la partie finale n'est jamais lue).
- IC 95 % par bootstrap sur les locuteurs (1000 tirages, graine 7030), mêmes tirages pour tous les modèles : les différences sont appariées.
- `coupe8_C2` : /content/drive/MyDrive/deepfakesDetection/etape9/evaluation/E7_finetuning/scores/evaluation/lin_l8_coupe8_C2
- `coupe8_C2_s2` : /content/drive/MyDrive/deepfakesDetection/etape12/evaluation_coupe8_C2_s2/E7_finetuning/scores/evaluation/lin_l8_coupe8_C2_s2
- `c8_lin` : /content/drive/MyDrive/deepfakesDetection/etape9/evaluation/E11_tete/scores/l8_scl025.parquet
- `c8s2_lin` : /content/drive/MyDrive/deepfakesDetection/etape12/evaluation_coupe8_C2_s2/E11_tete/scores/l8_scl025.parquet
- `c8_mlp_comite` : /content/drive/MyDrive/deepfakesDetection/etape12/scores/c8_mlp_comite.parquet
- `c8s2_mlp_comite` : /content/drive/MyDrive/deepfakesDetection/etape12/scores/c8s2_mlp_comite.parquet

### EER (%)

| Modèle | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| coupe8_C2 | 26.1 [20.9 ; 31.5] | 28.0 [21.5 ; 34.7] | 25.4 [19.0 ; 33.6] | 6.9 [4.6 ; 9.3] | 1.0 [0.4 ; 1.9] | 1.0 [0.7 ; 1.6] |
| coupe8_C2_s2 | 24.7 [19.5 ; 30.0] | 25.1 [18.6 ; 32.9] | 24.5 [18.1 ; 32.5] | 6.5 [4.4 ; 8.8] | 0.6 [0.4 ; 1.0] | 1.6 [1.0 ; 2.0] |
| c8_lin | 26.3 [21.1 ; 32.0] | 27.3 [20.6 ; 35.4] | 25.4 [18.9 ; 33.7] | 5.6 [3.9 ; 7.7] | 0.3 [0.1 ; 1.0] | 1.8 [1.2 ; 2.4] |
| c8s2_lin | 26.6 [21.1 ; 32.2] | 26.9 [20.4 ; 35.2] | 26.0 [19.2 ; 34.2] | 6.5 [4.5 ; 8.3] | 0.3 [0.0 ; 1.0] | 1.8 [1.4 ; 2.5] |
| c8_mlp_comite | 24.2 [19.1 ; 29.8] | 23.1 [17.2 ; 33.1] | 23.9 [17.7 ; 32.3] | 4.8 [2.8 ; 7.1] | 0.3 [0.0 ; 0.8] | 1.2 [0.8 ; 1.8] |
| c8s2_mlp_comite | 24.0 [19.1 ; 29.7] | 22.7 [16.0 ; 32.6] | 24.2 [17.8 ; 32.9] | 5.2 [3.2 ; 7.5] | 0.3 [0.0 ; 0.8] | 1.8 [1.1 ; 2.1] |

### Différences appariées (points d'EER, négatif = EER plus bas que la référence)

| Différence | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| coupe8_C2_s2 − coupe8_C2 | -1.4 [-2.6 ; -0.5] | -2.9 [-5.5 ; 0.4] | -0.8 [-1.8 ; -0.0] | -0.4 [-1.1 ; 0.4] | -0.3 [-1.1 ; 0.0] | +0.6 [-0.1 ; 0.8] |
| c8_lin − coupe8_C2 | +0.2 [-1.6 ; 1.8] | -0.7 [-3.8 ; 3.0] | +0.1 [-1.7 ; 2.1] | -1.3 [-2.6 ; -0.0] | -0.6 [-1.3 ; -0.2] | +0.8 [0.2 ; 1.2] |
| c8_lin − coupe8_C2_s2 | +1.6 [0.1 ; 3.2] | +2.2 [-0.5 ; 5.3] | +0.9 [-0.8 ; 3.0] | -0.8 [-1.9 ; 0.1] | -0.3 [-0.7 ; 0.2] | +0.3 [-0.2 ; 0.9] |
| c8s2_lin − coupe8_C2 | +0.5 [-1.3 ; 2.1] | -1.0 [-4.3 ; 2.9] | +0.6 [-1.2 ; 2.5] | -0.4 [-1.7 ; 0.8] | -0.7 [-1.3 ; -0.2] | +0.7 [0.3 ; 1.4] |
| c8s2_lin − coupe8_C2_s2 | +1.9 [0.4 ; 3.4] | +1.9 [-1.0 ; 5.1] | +1.5 [-0.3 ; 3.5] | +0.0 [-1.0 ; 0.8] | -0.3 [-0.7 ; 0.2] | +0.2 [-0.1 ; 0.9] |
| c8_mlp_comite − coupe8_C2 | -2.0 [-4.4 ; 0.2] | -4.8 [-9.2 ; 1.5] | -1.5 [-3.5 ; 0.9] | -2.1 [-4.1 ; -0.1] | -0.6 [-1.3 ; -0.2] | +0.2 [-0.3 ; 0.7] |
| c8_mlp_comite − coupe8_C2_s2 | -0.5 [-2.5 ; 1.4] | -1.9 [-6.1 ; 2.5] | -0.6 [-2.5 ; 1.9] | -1.7 [-3.5 ; -0.0] | -0.3 [-0.7 ; 0.1] | -0.4 [-0.8 ; 0.4] |
| c8s2_mlp_comite − coupe8_C2 | -2.1 [-4.7 ; 0.2] | -5.3 [-10.7 ; 1.1] | -1.2 [-3.0 ; 1.0] | -1.7 [-3.7 ; 0.3] | -0.7 [-1.4 ; -0.2] | +0.8 [-0.0 ; 1.1] |
| c8s2_mlp_comite − coupe8_C2_s2 | -0.7 [-2.8 ; 1.3] | -2.4 [-7.1 ; 2.0] | -0.4 [-1.9 ; 1.9] | -1.3 [-3.0 ; 0.3] | -0.4 [-0.7 ; 0.2] | +0.2 [-0.5 ; 0.8] |

### ML-ITW par plateforme, EER (%)

| Plateforme | Locuteurs | Vrais | Faux | coupe8_C2 | coupe8_C2_s2 | c8_lin | c8s2_lin | c8_mlp_comite | c8s2_mlp_comite |
|---|---|---|---|---|---|---|---|---|---|
| bilibili | 14 | 4263 | 793 | 24.9 | 24.7 | 27.3 | 27.4 | 24.7 [11-40] | 24.9 [11-40] |
| youtube | 19 | 3763 | 186 | 27.3 | 27.5 | 29.0 | 29.1 | 29.7 [24-37] | 28.0 [23-34] |
| x | 20 | 2504 | 695 | 29.3 | 25.5 | 28.1 | 28.4 | 27.1 [15-46] | 26.9 [14-46] |
| facebook | 18 | 1739 | 483 | 27.1 | 26.1 | 29.0 | 28.7 | 26.1 [17-42] | 26.1 [17-41] |
| rednote | 33 | 788 | 1030 | 36.3 | 35.1 | 33.6 | 34.8 | 32.3 [20-46] | 34.2 [21-47] |
| douyin | 5 | 48 | 461 | 6.7 | 8.3 | 10.2 | 10.0 | 10.3 [2-26] | 10.3 [3-24] |
| tiktok | 8 | 182 | 115 | 28.4 | 25.7 | 26.7 | 26.0 | 25.5 [15-45] | 24.3 [15-43] |

\* moins de 4 locuteurs ou une seule classe : EER peu fiable, sans intervalle.

### ML-ITW par plateforme, au seuil unique de chaque modèle : % vrais rejetés / % faux acceptés

Seuil de l'EER global d'ML-ITW de chaque modèle (c8_mlp_comite 0.9962, c8s2_mlp_comite 0.9965). Lignes dans l'ordre de la part des erreurs de c8_mlp_comite.

| Plateforme | c8_mlp_comite | c8s2_mlp_comite |
|---|---|---|
| bilibili | 29.3 / 20.1 | 29.5 / 19.8 |
| youtube | 22.1 / 37.1 | 21.2 / 34.4 |
| x | 15.8 / 36.8 | 15.9 / 33.7 |
| rednote | 45.2 / 17.5 | 45.9 / 19.0 |
| facebook | 17.1 / 42.9 | 17.1 / 44.3 |
| tiktok | 35.7 / 16.5 | 35.2 / 14.8 |
| douyin | 39.6 / 4.1 | 33.3 / 4.6 |

### ML-ITW par langue, EER (%)

| Langue | Locuteurs | Vrais | Faux | coupe8_C2 | coupe8_C2_s2 | c8_lin | c8s2_lin | c8_mlp_comite | c8s2_mlp_comite |
|---|---|---|---|---|---|---|---|---|---|
| chinese | 42 | 4762 | 1873 | 20.7 | 20.4 | 20.6 | 21.0 | 19.7 [11-33] | 19.9 [11-34] |
| english | 36 | 4392 | 1133 | 28.0 | 25.1 | 27.3 | 26.9 | 23.1 [17-33] | 22.7 [16-33] |
| japanese | 9 | 1013 | 35 | 31.8 | 32.0 | 37.8 | 42.5 | 41.0 [19-55] | 37.8 [19-53] |
| portuguese | 6 | 715 | 89 | 36.1 | 33.8 | 37.0 | 38.9 | 42.5 [19-57] | 41.9 [19-55] |
| german | 4 | 449 | 241 | 15.8 | 14.7 | 16.7 | 16.9 | 19.9 [7-36] | 20.0 [6-33] |
| korean | 4 | 577 | 68 | 32.2 | 34.3 | 35.4 | 33.7 | 34.1 [18-38] | 32.5 [23-37] |
| spanish * | 3 | 265 | 159 | 33.3 | 27.6 | 29.2 | 27.9 | 28.8 | 29.5 |
| russian * | 3 | 329 | 35 | 28.4 | 23.1 | 25.5 | 25.5 | 29.9 | 26.8 |
| turkish | 8 | 242 | 62 | 27.6 | 24.3 | 19.6 | 24.3 | 24.3 [12-48] | 24.7 [9-46] |
| hungarian * | 1 | 296 | 3 | 18.5 | 1.5 | 3.0 | 1.4 | 3.2 | 4.2 |
| french * | 2 | 173 | 12 | 75.4 | 75.4 | 73.0 | 73.6 | 67.4 | 65.1 |
| hebrew * | 1 | 36 | 13 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| ukrainian * | 3 | 23 | 17 | 35.0 | 29.9 | 45.3 | 54.7 | 29.9 | 29.9 |
| hindi * | 2 | 15 | 23 | 65.9 | 68.1 | 65.9 | 54.9 | 65.9 | 54.9 |

\* moins de 4 locuteurs ou une seule classe : EER peu fiable, sans intervalle.

### ML-ITW par langue, au seuil unique de chaque modèle : % vrais rejetés / % faux acceptés

Seuil de l'EER global d'ML-ITW de chaque modèle (c8_mlp_comite 0.9962, c8s2_mlp_comite 0.9965). Lignes dans l'ordre de la part des erreurs de c8_mlp_comite.

| Langue | c8_mlp_comite | c8s2_mlp_comite |
|---|---|---|
| chinese | 31.6 / 9.3 | 31.5 / 9.6 |
| english | 19.1 / 29.4 | 18.5 / 27.7 |
| japanese | 31.6 / 42.9 | 33.0 / 40.0 |
| portuguese | 35.8 / 43.8 | 35.4 / 44.9 |
| korean | 29.3 / 36.8 | 28.4 / 33.8 |
| german | 0.9 / 49.4 | 1.1 / 55.6 |
| spanish | 4.2 / 68.6 | 4.5 / 67.3 |
| french | 34.7 / 83.3 | 39.9 / 75.0 |
| turkish | 4.1 / 54.8 | 2.9 / 56.5 |
| russian | 8.2 / 45.7 | 7.6 / 45.7 |
| hindi | 33.3 / 91.3 | 20.0 / 78.3 |
| ukrainian | 13.0 / 70.6 | 17.4 / 64.7 |
| hungarian | 0.3 / 66.7 | 0.3 / 66.7 |
| hebrew | 5.6 / 0.0 | 8.3 / 0.0 |

