## Étape 12, comité des graines et erreurs d'ML-ITW

- ML-ITW : partie diagnostic seulement (la partie finale n'est jamais lue).
- IC 95 % par bootstrap sur les locuteurs (1000 tirages, graine 7030), mêmes tirages pour tous les modèles : les différences sont appariées.
- `tak_lin` : /content/drive/MyDrive/deepfakesDetection/etape7/evaluation/E7_finetuning/scores/evaluation/lin_l8_scl025
- `tak_mlp_comite` : /content/drive/MyDrive/deepfakesDetection/etape12/scores/tak_mlp_comite.parquet
- `coupe8_C2` : /content/drive/MyDrive/deepfakesDetection/etape9/evaluation/E7_finetuning/scores/evaluation/lin_l8_coupe8_C2
- `c8_lin` : /content/drive/MyDrive/deepfakesDetection/etape9/evaluation/E11_tete/scores/l8_scl025.parquet
- `c8_mlp_comite` : /content/drive/MyDrive/deepfakesDetection/etape12/scores/c8_mlp_comite.parquet

### EER (%)

| Modèle | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| tak_lin | 29.4 [23.3 ; 35.4] | 31.9 [23.6 ; 40.5] | 27.6 [20.4 ; 35.5] | 8.3 [6.0 ; 10.5] | 0.5 [0.1 ; 1.5] | 3.4 [2.7 ; 4.4] |
| tak_mlp_comite | 25.8 [20.5 ; 31.4] | 24.2 [17.5 ; 32.3] | 25.6 [18.6 ; 33.9] | 5.7 [3.6 ; 7.4] | 0.8 [0.0 ; 1.1] | 3.0 [2.3 ; 4.0] |
| coupe8_C2 | 26.1 [20.9 ; 31.5] | 28.0 [21.5 ; 34.7] | 25.4 [19.0 ; 33.6] | 6.9 [4.6 ; 9.3] | 1.0 [0.4 ; 1.9] | 1.0 [0.7 ; 1.6] |
| c8_lin | 26.3 [21.1 ; 32.0] | 27.3 [20.6 ; 35.4] | 25.4 [18.9 ; 33.7] | 5.6 [3.9 ; 7.7] | 0.3 [0.1 ; 1.0] | 1.8 [1.2 ; 2.4] |
| c8_mlp_comite | 24.2 [19.1 ; 29.8] | 23.1 [17.2 ; 33.1] | 23.9 [17.7 ; 32.3] | 4.8 [2.8 ; 7.1] | 0.3 [0.0 ; 0.8] | 1.2 [0.8 ; 1.8] |

### Différences appariées (points d'EER, négatif = EER plus bas que la référence)

| Différence | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| tak_lin − coupe8_C2 | +3.2 [1.2 ; 5.1] | +3.9 [0.0 ; 8.4] | +2.2 [0.2 ; 4.3] | +1.4 [0.4 ; 2.4] | -0.5 [-0.9 ; 0.0] | +2.4 [1.6 ; 3.4] |
| tak_lin − c8_lin | +3.0 [1.2 ; 4.7] | +4.6 [0.7 ; 7.9] | +2.2 [0.5 ; 3.6] | +2.7 [1.4 ; 3.9] | +0.1 [-0.0 ; 0.8] | +1.5 [1.0 ; 2.6] |
| tak_mlp_comite − coupe8_C2 | -0.3 [-2.8 ; 2.0] | -3.8 [-8.6 ; 1.1] | +0.2 [-2.3 ; 3.2] | -1.2 [-3.1 ; 0.4] | -0.2 [-1.2 ; 0.0] | +1.9 [1.2 ; 2.8] |
| tak_mlp_comite − c8_lin | -0.5 [-2.2 ; 1.2] | -3.1 [-6.1 ; -0.1] | +0.1 [-2.0 ; 2.2] | +0.0 [-0.9 ; 0.7] | +0.4 [-0.2 ; 0.4] | +1.1 [0.5 ; 2.1] |
| c8_lin − coupe8_C2 | +0.2 [-1.6 ; 1.8] | -0.7 [-3.8 ; 3.0] | +0.1 [-1.7 ; 2.1] | -1.3 [-2.6 ; -0.0] | -0.6 [-1.3 ; -0.2] | +0.8 [0.2 ; 1.2] |
| c8_mlp_comite − coupe8_C2 | -2.0 [-4.4 ; 0.2] | -4.8 [-9.2 ; 1.5] | -1.5 [-3.5 ; 0.9] | -2.1 [-4.1 ; -0.1] | -0.6 [-1.3 ; -0.2] | +0.2 [-0.3 ; 0.7] |
| c8_mlp_comite − c8_lin | -2.2 [-3.6 ; -0.6] | -4.1 [-6.8 ; -0.1] | -1.5 [-3.1 ; 0.3] | -0.9 [-1.7 ; 0.0] | +0.0 [-0.5 ; 0.2] | -0.6 [-1.0 ; 0.0] |

### ML-ITW par plateforme, EER (%)

| Plateforme | Locuteurs | Vrais | Faux | tak_lin | tak_mlp_comite | coupe8_C2 | c8_lin | c8_mlp_comite |
|---|---|---|---|---|---|---|---|---|
| bilibili | 14 | 4263 | 793 | 29.3 | 26.5 | 24.9 [11-39] | 27.3 | 24.7 [11-40] |
| youtube | 19 | 3763 | 186 | 31.8 | 27.4 | 27.3 [22-35] | 29.0 | 29.7 [24-37] |
| x | 20 | 2504 | 695 | 33.6 | 30.3 | 29.3 [19-47] | 28.1 | 27.1 [15-46] |
| facebook | 18 | 1739 | 483 | 33.1 | 28.9 | 27.1 [19-41] | 29.0 | 26.1 [17-42] |
| rednote | 33 | 788 | 1030 | 36.7 | 31.8 | 36.3 [24-49] | 33.6 | 32.3 [20-46] |
| douyin | 5 | 48 | 461 | 13.2 | 11.1 | 6.7 [3-18] | 10.2 | 10.3 [2-26] |
| tiktok | 8 | 182 | 115 | 25.0 | 25.7 | 28.4 [15-48] | 26.7 | 25.5 [15-45] |

\* moins de 4 locuteurs ou une seule classe : EER peu fiable, sans intervalle.

### ML-ITW par plateforme, au seuil unique de chaque modèle : % vrais rejetés / % faux acceptés

Seuil de l'EER global d'ML-ITW de chaque modèle (coupe8_C2 0.9997, c8_mlp_comite 0.9962). Lignes dans l'ordre de la part des erreurs de coupe8_C2.

| Plateforme | coupe8_C2 | c8_mlp_comite |
|---|---|---|
| bilibili | 30.7 / 17.4 | 29.3 / 20.1 |
| youtube | 28.0 / 25.3 | 22.1 / 37.1 |
| x | 14.3 / 46.2 | 15.8 / 36.8 |
| rednote | 48.7 / 22.3 | 45.2 / 17.5 |
| facebook | 16.2 / 46.4 | 17.1 / 42.9 |
| tiktok | 36.3 / 13.9 | 35.7 / 16.5 |
| douyin | 41.7 / 1.5 | 39.6 / 4.1 |

### ML-ITW par langue, EER (%)

| Langue | Locuteurs | Vrais | Faux | tak_lin | tak_mlp_comite | coupe8_C2 | c8_lin | c8_mlp_comite |
|---|---|---|---|---|---|---|---|---|
| chinese | 42 | 4762 | 1873 | 22.2 | 19.8 | 20.7 [12-33] | 20.6 | 19.7 [11-33] |
| english | 36 | 4392 | 1133 | 31.9 | 24.2 | 28.0 [22-35] | 27.3 | 23.1 [17-33] |
| japanese | 9 | 1013 | 35 | 51.4 | 39.9 | 31.8 [17-53] | 37.8 | 41.0 [19-55] |
| portuguese | 6 | 715 | 89 | 37.8 | 41.6 | 36.1 [17-53] | 37.0 | 42.5 [19-57] |
| german | 4 | 449 | 241 | 18.1 | 19.6 | 15.8 [7-42] | 16.7 | 19.9 [7-36] |
| korean | 4 | 577 | 68 | 37.9 | 33.6 | 32.2 [20-41] | 35.4 | 34.1 [18-38] |
| spanish * | 3 | 265 | 159 | 33.0 | 29.8 | 33.3 | 29.2 | 28.8 |
| russian * | 3 | 329 | 35 | 26.1 | 26.1 | 28.4 | 25.5 | 29.9 |
| turkish | 8 | 242 | 62 | 30.4 | 37.1 | 27.6 [12-44] | 19.6 | 24.3 [12-48] |
| hungarian * | 1 | 296 | 3 | 33.6 | 33.4 | 18.5 | 3.0 | 3.2 |
| french * | 2 | 173 | 12 | 68.6 | 72.9 | 75.4 | 73.0 | 67.4 |
| hebrew * | 1 | 36 | 13 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| ukrainian * | 3 | 23 | 17 | 62.0 | 43.1 | 35.0 | 45.3 | 29.9 |
| hindi * | 2 | 15 | 23 | 36.2 | 19.7 | 65.9 | 65.9 | 65.9 |

\* moins de 4 locuteurs ou une seule classe : EER peu fiable, sans intervalle.

### ML-ITW par langue, au seuil unique de chaque modèle : % vrais rejetés / % faux acceptés

Seuil de l'EER global d'ML-ITW de chaque modèle (coupe8_C2 0.9997, c8_mlp_comite 0.9962). Lignes dans l'ordre de la part des erreurs de coupe8_C2.

| Langue | coupe8_C2 | c8_mlp_comite |
|---|---|---|
| chinese | 30.5 / 11.5 | 31.6 / 9.3 |
| english | 26.3 / 29.8 | 19.1 / 29.4 |
| japanese | 38.3 / 25.7 | 31.6 / 42.9 |
| portuguese | 30.5 / 40.4 | 35.8 / 43.8 |
| korean | 27.4 / 35.3 | 29.3 / 36.8 |
| german | 3.1 / 61.0 | 0.9 / 49.4 |
| spanish | 4.5 / 70.4 | 4.2 / 68.6 |
| french | 20.2 / 83.3 | 34.7 / 83.3 |
| turkish | 3.3 / 56.5 | 4.1 / 54.8 |
| russian | 6.7 / 54.3 | 8.2 / 45.7 |
| hindi | 13.3 / 95.7 | 33.3 / 91.3 |
| ukrainian | 17.4 / 82.4 | 13.0 / 70.6 |
| hungarian | 0.3 / 66.7 | 0.3 / 66.7 |
| hebrew | 5.6 / 0.0 | 5.6 / 0.0 |

