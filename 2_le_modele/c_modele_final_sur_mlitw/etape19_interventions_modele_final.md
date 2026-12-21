## Étape 19, bloc A : interventions sur le modèle final

- Extraits : ML-ITW 1000 vrais / 1000 faux (102 locuteurs), In-the-Wild 1000 vrais / 1000 faux (54 locuteurs), SpoofCeleb eval 500 vrais / 1000 faux (40 locuteurs), ASVspoof eval 1000 vrais / 1000 faux (67 locuteurs). ASVspoof eval, In-the-Wild et ML-ITW diagnostic sont ceux de l'étape 5 ; SpoofCeleb eval remplace SpoofCeleb train (les extraits SpoofCeleb train de l'étape 5 sont tous dans la liste C2).
- Conditions de l'étape 5, même code (bruit blanc à 20 dB de RSB). Δ = EER(condition) − EER(ref), en points.
- IC 95 % par bootstrap sur les locuteurs (1000 tirages, graine 7030), mêmes tirages pour toutes les conditions et tous les modèles d'un corpus : Δ et différences de Δ appariés.
- Règle fixée avant les résultats, sur ML-ITW : « réagit » si |Δ| > 1.4 point et IC de Δ sans 0 ; sinon « pas au-delà du bruit ».
- Scores de l'étape 5 repris pour : Best_LA_model_for_DF.

### EER sans intervention (ref), %

| Modèle | ML-ITW | In-the-Wild | SpoofCeleb eval | ASVspoof eval |
|---|---|---|---|---|
| Best_LA_model_for_DF | 49.0 [41.8 ; 55.0] | 14.5 [11.0 ; 18.4] | 33.4 [30.6 ; 36.3] | 0.2 [0.0 ; 0.3] |
| C2 | 37.1 [30.8 ; 42.8] | 6.5 [3.8 ; 10.3] | 2.2 [1.5 ; 3.1] | 1.3 [0.9 ; 2.1] |
| coupe8_C2 | 31.2 [25.3 ; 36.7] | 7.3 [4.7 ; 10.3] | 1.0 [0.5 ; 1.6] | 1.2 [0.6 ; 2.3] |
| c8_mlp_temoin | 26.7 [20.7 ; 32.5] | 5.6 [3.3 ; 8.6] | 1.4 [0.7 ; 1.9] | 0.5 [0.2 ; 1.0] |

### Δ EER par intervention (points) [IC 95 %]

| Modèle | Condition | Δ ML-ITW | Verdict ML-ITW | Δ In-the-Wild | Δ SpoofCeleb eval | Δ ASVspoof eval |
|---|---|---|---|---|---|---|
| Best_LA_model_for_DF | silence_1s | +0.1 [-3.6 ; 4.1] | pas au-delà du bruit | -0.9 [-3.7 ; 1.3] | -7.5 [-10.4 ; -4.5] | +4.5 [3.4 ; 6.2] |
| Best_LA_model_for_DF | vad | +2.9 [-0.2 ; 6.7] | pas au-delà du bruit | +5.5 [2.3 ; 8.2] | -0.3 [-1.7 ; 0.7] | +5.0 [4.3 ; 6.3] |
| Best_LA_model_for_DF | niveau | -6.3 [-8.6 ; -2.8] | réagit | -3.4 [-5.8 ; -1.4] | -7.8 [-10.5 ; -5.0] | +0.2 [-0.1 ; 0.5] |
| Best_LA_model_for_DF | bande_8k | +1.5 [-0.2 ; 4.6] | pas au-delà du bruit | +2.5 [0.4 ; 4.0] | +1.9 [0.1 ; 4.3] | +0.0 [-0.1 ; 0.5] |
| Best_LA_model_for_DF | aac32 | -1.8 [-7.2 ; 3.1] | pas au-delà du bruit | +0.7 [-3.5 ; 4.6] | +8.8 [6.0 ; 11.4] | +2.2 [1.4 ; 3.2] |
| Best_LA_model_for_DF | opus32 | -0.8 [-3.0 ; 2.2] | pas au-delà du bruit | +2.8 [1.4 ; 3.7] | +1.4 [-0.3 ; 3.7] | +0.0 [-0.1 ; 0.4] |
| Best_LA_model_for_DF | bruit_rsb20 | +4.0 [0.8 ; 9.4] | réagit | +1.3 [-1.1 ; 3.6] | +1.2 [-1.6 ; 4.2] | -0.1 [-0.2 ; 0.3] |
| C2 | silence_1s | -0.1 [-6.0 ; 7.0] | pas au-delà du bruit | +0.8 [-0.8 ; 2.0] | +1.7 [0.8 ; 3.3] | +9.7 [7.6 ; 11.4] |
| C2 | vad | -1.0 [-3.9 ; 2.3] | pas au-delà du bruit | +1.5 [-0.5 ; 3.1] | +1.1 [0.3 ; 1.8] | +3.8 [2.3 ; 4.8] |
| C2 | niveau | +6.8 [1.8 ; 12.3] | réagit | -0.7 [-1.8 ; 0.4] | +0.4 [-0.6 ; 1.2] | +1.0 [0.2 ; 1.6] |
| C2 | bande_8k | +0.4 [-1.5 ; 2.1] | pas au-delà du bruit | +0.7 [-0.8 ; 1.6] | +1.1 [0.3 ; 2.0] | -0.4 [-1.1 ; -0.1] |
| C2 | aac32 | -2.9 [-7.5 ; 2.5] | pas au-delà du bruit | +0.5 [-1.6 ; 2.1] | +3.3 [1.8 ; 4.6] | +1.3 [0.0 ; 2.0] |
| C2 | opus32 | +0.2 [-1.8 ; 1.1] | pas au-delà du bruit | -0.2 [-1.1 ; 0.8] | +0.2 [-0.4 ; 1.1] | -0.5 [-1.1 ; 0.0] |
| C2 | bruit_rsb20 | +4.4 [0.3 ; 8.5] | réagit | +3.2 [1.1 ; 4.6] | +1.7 [0.6 ; 2.6] | -0.7 [-1.5 ; -0.4] |
| coupe8_C2 | silence_1s | +4.7 [0.5 ; 10.1] | réagit | +1.0 [-0.9 ; 3.1] | +3.7 [2.0 ; 4.3] | +3.8 [2.7 ; 4.8] |
| coupe8_C2 | vad | +0.2 [-0.9 ; 1.4] | pas au-delà du bruit | +0.7 [-0.7 ; 2.1] | +0.5 [-0.2 ; 0.9] | +8.5 [6.4 ; 10.3] |
| coupe8_C2 | niveau | +4.7 [0.6 ; 8.4] | réagit | -0.6 [-1.5 ; 1.0] | +1.0 [0.1 ; 1.2] | +0.7 [0.1 ; 1.0] |
| coupe8_C2 | bande_8k | +0.8 [-1.7 ; 4.2] | pas au-delà du bruit | -0.5 [-1.7 ; 1.1] | +1.0 [0.3 ; 2.0] | +0.4 [-0.2 ; 1.0] |
| coupe8_C2 | aac32 | +1.3 [-1.3 ; 4.5] | pas au-delà du bruit | +1.7 [0.7 ; 3.0] | +1.7 [0.8 ; 2.7] | +2.9 [1.9 ; 3.8] |
| coupe8_C2 | opus32 | -0.5 [-1.7 ; 1.1] | pas au-delà du bruit | +0.1 [-0.4 ; 1.1] | +0.4 [-0.1 ; 1.0] | +0.7 [-0.3 ; 0.8] |
| coupe8_C2 | bruit_rsb20 | +6.0 [3.5 ; 9.4] | réagit | +0.7 [-0.8 ; 2.0] | +1.4 [0.4 ; 2.4] | +0.1 [-0.7 ; 0.7] |
| c8_mlp_temoin | silence_1s | +2.4 [-0.6 ; 6.2] | pas au-delà du bruit | +2.6 [1.3 ; 4.6] | +3.7 [2.5 ; 4.7] | +3.9 [2.6 ; 5.2] |
| c8_mlp_temoin | vad | -0.1 [-0.9 ; 1.1] | pas au-delà du bruit | +1.4 [-0.0 ; 2.8] | +0.2 [-0.1 ; 0.7] | +5.8 [4.5 ; 7.4] |
| c8_mlp_temoin | niveau | +8.2 [2.6 ; 13.6] | réagit | -1.1 [-2.4 ; 0.4] | +0.2 [-0.4 ; 0.9] | +0.9 [0.3 ; 1.3] |
| c8_mlp_temoin | bande_8k | +2.3 [-0.1 ; 5.3] | pas au-delà du bruit | -0.1 [-0.9 ; 1.1] | +0.7 [-0.1 ; 1.6] | +0.0 [-0.4 ; 0.2] |
| c8_mlp_temoin | aac32 | +0.7 [-1.2 ; 3.5] | pas au-delà du bruit | +0.7 [-0.3 ; 1.7] | +1.6 [0.7 ; 2.5] | +1.8 [1.0 ; 2.8] |
| c8_mlp_temoin | opus32 | +0.4 [-0.6 ; 1.8] | pas au-delà du bruit | +0.0 [-0.6 ; 0.6] | +0.2 [-0.2 ; 0.9] | +0.0 [-0.3 ; 0.5] |
| c8_mlp_temoin | bruit_rsb20 | +3.6 [1.0 ; 6.5] | réagit | +2.0 [0.7 ; 3.5] | +0.5 [-0.4 ; 1.2] | +0.1 [-0.4 ; 0.3] |

### Δ(modèle) − Δ(Best_LA_model_for_DF), points [IC 95 %], sans verdict

ML-ITW

| Condition | C2 | coupe8_C2 | c8_mlp_temoin |
|---|---|---|---|
| silence_1s | -0.1 [-4.4 ; 5.4] | +4.7 [0.1 ; 9.3] | +2.4 [-1.2 ; 6.5] |
| vad | -3.9 [-7.1 ; -0.3] | -2.7 [-6.6 ; 0.9] | -3.0 [-6.9 ; 0.6] |
| niveau | +13.1 [5.3 ; 19.0] | +11.0 [4.9 ; 14.6] | +14.5 [6.9 ; 20.5] |
| bande_8k | -1.1 [-4.4 ; 0.8] | -0.7 [-4.7 ; 2.5] | +0.8 [-3.1 ; 4.1] |
| aac32 | -1.1 [-5.3 ; 4.7] | +3.0 [-0.7 ; 8.3] | +2.5 [-1.5 ; 8.4] |
| opus32 | +0.9 [-2.6 ; 2.4] | +0.3 [-2.7 ; 3.0] | +1.2 [-1.8 ; 4.0] |
| bruit_rsb20 | +0.4 [-6.2 ; 5.0] | +2.0 [-2.9 ; 5.8] | -0.4 [-6.0 ; 2.9] |

In-the-Wild

| Condition | C2 | coupe8_C2 | c8_mlp_temoin |
|---|---|---|---|
| silence_1s | +1.6 [-1.1 ; 4.5] | +1.9 [-1.1 ; 5.4] | +3.5 [0.9 ; 7.1] |
| vad | -4.0 [-7.6 ; -0.7] | -4.9 [-7.7 ; -1.3] | -4.2 [-7.3 ; -0.8] |
| niveau | +2.7 [0.4 ; 5.2] | +2.9 [0.9 ; 5.8] | +2.4 [0.3 ; 5.2] |
| bande_8k | -1.8 [-3.7 ; 0.2] | -3.0 [-4.8 ; 0.1] | -2.5 [-4.0 ; 0.1] |
| aac32 | -0.2 [-3.6 ; 3.6] | +1.0 [-2.9 ; 5.8] | +0.0 [-3.9 ; 4.4] |
| opus32 | -2.9 [-4.0 ; -1.5] | -2.7 [-3.7 ; -0.9] | -2.8 [-3.9 ; -1.3] |
| bruit_rsb20 | +1.9 [-0.8 ; 4.3] | -0.6 [-3.3 ; 1.9] | +0.7 [-1.5 ; 3.4] |

SpoofCeleb eval

| Condition | C2 | coupe8_C2 | c8_mlp_temoin |
|---|---|---|---|
| silence_1s | +9.1 [6.3 ; 12.4] | +11.1 [7.4 ; 13.8] | +11.1 [8.0 ; 14.1] |
| vad | +1.4 [0.1 ; 2.9] | +0.8 [-0.5 ; 2.1] | +0.5 [-0.6 ; 2.0] |
| niveau | +8.2 [5.1 ; 10.9] | +8.7 [5.6 ; 11.3] | +8.0 [5.0 ; 10.9] |
| bande_8k | -0.8 [-3.2 ; 1.1] | -0.9 [-3.3 ; 1.3] | -1.2 [-3.8 ; 0.9] |
| aac32 | -5.5 [-8.9 ; -2.5] | -7.1 [-10.0 ; -4.2] | -7.2 [-10.2 ; -4.3] |
| opus32 | -1.2 [-3.7 ; 1.1] | -1.0 [-3.5 ; 0.9] | -1.2 [-3.5 ; 0.8] |
| bruit_rsb20 | +0.5 [-2.7 ; 3.3] | +0.2 [-3.0 ; 3.0] | -0.7 [-3.9 ; 2.1] |

ASVspoof eval

| Condition | C2 | coupe8_C2 | c8_mlp_temoin |
|---|---|---|---|
| silence_1s | +5.2 [3.0 ; 6.5] | -0.6 [-2.1 ; 0.0] | -0.6 [-2.4 ; 0.4] |
| vad | -1.2 [-3.1 ; -0.4] | +3.5 [1.0 ; 5.2] | +0.8 [-0.8 ; 2.2] |
| niveau | +0.8 [0.0 ; 1.5] | +0.6 [-0.1 ; 0.9] | +0.8 [0.1 ; 1.2] |
| bande_8k | -0.4 [-1.3 ; -0.2] | +0.4 [-0.5 ; 1.0] | -0.0 [-0.7 ; 0.2] |
| aac32 | -1.0 [-2.3 ; 0.1] | +0.7 [-0.6 ; 1.8] | -0.4 [-1.3 ; 0.5] |
| opus32 | -0.5 [-1.2 ; -0.1] | +0.7 [-0.5 ; 0.8] | +0.0 [-0.5 ; 0.5] |
| bruit_rsb20 | -0.7 [-1.6 ; -0.5] | +0.1 [-0.7 ; 0.7] | +0.1 [-0.5 ; 0.3] |

### Déplacement des scores et erreurs au seuil du modèle, ML-ITW

Déplacement réduit = déplacement moyen divisé par l'écart-type des scores ref du modèle sur le corpus. Seuil : EER d'ASVspoof 2019 eval (A3) pour Best_LA_model_for_DF si le manifeste est donné, sinon EER des scores ref sur les extraits ASVspoof eval de l'échantillon.

| Modèle | Seuil | Condition | Dépl. vrais | Dépl. faux | Dépl. réduit vrais | Dépl. réduit faux | Vrais rejetés % | Faux acceptés % |
|---|---|---|---|---|---|---|---|---|
| Best_LA_model_for_DF | 1.727 | ref | +0.00 | +0.00 | +0.00 | +0.00 | 98.6 | 1.5 |
| Best_LA_model_for_DF | 1.727 | silence_1s | +2.57 | +2.40 | +2.53 | +2.36 | 75.8 | 25.4 |
| Best_LA_model_for_DF | 1.727 | vad | -0.05 | -0.06 | -0.05 | -0.06 | 98.8 | 1.1 |
| Best_LA_model_for_DF | 1.727 | niveau | +0.03 | -0.10 | +0.03 | -0.09 | 98.7 | 0.9 |
| Best_LA_model_for_DF | 1.727 | bande_8k | -0.13 | -0.05 | -0.13 | -0.05 | 99.4 | 1.4 |
| Best_LA_model_for_DF | 1.727 | aac32 | -0.13 | -0.07 | -0.12 | -0.07 | 99.4 | 1.2 |
| Best_LA_model_for_DF | 1.727 | opus32 | -0.13 | -0.10 | -0.13 | -0.10 | 99.4 | 1.3 |
| Best_LA_model_for_DF | 1.727 | bruit_rsb20 | -0.17 | -0.07 | -0.17 | -0.06 | 99.3 | 1.5 |
| C2 | 2.253 | ref | +0.00 | +0.00 | +0.00 | +0.00 | 49.1 | 28.8 |
| C2 | 2.253 | silence_1s | +1.01 | +1.36 | +0.59 | +0.79 | 9.4 | 69.5 |
| C2 | 2.253 | vad | +0.38 | +0.63 | +0.22 | +0.36 | 30.3 | 41.1 |
| C2 | 2.253 | niveau | -0.13 | +0.33 | -0.07 | +0.19 | 55.3 | 34.6 |
| C2 | 2.253 | bande_8k | -0.21 | -0.13 | -0.12 | -0.08 | 55.5 | 25.5 |
| C2 | 2.253 | aac32 | -0.89 | -1.17 | -0.51 | -0.68 | 68.7 | 10.6 |
| C2 | 2.253 | opus32 | -0.07 | -0.10 | -0.04 | -0.06 | 49.7 | 27.8 |
| C2 | 2.253 | bruit_rsb20 | -1.13 | -0.69 | -0.65 | -0.40 | 82.0 | 15.7 |
| coupe8_C2 | 2.130 | ref | +0.00 | +0.00 | +0.00 | +0.00 | 3.7 | 72.4 |
| coupe8_C2 | 2.130 | silence_1s | -1.86 | +0.81 | -0.22 | +0.09 | 4.4 | 78.0 |
| coupe8_C2 | 2.130 | vad | +0.66 | +0.61 | +0.08 | +0.07 | 3.2 | 74.9 |
| coupe8_C2 | 2.130 | niveau | -0.25 | +1.57 | -0.03 | +0.18 | 3.3 | 77.8 |
| coupe8_C2 | 2.130 | bande_8k | -2.81 | -2.63 | -0.33 | -0.30 | 7.6 | 64.9 |
| coupe8_C2 | 2.130 | aac32 | -4.74 | -3.79 | -0.55 | -0.44 | 10.8 | 58.6 |
| coupe8_C2 | 2.130 | opus32 | -1.04 | -0.83 | -0.12 | -0.10 | 4.7 | 70.3 |
| coupe8_C2 | 2.130 | bruit_rsb20 | -5.32 | -2.49 | -0.62 | -0.29 | 10.2 | 65.0 |
| c8_mlp_temoin | 2.480 | ref | +0.00 | +0.00 | +0.00 | +0.00 | 2.8 | 69.6 |
| c8_mlp_temoin | 2.480 | silence_1s | -3.20 | -0.82 | -0.46 | -0.12 | 3.3 | 68.3 |
| c8_mlp_temoin | 2.480 | vad | +0.41 | +0.37 | +0.06 | +0.05 | 2.5 | 70.9 |
| c8_mlp_temoin | 2.480 | niveau | -0.73 | +1.78 | -0.11 | +0.26 | 3.0 | 78.2 |
| c8_mlp_temoin | 2.480 | bande_8k | -2.54 | -1.72 | -0.37 | -0.25 | 5.9 | 62.2 |
| c8_mlp_temoin | 2.480 | aac32 | -4.05 | -3.32 | -0.58 | -0.48 | 10.7 | 50.9 |
| c8_mlp_temoin | 2.480 | opus32 | -0.64 | -0.38 | -0.09 | -0.05 | 3.5 | 68.6 |
| c8_mlp_temoin | 2.480 | bruit_rsb20 | -4.59 | -2.64 | -0.66 | -0.38 | 10.9 | 54.3 |

- Tous les corpus : `E19_interventions/effets.csv` ; différences : `differences.csv` ; figure : `deplacement_scores.png`.
