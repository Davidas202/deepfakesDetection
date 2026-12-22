## Étape 13, partie B, niveau ramené à -23 dBFS à l'entraînement et au scoring

- Extraits, ML-ITW 13287 vrais et 3763 faux / 110 locuteurs, ML-ITW anglais 4392 vrais et 1133 faux / 36 locuteurs, ML-ITW autres langues 8895 vrais et 2630 faux / 82 locuteurs, In-the-Wild 6282 vrais et 3718 faux / 54 locuteurs, ASVspoof eval 516 vrais et 4484 faux / 67 locuteurs, SpoofCeleb eval 500 vrais et 4500 faux / 40 locuteurs. ML-ITW, partie diagnostic seulement.
- Dossiers de scores
  - `coupe8_C2_niveau`, /content/drive/MyDrive/deepfakesDetection/etape13/evaluation_b/E7_finetuning/scores/evaluation_niveau/coupe8_C2_niveau
  - `coupe8_C2_niveau_brut`, /content/drive/MyDrive/deepfakesDetection/etape13/evaluation_b/E7_finetuning/scores/evaluation/coupe8_C2_niveau
  - `coupe8_C2`, /content/drive/MyDrive/deepfakesDetection/etape13/evaluation/E7_finetuning/scores/evaluation/coupe8_C2
  - `coupe8_C2_note23`, /content/drive/MyDrive/deepfakesDetection/etape13/evaluation/E7_finetuning/scores/evaluation_niveau/coupe8_C2
  - `coupe8_C2_s2`, /content/drive/MyDrive/deepfakesDetection/etape12/evaluation_coupe8_C2_s2/E7_finetuning/scores/evaluation/lin_l8_coupe8_C2_s2
- IC 95 % par bootstrap sur les locuteurs (1000 tirages demandés, graine 7030), les mêmes tirages
  pour tous les modèles d'un groupe, donc les différences sont appariées.
- Règle fixée avant les résultats, sur ML-ITW, coupe8_C2_niveau − coupe8_C2 comparé à l'écart entre graines
  |coupe8_C2_s2 − coupe8_C2| = 1.4 point(s).

### EER (%)

| Modèle | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| coupe8_C2_niveau | 27.9 [22.5 ; 33.8] | 29.5 [23.5 ; 35.1] | 27.4 [20.2 ; 35.9] | 4.7 [2.8 ; 7.0] | 1.3 [0.7 ; 2.1] | 1.4 [0.8 ; 2.0] |
| coupe8_C2_niveau_brut | 27.0 [21.6 ; 32.7] | 28.3 [22.2 ; 35.5] | 26.6 [19.4 ; 34.6] | 5.5 [3.7 ; 7.8] | 1.0 [0.4 ; 1.4] | 2.0 [1.2 ; 3.0] |
| coupe8_C2 | 26.1 [20.9 ; 31.5] | 28.0 [21.6 ; 34.7] | 25.4 [19.0 ; 33.6] | 6.9 [4.6 ; 9.3] | 1.0 [0.4 ; 1.9] | 1.0 [0.7 ; 1.6] |
| coupe8_C2_note23 | 28.1 [22.6 ; 33.8] | 29.4 [23.6 ; 35.1] | 27.5 [20.1 ; 35.9] | 5.9 [3.9 ; 8.5] | 1.3 [0.8 ; 2.3] | 1.8 [1.1 ; 2.6] |
| coupe8_C2_s2 | 24.7 [19.5 ; 30.0] | 25.1 [18.6 ; 32.9] | 24.5 [18.1 ; 32.5] | 6.5 [4.4 ; 8.8] | 0.6 [0.4 ; 1.0] | 1.6 [1.0 ; 2.0] |

### Différences appariées (points d'EER, négatif = le premier modèle fait mieux)

| Différence | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| coupe8_C2_niveau − coupe8_C2 | +1.8 [-0.7 ; 4.7] | +1.5 [-2.8 ; 6.9] | +2.0 [-0.1 ; 5.3] | -2.2 [-3.5 ; -0.7] | +0.4 [-0.1 ; 0.6] | +0.3 [-0.2 ; 0.8] |
| coupe8_C2_niveau − coupe8_C2_note23 | -0.2 [-1.6 ; 1.0] | +0.1 [-2.2 ; 1.9] | -0.1 [-1.1 ; 1.2] | -1.3 [-2.0 ; -0.6] | +0.0 [-0.6 ; 0.4] | -0.4 [-1.0 ; 0.1] |
| coupe8_C2_niveau_brut − coupe8_C2 | +0.9 [-1.1 ; 2.9] | +0.3 [-2.3 ; 4.5] | +1.2 [-0.4 ; 2.7] | -1.4 [-2.2 ; -0.4] | +0.0 [-0.8 ; 0.1] | +0.9 [0.2 ; 1.6] |
| coupe8_C2_note23 − coupe8_C2 | +2.0 [0.2 ; 4.2] | +1.4 [-1.7 ; 5.6] | +2.1 [0.0 ; 4.8] | -1.0 [-1.8 ; 0.2] | +0.4 [-0.0 ; 0.8] | +0.8 [0.2 ; 1.4] |
| coupe8_C2_s2 − coupe8_C2 | -1.4 [-2.6 ; -0.5] | -2.9 [-5.5 ; 0.4] | -0.9 [-1.9 ; -0.0] | -0.4 [-1.1 ; 0.4] | -0.3 [-1.1 ; 0.0] | +0.6 [-0.1 ; 0.8] |

### Verdict

coupe8_C2_niveau − coupe8_C2 sur ML-ITW, +1.8 [-0.7 ; 4.7],
écart entre graines 1.4. **Pas d'effet net au-delà du bruit de graine.**
