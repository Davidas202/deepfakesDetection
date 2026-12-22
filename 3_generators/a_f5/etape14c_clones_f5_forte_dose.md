## Étape 14c, clones F5-TTS de C2 à dose forte (environ la moitié des faux SpoofCeleb) pendant le fine-tuning de c8_mlp_comite

- Extraits, ML-ITW 13287 vrais et 3763 faux / 110 locuteurs, ML-ITW anglais 4392 vrais et 1133 faux / 36 locuteurs, ML-ITW autres langues 8895 vrais et 2630 faux / 82 locuteurs, In-the-Wild 6282 vrais et 3718 faux / 54 locuteurs, ASVspoof eval 516 vrais et 4484 faux / 67 locuteurs, SpoofCeleb eval 500 vrais et 4500 faux / 40 locuteurs. ML-ITW, partie diagnostic seulement.
- Les deux runs partent de c8_mlp_comite (réseau de coupe8_C2, tête comité des MLP de l'étape 11, entraînés ensemble)
  et refont la recette de coupe8_C2 avec la même graine. Seule différence, la liste SpoofCeleb : C2 (témoin) ou C2 plus les 4 498 clones F5-TTS de ses vrais répétés
  10 fois (c8_mlp_f5c2x10), même part de vrais, RawBoost dans les deux. Quart choisi sur selection.csv, jamais augmenté.
- Dossiers de scores
  - `c8_mlp_f5c2x10`, /content/drive/MyDrive/deepfakesDetection/etape14/evaluation_f5c2x10/E7_finetuning/scores/evaluation/c8_mlp_f5c2x10
  - `c8_mlp_temoin`, /content/drive/MyDrive/deepfakesDetection/etape14/evaluation/E7_finetuning/scores/evaluation/c8_mlp_temoin
  - `c8_mlp_aug`, /content/drive/MyDrive/deepfakesDetection/etape14/evaluation/E7_finetuning/scores/evaluation/c8_mlp_aug
  - `c8_mlp_comite`, /content/drive/MyDrive/deepfakesDetection/etape12/scores/c8_mlp_comite.parquet
  - `coupe8_C2`, /content/drive/MyDrive/deepfakesDetection/etape13/evaluation/E7_finetuning/scores/evaluation/coupe8_C2
  - `coupe8_C2_s2`, /content/drive/MyDrive/deepfakesDetection/etape12/evaluation_coupe8_C2_s2/E7_finetuning/scores/evaluation/lin_l8_coupe8_C2_s2
- Runs
  - `c8_mlp_f5c2x10`, RawBoost algo 3, augmentation aucune, graine 1234, Tesla T4. EER de sélection (%) q1 1.89, q2 1.58, q3 1.45, q4 1.24, quart retenu 4. Fichiers vus {'spoofceleb_spoof': 46367, 'asvspoof_spoof': 22914, 'spoofceleb_bonafide': 4641, 'asvspoof_bonafide': 2590}.
  - `c8_mlp_temoin`, RawBoost algo 3, augmentation aucune, graine 1234, NVIDIA L4. EER de sélection (%) q1 0.59, q2 0.62, q3 0.36, q4 0.37, quart retenu 3. Fichiers vus {'spoofceleb_spoof': 46371, 'asvspoof_spoof': 22913, 'spoofceleb_bonafide': 4637, 'asvspoof_bonafide': 2591}.
- IC 95 % par bootstrap sur les locuteurs (1000 tirages demandés, graine 7030), les mêmes tirages
  pour tous les modèles d'un groupe, donc les différences sont appariées.
- Règle fixée avant les résultats, sur ML-ITW, c8_mlp_f5c2x10 − c8_mlp_temoin comparé à l'écart entre graines
  |coupe8_C2_s2 − coupe8_C2| = 1.4 point(s).

### EER (%)

| Modèle | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| c8_mlp_f5c2x10 | 21.4 [16.1 ; 27.6] | 20.8 [13.6 ; 29.0] | 21.2 [15.3 ; 30.4] | 5.8 [3.9 ; 8.1] | 0.6 [0.2 ; 0.9] | 1.6 [1.0 ; 2.1] |
| c8_mlp_temoin | 21.8 [17.0 ; 27.4] | 20.7 [15.9 ; 29.3] | 22.4 [16.4 ; 31.1] | 5.1 [3.2 ; 7.4] | 0.4 [0.2 ; 0.8] | 1.1 [0.7 ; 1.8] |
| c8_mlp_aug | 28.5 [22.5 ; 35.2] | 31.6 [21.9 ; 43.8] | 25.9 [19.5 ; 34.7] | 6.5 [4.1 ; 9.4] | 0.4 [0.0 ; 0.8] | 1.0 [0.8 ; 1.6] |
| c8_mlp_comite | 24.2 [19.1 ; 29.8] | 23.1 [17.2 ; 33.1] | 23.9 [17.7 ; 32.3] | 4.8 [2.8 ; 7.1] | 0.3 [0.0 ; 0.8] | 1.2 [0.8 ; 1.8] |
| coupe8_C2 | 26.1 [20.9 ; 31.5] | 28.0 [21.6 ; 34.7] | 25.4 [19.0 ; 33.6] | 6.9 [4.6 ; 9.3] | 1.0 [0.4 ; 1.9] | 1.0 [0.7 ; 1.6] |
| coupe8_C2_s2 | 24.7 [19.5 ; 30.0] | 25.1 [18.6 ; 32.9] | 24.5 [18.1 ; 32.5] | 6.5 [4.4 ; 8.8] | 0.6 [0.4 ; 1.0] | 1.6 [1.0 ; 2.0] |

### Différences appariées (points d'EER, négatif = le premier modèle fait mieux)

| Différence | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| c8_mlp_f5c2x10 − c8_mlp_temoin | -0.4 [-2.7 ; 1.8] | +0.0 [-6.3 ; 5.9] | -1.2 [-3.3 ; 1.1] | +0.7 [-1.0 ; 2.7] | +0.2 [-0.2 ; 0.4] | +0.5 [-0.4 ; 1.0] |
| c8_mlp_f5c2x10 − c8_mlp_comite | -2.7 [-5.0 ; -0.4] | -2.3 [-9.5 ; 2.7] | -2.7 [-4.8 ; -0.3] | +1.0 [-0.6 ; 2.6] | +0.3 [-0.1 ; 0.4] | +0.4 [-0.4 ; 0.9] |
| c8_mlp_f5c2x10 − c8_mlp_aug | -7.0 [-10.2 ; -3.9] | -10.8 [-17.9 ; -4.5] | -4.6 [-7.3 ; -2.5] | -0.7 [-2.5 ; 1.0] | +0.2 [-0.2 ; 0.6] | +0.6 [-0.3 ; 1.0] |
| coupe8_C2_s2 − coupe8_C2 | -1.4 [-2.6 ; -0.5] | -2.9 [-5.5 ; 0.4] | -0.9 [-1.9 ; -0.0] | -0.4 [-1.1 ; 0.4] | -0.3 [-1.1 ; 0.0] | +0.6 [-0.1 ; 0.8] |

### Verdict

c8_mlp_f5c2x10 − c8_mlp_temoin sur ML-ITW, -0.4 [-2.7 ; 1.8],
écart entre graines 1.4. **Pas d'effet net au-delà du bruit de graine.**
