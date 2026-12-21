## Étape 18, recette du témoin à 24 couches (c24_mlp_temoin) contre 8 couches (c8_mlp_temoin)

- Extraits, ML-ITW 13287 vrais et 3763 faux / 110 locuteurs, ML-ITW anglais 4392 vrais et 1133 faux / 36 locuteurs, ML-ITW autres langues 8895 vrais et 2630 faux / 82 locuteurs, In-the-Wild 6282 vrais et 3718 faux / 54 locuteurs, ASVspoof eval 516 vrais et 4484 faux / 67 locuteurs, SpoofCeleb eval 500 vrais et 4500 faux / 40 locuteurs. ML-ITW, partie diagnostic seulement.
- c24_mlp_temoin part du réseau de coupe24_C2 (étape 17) avec un comité de 25 MLP entraînés sur sa couche 24 figée,
  puis refait la recette de c8_mlp_temoin (C2, 6 376 mises à jour, graine 1234, RawBoost algo 3, réseau 1e-6, tête 1e-5).
  Seule différence avec c8_mlp_temoin, 24 couches au lieu de 8. Quart choisi sur selection.csv, sans ML-ITW.
- Dossiers de scores
  - `c24_mlp_temoin`, /content/drive/MyDrive/deepfakesDetection/etape18/evaluation/E7_finetuning/scores/evaluation/c24_mlp_temoin
  - `c8_mlp_temoin`, /content/drive/MyDrive/deepfakesDetection/etape14/evaluation/E7_finetuning/scores/evaluation/c8_mlp_temoin
  - `coupe24_C2`, /content/drive/MyDrive/deepfakesDetection/etape17/evaluation/E7_finetuning/scores/evaluation/coupe24_C2
  - `coupe8_C2`, /content/drive/MyDrive/deepfakesDetection/etape13/evaluation/E7_finetuning/scores/evaluation/coupe8_C2
  - `coupe8_C2_s2`, /content/drive/MyDrive/deepfakesDetection/etape12/evaluation_coupe8_C2_s2/E7_finetuning/scores/evaluation/lin_l8_coupe8_C2_s2
- Runs
  - `c24_mlp_temoin`, RawBoost algo 3, augmentation aucune, graine 1234, NVIDIA L4. EER de sélection (%) q1 1.09, q2 0.69, q3 0.59, q4 0.93, quart retenu 3. Fichiers vus {'spoofceleb_spoof': 46371, 'asvspoof_spoof': 22913, 'spoofceleb_bonafide': 4637, 'asvspoof_bonafide': 2591}.
  - `c8_mlp_temoin`, RawBoost algo 3, augmentation aucune, graine 1234, NVIDIA L4. EER de sélection (%) q1 0.59, q2 0.62, q3 0.36, q4 0.37, quart retenu 3. Fichiers vus {'spoofceleb_spoof': 46371, 'asvspoof_spoof': 22913, 'spoofceleb_bonafide': 4637, 'asvspoof_bonafide': 2591}.
- IC 95 % par bootstrap sur les locuteurs (1000 tirages demandés, graine 7030), les mêmes tirages
  pour tous les modèles d'un groupe, donc les différences sont appariées.
- Règle fixée avant les résultats, sur ML-ITW, c24_mlp_temoin − c8_mlp_temoin comparé à l'écart entre graines
  |coupe8_C2_s2 − coupe8_C2| = 1.4 point(s).

### EER (%)

| Modèle | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| c24_mlp_temoin | 31.7 [24.9 ; 38.6] | 32.1 [19.7 ; 46.6] | 29.7 [22.1 ; 37.9] | 4.8 [2.8 ; 7.2] | 0.5 [0.3 ; 0.9] | 1.4 [0.8 ; 1.9] |
| c8_mlp_temoin | 21.8 [17.0 ; 27.4] | 20.7 [15.9 ; 29.3] | 22.4 [16.4 ; 31.1] | 5.1 [3.2 ; 7.4] | 0.4 [0.2 ; 0.8] | 1.1 [0.7 ; 1.8] |
| coupe24_C2 | 25.1 [20.1 ; 30.7] | 24.4 [17.2 ; 31.6] | 24.6 [18.5 ; 32.5] | 7.3 [5.2 ; 9.5] | 0.2 [0.0 ; 0.6] | 2.0 [1.1 ; 2.6] |
| coupe8_C2 | 26.1 [20.9 ; 31.5] | 28.0 [21.6 ; 34.7] | 25.4 [19.0 ; 33.6] | 6.9 [4.6 ; 9.3] | 1.0 [0.4 ; 1.9] | 1.0 [0.7 ; 1.6] |
| coupe8_C2_s2 | 24.7 [19.5 ; 30.0] | 25.1 [18.6 ; 32.9] | 24.5 [18.1 ; 32.5] | 6.5 [4.4 ; 8.8] | 0.6 [0.4 ; 1.0] | 1.6 [1.0 ; 2.0] |

### Différences appariées (points d'EER, négatif = le premier modèle fait mieux)

| Différence | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| c24_mlp_temoin − c8_mlp_temoin | +9.8 [4.9 ; 15.6] | +11.4 [0.6 ; 25.0] | +7.3 [3.0 ; 12.0] | -0.3 [-1.9 ; 1.5] | +0.2 [-0.3 ; 0.6] | +0.3 [-0.6 ; 0.8] |
| c24_mlp_temoin − coupe24_C2 | +6.6 [2.6 ; 10.6] | +7.7 [-0.9 ; 17.9] | +5.1 [2.0 ; 8.7] | -2.4 [-3.8 ; -1.0] | +0.4 [0.0 ; 0.7] | -0.5 [-1.0 ; 0.2] |
| c8_mlp_temoin − coupe8_C2 | -4.3 [-6.5 ; -2.1] | -7.2 [-11.5 ; -1.6] | -3.0 [-4.7 ; -0.8] | -1.8 [-3.3 ; -0.4] | -0.6 [-1.3 ; -0.1] | +0.1 [-0.3 ; 0.6] |
| coupe8_C2_s2 − coupe8_C2 | -1.4 [-2.6 ; -0.5] | -2.9 [-5.5 ; 0.4] | -0.9 [-1.9 ; -0.0] | -0.4 [-1.1 ; 0.4] | -0.3 [-1.1 ; 0.0] | +0.6 [-0.1 ; 0.8] |

### Verdict

c24_mlp_temoin − c8_mlp_temoin sur ML-ITW, +9.8 [4.9 ; 15.6],
écart entre graines 1.4. **24 couches font moins bien que 8.**
