## Étape 17, profondeur ou AASIST, plan 2 x 2

- Extraits, ML-ITW 13287 vrais et 3763 faux / 110 locuteurs, ML-ITW anglais 4392 vrais et 1133 faux / 36 locuteurs, ML-ITW autres langues 8895 vrais et 2630 faux / 82 locuteurs, In-the-Wild 6282 vrais et 3718 faux / 54 locuteurs, ASVspoof eval 516 vrais et 4484 faux / 67 locuteurs, SpoofCeleb eval 500 vrais et 4500 faux / 40 locuteurs. ML-ITW, partie diagnostic seulement.
- Même recette pour les quatre modèles (données C2, 6 376 mises à jour de 12 fichiers, graine 1234, RawBoost algo 3,
  quart choisi sur selection.csv). Tête linéaire partie de la sonde de sa couche (l8_scl025, l24_scl025), réseau à 1e-6
  et tête à 1e-5. Avec AASIST, les poids de Tak, tout le modèle à 1e-6.
- Dossiers de scores
  - `coupe8_aasist_C2`, /content/drive/MyDrive/deepfakesDetection/etape17/evaluation/E7_finetuning/scores/evaluation/coupe8_aasist_C2
  - `coupe24_C2`, /content/drive/MyDrive/deepfakesDetection/etape17/evaluation/E7_finetuning/scores/evaluation/coupe24_C2
  - `coupe8_C2`, /content/drive/MyDrive/deepfakesDetection/etape13/evaluation/E7_finetuning/scores/evaluation/coupe8_C2
  - `C2`, /content/drive/MyDrive/deepfakesDetection/etape7/evaluation/E7_finetuning/scores/evaluation/C2
  - `coupe8_C2_s2`, /content/drive/MyDrive/deepfakesDetection/etape12/evaluation_coupe8_C2_s2/E7_finetuning/scores/evaluation/lin_l8_coupe8_C2_s2
- Runs
  - `coupe8_aasist_C2`, RawBoost algo 3, augmentation aucune, graine 1234, NVIDIA L4. EER de sélection (%) q1 4.07, q2 3.01, q3 1.81, q4 2.04, quart retenu 3. Fichiers vus {'spoofceleb_spoof': 46371, 'asvspoof_spoof': 22913, 'spoofceleb_bonafide': 4637, 'asvspoof_bonafide': 2591}.
  - `coupe24_C2`, RawBoost algo 3, augmentation aucune, graine 1234, NVIDIA L4. EER de sélection (%) q1 2.03, q2 1.05, q3 0.85, q4 0.81, quart retenu 4. Fichiers vus {'spoofceleb_spoof': 46371, 'asvspoof_spoof': 22913, 'spoofceleb_bonafide': 4637, 'asvspoof_bonafide': 2591}.
  - `coupe8_C2`, RawBoost algo 3, augmentation aucune, graine 1234, NVIDIA L4. EER de sélection (%) q1 1.20, q2 0.94, q3 0.82, q4 0.72, quart retenu 4. Fichiers vus {'spoofceleb_spoof': 46371, 'asvspoof_spoof': 22913, 'spoofceleb_bonafide': 4637, 'asvspoof_bonafide': 2591}.
  - `C2`, RawBoost algo 3, augmentation aucune, graine 1234, Tesla T4. EER de sélection (%) q1 2.85, q2 2.02, q3 1.25, q4 1.48, quart retenu 3. Fichiers vus {'spoofceleb_spoof': 46371, 'asvspoof_spoof': 22913, 'spoofceleb_bonafide': 4637, 'asvspoof_bonafide': 2591}.
- IC 95 % par bootstrap sur les locuteurs (1000 tirages demandés, graine 7030), mêmes tirages
  pour tous les modèles d'un groupe, donc les différences sont appariées. Seuil, l'écart entre les deux graines de
  coupe8_C2, 1.4 point(s).

### ML-ITW diagnostic, EER (%)

| | Tête linéaire | AASIST de Tak |
|---|---|---|
| Couches 1 à 8 | 26.1 [20.9 ; 31.5] (coupe8_C2) | 30.4 [24.3 ; 36.5] (coupe8_aasist_C2) |
| Couches 1 à 24 | 25.1 [20.1 ; 30.7] (coupe24_C2) | 36.2 [28.7 ; 43.9] (C2) |

### EER par groupe (%)

| Modèle | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| coupe8_aasist_C2 | 30.4 [24.3 ; 36.5] | 31.8 [23.6 ; 40.3] | 29.2 [21.4 ; 37.9] | 5.5 [3.6 ; 7.8] | 1.8 [1.1 ; 2.5] | 3.5 [3.0 ; 4.8] |
| coupe24_C2 | 25.1 [20.1 ; 30.7] | 24.4 [17.2 ; 31.6] | 24.6 [18.5 ; 32.5] | 7.3 [5.2 ; 9.5] | 0.2 [0.0 ; 0.6] | 2.0 [1.1 ; 2.6] |
| coupe8_C2 | 26.1 [20.9 ; 31.5] | 28.0 [21.6 ; 34.7] | 25.4 [19.0 ; 33.6] | 6.9 [4.6 ; 9.3] | 1.0 [0.4 ; 1.9] | 1.0 [0.7 ; 1.6] |
| C2 | 36.2 [28.7 ; 43.9] | 39.0 [25.4 ; 55.2] | 32.4 [24.7 ; 40.4] | 6.3 [4.1 ; 9.1] | 1.5 [1.0 ; 1.8] | 2.2 [1.6 ; 3.0] |
| coupe8_C2_s2 | 24.7 [19.5 ; 30.0] | 25.1 [18.6 ; 32.9] | 24.5 [18.1 ; 32.5] | 6.5 [4.4 ; 8.8] | 0.6 [0.4 ; 1.0] | 1.6 [1.0 ; 2.0] |

### Différences appariées (points d'EER, positif = le premier modèle fait moins bien)

| Différence | Ce qui change | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|---|
| coupe8_aasist_C2 − coupe8_C2 | AASIST à la place de la tête linéaire, à 8 couches | +4.3 [0.6 ; 7.4] | +3.9 [-3.6 ; 10.9] | +3.8 [0.7 ; 8.1] | -1.4 [-3.0 ; 0.6] | +0.8 [-0.2 ; 1.5] | +2.5 [1.8 ; 3.8] |
| coupe24_C2 − coupe8_C2 | 24 couches au lieu de 8, tête linéaire | -1.0 [-3.6 ; 1.4] | -3.5 [-9.3 ; 1.8] | -0.8 [-2.7 ; 1.3] | +0.4 [-1.0 ; 1.9] | -0.8 [-1.7 ; 0.0] | +0.9 [-0.0 ; 1.5] |
| C2 − coupe24_C2 | AASIST à la place de la tête linéaire, à 24 couches | +11.1 [6.3 ; 16.3] | +14.6 [4.5 ; 26.2] | +7.8 [4.1 ; 11.4] | -0.9 [-2.3 ; 0.8] | +1.4 [0.7 ; 1.7] | +0.2 [-0.3 ; 1.2] |
| C2 − coupe8_aasist_C2 | 24 couches au lieu de 8, avec AASIST | +5.8 [1.6 ; 10.4] | +7.2 [-0.4 ; 16.9] | +3.1 [0.4 ; 6.0] | +0.9 [-0.6 ; 2.5] | -0.3 [-1.1 ; 0.5] | -1.3 [-2.6 ; -0.6] |
| coupe8_C2_s2 − coupe8_C2 | deux graines de coupe8_C2 (bruit) | -1.4 [-2.6 ; -0.5] | -2.9 [-5.5 ; 0.4] | -0.9 [-1.9 ; -0.0] | -0.4 [-1.1 ; 0.4] | -0.3 [-1.1 ; 0.0] | +0.6 [-0.1 ; 0.8] |

### Verdicts (règle fixée avant les résultats, ML-ITW)

- AASIST à la place de la tête linéaire, à 8 couches (coupe8_aasist_C2 − coupe8_C2) : +4.3 [0.6 ; 7.4], **nuit**.
- 24 couches au lieu de 8, tête linéaire (coupe24_C2 − coupe8_C2) : -1.0 [-3.6 ; 1.4], **pas d'effet net**.
- AASIST à la place de la tête linéaire, à 24 couches (C2 − coupe24_C2) : +11.1 [6.3 ; 16.3], **nuit**.
- 24 couches au lieu de 8, avec AASIST (C2 − coupe8_aasist_C2) : +5.8 [1.6 ; 10.4], **nuit**.

**Lecture d'ensemble, c'est AASIST qui nuit ; couper les couches 9 à 24 n'aide pas en soi.**
