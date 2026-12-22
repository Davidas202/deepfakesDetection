## Étape 30 : contrôles de f5eleven, et moyenne des scores de deux graines

- Vérification faite après avoir vu la partie finale, sur les mêmes locuteurs.
- temoin = C2 ; f5 = C2 + clones F5 ×10 ; eleven = C2 + ElevenLabs en AAC et ses vraies voix en AAC ; f5voix = f5 + F5 avec d'autres voix en AAC et les vraies voix en AAC ; f5eleven = f5 + ElevenLabs en AAC et ses vraies voix en AAC.
- temoin, f5 et f5eleven viennent de l'étape 29, pas réentraînés.
- `_moy` = moyenne des scores des graines d'un bras, donc deux réseaux à faire tourner au lieu d'un.
- L'IC couvre le hasard des locuteurs, pas celui des graines.

### Verdicts (règles fixées avant les résultats, ML-ITW complet)

- **G1**, f5eleven − f5voix : -2.9 [-4.4 ; -1.6] point → **aide**.
- **G2**, eleven − temoin : -3.1 [-5.2 ; -1.0] point → **aide**.
- **G3**, f5eleven − eleven : -3.1 [-5.2 ; -1.2] point → **aide**.

### EER (%)

| Modèle | Complet | Finale | Diagnostic |
|---|---|---|---|
| temoin_s1235 | 24.6 [20.5 ; 29.1] | 27.9 [21.6 ; 36.2] | 21.9 [16.7 ; 27.3] |
| temoin_s1236 | 25.7 [21.7 ; 30.1] | 28.3 [22.1 ; 36.0] | 22.9 [17.7 ; 28.5] |
| **temoin_moy** | 25.2 [21.0 ; 29.5] | 28.1 [21.8 ; 36.3] | 22.3 [17.1 ; 27.9] |
| f5_s1235 | 21.9 [18.2 ; 26.1] | 23.1 [17.7 ; 30.3] | 20.6 [15.5 ; 26.5] |
| f5_s1236 | 21.4 [17.8 ; 25.5] | 22.0 [16.9 ; 28.4] | 20.4 [15.5 ; 26.6] |
| **f5_moy** | 21.5 [17.8 ; 25.7] | 22.4 [17.2 ; 29.0] | 20.5 [15.4 ; 26.5] |
| eleven_s1235 | 21.8 [18.0 ; 26.2] | 24.5 [18.8 ; 31.4] | 18.5 [14.2 ; 23.5] |
| eleven_s1236 | 22.2 [18.3 ; 26.5] | 25.9 [20.4 ; 33.2] | 18.6 [14.4 ; 23.5] |
| **eleven_moy** | 21.9 [18.1 ; 26.2] | 25.2 [19.6 ; 32.1] | 18.5 [14.3 ; 23.4] |
| f5voix_s1235 | 22.0 [18.4 ; 26.2] | 23.1 [17.7 ; 29.7] | 21.0 [15.8 ; 27.0] |
| f5voix_s1236 | 21.7 [18.0 ; 25.8] | 22.1 [16.9 ; 28.6] | 20.4 [15.6 ; 26.4] |
| **f5voix_moy** | 21.7 [18.0 ; 25.9] | 22.4 [17.2 ; 29.1] | 20.7 [15.6 ; 26.6] |
| f5eleven_s1235 | 18.9 [15.4 ; 22.8] | 21.4 [16.0 ; 27.6] | 16.7 [12.5 ; 21.9] |
| f5eleven_s1236 | 19.0 [15.5 ; 22.7] | 21.0 [15.4 ; 27.1] | 16.7 [12.7 ; 21.9] |
| **f5eleven_moy** | 18.9 [15.4 ; 22.6] | 21.0 [15.8 ; 27.3] | 16.7 [12.6 ; 21.8] |

### Différences (points d'EER, négatif = le premier fait mieux)

| Comparaison | Graine | Complet | Finale | Diagnostic |
|---|---|---|---|---|
| f5eleven − f5voix | 1235 | -3.1 [-4.8 ; -1.6] | -1.6 [-3.6 ; -0.3] | -4.3 [-6.8 ; -1.9] |
| f5eleven − f5voix | 1236 | -2.7 [-4.1 ; -1.3] | -1.0 [-3.0 ; 0.2] | -3.7 [-5.8 ; -1.9] |
| f5eleven − f5voix | **moyenne des graines** | -2.9 [-4.4 ; -1.6] | -1.3 [-3.1 ; -0.2] | -4.0 [-6.3 ; -2.0] |
| f5eleven − f5voix | scores moyennés | -2.8 [-4.3 ; -1.5] | -1.4 [-3.0 ; -0.2] | -4.0 [-6.2 ; -1.9] |
| eleven − temoin | 1235 | -2.8 [-5.0 ; -0.4] | -3.4 [-7.1 ; -0.3] | -3.4 [-6.4 ; -0.7] |
| eleven − temoin | 1236 | -3.5 [-5.7 ; -1.0] | -2.4 [-4.9 ; 0.5] | -4.3 [-7.8 ; -1.3] |
| eleven − temoin | **moyenne des graines** | -3.1 [-5.2 ; -1.0] | -2.9 [-5.4 ; -0.4] | -3.9 [-7.1 ; -1.1] |
| eleven − temoin | scores moyennés | -3.3 [-5.3 ; -1.0] | -2.9 [-5.4 ; -0.5] | -3.8 [-7.2 ; -1.0] |
| f5eleven − eleven | 1235 | -2.9 [-4.6 ; -1.2] | -3.1 [-6.9 ; 0.3] | -1.8 [-3.1 ; -0.2] |
| f5eleven − eleven | 1236 | -3.2 [-5.8 ; -1.1] | -4.8 [-10.0 ; -0.8] | -1.9 [-3.4 ; -0.1] |
| f5eleven − eleven | **moyenne des graines** | -3.1 [-5.2 ; -1.2] | -4.0 [-8.0 ; -0.4] | -1.8 [-3.3 ; -0.2] |
| f5eleven − eleven | scores moyennés | -2.9 [-5.0 ; -1.2] | -4.2 [-8.2 ; -0.3] | -1.8 [-3.3 ; -0.2] |
| f5voix − f5 | 1235 | +0.2 [-0.7 ; 1.0] | -0.0 [-1.5 ; 1.3] | +0.4 [-0.7 ; 1.5] |
| f5voix − f5 | 1236 | +0.2 [-0.5 ; 0.9] | +0.1 [-0.8 ; 1.2] | +0.0 [-0.9 ; 0.8] |
| f5voix − f5 | **moyenne des graines** | +0.2 [-0.5 ; 0.7] | +0.1 [-0.8 ; 0.9] | +0.2 [-0.6 ; 0.9] |
| f5voix − f5 | scores moyennés | +0.2 [-0.4 ; 0.8] | +0.0 [-0.7 ; 1.1] | +0.2 [-0.7 ; 1.0] |
| eleven − f5 | 1235 | -0.0 [-2.4 ; 2.3] | +1.4 [-2.1 ; 4.5] | -2.1 [-5.4 ; 0.5] |
| eleven − f5 | 1236 | +0.8 [-2.1 ; 3.8] | +3.9 [-0.7 ; 8.6] | -1.8 [-5.6 ; 1.2] |
| eleven − f5 | **moyenne des graines** | +0.4 [-2.1 ; 2.9] | +2.7 [-1.2 ; 6.5] | -1.9 [-5.3 ; 0.8] |
| eleven − f5 | scores moyennés | +0.4 [-2.2 ; 3.0] | +2.8 [-1.1 ; 6.7] | -2.0 [-5.4 ; 0.9] |
| f5eleven − f5 | 1235 | -2.9 [-4.7 ; -1.5] | -1.7 [-3.5 ; -0.4] | -3.9 [-6.6 ; -1.7] |
| f5eleven − f5 | 1236 | -2.4 [-4.1 ; -0.9] | -0.9 [-3.0 ; 0.6] | -3.6 [-6.3 ; -1.6] |
| f5eleven − f5 | **moyenne des graines** | -2.7 [-4.4 ; -1.3] | -1.3 [-2.9 ; -0.1] | -3.8 [-6.3 ; -1.7] |
| f5eleven − f5 | scores moyennés | -2.6 [-4.3 ; -1.2] | -1.4 [-2.8 ; -0.1] | -3.8 [-6.4 ; -1.7] |
| f5eleven − temoin | 1235 | -5.7 [-8.4 ; -3.2] | -6.5 [-12.5 ; -1.6] | -5.2 [-8.0 ; -2.5] |
| f5eleven − temoin | 1236 | -6.7 [-9.4 ; -4.3] | -7.2 [-11.9 ; -2.7] | -6.2 [-9.0 ; -3.3] |
| f5eleven − temoin | **moyenne des graines** | -6.2 [-8.8 ; -3.7] | -6.8 [-12.1 ; -2.2] | -5.7 [-8.5 ; -3.0] |
| f5eleven − temoin | scores moyennés | -6.2 [-8.8 ; -3.6] | -7.1 [-12.2 ; -2.3] | -5.6 [-8.5 ; -2.9] |
| temoin_moy − graine seule | scores moyennés | +0.0 [-0.3 ; 0.1] | +0.0 [-0.4 ; 0.3] | -0.1 [-0.3 ; 0.1] |
| f5_moy − graine seule | scores moyennés | -0.1 [-0.3 ; 0.1] | -0.1 [-0.5 ; 0.1] | -0.0 [-0.3 ; 0.1] |
| eleven_moy − graine seule | scores moyennés | -0.2 [-0.3 ; 0.1] | +0.0 [-0.4 ; 0.3] | -0.0 [-0.3 ; 0.2] |
| f5voix_moy − graine seule | scores moyennés | -0.1 [-0.3 ; 0.1] | -0.1 [-0.5 ; 0.3] | +0.0 [-0.3 ; 0.1] |
| f5eleven_moy − graine seule | scores moyennés | -0.0 [-0.2 ; 0.1] | -0.2 [-0.4 ; 0.3] | -0.0 [-0.3 ; 0.1] |

### Runs

  - `temoin_s1235`, RawBoost algo 3, augmentation aucune, graine 1235, Tesla T4. EER de sélection (%) q1 0.60, q2 0.42, q3 0.24, q4 0.22, quart retenu 4. Fichiers vus {'asvspoof_spoof': 22913, 'spoofceleb_spoof': 46326, 'asvspoof_bonafide': 2591, 'spoofceleb_bonafide': 4682}.
  - `f5_s1235`, RawBoost algo 3, augmentation aucune, graine 1235, Tesla T4. EER de sélection (%) q1 1.40, q2 1.47, q3 1.44, q4 1.24, quart retenu 4. Fichiers vus {'asvspoof_spoof': 22915, 'spoofceleb_spoof': 46287, 'asvspoof_bonafide': 2589, 'spoofceleb_bonafide': 4721}.
  - `f5eleven_s1235`, RawBoost algo 3, augmentation aucune, graine 1235, Tesla T4. EER de sélection (%) q1 1.83, q2 1.79, q3 1.50, q4 1.08, quart retenu 4. Fichiers vus {'spoofceleb_spoof': 46336, 'asvspoof_spoof': 22906, 'asvspoof_bonafide': 2598, 'spoofceleb_bonafide': 4672}.
  - `temoin_s1236`, RawBoost algo 3, augmentation aucune, graine 1236, Tesla T4. EER de sélection (%) q1 0.68, q2 0.33, q3 0.37, q4 0.43, quart retenu 2. Fichiers vus {'spoofceleb_spoof': 46412, 'asvspoof_spoof': 22915, 'asvspoof_bonafide': 2589, 'spoofceleb_bonafide': 4596}.
  - `f5_s1236`, RawBoost algo 3, augmentation aucune, graine 1236, Tesla T4. EER de sélection (%) q1 1.87, q2 1.25, q3 1.05, q4 0.83, quart retenu 4. Fichiers vus {'spoofceleb_spoof': 46344, 'asvspoof_spoof': 22915, 'asvspoof_bonafide': 2589, 'spoofceleb_bonafide': 4664}.
  - `f5eleven_s1236`, RawBoost algo 3, augmentation aucune, graine 1236, Tesla T4. EER de sélection (%) q1 1.79, q2 2.03, q3 1.40, q4 1.24, quart retenu 4. Fichiers vus {'asvspoof_spoof': 22915, 'asvspoof_bonafide': 2589, 'spoofceleb_spoof': 46356, 'spoofceleb_bonafide': 4652}.
  - `f5voix_s1235`, RawBoost algo 3, augmentation aucune, graine 1235, Tesla T4. EER de sélection (%) q1 1.54, q2 1.63, q3 1.43, q4 1.29, quart retenu 4. Fichiers vus {'spoofceleb_spoof': 46352, 'asvspoof_bonafide': 2596, 'asvspoof_spoof': 22908, 'spoofceleb_bonafide': 4656}.
  - `eleven_s1235`, RawBoost algo 3, augmentation aucune, graine 1235, Tesla T4. EER de sélection (%) q1 0.81, q2 0.63, q3 0.51, q4 0.53, quart retenu 3. Fichiers vus {'spoofceleb_bonafide': 4653, 'spoofceleb_spoof': 46355, 'asvspoof_spoof': 22913, 'asvspoof_bonafide': 2591}.
  - `f5voix_s1236`, RawBoost algo 3, augmentation aucune, graine 1236, Tesla T4. EER de sélection (%) q1 1.61, q2 1.71, q3 1.04, q4 1.08, quart retenu 3. Fichiers vus {'spoofceleb_spoof': 46351, 'asvspoof_bonafide': 2592, 'asvspoof_spoof': 22912, 'spoofceleb_bonafide': 4657}.
  - `eleven_s1236`, RawBoost algo 3, augmentation aucune, graine 1236, Tesla T4. EER de sélection (%) q1 0.66, q2 0.46, q3 0.69, q4 0.36, quart retenu 4. Fichiers vus {'spoofceleb_spoof': 46382, 'asvspoof_spoof': 22911, 'spoofceleb_bonafide': 4626, 'asvspoof_bonafide': 2593}.
