## Étape 29 : F5 ×10 avec d'autres graines, et avec ElevenLabs

- Vérification faite après avoir vu la partie finale (étape 26), sur les mêmes locuteurs. Seules les graines sont neuves.
- temoin = C2 ; f5 = C2 + clones F5 ×10 ; f5eleven = f5 + ElevenLabs en AAC et ses vraies voix en AAC.
- L'IC couvre le hasard des locuteurs, pas celui des graines : regarder aussi l'accord entre les graines.

### Verdicts (règles fixées avant les résultats, ML-ITW complet, graines neuves)

- **F1**, f5 − temoin : -3.5 [-5.7 ; -1.4] point → **aide**.
- **F2**, f5eleven − f5 : -2.7 [-4.4 ; -1.3] point → **aide**.

### Différences (points d'EER, négatif = le premier bras fait mieux)

| Comparaison | Graine | Complet | Finale | Diagnostic |
|---|---|---|---|---|
| f5 − temoin | 1234 (étapes 14 et 26) | -3.2 [-6.0 ; -0.4] | -6.2 [-12.2 ; -0.6] | -0.4 [-2.7 ; 1.8] |
| f5 − temoin | 1235 | -2.8 [-5.1 ; -0.6] | -4.8 [-9.9 ; -0.4] | -1.3 [-3.7 ; 1.2] |
| f5 − temoin | 1236 | -4.3 [-6.4 ; -2.1] | -6.3 [-10.6 ; -2.1] | -2.5 [-4.5 ; -0.2] |
| f5 − temoin | **moyenne des graines neuves** | -3.5 [-5.7 ; -1.4] | -5.6 [-10.2 ; -1.3] | -1.9 [-4.1 ; 0.4] |
| f5eleven − f5 | 1235 | -2.9 [-4.7 ; -1.5] | -1.7 [-3.5 ; -0.4] | -3.9 [-6.6 ; -1.7] |
| f5eleven − f5 | 1236 | -2.4 [-4.1 ; -0.9] | -0.9 [-3.0 ; 0.6] | -3.6 [-6.3 ; -1.6] |
| f5eleven − f5 | **moyenne des graines neuves** | -2.7 [-4.4 ; -1.3] | -1.3 [-2.9 ; -0.1] | -3.8 [-6.3 ; -1.7] |
| f5eleven − temoin | 1235 | -5.7 [-8.4 ; -3.2] | -6.5 [-12.5 ; -1.6] | -5.2 [-8.0 ; -2.5] |
| f5eleven − temoin | 1236 | -6.7 [-9.4 ; -4.3] | -7.2 [-11.9 ; -2.7] | -6.2 [-9.0 ; -3.3] |
| f5eleven − temoin | **moyenne des graines neuves** | -6.2 [-8.8 ; -3.7] | -6.8 [-12.1 ; -2.2] | -5.7 [-8.5 ; -3.0] |

### EER (%)

| Modèle | Complet | Finale | Diagnostic |
|---|---|---|---|
| temoin_s1234 | 25.4 [21.1 ; 30.0] | 28.9 [22.1 ; 37.8] | 21.8 [17.0 ; 27.4] |
| f5_s1234 | 22.2 [18.4 ; 26.5] | 22.7 [17.4 ; 29.3] | 21.4 [16.1 ; 27.6] |
| f5_s1235 | 21.9 [18.2 ; 26.1] | 23.1 [17.7 ; 30.3] | 20.6 [15.5 ; 26.5] |
| temoin_s1235 | 24.6 [20.5 ; 29.1] | 27.9 [21.6 ; 36.2] | 21.9 [16.7 ; 27.3] |
| f5eleven_s1235 | 18.9 [15.4 ; 22.8] | 21.4 [16.0 ; 27.6] | 16.7 [12.5 ; 21.9] |
| f5_s1236 | 21.4 [17.8 ; 25.5] | 22.0 [16.9 ; 28.4] | 20.4 [15.5 ; 26.6] |
| temoin_s1236 | 25.7 [21.7 ; 30.1] | 28.3 [22.1 ; 36.0] | 22.9 [17.7 ; 28.5] |
| f5eleven_s1236 | 19.0 [15.5 ; 22.7] | 21.0 [15.4 ; 27.1] | 16.7 [12.7 ; 21.9] |

### Runs

  - `temoin_s1234`, RawBoost algo 3, augmentation aucune, graine 1234, NVIDIA L4. EER de sélection (%) q1 0.59, q2 0.62, q3 0.36, q4 0.37, quart retenu 3. Fichiers vus {'spoofceleb_spoof': 46371, 'asvspoof_spoof': 22913, 'spoofceleb_bonafide': 4637, 'asvspoof_bonafide': 2591}.
  - `f5_s1234`, RawBoost algo 3, augmentation aucune, graine 1234, Tesla T4. EER de sélection (%) q1 1.89, q2 1.58, q3 1.45, q4 1.24, quart retenu 4. Fichiers vus {'spoofceleb_spoof': 46367, 'asvspoof_spoof': 22914, 'spoofceleb_bonafide': 4641, 'asvspoof_bonafide': 2590}.
  - `f5_s1235`, RawBoost algo 3, augmentation aucune, graine 1235, Tesla T4. EER de sélection (%) q1 1.40, q2 1.47, q3 1.44, q4 1.24, quart retenu 4. Fichiers vus {'asvspoof_spoof': 22915, 'spoofceleb_spoof': 46287, 'asvspoof_bonafide': 2589, 'spoofceleb_bonafide': 4721}.
  - `temoin_s1235`, RawBoost algo 3, augmentation aucune, graine 1235, Tesla T4. EER de sélection (%) q1 0.60, q2 0.42, q3 0.24, q4 0.22, quart retenu 4. Fichiers vus {'asvspoof_spoof': 22913, 'spoofceleb_spoof': 46326, 'asvspoof_bonafide': 2591, 'spoofceleb_bonafide': 4682}.
  - `f5eleven_s1235`, RawBoost algo 3, augmentation aucune, graine 1235, Tesla T4. EER de sélection (%) q1 1.83, q2 1.79, q3 1.50, q4 1.08, quart retenu 4. Fichiers vus {'spoofceleb_spoof': 46336, 'asvspoof_spoof': 22906, 'asvspoof_bonafide': 2598, 'spoofceleb_bonafide': 4672}.
  - `f5_s1236`, RawBoost algo 3, augmentation aucune, graine 1236, Tesla T4. EER de sélection (%) q1 1.87, q2 1.25, q3 1.05, q4 0.83, quart retenu 4. Fichiers vus {'spoofceleb_spoof': 46344, 'asvspoof_spoof': 22915, 'asvspoof_bonafide': 2589, 'spoofceleb_bonafide': 4664}.
  - `temoin_s1236`, RawBoost algo 3, augmentation aucune, graine 1236, Tesla T4. EER de sélection (%) q1 0.68, q2 0.33, q3 0.37, q4 0.43, quart retenu 2. Fichiers vus {'spoofceleb_spoof': 46412, 'asvspoof_spoof': 22915, 'asvspoof_bonafide': 2589, 'spoofceleb_bonafide': 4596}.
  - `f5eleven_s1236`, RawBoost algo 3, augmentation aucune, graine 1236, Tesla T4. EER de sélection (%) q1 1.79, q2 2.03, q3 1.40, q4 1.24, quart retenu 4. Fichiers vus {'asvspoof_spoof': 22915, 'asvspoof_bonafide': 2589, 'spoofceleb_spoof': 46356, 'spoofceleb_bonafide': 4652}.
