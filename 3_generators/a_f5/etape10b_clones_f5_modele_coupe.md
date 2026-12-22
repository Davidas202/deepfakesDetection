## Étape 10, clones F5-TTS des vrais de SpoofCeleb sur les têtes linéaires (f5c2)

- Clones : 4498 générés sur 4637 vrais visés
  (/content/drive/MyDrive/deepfakesDetection/etape10/clones_c2/clones.csv). Sans clone : 139
  (aucune référence utilisable 88, pas de parole dans le clone 45, exception 6).
  Langues des vrais sautés : —.
- Génération : F5TTS_v1_Base, vitesse naturelle, nfe_step 32,
  graine 7030 ; texte : whisper 4498 ;
  soxr VHQ 24 → 16 kHz, silences de début et de fin retirés par Silero (speech_pad_ms=0), FLAC 16 bits ; aucune augmentation.
- Entrée des têtes : couche 8 du modèle figé, 64 600 échantillons (même code que l'étape 4).
- ML-ITW : partie diagnostic seulement. Extraits : ML-ITW 17050 extraits (13287 vrais) / 110 locuteurs, ML-ITW anglais 5525 extraits (4392 vrais) / 36 locuteurs, ML-ITW autres langues 11525 extraits (8895 vrais) / 82 locuteurs, In-the-Wild 10000 extraits (6282 vrais) / 54 locuteurs, ASVspoof eval 5000 extraits (516 vrais) / 67 locuteurs, SpoofCeleb eval 5000 extraits (500 vrais) / 40 locuteurs.
- IC 95 % par bootstrap sur les locuteurs (1000 tirages, graine 7030), les mêmes tirages pour
  toutes les têtes : les différences sont appariées.

### Clones (moyenne / médiane / p10 / p90)

| Mesure | Valeur |
|---|---|
| Taux d'erreur de mots du clone (Whisper) | 0.165 / 0.000 / 0.000 / 0.286 |
| Similarité ECAPA clone / vrai | 0.433 / 0.443 / 0.229 / 0.625 |
| Similarité ECAPA référence / vrai | 0.535 / 0.542 / 0.359 / 0.703 |
| Durée du vrai (s) | 2.58 / 2.16 / 1.18 / 4.67 |
| Parole du vrai, sans silences de bord (s) | 2.54 / 2.09 / 1.13 / 4.64 |
| Durée du clone écrit (s) | 2.18 / 1.72 / 0.75 / 4.30 |
| Silence de début retiré du clone (s) | 0.41 / 0.38 / 0.29 / 0.58 |
| Silence de fin retiré du clone (s) | 0.00 / 0.00 / 0.00 / 0.00 |
| Durée de la référence (s) | 4.32 / 3.93 / 3.14 / 6.14 |
| Crête du clone (dBFS) | -11.02 / -10.68 / -19.47 / -2.97 |
| Clones avec échantillons écrêtés | 163 |

### Données d'entraînement (moyenne sur les tirages)

| Tête | Tirages | Extraits de l'étape 4 | dont vrais | Clones par tirage | Exemples |
|---|---|---|---|---|---|
| lin_c8_l8_scl025 | 5 | 12059 | 3169 | — | 12059 |
| lin_c8_l8_scl2 | 1 | 56587 | 7217 | — | 56587 |
| lin_c8_l8_scl2_f5c2 | 1 | 56587 | 7217 | 4498 | 61085 |

### EER (%)

| Tête | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| lin_c8_l8_scl025 | 26.3 [21.1 ; 32.0] | 27.3 [20.6 ; 35.4] | 25.4 [18.9 ; 33.7] | 5.6 [3.9 ; 7.7] | 0.3 [0.1 ; 1.0] | 1.8 [1.2 ; 2.4] |
| lin_l8_coupe8_C2 | 26.1 [20.9 ; 31.5] | 28.0 [21.5 ; 34.7] | 25.4 [19.0 ; 33.6] | 6.9 [4.6 ; 9.3] | 1.0 [0.4 ; 1.9] | 1.0 [0.7 ; 1.6] |
| lin_c8_l8_scl2 | 26.2 [20.5 ; 32.1] | 25.9 [19.6 ; 33.5] | 26.0 [19.0 ; 34.3] | 6.8 [4.8 ; 8.9] | 1.1 [0.7 ; 1.9] | 1.3 [0.8 ; 1.4] |
| lin_c8_l8_scl2_f5c2 | 27.5 [21.8 ; 33.7] | 28.8 [20.7 ; 37.1] | 26.3 [19.2 ; 34.7] | 9.4 [7.2 ; 11.9] | 1.9 [1.4 ; 2.7] | 2.8 [1.8 ; 3.4] |

### Différences appariées (points d'EER, négatif = la tête avec clones a un EER plus bas)

| Différence | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| lin_c8_l8_scl025 − lin_l8_coupe8_C2 | +0.2 [-1.6 ; 1.8] | -0.7 [-3.8 ; 3.0] | +0.1 [-1.7 ; 2.1] | -1.3 [-2.6 ; -0.0] | -0.6 [-1.3 ; -0.2] | +0.8 [0.2 ; 1.2] |
| lin_c8_l8_scl2 − lin_l8_coupe8_C2 | +0.1 [-1.4 ; 1.3] | -2.1 [-3.8 ; 0.6] | +0.6 [-1.2 ; 2.4] | -0.1 [-1.3 ; 1.0] | +0.2 [-0.6 ; 0.6] | +0.2 [-0.5 ; 0.4] |
| lin_c8_l8_scl2_f5c2 − lin_l8_coupe8_C2 | +1.4 [-1.2 ; 3.8] | +0.8 [-5.9 ; 7.1] | +0.9 [-1.6 ; 4.0] | +2.5 [0.6 ; 4.7] | +0.9 [0.0 ; 1.6] | +1.8 [0.7 ; 2.4] |
| lin_c8_l8_scl2_f5c2 − lin_c8_l8_scl2 | +1.3 [-1.0 ; 3.6] | +2.9 [-4.2 ; 8.5] | +0.3 [-1.5 ; 2.6] | +2.7 [0.9 ; 4.3] | +0.8 [0.3 ; 1.3] | +1.5 [0.8 ; 2.3] |

### Au seuil d'EER de chaque tête sur ASVspoof eval

| Tête | Groupe | Seuil | Vrais rejetés % | Faux acceptés % |
|---|---|---|---|---|
| lin_c8_l8_scl025 | ML-ITW | 0.989 | 15.6 | 40.2 |
| lin_c8_l8_scl025 | ML-ITW anglais | 0.989 | 12.1 | 57.0 |
| lin_c8_l8_scl025 | ML-ITW autres langues | 0.989 | 17.3 | 33.0 |
| lin_c8_l8_scl025 | In-the-Wild | 0.989 | 16.9 | 2.0 |
| lin_c8_l8_scl025 | ASVspoof eval | 0.989 | 0.4 | 0.3 |
| lin_c8_l8_scl025 | SpoofCeleb eval | 0.989 | 25.4 | 0.0 |
| lin_l8_coupe8_C2 | ML-ITW | 0.935 | 8.9 | 53.4 |
| lin_l8_coupe8_C2 | ML-ITW anglais | 0.935 | 5.7 | 77.3 |
| lin_l8_coupe8_C2 | ML-ITW autres langues | 0.935 | 10.5 | 43.1 |
| lin_l8_coupe8_C2 | In-the-Wild | 0.935 | 9.2 | 4.7 |
| lin_l8_coupe8_C2 | ASVspoof eval | 0.935 | 1.2 | 0.8 |
| lin_l8_coupe8_C2 | SpoofCeleb eval | 0.935 | 7.2 | 0.1 |
| lin_c8_l8_scl2 | ML-ITW | 1.000 | 11.1 | 50.1 |
| lin_c8_l8_scl2 | ML-ITW anglais | 1.000 | 7.1 | 72.3 |
| lin_c8_l8_scl2 | ML-ITW autres langues | 1.000 | 13.1 | 40.5 |
| lin_c8_l8_scl2 | In-the-Wild | 1.000 | 14.5 | 2.4 |
| lin_c8_l8_scl2 | ASVspoof eval | 1.000 | 1.2 | 1.1 |
| lin_c8_l8_scl2 | SpoofCeleb eval | 1.000 | 14.0 | 0.1 |
| lin_c8_l8_scl2_f5c2 | ML-ITW | 0.996 | 18.1 | 40.2 |
| lin_c8_l8_scl2_f5c2 | ML-ITW anglais | 0.996 | 14.7 | 55.7 |
| lin_c8_l8_scl2_f5c2 | ML-ITW autres langues | 0.996 | 19.8 | 33.5 |
| lin_c8_l8_scl2_f5c2 | In-the-Wild | 0.996 | 32.3 | 1.1 |
| lin_c8_l8_scl2_f5c2 | ASVspoof eval | 0.996 | 1.9 | 1.9 |
| lin_c8_l8_scl2_f5c2 | SpoofCeleb eval | 0.996 | 13.8 | 0.1 |
