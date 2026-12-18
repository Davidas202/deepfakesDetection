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
| lin_l8_scl2_f5c2 | 1 | 56587 | 7217 | 4498 | 61085 |
| lin_l8_scl2 | 1 | 56587 | 7217 | — | 56587 |
| lin_l8_asv_f5c2 | 1 | 5580 | 2580 | 4498 | 10078 |
| lin_l8_asv | 1 | 5580 | 2580 | — | 5580 |

### EER (%)

| Tête | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| lin_l8_scl2_f5c2 | 28.2 [22.3 ; 34.3] | 31.5 [21.0 ; 40.0] | 26.4 [20.0 ; 33.8] | 15.3 [11.7 ; 18.9] | 2.3 [1.5 ; 3.3] | 4.8 [3.7 ; 6.2] |
| lin_l8_scl2 | 31.7 [25.5 ; 37.7] | 33.5 [24.1 ; 41.9] | 30.4 [22.4 ; 39.0] | 11.3 [8.6 ; 14.2] | 1.7 [1.2 ; 2.3] | 3.0 [2.0 ; 4.0] |
| lin_l8_asv_f5c2 | 42.3 [35.8 ; 49.0] | 46.5 [37.4 ; 57.4] | 39.9 [32.1 ; 48.4] | 14.3 [10.7 ; 18.0] | 0.2 [0.0 ; 0.2] | 31.6 [28.8 ; 35.0] |
| lin_l8_asv | 38.8 [32.1 ; 45.0] | 42.8 [34.8 ; 51.7] | 36.0 [27.9 ; 44.3] | 14.0 [10.8 ; 17.1] | 0.5 [0.2 ; 1.0] | 35.8 [33.3 ; 38.6] |

### Différences appariées (points d'EER, négatif = la tête avec clones a un EER plus bas)

| Différence | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| lin_l8_scl2_f5c2 − lin_l8_scl2 | -3.5 [-6.3 ; -1.0] | -2.0 [-9.5 ; 2.9] | -4.0 [-6.6 ; -0.3] | +4.0 [1.7 ; 6.3] | +0.6 [0.2 ; 1.3] | +1.7 [0.8 ; 3.2] |
| lin_l8_asv_f5c2 − lin_l8_asv | +3.5 [0.8 ; 6.7] | +3.8 [-0.5 ; 7.5] | +3.9 [0.4 ; 8.1] | +0.3 [-2.7 ; 3.2] | -0.4 [-0.9 ; -0.1] | -4.3 [-6.5 ; -1.6] |

### Au seuil d'EER de chaque tête sur ASVspoof eval

| Tête | Groupe | Seuil | Vrais rejetés % | Faux acceptés % |
|---|---|---|---|---|
| lin_l8_scl2_f5c2 | ML-ITW | 0.993 | 28.0 | 28.4 |
| lin_l8_scl2_f5c2 | ML-ITW anglais | 0.993 | 26.6 | 38.5 |
| lin_l8_scl2_f5c2 | ML-ITW autres langues | 0.993 | 28.6 | 24.0 |
| lin_l8_scl2_f5c2 | In-the-Wild | 0.993 | 54.1 | 0.6 |
| lin_l8_scl2_f5c2 | ASVspoof eval | 0.993 | 2.3 | 2.3 |
| lin_l8_scl2_f5c2 | SpoofCeleb eval | 0.993 | 22.2 | 0.4 |
| lin_l8_scl2 | ML-ITW | 0.996 | 17.2 | 48.3 |
| lin_l8_scl2 | ML-ITW anglais | 0.996 | 12.9 | 69.8 |
| lin_l8_scl2 | ML-ITW autres langues | 0.996 | 19.4 | 39.0 |
| lin_l8_scl2 | In-the-Wild | 0.996 | 33.3 | 1.9 |
| lin_l8_scl2 | ASVspoof eval | 0.996 | 1.7 | 1.7 |
| lin_l8_scl2 | SpoofCeleb eval | 0.996 | 16.4 | 0.2 |
| lin_l8_asv_f5c2 | ML-ITW | 0.994 | 99.9 | 0.0 |
| lin_l8_asv_f5c2 | ML-ITW anglais | 0.994 | 99.8 | 0.0 |
| lin_l8_asv_f5c2 | ML-ITW autres langues | 0.994 | 99.9 | 0.0 |
| lin_l8_asv_f5c2 | In-the-Wild | 0.994 | 98.5 | 0.1 |
| lin_l8_asv_f5c2 | ASVspoof eval | 0.994 | 0.2 | 0.1 |
| lin_l8_asv_f5c2 | SpoofCeleb eval | 0.994 | 100.0 | 0.0 |
| lin_l8_asv | ML-ITW | 1.000 | 85.9 | 10.9 |
| lin_l8_asv | ML-ITW anglais | 1.000 | 81.3 | 13.3 |
| lin_l8_asv | ML-ITW autres langues | 1.000 | 88.2 | 9.8 |
| lin_l8_asv | In-the-Wild | 1.000 | 63.0 | 1.0 |
| lin_l8_asv | ASVspoof eval | 1.000 | 0.6 | 0.5 |
| lin_l8_asv | SpoofCeleb eval | 1.000 | 99.2 | 0.2 |
