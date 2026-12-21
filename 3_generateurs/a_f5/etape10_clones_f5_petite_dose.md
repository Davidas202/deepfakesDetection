## Étape 10, clones F5-TTS des vrais de SpoofCeleb sur les têtes linéaires (f5)

- Clones : 1732 générés sur 1786 vrais visés
  (/content/drive/MyDrive/deepfakesDetection/etape10/clones/clones.csv). Sans clone : 54
  (aucune référence utilisable 37, pas de parole dans le clone 16, exception 1).
  Langues des vrais sautés : —.
- Génération : F5TTS_v1_Base, vitesse naturelle, nfe_step 32,
  graine 7030 ; texte : whisper 1732 ;
  soxr VHQ 24 → 16 kHz, silences de début et de fin retirés par Silero (speech_pad_ms=0), FLAC 16 bits ; aucune augmentation.
- Entrée des têtes : couche 8 du modèle figé, 64 600 échantillons (même code que l'étape 4).
- ML-ITW : partie diagnostic seulement. Extraits : ML-ITW 17050 extraits (13287 vrais) / 110 locuteurs, ML-ITW anglais 5525 extraits (4392 vrais) / 36 locuteurs, ML-ITW autres langues 11525 extraits (8895 vrais) / 82 locuteurs, In-the-Wild 10000 extraits (6282 vrais) / 54 locuteurs, ASVspoof eval 5000 extraits (516 vrais) / 67 locuteurs, SpoofCeleb eval 5000 extraits (500 vrais) / 40 locuteurs.
- IC 95 % par bootstrap sur les locuteurs (1000 tirages, graine 7030), les mêmes tirages pour
  toutes les têtes : les différences sont appariées.

### Clones (moyenne / médiane / p10 / p90)

| Mesure | Valeur |
|---|---|
| Taux d'erreur de mots du clone (Whisper) | 0.157 / 0.000 / 0.000 / 0.250 |
| Similarité ECAPA clone / vrai | 0.434 / 0.441 / 0.230 / 0.625 |
| Similarité ECAPA référence / vrai | 0.534 / 0.541 / 0.353 / 0.703 |
| Durée du vrai (s) | 2.52 / 2.10 / 1.18 / 4.49 |
| Parole du vrai, sans silences de bord (s) | 2.48 / 2.05 / 1.13 / 4.42 |
| Durée du clone écrit (s) | 2.13 / 1.68 / 0.78 / 4.14 |
| Silence de début retiré du clone (s) | 0.41 / 0.38 / 0.29 / 0.54 |
| Silence de fin retiré du clone (s) | 0.00 / 0.00 / 0.00 / 0.00 |
| Durée de la référence (s) | 4.28 / 3.86 / 3.14 / 6.01 |
| Crête du clone (dBFS) | -11.05 / -10.71 / -19.76 / -3.01 |
| Clones avec échantillons écrêtés | 61 |

### Données d'entraînement (moyenne sur les tirages)

| Tête | Tirages | Extraits de l'étape 4 | dont vrais | Clones par tirage | Exemples |
|---|---|---|---|---|---|
| lin_l8_scl025_f5 | 5 | 12059 | 3169 | 575, 570, 568, 571, 573 | 12630 |
| lin_l8_scl025 | 5 | 12059 | 3169 | — | 12059 |
| lin_l8_asv_f5 | 5 | 5580 | 2580 | 575, 570, 568, 571, 573 | 6151 |
| lin_l8_asv | 1 | 5580 | 2580 | — | 5580 |

### EER (%)

| Tête | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| lin_l8_scl025_f5 | 26.8 [21.1 ; 33.3] | 29.9 [20.3 ; 40.6] | 25.4 [19.1 ; 33.6] | 10.1 [7.5 ; 13.0] | 1.0 [0.4 ; 1.3] | 5.0 [3.8 ; 6.0] |
| lin_l8_scl025 | 29.4 [23.3 ; 35.4] | 31.9 [23.6 ; 40.5] | 27.6 [20.4 ; 35.5] | 8.3 [6.0 ; 10.5] | 0.5 [0.1 ; 1.5] | 3.4 [2.7 ; 4.4] |
| lin_l8_asv_f5 | 45.4 [38.2 ; 52.8] | 46.8 [36.0 ; 59.3] | 44.4 [35.9 ; 53.7] | 15.0 [11.5 ; 18.8] | 0.2 [0.0 ; 0.4] | 37.8 [35.3 ; 41.4] |
| lin_l8_asv | 38.8 [32.1 ; 45.0] | 42.8 [34.8 ; 51.7] | 36.0 [27.9 ; 44.3] | 14.0 [10.8 ; 17.1] | 0.5 [0.2 ; 1.0] | 35.8 [33.3 ; 38.6] |

### Différences appariées (points d'EER, négatif = la tête avec clones a un EER plus bas)

| Différence | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| lin_l8_scl025_f5 − lin_l8_scl025 | -2.5 [-4.4 ; -0.2] | -2.0 [-8.5 ; 5.3] | -2.2 [-4.0 ; 0.2] | +1.8 [-0.2 ; 4.0] | +0.6 [-0.5 ; 0.7] | +1.7 [0.4 ; 2.4] |
| lin_l8_asv_f5 − lin_l8_asv | +6.6 [4.3 ; 9.5] | +4.1 [-0.3 ; 8.8] | +8.5 [5.7 ; 12.1] | +1.0 [-0.9 ; 3.1] | -0.4 [-0.9 ; -0.0] | +2.0 [0.1 ; 4.2] |

### Au seuil d'EER de chaque tête sur ASVspoof eval

| Tête | Groupe | Seuil | Vrais rejetés % | Faux acceptés % |
|---|---|---|---|---|
| lin_l8_scl025_f5 | ML-ITW | 0.861 | 31.8 | 22.4 |
| lin_l8_scl025_f5 | ML-ITW anglais | 0.861 | 28.3 | 32.0 |
| lin_l8_scl025_f5 | ML-ITW autres langues | 0.861 | 33.5 | 18.3 |
| lin_l8_scl025_f5 | In-the-Wild | 0.861 | 50.5 | 0.3 |
| lin_l8_scl025_f5 | ASVspoof eval | 0.861 | 1.0 | 1.1 |
| lin_l8_scl025_f5 | SpoofCeleb eval | 0.861 | 30.6 | 0.3 |
| lin_l8_scl025 | ML-ITW | 0.985 | 25.4 | 33.9 |
| lin_l8_scl025 | ML-ITW anglais | 0.985 | 22.2 | 47.2 |
| lin_l8_scl025 | ML-ITW autres langues | 0.985 | 27.0 | 28.1 |
| lin_l8_scl025 | In-the-Wild | 0.985 | 38.0 | 0.8 |
| lin_l8_scl025 | ASVspoof eval | 0.985 | 0.8 | 0.2 |
| lin_l8_scl025 | SpoofCeleb eval | 0.985 | 38.4 | 0.0 |
| lin_l8_asv_f5 | ML-ITW | 0.999 | 100.0 | 0.1 |
| lin_l8_asv_f5 | ML-ITW anglais | 0.999 | 100.0 | 0.3 |
| lin_l8_asv_f5 | ML-ITW autres langues | 0.999 | 100.0 | 0.0 |
| lin_l8_asv_f5 | In-the-Wild | 0.999 | 98.6 | 0.0 |
| lin_l8_asv_f5 | ASVspoof eval | 0.999 | 0.2 | 0.1 |
| lin_l8_asv_f5 | SpoofCeleb eval | 0.999 | 100.0 | 0.0 |
| lin_l8_asv | ML-ITW | 1.000 | 85.9 | 10.9 |
| lin_l8_asv | ML-ITW anglais | 1.000 | 81.3 | 13.3 |
| lin_l8_asv | ML-ITW autres langues | 1.000 | 88.2 | 9.8 |
| lin_l8_asv | In-the-Wild | 1.000 | 63.0 | 1.0 |
| lin_l8_asv | ASVspoof eval | 1.000 | 0.6 | 0.5 |
| lin_l8_asv | SpoofCeleb eval | 1.000 | 99.2 | 0.2 |
