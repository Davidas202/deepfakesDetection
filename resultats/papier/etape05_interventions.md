## Étape 5, interventions sur l'entrée

- Extraits : ASVspoof eval 1000 vrais / 1000 faux, SpoofCeleb 1000 vrais / 1000 faux, In-the-Wild 1000 vrais / 1000 faux, ML-ITW 1000 vrais / 1000 faux. ASVspoof eval (et non train) pour ASVspoof.
- Chaque condition transforme l'audio décodé (16 kHz) de tous les extraits, vrais et faux, avant la coupe à
  64 600 échantillons : silence_1s (1 s de silence numérique au début), vad (Silero, piste B), niveau (−23 dBFS),
  bande_8k (aller-retour à 8 kHz), aac32 et opus32 (ffmpeg, 32 kb/s), bruit_rsb20 (bruit blanc gaussien à
  20 dB de RSB ; réglage provisoire, à aligner sur celui de David).
- Déplacement = moyenne, sur les mêmes extraits, du score avec l'intervention moins le score de ref.
- Seuil : EER d'ASVspoof 2019 eval (A3) pour Best_LA_model_for_DF ; pour les autres modèles, EER de leurs scores
  ref sur les extraits ASVspoof eval de cet échantillon. IC 95 % par bootstrap sur les locuteurs (1000 tirages).

### Best_LA_model_for_DF (seuil 1.727)

| Condition | Corpus | EER % [IC] | Δ EER (pts) | Déplacement vrais | Déplacement faux | Vrais rejetés % | Faux acceptés % |
|---|---|---|---|---|---|---|---|
| ref | ASVspoof eval | 0.2 [0.0 ; 0.3] | +0.0 | +0.00 | +0.00 | 0.1 | 0.0 |
| ref | SpoofCeleb | 31.8 [29.6 ; 33.8] | +0.0 | +0.00 | +0.00 | 100.0 | 0.2 |
| ref | In-the-Wild | 14.5 [11.0 ; 18.4] | +0.0 | +0.00 | +0.00 | 79.1 | 0.5 |
| ref | ML-ITW | 49.0 [41.8 ; 55.0] | +0.0 | +0.00 | +0.00 | 98.6 | 1.5 |
| silence_1s | ASVspoof eval | 4.6 [3.5 ; 6.2] | +4.5 | +0.05 | +0.93 | 0.2 | 10.0 |
| silence_1s | SpoofCeleb | 20.2 [18.4 ; 22.0] | -11.6 | +1.96 | +0.30 | 85.9 | 2.0 |
| silence_1s | In-the-Wild | 13.7 [10.4 ; 16.8] | -0.9 | +1.57 | +0.25 | 61.2 | 1.0 |
| silence_1s | ML-ITW | 49.1 [41.0 ; 54.9] | +0.1 | +2.57 | +2.40 | 75.8 | 25.4 |
| vad | ASVspoof eval | 5.2 [4.3 ; 6.3] | +5.0 | -5.75 | -0.03 | 84.4 | 0.0 |
| vad | SpoofCeleb | 31.6 [29.6 ; 33.9] | -0.1 | +0.00 | -0.01 | 100.0 | 0.0 |
| vad | In-the-Wild | 20.0 [16.6 ; 23.2] | +5.5 | -1.72 | -0.01 | 96.8 | 0.4 |
| vad | ML-ITW | 52.0 [43.9 ; 57.6] | +2.9 | -0.05 | -0.06 | 98.8 | 1.1 |
| niveau | ASVspoof eval | 0.3 [0.0 ; 0.5] | +0.2 | -0.01 | -0.00 | 0.4 | 0.2 |
| niveau | SpoofCeleb | 24.3 [22.2 ; 26.3] | -7.5 | +0.06 | -0.03 | 99.9 | 0.0 |
| niveau | In-the-Wild | 11.1 [8.1 ; 14.5] | -3.4 | +0.49 | -0.04 | 72.0 | 0.4 |
| niveau | ML-ITW | 42.8 [35.9 ; 49.3] | -6.3 | +0.03 | -0.10 | 98.7 | 0.9 |
| bande_8k | ASVspoof eval | 0.2 [0.0 ; 0.5] | +0.0 | -0.04 | -0.02 | 0.6 | 0.0 |
| bande_8k | SpoofCeleb | 32.6 [30.6 ; 34.9] | +0.8 | +0.03 | +0.02 | 99.9 | 0.3 |
| bande_8k | In-the-Wild | 17.0 [12.9 ; 21.1] | +2.5 | -0.50 | +0.00 | 83.9 | 0.5 |
| bande_8k | ML-ITW | 50.6 [43.9 ; 56.8] | +1.5 | -0.13 | -0.05 | 99.4 | 1.4 |
| aac32 | ASVspoof eval | 2.4 [1.4 ; 3.2] | +2.2 | -2.79 | -0.02 | 40.7 | 0.1 |
| aac32 | SpoofCeleb | 38.0 [36.2 ; 40.3] | +6.3 | -0.03 | +0.03 | 100.0 | 0.1 |
| aac32 | In-the-Wild | 15.2 [11.9 ; 18.8] | +0.7 | -1.03 | +0.04 | 95.4 | 0.5 |
| aac32 | ML-ITW | 47.3 [39.6 ; 53.6] | -1.8 | -0.13 | -0.07 | 99.4 | 1.2 |
| opus32 | ASVspoof eval | 0.2 [0.0 ; 0.4] | +0.0 | -0.01 | -0.02 | 0.5 | 0.1 |
| opus32 | SpoofCeleb | 33.9 [31.6 ; 35.8] | +2.1 | -0.02 | +0.01 | 100.0 | 0.2 |
| opus32 | In-the-Wild | 17.3 [13.6 ; 21.2] | +2.8 | -0.54 | -0.01 | 84.1 | 0.4 |
| opus32 | ML-ITW | 48.3 [41.8 ; 54.3] | -0.8 | -0.13 | -0.10 | 99.4 | 1.3 |
| bruit_rsb20 | ASVspoof eval | 0.1 [0.0 ; 0.4] | -0.1 | +0.09 | +0.02 | 0.2 | 0.1 |
| bruit_rsb20 | SpoofCeleb | 33.4 [31.0 ; 35.3] | +1.6 | +0.12 | +0.04 | 99.4 | 0.4 |
| bruit_rsb20 | In-the-Wild | 15.8 [12.5 ; 19.5] | +1.3 | -0.27 | +0.01 | 78.0 | 0.7 |
| bruit_rsb20 | ML-ITW | 53.0 [46.8 ; 58.8] | +4.0 | -0.17 | -0.07 | 99.3 | 1.5 |

- Figure : `E5_interventions/deplacement_scores_Best_LA_model_for_DF.png`.
