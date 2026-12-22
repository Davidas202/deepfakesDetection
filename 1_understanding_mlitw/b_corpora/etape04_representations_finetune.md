## Étape 4, représentations : carte, transfert, directions (finetune)

- Échantillon de l'étape 2 : ASVspoof 2580 vrais / 3000 faux, SpoofCeleb 3000 vrais / 3000 faux, In-the-Wild 3000 vrais / 3000 faux, ML-ITW 3000 vrais / 3000 faux. Sondes comme en C3, plis groupés par locuteur, IC 95 % par bootstrap
  sur les locuteurs du test (1000 tirages, sans la variabilité de l'ajustement).
- Toutes les représentations : `4b_transfert.csv` (avec 4d) et `4c_cosinus.csv` ; 4a sur l8,l24,aasist.
- 4d : un recentrage décale tous les scores linéaires d'un corpus d'une même constante, donc ne change pas son EER.
  Il est lu au seuil fixé sur le corpus d'entraînement (seuil d'EER de ses propres scores ; diagonale : seuil d'EER
  des scores hors pli), en HTER = moyenne des vrais rejetés et des faux acceptés.
  Ci-dessous, les représentations l8,l24,aasist.

### l8

4b, EER % [IC 95 %] :

| Entraînée sur \ testée sur | ASVspoof | SpoofCeleb | In-the-Wild | ML-ITW |
|---|---|---|---|---|
| ASVspoof | 0.0 [0.0 ; 0.0] | 31.5 [30.3 ; 32.6] | 15.0 [11.6 ; 18.3] | 40.8 [34.8 ; 46.4] |
| SpoofCeleb | 17.5 [16.4 ; 18.9] | 2.6 [2.2 ; 3.1] | 11.0 [8.0 ; 13.9] | 28.3 [22.6 ; 34.1] |
| In-the-Wild | 6.1 [5.1 ; 7.3] | 13.5 [12.7 ; 14.5] | 4.2 [1.6 ; 8.4] | 21.9 [17.3 ; 27.1] |
| ML-ITW | 28.1 [25.6 ; 30.2] | 38.2 [37.1 ; 39.5] | 25.3 [20.7 ; 30.2] | 15.3 [11.5 ; 19.4] |

4d, HTER % [IC 95 %] au seuil du corpus d'entraînement, sans recentrage :

| Entraînée sur \ testée sur | ASVspoof | SpoofCeleb | In-the-Wild | ML-ITW |
|---|---|---|---|---|
| ASVspoof | 0.0 [0.0 ; 0.0] | 45.8 [45.1 ; 46.4] | 16.6 [13.0 ; 20.1] | 40.3 [34.9 ; 45.3] |
| SpoofCeleb | 15.3 [13.6 ; 17.3] | 2.7 [2.2 ; 3.1] | 11.1 [8.1 ; 14.2] | 35.8 [29.3 ; 41.7] |
| In-the-Wild | 12.2 [11.2 ; 13.2] | 15.8 [14.9 ; 16.8] | 4.2 [2.1 ; 7.1] | 26.8 [22.2 ; 31.9] |
| ML-ITW | 45.0 [43.2 ; 46.6] | 40.9 [39.7 ; 42.0] | 25.4 [21.0 ; 30.3] | 15.3 [11.6 ; 19.5] |

4d, HTER % [IC 95 %] au même type de seuil, chaque corpus recentré sur sa moyenne :

| Entraînée sur \ testée sur | ASVspoof | SpoofCeleb | In-the-Wild | ML-ITW |
|---|---|---|---|---|
| ASVspoof | 0.0 [0.0 ; 0.0] | 35.9 [34.8 ; 37.2] | 18.1 [14.4 ; 21.8] | 45.1 [39.3 ; 50.0] |
| SpoofCeleb | 13.4 [12.5 ; 14.3] | 2.7 [2.2 ; 3.1] | 12.3 [9.2 ; 15.8] | 29.0 [23.3 ; 35.5] |
| In-the-Wild | 9.2 [8.0 ; 10.3] | 13.9 [12.9 ; 14.8] | 4.2 [2.1 ; 7.1] | 23.2 [18.7 ; 28.9] |
| ML-ITW | 27.8 [25.0 ; 30.8] | 38.5 [37.4 ; 39.8] | 25.4 [21.0 ; 30.4] | 15.3 [11.6 ; 19.5] |

4d, variante : EER % [IC 95 %], chaque corpus standardisé sur sa moyenne et son écart-type :

| Entraînée sur \ testée sur | ASVspoof | SpoofCeleb | In-the-Wild | ML-ITW |
|---|---|---|---|---|
| ASVspoof | 0.0 [0.0 ; 0.0] | 27.3 [26.2 ; 28.3] | 13.8 [10.6 ; 16.9] | 41.7 [35.4 ; 47.7] |
| SpoofCeleb | 24.0 [22.2 ; 25.5] | 2.6 [2.2 ; 3.1] | 11.5 [8.5 ; 14.2] | 30.5 [24.4 ; 36.7] |
| In-the-Wild | 7.3 [6.0 ; 8.7] | 13.9 [12.9 ; 14.8] | 4.2 [1.6 ; 8.4] | 24.7 [19.3 ; 30.4] |
| ML-ITW | 30.4 [27.9 ; 32.5] | 34.3 [33.3 ; 35.6] | 27.4 [22.8 ; 32.4] | 15.3 [11.5 ; 19.4] |

4c, cosinus entre directions de classe :

| | ASVspoof | SpoofCeleb | In-the-Wild | ML-ITW |
|---|---|---|---|---|
| ASVspoof | 1.00 | 0.03 | 0.04 | 0.03 |
| SpoofCeleb | 0.03 | 1.00 | 0.19 | 0.09 |
| In-the-Wild | 0.04 | 0.19 | 1.00 | 0.09 |
| ML-ITW | 0.03 | 0.09 | 0.09 | 1.00 |

4a : `E4_representations/finetune/4a_separabilite_l8.png` (AUC % hors pli, 8 groupes).
### l24

4b, EER % [IC 95 %] :

| Entraînée sur \ testée sur | ASVspoof | SpoofCeleb | In-the-Wild | ML-ITW |
|---|---|---|---|---|
| ASVspoof | 0.0 [0.0 ; 0.0] | 28.9 [27.7 ; 29.9] | 14.5 [11.3 ; 18.3] | 44.5 [37.0 ; 50.6] |
| SpoofCeleb | 26.0 [22.1 ; 29.3] | 5.8 [5.2 ; 6.4] | 25.6 [21.7 ; 29.8] | 30.0 [24.5 ; 35.8] |
| In-the-Wild | 3.8 [2.6 ; 5.8] | 18.0 [17.1 ; 19.0] | 5.3 [2.9 ; 9.1] | 36.8 [30.5 ; 42.7] |
| ML-ITW | 20.3 [15.8 ; 24.9] | 40.8 [39.6 ; 41.9] | 24.8 [20.7 ; 29.2] | 15.1 [12.1 ; 18.8] |

4d, HTER % [IC 95 %] au seuil du corpus d'entraînement, sans recentrage :

| Entraînée sur \ testée sur | ASVspoof | SpoofCeleb | In-the-Wild | ML-ITW |
|---|---|---|---|---|
| ASVspoof | 0.0 [0.0 ; 0.0] | 49.9 [49.7 ; 50.0] | 35.8 [32.0 ; 39.1] | 50.3 [49.2 ; 51.4] |
| SpoofCeleb | 26.2 [23.5 ; 29.1] | 5.8 [5.2 ; 6.4] | 26.6 [23.2 ; 30.2] | 35.4 [31.0 ; 39.6] |
| In-the-Wild | 16.0 [15.2 ; 16.7] | 18.1 [17.2 ; 19.1] | 5.3 [3.0 ; 8.2] | 38.9 [33.6 ; 43.4] |
| ML-ITW | 19.7 [15.0 ; 24.6] | 42.4 [41.3 ; 43.4] | 25.2 [21.1 ; 29.6] | 15.1 [12.3 ; 18.8] |

4d, HTER % [IC 95 %] au même type de seuil, chaque corpus recentré sur sa moyenne :

| Entraînée sur \ testée sur | ASVspoof | SpoofCeleb | In-the-Wild | ML-ITW |
|---|---|---|---|---|
| ASVspoof | 0.0 [0.0 ; 0.0] | 38.4 [37.5 ; 39.4] | 23.8 [19.4 ; 27.9] | 48.5 [42.7 ; 53.7] |
| SpoofCeleb | 25.4 [22.7 ; 28.4] | 5.8 [5.2 ; 6.4] | 25.1 [21.2 ; 29.2] | 30.6 [24.8 ; 36.4] |
| In-the-Wild | 9.0 [7.7 ; 10.3] | 19.4 [18.5 ; 20.3] | 5.3 [3.0 ; 8.2] | 37.0 [31.4 ; 42.4] |
| ML-ITW | 18.5 [14.6 ; 22.4] | 40.8 [39.7 ; 41.9] | 24.5 [20.4 ; 28.7] | 15.1 [12.2 ; 18.8] |

4d, variante : EER % [IC 95 %], chaque corpus standardisé sur sa moyenne et son écart-type :

| Entraînée sur \ testée sur | ASVspoof | SpoofCeleb | In-the-Wild | ML-ITW |
|---|---|---|---|---|
| ASVspoof | 0.0 [0.0 ; 0.0] | 32.0 [30.9 ; 33.1] | 16.0 [12.5 ; 19.8] | 44.6 [37.0 ; 50.9] |
| SpoofCeleb | 16.0 [13.7 ; 17.8] | 5.8 [5.2 ; 6.4] | 23.7 [19.9 ; 27.5] | 35.7 [29.8 ; 42.6] |
| In-the-Wild | 25.2 [21.4 ; 28.4] | 20.2 [19.1 ; 21.2] | 5.3 [2.9 ; 9.1] | 37.0 [30.7 ; 42.9] |
| ML-ITW | 68.5 [63.8 ; 73.3] | 43.5 [42.3 ; 44.7] | 36.3 [31.2 ; 41.1] | 15.2 [12.2 ; 18.8] |

4c, cosinus entre directions de classe :

| | ASVspoof | SpoofCeleb | In-the-Wild | ML-ITW |
|---|---|---|---|---|
| ASVspoof | 1.00 | 0.00 | 0.01 | 0.01 |
| SpoofCeleb | 0.00 | 1.00 | 0.16 | 0.08 |
| In-the-Wild | 0.01 | 0.16 | 1.00 | 0.07 |
| ML-ITW | 0.01 | 0.08 | 0.07 | 1.00 |

4a : `E4_representations/finetune/4a_separabilite_l24.png` (AUC % hors pli, 8 groupes).
### aasist

4b, EER % [IC 95 %] :

| Entraînée sur \ testée sur | ASVspoof | SpoofCeleb | In-the-Wild | ML-ITW |
|---|---|---|---|---|
| ASVspoof | 0.0 [0.0 ; 0.0] | 39.7 [38.3 ; 40.9] | 17.0 [13.3 ; 21.4] | 43.3 [36.3 ; 50.0] |
| SpoofCeleb | 0.2 [0.1 ; 0.5] | 17.0 [16.1 ; 17.9] | 23.0 [20.4 ; 25.7] | 48.1 [41.8 ; 53.3] |
| In-the-Wild | 0.3 [0.1 ; 0.4] | 27.2 [26.1 ; 28.2] | 8.8 [6.3 ; 11.6] | 46.2 [39.2 ; 52.9] |
| ML-ITW | 29.1 [26.7 ; 31.4] | 43.8 [42.5 ; 44.8] | 36.8 [32.6 ; 41.2] | 29.7 [23.4 ; 36.5] |

4d, HTER % [IC 95 %] au seuil du corpus d'entraînement, sans recentrage :

| Entraînée sur \ testée sur | ASVspoof | SpoofCeleb | In-the-Wild | ML-ITW |
|---|---|---|---|---|
| ASVspoof | 0.0 [0.0 ; 0.0] | 49.9 [49.8 ; 50.0] | 37.0 [33.4 ; 40.3] | 50.2 [49.3 ; 51.1] |
| SpoofCeleb | 3.4 [2.9 ; 4.0] | 17.0 [16.1 ; 18.0] | 22.9 [20.4 ; 25.6] | 45.7 [40.9 ; 49.9] |
| In-the-Wild | 1.4 [1.1 ; 1.7] | 34.9 [33.8 ; 36.0] | 8.8 [6.5 ; 11.7] | 44.1 [38.5 ; 49.2] |
| ML-ITW | 34.3 [32.3 ; 36.2] | 45.8 [44.7 ; 46.9] | 39.9 [35.7 ; 44.4] | 29.7 [23.4 ; 36.7] |

4d, HTER % [IC 95 %] au même type de seuil, chaque corpus recentré sur sa moyenne :

| Entraînée sur \ testée sur | ASVspoof | SpoofCeleb | In-the-Wild | ML-ITW |
|---|---|---|---|---|
| ASVspoof | 0.0 [0.0 ; 0.0] | 49.5 [49.3 ; 49.7] | 31.9 [27.8 ; 35.6] | 50.4 [48.7 ; 52.0] |
| SpoofCeleb | 0.8 [0.3 ; 1.4] | 17.0 [16.1 ; 18.0] | 23.9 [21.5 ; 26.3] | 48.7 [43.3 ; 53.6] |
| In-the-Wild | 0.8 [0.6 ; 1.0] | 27.6 [26.5 ; 28.7] | 8.9 [6.5 ; 11.7] | 45.1 [38.7 ; 51.7] |
| ML-ITW | 28.0 [25.8 ; 30.1] | 43.6 [42.4 ; 44.8] | 37.3 [33.1 ; 41.9] | 29.8 [23.5 ; 36.8] |

4d, variante : EER % [IC 95 %], chaque corpus standardisé sur sa moyenne et son écart-type :

| Entraînée sur \ testée sur | ASVspoof | SpoofCeleb | In-the-Wild | ML-ITW |
|---|---|---|---|---|
| ASVspoof | 0.0 [0.0 ; 0.0] | 37.2 [36.0 ; 38.4] | 16.6 [12.7 ; 20.5] | 43.2 [36.1 ; 50.4] |
| SpoofCeleb | 95.1 [91.8 ; 97.4] | 17.0 [16.1 ; 17.9] | 49.8 [46.0 ; 53.6] | 50.6 [45.7 ; 55.1] |
| In-the-Wild | 22.4 [20.0 ; 24.6] | 26.9 [25.9 ; 28.1] | 8.9 [6.3 ; 11.6] | 45.5 [38.6 ; 51.6] |
| ML-ITW | 0.1 [0.0 ; 0.2] | 43.2 [42.1 ; 44.4] | 18.1 [15.3 ; 21.3] | 29.8 [23.4 ; 36.5] |

4c, cosinus entre directions de classe :

| | ASVspoof | SpoofCeleb | In-the-Wild | ML-ITW |
|---|---|---|---|---|
| ASVspoof | 1.00 | 0.03 | 0.04 | 0.01 |
| SpoofCeleb | 0.03 | 1.00 | 0.28 | 0.06 |
| In-the-Wild | 0.04 | 0.28 | 1.00 | 0.30 |
| ML-ITW | 0.01 | 0.06 | 0.30 | 1.00 |

4a : `E4_representations/finetune/4a_separabilite_aasist.png` (AUC % hors pli, 8 groupes).

### 4e, résidu de la direction d'ML-ITW et vecteurs de concepts

Résidu = direction d'ML-ITW moins sa part alignée sur celle d'ASVspoof (espace standardisé commun).
Concepts : ridge sur chaque mesure de l'étape 3 (R² hors pli, plis groupés par locuteur), logistique pour
l'anglais contre les autres langues et pour chaque plateforme (ML-ITW), et pour chaque famille de générateurs
(faux de SpoofCeleb) (AUC hors pli) ; classes d'au moins 5 locuteurs. Effacement : composante du concept
retirée de tous les plongements, sondes des quatre corpus réajustées, Δ EER par rapport aux mêmes sondes sans
effacement. Concepts triés par |cos résidu|.

#### l8

- cos(ML-ITW, ASVspoof) = 0.03 ; part de la direction d'ML-ITW alignée sur ASVspoof = 0.1 %.
- cos(ML-ITW, SpoofCeleb) = 0.09 ; cos(résidu, SpoofCeleb) = 0.09.

| Concept | Qualité hors pli | cos résidu | cos ML-ITW | cos ASVspoof | cos SpoofCeleb | Δ EER ASV → ML-ITW (pts) | Δ EER SCL → ML-ITW (pts) |
|---|---|---|---|---|---|---|---|
| plateforme:youtube | AUC hors pli 0.87 | +0.21 | +0.21 | -0.02 | -0.01 | +0.1 | -0.2 |
| plateforme:x | AUC hors pli 0.77 | -0.10 | -0.10 | +0.03 | +0.01 | +0.1 | +0.1 |
| plateforme:rednote | AUC hors pli 0.88 | -0.07 | -0.07 | -0.02 | +0.00 | +0.0 | +0.0 |
| mesure:bp99_hz | R2 hors pli 0.60 | +0.06 | +0.06 | -0.01 | +0.02 | +0.0 | +0.1 |
| plateforme:facebook | AUC hors pli 0.68 | -0.05 | -0.05 | -0.00 | +0.03 | +0.0 | -0.3 |
| plateforme:tiktok | AUC hors pli 0.88 | -0.05 | -0.05 | -0.02 | -0.04 | -0.1 | +0.4 |
| mesure:part_energie_4k | R2 hors pli 0.32 | +0.05 | +0.05 | -0.00 | +0.03 | +0.1 | -0.1 |
| mesure:part_silence | R2 hors pli 0.92 | -0.04 | -0.04 | -0.03 | +0.02 | +0.1 | +0.0 |
| mesure:crete_dbfs | R2 hors pli 0.92 | -0.04 | -0.04 | -0.05 | -0.02 | +0.0 | +0.1 |
| mesure:rms_dbfs | R2 hors pli 0.96 | -0.04 | -0.04 | -0.05 | -0.00 | +0.0 | -0.1 |
| plateforme:douyin | AUC hors pli 0.93 | +0.03 | +0.03 | -0.05 | -0.06 | -0.1 | +0.1 |
| plateforme:bilibili | AUC hors pli 0.73 | +0.03 | +0.03 | -0.02 | -0.03 | +0.2 | +0.0 |
| famille:MatchaTTS | AUC hors pli 1.00 | +0.03 | +0.03 | +0.05 | +0.10 | -0.0 | +0.7 |
| mesure:silence_fin_s | R2 hors pli 0.48 | -0.02 | -0.02 | -0.01 | -0.01 | -0.0 | +0.0 |
| famille:jetons | AUC hors pli 1.00 | -0.02 | -0.02 | -0.04 | -0.09 | +0.0 | -0.1 |
| mesure:silence_debut_s | R2 hors pli 0.88 | +0.02 | +0.02 | +0.02 | +0.00 | +0.0 | -0.1 |
| mesure:coupure_haute_hz | R2 hors pli 0.53 | +0.02 | +0.02 | -0.00 | -0.02 | -0.1 | -0.0 |
| langue:anglais | AUC hors pli 0.99 | -0.02 | -0.02 | -0.04 | +0.03 | +0.4 | -0.2 |
| mesure:facteur_crete_db | R2 hors pli 0.64 | -0.01 | -0.01 | -0.00 | -0.02 | +0.1 | +0.0 |
| mesure:rsb_db | R2 hors pli 0.86 | +0.01 | +0.01 | -0.04 | +0.01 | +0.0 | +0.1 |
| mesure:duree_parole_s | R2 hors pli 0.44 | +0.01 | +0.01 | +0.03 | +0.04 | +0.0 | -0.4 |
| mesure:duree_s | R2 hors pli 0.42 | +0.01 | +0.01 | +0.03 | +0.04 | -0.0 | -0.1 |
| famille:VITS | AUC hors pli 1.00 | +0.01 | +0.01 | -0.01 | +0.08 | -0.0 | -0.6 |
| famille:GradTTS | AUC hors pli 1.00 | -0.00 | -0.00 | +0.02 | +0.00 | +0.1 | +0.0 |
| mesure:trous_spectraux | R2 hors pli 0.80 | +0.00 | +0.00 | -0.00 | +0.01 | +0.0 | +0.0 |
#### l24

- cos(ML-ITW, ASVspoof) = 0.01 ; part de la direction d'ML-ITW alignée sur ASVspoof = 0.0 %.
- cos(ML-ITW, SpoofCeleb) = 0.08 ; cos(résidu, SpoofCeleb) = 0.08.

| Concept | Qualité hors pli | cos résidu | cos ML-ITW | cos ASVspoof | cos SpoofCeleb | Δ EER ASV → ML-ITW (pts) | Δ EER SCL → ML-ITW (pts) |
|---|---|---|---|---|---|---|---|
| plateforme:youtube | AUC hors pli 0.83 | +0.20 | +0.20 | +0.01 | -0.01 | +0.0 | -0.1 |
| plateforme:tiktok | AUC hors pli 0.88 | -0.11 | -0.11 | +0.04 | -0.03 | -0.1 | +0.4 |
| plateforme:rednote | AUC hors pli 0.84 | -0.10 | -0.10 | +0.02 | +0.07 | -0.0 | -0.8 |
| plateforme:x | AUC hors pli 0.73 | -0.08 | -0.08 | +0.00 | -0.01 | +0.0 | -0.0 |
| famille:MatchaTTS | AUC hors pli 0.99 | -0.06 | -0.06 | +0.04 | +0.00 | +0.0 | +0.1 |
| mesure:rsb_db | R2 hors pli 0.86 | -0.06 | -0.06 | -0.00 | -0.01 | +0.0 | +0.0 |
| mesure:rms_dbfs | R2 hors pli 0.96 | -0.05 | -0.05 | -0.00 | -0.06 | +0.0 | +0.1 |
| mesure:facteur_crete_db | R2 hors pli 0.63 | +0.05 | +0.05 | +0.00 | -0.02 | +0.0 | +0.1 |
| mesure:duree_parole_s | R2 hors pli 0.51 | -0.05 | -0.05 | +0.00 | +0.03 | -0.0 | -0.0 |
| mesure:duree_s | R2 hors pli 0.50 | -0.05 | -0.05 | +0.00 | +0.03 | -0.0 | +0.1 |
| plateforme:facebook | AUC hors pli 0.67 | -0.05 | -0.05 | +0.00 | +0.03 | +0.0 | +0.1 |
| mesure:part_silence | R2 hors pli 0.92 | -0.04 | -0.04 | +0.00 | +0.02 | -0.0 | +0.0 |
| famille:GradTTS | AUC hors pli 1.00 | +0.04 | +0.04 | -0.02 | +0.01 | +0.1 | +0.0 |
| mesure:bp99_hz | R2 hors pli 0.62 | +0.04 | +0.04 | +0.00 | +0.07 | +0.0 | -0.1 |
| mesure:coupure_haute_hz | R2 hors pli 0.42 | +0.03 | +0.03 | +0.00 | +0.01 | +0.0 | -0.1 |
| mesure:part_energie_4k | R2 hors pli 0.38 | +0.03 | +0.03 | +0.00 | +0.05 | +0.0 | -0.1 |
| plateforme:douyin | AUC hors pli 0.96 | -0.03 | -0.03 | -0.01 | -0.06 | -0.0 | +0.6 |
| mesure:trous_spectraux | R2 hors pli 0.72 | -0.02 | -0.02 | -0.00 | -0.04 | +0.0 | +0.0 |
| mesure:crete_dbfs | R2 hors pli 0.91 | -0.01 | -0.01 | -0.00 | -0.07 | -0.0 | +0.3 |
| famille:jetons | AUC hors pli 0.99 | +0.01 | +0.01 | -0.02 | -0.04 | +0.0 | +0.8 |
| famille:VITS | AUC hors pli 0.99 | -0.01 | -0.01 | +0.07 | +0.08 | +0.0 | +1.1 |
| mesure:silence_fin_s | R2 hors pli 0.45 | -0.01 | -0.01 | -0.00 | -0.00 | +0.0 | +0.0 |
| plateforme:bilibili | AUC hors pli 0.70 | +0.01 | +0.01 | +0.00 | -0.03 | -0.0 | +0.1 |
| mesure:silence_debut_s | R2 hors pli 0.87 | +0.01 | +0.01 | +0.00 | +0.01 | +0.0 | -0.1 |
| langue:anglais | AUC hors pli 0.98 | +0.00 | +0.00 | -0.00 | -0.05 | +0.0 | +1.5 |
#### aasist

- cos(ML-ITW, ASVspoof) = 0.01 ; part de la direction d'ML-ITW alignée sur ASVspoof = 0.0 %.
- cos(ML-ITW, SpoofCeleb) = 0.06 ; cos(résidu, SpoofCeleb) = 0.06.

| Concept | Qualité hors pli | cos résidu | cos ML-ITW | cos ASVspoof | cos SpoofCeleb | Δ EER ASV → ML-ITW (pts) | Δ EER SCL → ML-ITW (pts) |
|---|---|---|---|---|---|---|---|
| langue:anglais | AUC hors pli 0.73 | -0.57 | -0.57 | +0.01 | +0.13 | -0.1 | +0.9 |
| plateforme:rednote | AUC hors pli 0.77 | -0.47 | -0.47 | -0.01 | -0.06 | +0.0 | +0.8 |
| plateforme:x | AUC hors pli 0.67 | +0.47 | +0.47 | -0.00 | -0.10 | -0.1 | +0.7 |
| mesure:rms_dbfs | R2 hors pli 0.58 | -0.45 | -0.45 | -0.00 | -0.06 | -0.1 | +0.1 |
| mesure:crete_dbfs | R2 hors pli 0.57 | -0.43 | -0.43 | -0.00 | -0.03 | -0.1 | +0.0 |
| plateforme:bilibili | AUC hors pli 0.53 | -0.39 | -0.39 | -0.01 | +0.01 | -0.1 | +1.1 |
| plateforme:tiktok | AUC hors pli 0.71 | -0.37 | -0.37 | +0.00 | -0.14 | +0.0 | +0.6 |
| mesure:trous_spectraux | R2 hors pli 0.22 | -0.35 | -0.35 | -0.01 | -0.29 | +0.0 | +1.3 |
| famille:MatchaTTS | AUC hors pli 0.87 | +0.30 | +0.30 | -0.00 | -0.36 | +0.0 | -0.4 |
| plateforme:facebook | AUC hors pli 0.54 | +0.30 | +0.30 | +0.02 | +0.07 | +0.1 | +0.3 |
| famille:jetons | AUC hors pli 0.92 | -0.27 | -0.27 | +0.01 | +0.53 | +0.1 | -0.9 |
| mesure:part_silence | R2 hors pli 0.71 | -0.27 | -0.27 | -0.01 | -0.14 | +0.0 | +0.4 |
| mesure:rsb_db | R2 hors pli 0.56 | -0.22 | -0.22 | -0.01 | -0.09 | +0.0 | +0.4 |
| mesure:facteur_crete_db | R2 hors pli 0.27 | +0.22 | +0.22 | -0.00 | +0.17 | -0.1 | +0.9 |
| famille:VITS | AUC hors pli 0.83 | -0.21 | -0.21 | -0.20 | -0.01 | -0.3 | +0.1 |
| mesure:silence_debut_s | R2 hors pli 0.67 | -0.20 | -0.20 | -0.00 | -0.15 | -0.0 | +0.5 |
| mesure:silence_fin_s | R2 hors pli 0.32 | -0.18 | -0.18 | -0.01 | -0.10 | +0.0 | +0.1 |
| mesure:duree_parole_s | R2 hors pli 0.20 | +0.18 | +0.18 | +0.00 | +0.07 | +0.0 | +0.2 |
| plateforme:douyin | AUC hors pli 0.94 | -0.15 | -0.15 | -0.02 | -0.07 | +0.1 | +0.3 |
| mesure:duree_s | R2 hors pli 0.17 | +0.14 | +0.14 | -0.00 | +0.04 | +0.0 | +0.1 |
| plateforme:youtube | AUC hors pli 0.65 | +0.13 | +0.13 | -0.01 | +0.07 | +0.0 | +0.5 |
| famille:GradTTS | AUC hors pli 0.90 | +0.12 | +0.12 | -0.02 | -0.25 | +0.0 | +0.1 |
| mesure:part_energie_4k | R2 hors pli 0.07 | +0.08 | +0.08 | +0.00 | -0.01 | -0.1 | +0.3 |
| mesure:coupure_haute_hz | R2 hors pli 0.11 | -0.02 | -0.02 | +0.00 | +0.26 | +0.0 | +0.5 |
| mesure:bp99_hz | R2 hors pli 0.08 | +0.00 | +0.00 | +0.00 | +0.15 | -0.1 | +0.1 |

- Écoute : `E4_representations/finetune/ecoute_residu/<représentation>/`, 10 extraits d'ML-ITW à chaque bout
  du résidu (liste dans `4e_ecoute.csv`).
