## Étape 4, représentations : carte, transfert, directions (pretrained)

- Échantillon de l'étape 2 : ASVspoof 2580 vrais / 3000 faux, SpoofCeleb 3000 vrais / 3000 faux, In-the-Wild 3000 vrais / 3000 faux, ML-ITW 3000 vrais / 3000 faux. Sondes comme en C3, plis groupés par locuteur, IC 95 % par bootstrap
  sur les locuteurs du test (1000 tirages, sans la variabilité de l'ajustement).
- Toutes les représentations : `4b_transfert.csv` (avec 4d) et `4c_cosinus.csv` ; 4a sur l8,l24.
- 4d : un recentrage décale tous les scores linéaires d'un corpus d'une même constante, donc ne change pas son EER.
  Il est lu au seuil fixé sur le corpus d'entraînement (seuil d'EER de ses propres scores ; diagonale : seuil d'EER
  des scores hors pli), en HTER = moyenne des vrais rejetés et des faux acceptés.
  Ci-dessous, les représentations l8,l24.

### l8

4b, EER % [IC 95 %] :

| Entraînée sur \ testée sur | ASVspoof | SpoofCeleb | In-the-Wild | ML-ITW |
|---|---|---|---|---|
| ASVspoof | 0.1 [0.0 ; 0.2] | 28.5 [27.5 ; 29.7] | 36.0 [30.2 ; 41.4] | 35.0 [29.1 ; 41.4] |
| SpoofCeleb | 18.1 [16.2 ; 19.5] | 2.8 [2.4 ; 3.3] | 11.5 [8.7 ; 14.1] | 25.6 [19.8 ; 31.8] |
| In-the-Wild | 11.1 [9.1 ; 12.9] | 14.4 [13.5 ; 15.3] | 4.5 [1.7 ; 8.4] | 19.5 [15.5 ; 24.7] |
| ML-ITW | 20.3 [17.6 ; 23.1] | 38.7 [37.5 ; 39.9] | 25.1 [20.6 ; 29.7] | 15.1 [11.3 ; 19.0] |

4d, HTER % [IC 95 %] au seuil du corpus d'entraînement, sans recentrage :

| Entraînée sur \ testée sur | ASVspoof | SpoofCeleb | In-the-Wild | ML-ITW |
|---|---|---|---|---|
| ASVspoof | 0.1 [0.0 ; 0.2] | 49.4 [49.1 ; 49.7] | 46.7 [44.2 ; 48.7] | 46.4 [44.1 ; 48.4] |
| SpoofCeleb | 16.1 [15.1 ; 17.2] | 2.8 [2.4 ; 3.3] | 12.3 [9.2 ; 15.5] | 34.9 [28.2 ; 41.1] |
| In-the-Wild | 10.1 [9.3 ; 11.0] | 19.0 [18.1 ; 20.0] | 4.5 [2.2 ; 7.5] | 23.4 [19.1 ; 28.5] |
| ML-ITW | 40.0 [37.5 ; 42.4] | 39.4 [38.3 ; 40.6] | 25.7 [20.9 ; 30.4] | 15.1 [11.5 ; 19.3] |

4d, HTER % [IC 95 %] au même type de seuil, chaque corpus recentré sur sa moyenne :

| Entraînée sur \ testée sur | ASVspoof | SpoofCeleb | In-the-Wild | ML-ITW |
|---|---|---|---|---|
| ASVspoof | 0.1 [0.0 ; 0.2] | 41.5 [40.6 ; 42.4] | 41.9 [37.9 ; 45.9] | 44.3 [41.0 ; 47.2] |
| SpoofCeleb | 16.2 [15.1 ; 17.3] | 2.8 [2.4 ; 3.3] | 12.4 [9.7 ; 15.4] | 26.2 [20.6 ; 32.3] |
| In-the-Wild | 9.4 [8.5 ; 10.3] | 15.7 [14.7 ; 16.6] | 4.5 [2.2 ; 7.5] | 21.5 [17.3 ; 26.6] |
| ML-ITW | 19.9 [17.2 ; 22.9] | 38.8 [37.6 ; 39.9] | 25.3 [20.7 ; 29.9] | 15.1 [11.5 ; 19.3] |

4d, variante : EER % [IC 95 %], chaque corpus standardisé sur sa moyenne et son écart-type :

| Entraînée sur \ testée sur | ASVspoof | SpoofCeleb | In-the-Wild | ML-ITW |
|---|---|---|---|---|
| ASVspoof | 0.1 [0.0 ; 0.2] | 27.3 [26.2 ; 28.5] | 33.8 [28.4 ; 39.0] | 36.1 [29.9 ; 42.2] |
| SpoofCeleb | 21.4 [19.4 ; 23.7] | 2.8 [2.4 ; 3.3] | 12.7 [9.8 ; 15.6] | 29.5 [23.2 ; 36.2] |
| In-the-Wild | 11.6 [10.0 ; 13.3] | 14.8 [13.9 ; 15.8] | 4.5 [1.7 ; 8.4] | 21.1 [16.9 ; 26.0] |
| ML-ITW | 23.2 [20.7 ; 26.5] | 38.6 [37.6 ; 39.8] | 26.1 [21.6 ; 31.0] | 15.1 [11.3 ; 19.0] |

4c, cosinus entre directions de classe :

| | ASVspoof | SpoofCeleb | In-the-Wild | ML-ITW |
|---|---|---|---|---|
| ASVspoof | 1.00 | 0.10 | 0.17 | 0.07 |
| SpoofCeleb | 0.10 | 1.00 | 0.20 | 0.13 |
| In-the-Wild | 0.17 | 0.20 | 1.00 | 0.07 |
| ML-ITW | 0.07 | 0.13 | 0.07 | 1.00 |

4a : `E4_representations/pretrained/4a_separabilite_l8.png` (AUC % hors pli, 8 groupes).
### l24

4b, EER % [IC 95 %] :

| Entraînée sur \ testée sur | ASVspoof | SpoofCeleb | In-the-Wild | ML-ITW |
|---|---|---|---|---|
| ASVspoof | 0.5 [0.3 ; 0.7] | 38.1 [36.9 ; 39.3] | 25.3 [20.6 ; 29.9] | 48.4 [42.0 ; 54.5] |
| SpoofCeleb | 19.9 [18.0 ; 21.8] | 6.5 [5.8 ; 7.1] | 19.6 [16.2 ; 23.1] | 31.3 [26.2 ; 36.7] |
| In-the-Wild | 12.9 [11.4 ; 14.5] | 22.8 [21.7 ; 23.8] | 5.4 [2.8 ; 8.9] | 31.4 [25.9 ; 37.5] |
| ML-ITW | 38.0 [35.9 ; 40.0] | 41.9 [40.6 ; 43.1] | 24.4 [19.7 ; 29.3] | 15.0 [12.1 ; 18.2] |

4d, HTER % [IC 95 %] au seuil du corpus d'entraînement, sans recentrage :

| Entraînée sur \ testée sur | ASVspoof | SpoofCeleb | In-the-Wild | ML-ITW |
|---|---|---|---|---|
| ASVspoof | 0.5 [0.3 ; 0.7] | 48.8 [48.4 ; 49.1] | 47.3 [45.9 ; 48.5] | 49.2 [44.3 ; 53.4] |
| SpoofCeleb | 20.2 [17.8 ; 23.0] | 6.5 [5.9 ; 7.1] | 20.7 [17.1 ; 24.3] | 36.0 [30.9 ; 40.6] |
| In-the-Wild | 15.8 [15.0 ; 16.8] | 25.5 [24.6 ; 26.6] | 5.5 [3.2 ; 8.2] | 31.8 [26.7 ; 37.4] |
| ML-ITW | 49.9 [49.6 ; 50.1] | 42.8 [41.8 ; 43.7] | 24.2 [19.6 ; 29.3] | 15.0 [12.2 ; 18.4] |

4d, HTER % [IC 95 %] au même type de seuil, chaque corpus recentré sur sa moyenne :

| Entraînée sur \ testée sur | ASVspoof | SpoofCeleb | In-the-Wild | ML-ITW |
|---|---|---|---|---|
| ASVspoof | 0.5 [0.3 ; 0.7] | 42.3 [41.5 ; 43.3] | 33.4 [29.4 ; 36.9] | 49.1 [43.5 ; 53.9] |
| SpoofCeleb | 19.3 [17.6 ; 21.2] | 6.5 [5.9 ; 7.1] | 19.7 [16.2 ; 23.1] | 31.4 [26.2 ; 37.0] |
| In-the-Wild | 12.2 [10.6 ; 13.8] | 23.9 [22.9 ; 25.0] | 5.5 [3.2 ; 8.2] | 33.0 [27.5 ; 38.6] |
| ML-ITW | 38.0 [35.6 ; 40.3] | 41.7 [40.5 ; 42.8] | 24.3 [19.5 ; 29.1] | 15.0 [12.2 ; 18.4] |

4d, variante : EER % [IC 95 %], chaque corpus standardisé sur sa moyenne et son écart-type :

| Entraînée sur \ testée sur | ASVspoof | SpoofCeleb | In-the-Wild | ML-ITW |
|---|---|---|---|---|
| ASVspoof | 0.5 [0.3 ; 0.7] | 39.1 [37.9 ; 40.3] | 25.5 [21.2 ; 30.2] | 48.9 [42.0 ; 55.3] |
| SpoofCeleb | 27.2 [24.8 ; 29.3] | 6.5 [5.8 ; 7.1] | 20.5 [16.9 ; 23.7] | 33.5 [28.6 ; 38.9] |
| In-the-Wild | 14.0 [12.5 ; 15.8] | 23.3 [22.4 ; 24.4] | 5.4 [2.8 ; 8.9] | 32.4 [27.1 ; 38.0] |
| ML-ITW | 37.8 [35.5 ; 39.7] | 41.3 [40.2 ; 42.6] | 23.7 [19.3 ; 28.4] | 15.0 [12.2 ; 18.3] |

4c, cosinus entre directions de classe :

| | ASVspoof | SpoofCeleb | In-the-Wild | ML-ITW |
|---|---|---|---|---|
| ASVspoof | 1.00 | 0.12 | 0.18 | 0.07 |
| SpoofCeleb | 0.12 | 1.00 | 0.31 | 0.13 |
| In-the-Wild | 0.18 | 0.31 | 1.00 | 0.09 |
| ML-ITW | 0.07 | 0.13 | 0.09 | 1.00 |

4a : `E4_representations/pretrained/4a_separabilite_l24.png` (AUC % hors pli, 8 groupes).

### 4e, résidu de la direction d'ML-ITW et vecteurs de concepts

Résidu = direction d'ML-ITW moins sa part alignée sur celle d'ASVspoof (espace standardisé commun).
Concepts : ridge sur chaque mesure de l'étape 3 (R² hors pli, plis groupés par locuteur), logistique pour
l'anglais contre les autres langues et pour chaque plateforme (ML-ITW), et pour chaque famille de générateurs
(faux de SpoofCeleb) (AUC hors pli) ; classes d'au moins 5 locuteurs. Effacement : composante du concept
retirée de tous les plongements, sondes des quatre corpus réajustées, Δ EER par rapport aux mêmes sondes sans
effacement. Concepts triés par |cos résidu|.

- Non calculé (--skip-concepts).

- Écoute : `E4_representations/pretrained/ecoute_residu/<représentation>/`, 10 extraits d'ML-ITW à chaque bout
  du résidu (liste dans `4e_ecoute.csv`).
