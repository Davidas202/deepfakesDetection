## Étape 3, mesures acoustiques (sans modèle)

- Échantillon de l'étape 2 : ASVspoof 2580 vrais / 3000 faux, SpoofCeleb 3000 vrais / 3000 faux, In-the-Wild 3000 vrais / 3000 faux, ML-ITW 3000 vrais / 3000 faux.
- Mesures : celles de A4, plus crête, facteur de crête, durée de parole, part d'énergie au-dessus de 4 kHz,
  coupure haute (−60 dB sous le maximum du spectre moyen), trous spectraux (cases à plus de 60 dB sous le maximum
  de leur trame, trames voisées) et fréquence d'origine. Audio à 16 kHz.
- AUC % [IC 95 %, bootstrap sur les locuteurs, 1000 tirages]. 50 % = aucune différence.

### Q1, écart entre corpus, classe par classe

AUC de la mesure seule pour reconnaître le premier corpus de la paire ; au-dessus de 50 %, valeurs plus
grandes dans le premier corpus.

#### Vrais

| Mesure | ASVspoof / SpoofCeleb | ASVspoof / In-the-Wild | ASVspoof / ML-ITW | SpoofCeleb / In-the-Wild | SpoofCeleb / ML-ITW | In-the-Wild / ML-ITW |
|---|---|---|---|---|---|---|
| duree_s | 73.4 [69.9 ; 76.8] | 51.2 [45.9 ; 56.7] | 43.0 [35.5 ; 50.8] | 33.0 [29.9 ; 35.6] | 22.8 [19.6 ; 25.8] | 43.1 [37.9 ; 48.8] |
| part_silence | 99.8 [99.7 ; 99.9] | 96.2 [93.9 ; 97.9] | 100.0 [99.9 ; 100.0] | 40.9 [32.3 ; 50.0] | 69.4 [63.6 ; 74.5] | 68.8 [59.5 ; 77.1] |
| silence_debut_s | 99.5 [99.1 ; 99.8] | 97.9 [96.4 ; 99.0] | 99.3 [98.7 ; 99.7] | 23.8 [18.8 ; 28.9] | 28.2 [23.3 ; 34.1] | 65.0 [57.0 ; 73.3] |
| silence_fin_s | 98.0 [97.0 ; 98.9] | 79.5 [71.9 ; 86.2] | 94.6 [92.0 ; 96.7] | 25.1 [19.8 ; 30.4] | 33.0 [29.0 ; 37.4] | 63.7 [55.6 ; 71.3] |
| rms_dbfs | 92.6 [91.3 ; 93.8] | 87.7 [81.3 ; 93.3] | 82.2 [72.7 ; 89.3] | 39.3 [32.3 ; 45.9] | 38.1 [27.4 ; 47.0] | 48.1 [35.5 ; 58.7] |
| bp99_hz | 47.9 [41.7 ; 54.4] | 60.3 [51.0 ; 69.2] | 48.3 [38.6 ; 57.2] | 61.1 [55.0 ; 67.1] | 51.5 [46.1 ; 57.3] | 39.6 [31.7 ; 48.9] |
| rsb_db | 95.5 [94.4 ; 96.4] | 93.5 [88.8 ; 97.2] | 99.8 [99.6 ; 100.0] | 29.2 [24.9 ; 34.0] | 58.0 [52.8 ; 62.8] | 81.3 [75.2 ; 86.3] |
| crete_dbfs | 99.6 [99.5 ; 99.8] | 99.4 [98.5 ; 99.9] | 96.7 [93.8 ; 98.6] | 39.1 [31.7 ; 45.8] | 38.3 [26.7 ; 47.7] | 48.7 [35.5 ; 59.3] |
| facteur_crete_db | 73.3 [67.3 ; 78.0] | 71.8 [63.2 ; 78.9] | 75.9 [66.8 ; 83.6] | 49.9 [43.0 ; 56.3] | 51.9 [45.7 ; 58.5] | 51.9 [42.4 ; 61.1] |
| duree_parole_s | 43.0 [39.4 ; 47.1] | 30.3 [26.2 ; 34.4] | 12.8 [9.6 ; 16.6] | 37.5 [34.1 ; 40.5] | 23.3 [20.1 ; 26.5] | 40.0 [35.0 ; 45.5] |
| part_energie_4k | 45.2 [39.3 ; 51.5] | 59.8 [50.2 ; 69.2] | 46.8 [36.5 ; 56.2] | 62.6 [56.2 ; 68.6] | 51.7 [45.1 ; 58.3] | 38.4 [30.4 ; 47.9] |
| coupure_haute_hz | 50.5 [50.1 ; 50.9] | 99.6 [99.4 ; 99.8] | 50.7 [49.9 ; 51.7] | 98.6 [98.1 ; 99.0] | 50.1 [49.4 ; 51.3] | 1.3 [0.4 ; 2.9] |
| trous_spectraux | 74.4 [68.3 ; 80.8] | 66.9 [57.3 ; 76.0] | 82.2 [74.3 ; 89.2] | 44.7 [38.2 ; 52.2] | 59.0 [51.4 ; 65.5] | 63.5 [54.7 ; 71.8] |
| sr_natif | — | — | — | — | — | — |
#### Faux

| Mesure | ASVspoof / SpoofCeleb | ASVspoof / In-the-Wild | ASVspoof / ML-ITW | SpoofCeleb / In-the-Wild | SpoofCeleb / ML-ITW | In-the-Wild / ML-ITW |
|---|---|---|---|---|---|---|
| duree_s | 63.7 [60.9 ; 66.2] | 39.0 [33.9 ; 43.8] | 40.8 [36.3 ; 45.5] | 30.4 [26.6 ; 34.2] | 28.3 [25.7 ; 30.6] | 54.5 [49.5 ; 60.1] |
| part_silence | 98.2 [97.6 ; 98.7] | 81.5 [77.9 ; 85.1] | 98.6 [97.5 ; 99.4] | 13.2 [8.9 ; 17.9] | 61.6 [52.1 ; 71.0] | 89.6 [84.4 ; 94.4] |
| silence_debut_s | 97.5 [97.0 ; 97.9] | 70.0 [66.5 ; 73.5] | 97.1 [96.1 ; 98.0] | 9.6 [5.7 ; 13.5] | 42.9 [35.8 ; 50.1] | 89.0 [83.8 ; 93.6] |
| silence_fin_s | 98.4 [97.6 ; 98.9] | 72.9 [68.8 ; 77.2] | 93.5 [90.7 ; 95.9] | 8.8 [5.3 ; 12.3] | 36.1 [27.9 ; 44.2] | 84.8 [78.5 ; 90.9] |
| rms_dbfs | 83.8 [82.3 ; 85.6] | 96.6 [94.3 ; 98.4] | 50.7 [38.1 ; 63.9] | 51.8 [46.3 ; 57.0] | 20.8 [16.0 ; 26.0] | 12.4 [7.8 ; 18.8] |
| bp99_hz | 54.1 [49.6 ; 58.5] | 56.1 [48.3 ; 63.9] | 41.5 [33.0 ; 50.7] | 52.5 [46.4 ; 58.4] | 39.1 [33.2 ; 45.9] | 36.9 [28.9 ; 46.1] |
| rsb_db | 96.6 [95.8 ; 97.2] | 68.8 [59.6 ; 76.6] | 95.9 [92.4 ; 98.5] | 11.9 [8.9 ; 15.4] | 56.4 [47.6 ; 65.3] | 89.0 [82.7 ; 94.6] |
| crete_dbfs | 97.2 [96.6 ; 97.7] | 99.9 [99.8 ; 100.0] | 90.3 [83.5 ; 96.4] | 46.5 [41.6 ; 51.2] | 22.9 [17.8 ; 28.6] | 18.3 [11.6 ; 26.1] |
| facteur_crete_db | 71.6 [66.6 ; 75.6] | 54.4 [47.1 ; 62.0] | 84.7 [77.6 ; 90.4] | 31.7 [27.2 ; 36.3] | 67.4 [59.2 ; 74.2] | 82.7 [75.6 ; 89.0] |
| duree_parole_s | 43.0 [40.5 ; 45.3] | 30.4 [26.2 ; 34.7] | 20.2 [17.2 ; 23.3] | 35.8 [31.6 ; 40.0] | 29.0 [26.1 ; 31.6] | 50.4 [45.2 ; 56.0] |
| part_energie_4k | 50.9 [47.5 ; 54.7] | 56.7 [48.9 ; 64.5] | 40.0 [30.4 ; 51.1] | 56.0 [48.9 ; 63.1] | 40.5 [32.3 ; 50.5] | 35.9 [26.8 ; 46.1] |
| coupure_haute_hz | 26.8 [25.5 ; 27.9] | 82.9 [78.7 ; 87.1] | 29.1 [25.3 ; 35.1] | 98.1 [97.6 ; 98.6] | 51.6 [49.1 ; 56.0] | 4.5 [0.9 ; 11.7] |
| trous_spectraux | 80.9 [76.7 ; 84.9] | 37.0 [27.8 ; 45.8] | 75.8 [67.7 ; 83.1] | 15.5 [11.2 ; 20.5] | 40.2 [34.6 ; 46.5] | 81.1 [73.8 ; 87.8] |
| sr_natif | — | — | — | — | — | — |

### Q2, vrai contre faux dans chaque corpus

AUC de la mesure seule comme score « vrai » ; au-dessus de 50 %, valeurs plus grandes chez les vrais.
Dernière colonne, règle fixée d'avance : « s'inverse » si les IC d'ASVspoof et d'ML-ITW excluent 50 % de part et
d'autre ; « disparaît » si l'IC d'ASVspoof exclut 50 % et celui d'ML-ITW le contient.

| Mesure | ASVspoof | SpoofCeleb | In-the-Wild | ML-ITW | ASVspoof → ML-ITW |
|---|---|---|---|---|---|
| duree_s | 52.5 [47.3 ; 57.7] | 44.2 [43.8 ; 44.7] | 41.5 [38.0 ; 45.5] | 50.9 [44.6 ; 57.8] |  |
| part_silence | 69.5 [65.4 ; 73.6] | 59.1 [57.9 ; 60.3] | 34.3 [27.2 ; 42.2] | 57.1 [46.0 ; 67.8] | disparaît |
| silence_debut_s | 69.3 [64.7 ; 74.3] | 44.7 [44.0 ; 45.4] | 41.0 [33.0 ; 49.5] | 57.5 [47.4 ; 67.2] | disparaît |
| silence_fin_s | 49.4 [41.7 ; 58.0] | 49.2 [48.4 ; 49.9] | 35.5 [28.0 ; 43.7] | 49.7 [40.0 ; 59.0] |  |
| rms_dbfs | 45.0 [40.3 ; 49.6] | 46.9 [45.7 ; 48.1] | 60.6 [50.8 ; 69.7] | 23.1 [15.8 ; 32.6] |  |
| bp99_hz | 54.8 [49.3 ; 59.7] | 58.5 [57.5 ; 59.6] | 49.8 [43.1 ; 56.6] | 46.8 [37.7 ; 56.5] |  |
| rsb_db | 48.4 [41.1 ; 55.5] | 58.2 [57.0 ; 59.4] | 27.5 [20.8 ; 34.1] | 59.6 [48.2 ; 70.1] |  |
| crete_dbfs | 52.2 [48.8 ; 55.4] | 47.4 [46.1 ; 48.6] | 55.0 [45.3 ; 63.9] | 26.2 [18.3 ; 36.9] |  |
| facteur_crete_db | 55.0 [50.4 ; 59.6] | 53.9 [52.7 ; 55.2] | 36.3 [30.0 ; 43.5] | 69.9 [60.6 ; 77.8] |  |
| duree_parole_s | 43.8 [40.8 ; 46.7] | 44.4 [43.9 ; 44.8] | 43.1 [39.6 ; 46.9] | 51.1 [44.6 ; 58.0] | disparaît |
| part_energie_4k | 55.1 [49.2 ; 60.7] | 58.6 [57.6 ; 59.6] | 51.2 [45.4 ; 57.4] | 47.7 [37.2 ; 58.9] |  |
| coupure_haute_hz | 74.9 [74.0 ; 76.0] | 51.0 [50.5 ; 51.4] | 56.1 [49.9 ; 62.2] | 52.4 [49.6 ; 56.6] | disparaît |
| trous_spectraux | 31.1 [27.3 ; 34.7] | 50.6 [49.5 ; 51.9] | 18.2 [12.0 ; 24.9] | 31.1 [23.4 ; 40.5] |  |
| sr_natif | — | — | — | — |  |

### Classifieur de corpus sur les mesures seules

Régression logistique multinomiale, mesures standardisées, 5 plis groupés par locuteur. Hasard : 25.0 %.

| Données | Exactitude équilibrée % |
|---|---|
| toutes les mesures, faux seulement | 87.4 |
| toutes les mesures, deux classes | 85.7 |
| toutes les mesures, vrais seulement | 83.9 |
| silence_debut_s seule | 64.5 |
| part_silence seule | 56.6 |
| crete_dbfs seule | 52.9 |
| rsb_db seule | 52.9 |
| silence_fin_s seule | 49.5 |
| coupure_haute_hz seule | 46.3 |
| rms_dbfs seule | 42.7 |
| duree_s seule | 36.0 |
| facteur_crete_db seule | 35.8 |
| duree_parole_s seule | 35.3 |
| trous_spectraux seule | 32.4 |
| bp99_hz seule | 29.5 |
| part_energie_4k seule | 27.2 |

Matrice de confusion (toutes les mesures, deux classes) :

| Vrai \ prédit | ASVspoof | In-the-Wild | ML-ITW | SpoofCeleb |
|---|---|---|---|---|
| ASVspoof | 5539 | 4 | 14 | 23 |
| In-the-Wild | 66 | 4962 | 620 | 352 |
| ML-ITW | 25 | 436 | 4583 | 956 |
| SpoofCeleb | 10 | 116 | 815 | 5059 |

- Poids du modèle ajusté sur tout l'échantillon : `E3_acoustique/classifieur_corpus_poids.csv`.

### Variabilité des conditions (vrais seulement)

Condition : vidéo pour les locuteurs complets de SpoofCeleb, plateforme pour ML-ITW, aucune pour ASVspoof et
In-the-Wild. Conditions d'au moins 3 vrais. Rapport = SD entre conditions d'un même locuteur / SD entre locuteurs.

- ASVspoof : 20 locuteurs, 20 conditions d'au moins 3 vrais, 0 locuteurs avec au moins 2 conditions.
- In-the-Wild : 54 locuteurs, 54 conditions d'au moins 3 vrais, 0 locuteurs avec au moins 2 conditions.
- ML-ITW : 79 locuteurs, 72 conditions d'au moins 3 vrais, 2 locuteurs avec au moins 2 conditions.
- SpoofCeleb : 48 locuteurs, 662 conditions d'au moins 3 vrais, 48 locuteurs avec au moins 2 conditions.

| Corpus | Condition | Mesure | SD entre locuteurs | SD entre conditions (même locuteur) | SD dans une condition | Rapport |
|---|---|---|---|---|---|---|
| ASVspoof | (aucune) | duree_s | 0.568 | — | 0.807 | — |
| ASVspoof | (aucune) | part_silence | 0.0596 | — | 0.093 | — |
| ASVspoof | (aucune) | silence_debut_s | 0.243 | — | 0.29 | — |
| ASVspoof | (aucune) | silence_fin_s | 0.258 | — | 0.302 | — |
| ASVspoof | (aucune) | rms_dbfs | 1.06 | — | 1.65 | — |
| ASVspoof | (aucune) | bp99_hz | 844 | — | 1.06e+03 | — |
| ASVspoof | (aucune) | rsb_db | 4.09 | — | 1.98 | — |
| ASVspoof | (aucune) | crete_dbfs | 0.00488 | — | 0.0135 | — |
| ASVspoof | (aucune) | facteur_crete_db | 1.06 | — | 1.65 | — |
| ASVspoof | (aucune) | duree_parole_s | 0.282 | — | 0.718 | — |
| ASVspoof | (aucune) | part_energie_4k | 0.00669 | — | 0.00946 | — |
| ASVspoof | (aucune) | coupure_haute_hz | 5.13 | — | 26.4 | — |
| ASVspoof | (aucune) | trous_spectraux | 0.0451 | — | 0.0455 | — |
| In-the-Wild | (aucune) | duree_s | 1.76 | — | 3.57 | — |
| In-the-Wild | (aucune) | part_silence | 0.0991 | — | 0.0747 | — |
| In-the-Wild | (aucune) | silence_debut_s | 0.12 | — | 0.1 | — |
| In-the-Wild | (aucune) | silence_fin_s | 0.118 | — | 0.0789 | — |
| In-the-Wild | (aucune) | rms_dbfs | 5.67 | — | 3.51 | — |
| In-the-Wild | (aucune) | bp99_hz | 1.24e+03 | — | 1.01e+03 | — |
| In-the-Wild | (aucune) | rsb_db | 7.07 | — | 4.75 | — |
| In-the-Wild | (aucune) | crete_dbfs | 4.85 | — | 3.29 | — |
| In-the-Wild | (aucune) | facteur_crete_db | 2.3 | — | 1.88 | — |
| In-the-Wild | (aucune) | duree_parole_s | 1.77 | — | 3.54 | — |
| In-the-Wild | (aucune) | part_energie_4k | 0.0217 | — | 0.0191 | — |
| In-the-Wild | (aucune) | coupure_haute_hz | 597 | — | 183 | — |
| In-the-Wild | (aucune) | trous_spectraux | 0.0748 | — | 0.0501 | — |
| ML-ITW | platform | duree_s | 1.41 | 0.655 | 1.51 | 0.46 |
| ML-ITW | platform | part_silence | 0.0373 | 0.00959 | 0.0309 | 0.26 |
| ML-ITW | platform | silence_debut_s | 0.0125 | 0.0002 | 0.0127 | 0.02 |
| ML-ITW | platform | silence_fin_s | 0.0353 | 0.00749 | 0.035 | 0.21 |
| ML-ITW | platform | rms_dbfs | 5.86 | 1.94 | 3.06 | 0.33 |
| ML-ITW | platform | bp99_hz | 1.33e+03 | 922 | 1.06e+03 | 0.69 |
| ML-ITW | platform | rsb_db | 5.01 | 1.49 | 4.12 | 0.30 |
| ML-ITW | platform | crete_dbfs | 4.6 | 2.44 | 2.67 | 0.53 |
| ML-ITW | platform | facteur_crete_db | 2.18 | 0.5 | 1.72 | 0.23 |
| ML-ITW | platform | duree_parole_s | 1.42 | 0.649 | 1.51 | 0.46 |
| ML-ITW | platform | part_energie_4k | 0.0407 | 0.0082 | 0.0161 | 0.20 |
| ML-ITW | platform | coupure_haute_hz | 105 | 0 | 37.3 | 0.00 |
| ML-ITW | platform | trous_spectraux | 0.0625 | 0.073 | 0.0443 | 1.17 |
| SpoofCeleb | video | duree_s | 0.228 | 0.543 | 1.2 | 2.38 |
| SpoofCeleb | video | part_silence | 0.0158 | 0.0244 | 0.0512 | 1.54 |
| SpoofCeleb | video | silence_debut_s | 0.00262 | 0.00469 | 0.00468 | 1.79 |
| SpoofCeleb | video | silence_fin_s | 0.00133 | 0.00329 | 0.00554 | 2.47 |
| SpoofCeleb | video | rms_dbfs | 3.47 | 5.61 | 2.25 | 1.62 |
| SpoofCeleb | video | bp99_hz | 960 | 1.06e+03 | 1.1e+03 | 1.11 |
| SpoofCeleb | video | rsb_db | 2.69 | 4.03 | 8.15 | 1.50 |
| SpoofCeleb | video | crete_dbfs | 3.14 | 5.2 | 2.3 | 1.66 |
| SpoofCeleb | video | facteur_crete_db | 1.05 | 1.49 | 1.68 | 1.42 |
| SpoofCeleb | video | duree_parole_s | 0.227 | 0.544 | 1.2 | 2.40 |
| SpoofCeleb | video | part_energie_4k | 0.0167 | 0.0201 | 0.0203 | 1.21 |
| SpoofCeleb | video | coupure_haute_hz | 49.6 | 29.8 | 18.2 | 0.60 |
| SpoofCeleb | video | trous_spectraux | 0.0463 | 0.0561 | 0.0346 | 1.21 |

- Figures : `E3_acoustique/mesures_par_corpus_classe.png`, `E3_acoustique/spectre_moyen_long_terme.png`.
