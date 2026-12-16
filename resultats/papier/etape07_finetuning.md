## Étape 7, fine-tunings de validation

- Extraits : ML-ITW 17050 extraits / 110 locuteurs, ML-ITW anglais 5525 extraits / 36 locuteurs, ML-ITW autres langues 11525 extraits / 82 locuteurs, In-the-Wild 10000 extraits / 54 locuteurs, ASVspoof eval 5000 extraits / 67 locuteurs, SpoofCeleb eval 5000 extraits / 40 locuteurs. ML-ITW : partie diagnostic seulement.
- Entrée identique à eval_eer.py (pas de RawBoost, répétition jusqu'à 64 600 échantillons). Checkpoint de chaque
  run : le quart au plus bas EER sur la liste de choix (ASVspoof dev et SpoofCeleb dev). GPU : Tesla T4.
- IC 95 % par bootstrap sur les locuteurs (1000 tirages), les mêmes tirages pour tous les modèles :
  les gains et les différences sont appariés. « depart » = Best_LA_model_for_DF.pth sans fine-tuning.

### EER (%)

| Modèle | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| depart | 42.6 [35.5 ; 49.8] | 42.7 [29.7 ; 56.9] | 41.5 [33.4 ; 50.6] | 13.5 [10.2 ; 17.1] | 0.1 [0.0 ; 0.6] | 32.9 [30.6 ; 35.9] |
| T | 44.1 [37.4 ; 51.1] | 44.7 [32.4 ; 58.8] | 43.6 [35.2 ; 51.6] | 15.3 [11.7 ; 18.7] | 0.3 [0.0 ; 0.5] | 32.3 [29.5 ; 35.3] |
| C0_25 | 37.0 [29.3 ; 45.3] | 41.3 [25.1 ; 57.3] | 34.4 [26.3 ; 42.4] | 6.3 [4.2 ; 8.8] | 0.9 [0.7 ; 1.7] | 2.0 [1.3 ; 3.3] |
| C1 | 35.1 [27.8 ; 43.3] | 38.6 [24.3 ; 54.3] | 31.5 [23.9 ; 39.8] | 6.0 [3.9 ; 8.8] | 0.7 [0.4 ; 1.2] | 1.6 [1.2 ; 2.2] |
| C2 | 36.2 [28.7 ; 43.9] | 39.0 [25.4 ; 55.2] | 32.4 [24.7 ; 40.4] | 6.3 [4.1 ; 9.1] | 1.5 [1.0 ; 1.8] | 2.2 [1.6 ; 3.0] |
| V | 44.7 [38.0 ; 50.4] | 45.6 [36.8 ; 57.0] | 42.7 [34.8 ; 49.9] | 37.6 [33.3 ; 42.4] | 2.1 [1.6 ; 2.7] | 45.2 [43.1 ; 47.5] |
| F | 47.0 [40.0 ; 54.1] | 48.5 [36.8 ; 63.1] | 46.0 [37.2 ; 55.3] | 17.3 [13.1 ; 21.6] | 0.2 [0.0 ; 0.6] | 29.0 [26.6 ; 31.6] |
| G1 | 43.0 [36.7 ; 49.3] | 44.9 [33.5 ; 58.3] | 40.0 [33.5 ; 47.3] | 11.5 [8.6 ; 14.8] | 2.0 [1.4 ; 2.5] | 22.2 [20.7 ; 23.8] |
| L20 | 35.4 [27.8 ; 43.6] | 40.8 [26.0 ; 56.3] | 31.9 [24.2 ; 40.0] | 8.3 [5.9 ; 11.0] | 1.2 [0.7 ; 1.6] | 2.8 [2.0 ; 3.9] |
| G1b | 37.5 [30.6 ; 44.6] | 44.9 [32.6 ; 56.8] | 32.8 [26.3 ; 39.8] | 14.1 [10.6 ; 17.2] | 1.0 [0.6 ; 1.8] | 16.8 [15.5 ; 18.6] |
| G3mix | 40.2 [32.4 ; 47.5] | 45.6 [34.3 ; 58.1] | 34.8 [27.8 ; 43.5] | 7.7 [5.3 ; 10.7] | 3.6 [2.6 ; 4.5] | 7.0 [5.8 ; 8.1] |
| C1_s2 | 34.5 [27.7 ; 41.5] | 40.6 [29.8 ; 52.9] | 29.9 [23.4 ; 37.4] | 8.4 [5.9 ; 11.3] | 1.7 [1.2 ; 2.1] | 2.2 [1.5 ; 2.6] |
| G1b_s2 | 40.5 [33.5 ; 47.4] | 46.3 [33.8 ; 58.7] | 36.0 [28.9 ; 42.5] | 15.1 [11.2 ; 18.8] | 0.8 [0.4 ; 1.5] | 18.7 [17.2 ; 20.0] |
| C1sansM | 37.0 [29.2 ; 45.1] | 41.2 [25.8 ; 57.5] | 33.4 [25.5 ; 42.1] | 8.1 [6.0 ; 10.6] | 0.4 [0.2 ; 1.0] | 6.1 [4.9 ; 8.0] |
| lin_l8_asv | 38.8 [32.1 ; 45.0] | 42.8 [34.8 ; 51.7] | 36.0 [27.9 ; 44.3] | 14.0 [10.8 ; 17.1] | 0.5 [0.2 ; 1.0] | 35.8 [33.3 ; 38.6] |
| lin_l8_coupe8_C2 | 26.1 [20.9 ; 31.5] | 28.0 [21.5 ; 34.7] | 25.4 [19.0 ; 33.6] | 6.9 [4.6 ; 9.3] | 1.0 [0.4 ; 1.9] | 1.0 [0.7 ; 1.6] |
| lin_l8_coupe8_C2_scl | 26.6 [21.3 ; 31.9] | 28.7 [21.8 ; 36.5] | 25.5 [19.1 ; 33.6] | 8.2 [5.8 ; 10.7] | 1.4 [0.4 ; 1.8] | 2.3 [1.4 ; 2.8] |
| lin_l8_scl025 | 29.4 [23.3 ; 35.4] | 31.9 [23.6 ; 40.5] | 27.6 [20.4 ; 35.5] | 8.3 [6.0 ; 10.5] | 0.5 [0.1 ; 1.5] | 3.4 [2.7 ; 4.4] |
| lin_l8_scl1 | 31.8 [25.6 ; 38.1] | 34.6 [25.1 ; 44.5] | 30.5 [22.6 ; 39.2] | 10.5 [8.0 ; 13.1] | 1.5 [0.8 ; 2.2] | 3.6 [2.8 ; 4.6] |
| lin_l8_scl2 | 31.7 [25.5 ; 37.7] | 33.5 [24.1 ; 41.9] | 30.4 [22.4 ; 39.0] | 11.3 [8.6 ; 14.2] | 1.7 [1.2 ; 2.3] | 3.0 [2.0 ; 4.0] |

### Gain d'EER sur T (points, positif = mieux que T)

| Run | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| depart | +1.4 [0.3 ; 3.1] | +2.0 [0.3 ; 3.9] | +2.2 [0.3 ; 3.2] | +1.8 [0.0 ; 3.3] | +0.1 [-0.5 ; 0.0] | -0.6 [-3.0 ; 1.1] |
| C0_25 | +7.0 [2.6 ; 12.0] | +3.5 [-2.4 ; 12.9] | +9.2 [4.7 ; 14.2] | +9.0 [5.3 ; 12.2] | -0.6 [-1.5 ; -0.5] | +30.2 [27.1 ; 33.2] |
| C1 | +9.0 [3.7 ; 14.2] | +6.1 [0.1 ; 14.7] | +12.1 [6.8 ; 17.4] | +9.3 [5.1 ; 12.7] | -0.5 [-1.0 ; -0.2] | +30.7 [27.8 ; 33.7] |
| C2 | +7.9 [2.9 ; 13.2] | +5.7 [-0.4 ; 12.3] | +11.2 [6.3 ; 16.2] | +9.0 [5.0 ; 12.2] | -1.2 [-1.7 ; -0.8] | +30.1 [27.1 ; 33.1] |
| V | -0.7 [-7.2 ; 7.0] | -0.8 [-8.6 ; 7.3] | +0.9 [-9.7 ; 10.4] | -22.3 [-27.8 ; -17.5] | -1.9 [-2.6 ; -1.4] | -13.0 [-16.2 ; -9.9] |
| F | -3.0 [-5.2 ; 0.1] | -3.8 [-7.8 ; -2.2] | -2.4 [-5.9 ; 1.8] | -1.9 [-3.9 ; 0.1] | +0.1 [-0.5 ; 0.3] | +3.3 [0.9 ; 5.1] |
| G1 | +1.1 [-3.9 ; 6.7] | -0.2 [-5.3 ; 6.3] | +3.6 [-3.1 ; 9.7] | +3.8 [-0.1 ; 7.0] | -1.7 [-2.3 ; -1.3] | +10.1 [7.2 ; 13.4] |
| L20 | +8.7 [3.4 ; 14.2] | +3.9 [-0.8 ; 11.9] | +11.7 [6.3 ; 17.2] | +7.0 [3.2 ; 10.5] | -0.9 [-1.5 ; -0.5] | +29.4 [26.7 ; 32.3] |
| G1b | +6.6 [-0.1 ; 14.2] | -0.2 [-7.3 ; 8.9] | +10.8 [2.0 ; 18.5] | +1.2 [-3.1 ; 5.6] | -0.7 [-1.6 ; -0.4] | +15.4 [12.6 ; 18.3] |
| G3mix | +3.9 [-1.9 ; 10.3] | -0.8 [-7.0 ; 7.4] | +8.8 [2.9 ; 14.2] | +7.6 [3.8 ; 10.9] | -3.3 [-4.3 ; -2.4] | +25.3 [22.5 ; 28.2] |
| C1_s2 | +9.6 [4.2 ; 15.2] | +4.1 [-1.6 ; 11.8] | +13.7 [8.2 ; 19.0] | +6.9 [2.9 ; 10.3] | -1.4 [-2.0 ; -1.0] | +30.1 [27.3 ; 33.3] |
| G1b_s2 | +3.5 [-3.2 ; 11.6] | -1.6 [-9.0 ; 7.7] | +7.6 [-1.4 ; 15.7] | +0.2 [-3.7 ; 4.3] | -0.5 [-1.2 ; -0.2] | +13.5 [10.9 ; 16.7] |
| C1sansM | +7.0 [2.6 ; 12.1] | +3.5 [-1.5 ; 10.7] | +10.2 [5.4 ; 14.6] | +7.2 [4.1 ; 9.6] | -0.2 [-0.7 ; -0.0] | +26.2 [23.1 ; 29.0] |
| lin_l8_asv | +5.3 [2.9 ; 8.3] | +2.0 [-4.0 ; 8.6] | +7.6 [4.7 ; 10.8] | +1.3 [-1.4 ; 3.9] | -0.3 [-0.9 ; -0.0] | -3.6 [-6.4 ; -1.2] |
| lin_l8_coupe8_C2 | +17.9 [12.7 ; 23.6] | +16.8 [4.6 ; 30.5] | +18.2 [12.8 ; 23.7] | +8.4 [4.2 ; 12.5] | -0.7 [-1.7 ; -0.2] | +31.2 [28.4 ; 34.3] |
| lin_l8_coupe8_C2_scl | +17.5 [12.5 ; 22.8] | +16.0 [5.4 ; 27.7] | +18.1 [12.6 ; 23.4] | +7.1 [2.9 ; 11.1] | -1.1 [-1.7 ; -0.2] | +30.0 [27.4 ; 33.1] |
| lin_l8_scl025 | +14.7 [10.0 ; 20.2] | +12.9 [3.1 ; 23.5] | +16.0 [11.2 ; 20.9] | +7.0 [3.2 ; 10.7] | -0.2 [-1.4 ; 0.2] | +28.9 [26.2 ; 31.5] |
| lin_l8_scl1 | +12.3 [7.8 ; 17.0] | +10.1 [3.1 ; 17.9] | +13.2 [8.4 ; 18.3] | +4.8 [1.0 ; 8.2] | -1.3 [-2.1 ; -0.4] | +28.6 [25.8 ; 31.6] |
| lin_l8_scl2 | +12.3 [7.6 ; 17.4] | +11.2 [2.1 ; 21.2] | +13.2 [8.7 ; 18.1] | +4.0 [-0.0 ; 7.4] | -1.5 [-2.3 ; -0.9] | +29.2 [26.5 ; 32.0] |

### Part du gain de C2 atteinte (%)

| Run | Groupe | Part [IC] | Tirages où le gain de C2 est positif |
|---|---|---|---|
| C0_25 | ML-ITW | 89 [62 ; 118] | 1000 |
| C1 | ML-ITW | 114 [92 ; 150] | 1000 |
| C0_25 | ML-ITW anglais | 60 [-104 ; 164] | 962 |
| C1 | ML-ITW anglais | 106 [33 ; 262] | 962 |
| C0_25 | ML-ITW autres langues | 82 [68 ; 99] | 1000 |
| C1 | ML-ITW autres langues | 108 [94 ; 121] | 1000 |
| C0_25 | In-the-Wild | 100 [92 ; 116] | 1000 |
| C1 | In-the-Wild | 104 [95 ; 114] | 1000 |
| C0_25 | ASVspoof eval | — | 0 |
| C1 | ASVspoof eval | — | 0 |
| C0_25 | SpoofCeleb eval | 101 [97 ; 103] | 1000 |
| C1 | SpoofCeleb eval | 102 [100 ; 104] | 1000 |

### Comparaisons prévues (différence d'EER en points, négatif = le run fait mieux)

| Différence | Ce qui change | Groupe | Points [IC] |
|---|---|---|---|
| V − C1 | vrais de SpoofCeleb seuls | ML-ITW | +9.6 [3.1 ; 16.1] |
| F − C1 | faux de SpoofCeleb seuls | ML-ITW | +11.9 [6.5 ; 17.3] |
| G1 − C1 | une seule famille de générateurs | ML-ITW | +7.9 [4.2 ; 11.7] |
| L20 − C0_25 | 20 locuteurs | ML-ITW | -1.6 [-4.1 ; 0.7] |
| G1b − C1 | une autre famille seule | ML-ITW | +2.4 [-3.3 ; 7.8] |
| G1b − G1 | une famille contre une autre | ML-ITW | -5.5 [-9.3 ; -2.3] |
| G3mix − C1 | 3 générateurs de 3 familles | ML-ITW | +5.1 [1.1 ; 10.0] |
| G3mix − G1 | 3 familles contre 1, à 3 générateurs | ML-ITW | -2.8 [-6.4 ; 0.4] |
| V − C1 | vrais de SpoofCeleb seuls | ML-ITW anglais | +6.9 [-0.3 ; 15.2] |
| F − C1 | faux de SpoofCeleb seuls | ML-ITW anglais | +9.9 [3.4 ; 20.3] |
| G1 − C1 | une seule famille de générateurs | ML-ITW anglais | +6.3 [1.9 ; 11.9] |
| L20 − C0_25 | 20 locuteurs | ML-ITW anglais | -0.4 [-6.6 ; 5.8] |
| G1b − C1 | une autre famille seule | ML-ITW anglais | +6.2 [-2.6 ; 15.0] |
| G1b − G1 | une famille contre une autre | ML-ITW anglais | -0.1 [-6.0 ; 4.3] |
| G3mix − C1 | 3 générateurs de 3 familles | ML-ITW anglais | +6.9 [-0.5 ; 14.4] |
| G3mix − G1 | 3 familles contre 1, à 3 générateurs | ML-ITW anglais | +0.6 [-4.2 ; 4.0] |
| V − C1 | vrais de SpoofCeleb seuls | ML-ITW autres langues | +11.2 [3.1 ; 20.0] |
| F − C1 | faux de SpoofCeleb seuls | ML-ITW autres langues | +14.5 [8.6 ; 20.4] |
| G1 − C1 | une seule famille de générateurs | ML-ITW autres langues | +8.5 [4.6 ; 13.0] |
| L20 − C0_25 | 20 locuteurs | ML-ITW autres langues | -2.5 [-4.4 ; -0.5] |
| G1b − C1 | une autre famille seule | ML-ITW autres langues | +1.3 [-4.3 ; 8.1] |
| G1b − G1 | une famille contre une autre | ML-ITW autres langues | -7.3 [-11.5 ; -3.6] |
| G3mix − C1 | 3 générateurs de 3 familles | ML-ITW autres langues | +3.3 [1.1 ; 5.4] |
| G3mix − G1 | 3 familles contre 1, à 3 générateurs | ML-ITW autres langues | -5.2 [-9.5 ; -1.5] |
| V − C1 | vrais de SpoofCeleb seuls | In-the-Wild | +31.6 [26.7 ; 36.7] |
| F − C1 | faux de SpoofCeleb seuls | In-the-Wild | +11.3 [6.9 ; 15.3] |
| G1 − C1 | une seule famille de générateurs | In-the-Wild | +5.5 [2.9 ; 7.8] |
| L20 − C0_25 | 20 locuteurs | In-the-Wild | +2.0 [0.1 ; 3.7] |
| G1b − C1 | une autre famille seule | In-the-Wild | +8.1 [5.5 ; 10.1] |
| G1b − G1 | une famille contre une autre | In-the-Wild | +2.6 [-0.1 ; 4.8] |
| G3mix − C1 | 3 générateurs de 3 familles | In-the-Wild | +1.7 [-0.2 ; 3.3] |
| G3mix − G1 | 3 familles contre 1, à 3 générateurs | In-the-Wild | -3.8 [-5.7 ; -1.8] |
| V − C1 | vrais de SpoofCeleb seuls | ASVspoof eval | +1.4 [0.8 ; 2.0] |
| F − C1 | faux de SpoofCeleb seuls | ASVspoof eval | -0.5 [-0.9 ; -0.2] |
| G1 − C1 | une seule famille de générateurs | ASVspoof eval | +1.2 [0.6 ; 1.7] |
| L20 − C0_25 | 20 locuteurs | ASVspoof eval | +0.2 [-0.6 ; 0.5] |
| G1b − C1 | une autre famille seule | ASVspoof eval | +0.2 [-0.3 ; 1.0] |
| G1b − G1 | une famille contre une autre | ASVspoof eval | -1.0 [-1.6 ; -0.0] |
| G3mix − C1 | 3 générateurs de 3 familles | ASVspoof eval | +2.8 [1.7 ; 3.8] |
| G3mix − G1 | 3 familles contre 1, à 3 générateurs | ASVspoof eval | +1.6 [0.7 ; 2.4] |
| V − C1 | vrais de SpoofCeleb seuls | SpoofCeleb eval | +43.6 [41.3 ; 45.9] |
| F − C1 | faux de SpoofCeleb seuls | SpoofCeleb eval | +27.4 [25.0 ; 30.0] |
| G1 − C1 | une seule famille de générateurs | SpoofCeleb eval | +20.6 [18.8 ; 22.2] |
| L20 − C0_25 | 20 locuteurs | SpoofCeleb eval | +0.8 [0.2 ; 1.4] |
| G1b − C1 | une autre famille seule | SpoofCeleb eval | +15.2 [13.9 ; 16.8] |
| G1b − G1 | une famille contre une autre | SpoofCeleb eval | -5.4 [-6.8 ; -3.6] |
| G3mix − C1 | 3 générateurs de 3 familles | SpoofCeleb eval | +5.4 [4.2 ; 6.4] |
| G3mix − G1 | 3 familles contre 1, à 3 générateurs | SpoofCeleb eval | -15.2 [-16.9 ; -13.4] |

### Au seuil d'EER de chaque modèle sur ASVspoof eval

| Modèle | Groupe | Seuil | Vrais rejetés % | Faux acceptés % |
|---|---|---|---|---|
| depart | ML-ITW | 2.084 | 98.1 | 1.2 |
| depart | In-the-Wild | 2.084 | 76.5 | 0.2 |
| depart | SpoofCeleb eval | 2.084 | 99.8 | 0.0 |
| T | ML-ITW | -2.092 | 95.5 | 2.7 |
| T | In-the-Wild | -2.092 | 64.9 | 0.4 |
| T | SpoofCeleb eval | -2.092 | 99.8 | 0.1 |
| C0_25 | ML-ITW | 2.670 | 63.2 | 21.3 |
| C0_25 | In-the-Wild | 2.670 | 30.1 | 1.2 |
| C0_25 | SpoofCeleb eval | 2.670 | 20.0 | 0.2 |
| C1 | ML-ITW | 3.301 | 74.7 | 12.3 |
| C1 | In-the-Wild | 3.301 | 44.7 | 0.5 |
| C1 | SpoofCeleb eval | 3.301 | 31.4 | 0.1 |
| C2 | ML-ITW | 2.359 | 63.1 | 18.2 |
| C2 | In-the-Wild | 2.359 | 35.5 | 0.8 |
| C2 | SpoofCeleb eval | 2.359 | 25.4 | 0.2 |
| V | ML-ITW | 4.738 | 76.4 | 17.0 |
| V | In-the-Wild | 4.738 | 59.7 | 24.3 |
| V | SpoofCeleb eval | 4.738 | 58.2 | 36.4 |
| F | ML-ITW | -2.603 | 99.5 | 0.6 |
| F | In-the-Wild | -2.603 | 86.2 | 0.1 |
| F | SpoofCeleb eval | -2.603 | 99.8 | 0.0 |
| G1 | ML-ITW | 4.794 | 67.4 | 21.7 |
| G1 | In-the-Wild | 4.794 | 33.4 | 5.5 |
| G1 | SpoofCeleb eval | 4.794 | 30.4 | 19.4 |
| L20 | ML-ITW | 3.609 | 62.0 | 17.7 |
| L20 | In-the-Wild | 3.609 | 22.2 | 3.0 |
| L20 | SpoofCeleb eval | 3.609 | 22.8 | 0.6 |
| G1b | ML-ITW | 3.856 | 58.7 | 22.1 |
| G1b | In-the-Wild | 3.856 | 33.8 | 5.6 |
| G1b | SpoofCeleb eval | 3.856 | 23.8 | 15.0 |
| G3mix | ML-ITW | 3.086 | 68.0 | 19.4 |
| G3mix | In-the-Wild | 3.086 | 36.8 | 1.8 |
| G3mix | SpoofCeleb eval | 3.086 | 51.0 | 0.8 |
| C1_s2 | ML-ITW | 3.484 | 67.3 | 14.5 |
| C1_s2 | In-the-Wild | 3.484 | 40.2 | 2.5 |
| C1_s2 | SpoofCeleb eval | 3.484 | 32.2 | 0.6 |
| G1b_s2 | ML-ITW | 4.359 | 75.6 | 13.4 |
| G1b_s2 | In-the-Wild | 4.359 | 48.1 | 3.3 |
| G1b_s2 | SpoofCeleb eval | 4.359 | 41.2 | 11.9 |
| C1sansM | ML-ITW | 1.923 | 89.7 | 4.3 |
| C1sansM | In-the-Wild | 1.923 | 58.9 | 0.2 |
| C1sansM | SpoofCeleb eval | 1.923 | 84.4 | 0.0 |
| lin_l8_asv | ML-ITW | 1.000 | 85.9 | 10.9 |
| lin_l8_asv | In-the-Wild | 1.000 | 63.0 | 1.0 |
| lin_l8_asv | SpoofCeleb eval | 1.000 | 99.2 | 0.2 |
| lin_l8_coupe8_C2 | ML-ITW | 0.935 | 8.9 | 53.4 |
| lin_l8_coupe8_C2 | In-the-Wild | 0.935 | 9.2 | 4.7 |
| lin_l8_coupe8_C2 | SpoofCeleb eval | 0.935 | 7.2 | 0.1 |
| lin_l8_coupe8_C2_scl | ML-ITW | 0.999 | 12.5 | 47.1 |
| lin_l8_coupe8_C2_scl | In-the-Wild | 0.999 | 16.1 | 3.6 |
| lin_l8_coupe8_C2_scl | SpoofCeleb eval | 0.999 | 13.8 | 0.1 |
| lin_l8_scl025 | ML-ITW | 0.985 | 25.4 | 33.9 |
| lin_l8_scl025 | In-the-Wild | 0.985 | 38.0 | 0.8 |
| lin_l8_scl025 | SpoofCeleb eval | 0.985 | 38.4 | 0.0 |
| lin_l8_scl1 | ML-ITW | 0.974 | 13.4 | 53.5 |
| lin_l8_scl1 | In-the-Wild | 0.974 | 23.9 | 3.6 |
| lin_l8_scl1 | SpoofCeleb eval | 0.974 | 15.8 | 0.4 |
| lin_l8_scl2 | ML-ITW | 0.996 | 17.2 | 48.3 |
| lin_l8_scl2 | In-the-Wild | 0.996 | 33.3 | 1.9 |
| lin_l8_scl2 | SpoofCeleb eval | 0.996 | 16.4 | 0.2 |

### Choix du checkpoint (EER % sur la liste de choix, par quart)

| Run | Quart | Mise à jour | Tout | ASVspoof dev | SpoofCeleb dev | Retenu |
|---|---|---|---|---|---|---|
| T | 1 | 1594 | 23.09 | 0.00 | 33.29 | oui |
| T | 2 | 3188 | 26.42 | 0.00 | 35.80 |  |
| T | 3 | 4782 | 28.11 | 0.00 | 36.09 |  |
| T | 4 | 6376 | 29.46 | 0.00 | 40.64 |  |
| C0_25 | 1 | 1594 | 2.72 | 0.00 | 4.64 |  |
| C0_25 | 2 | 3188 | 2.12 | 0.06 | 3.09 |  |
| C0_25 | 3 | 4782 | 1.45 | 0.06 | 2.33 |  |
| C0_25 | 4 | 6376 | 1.20 | 0.06 | 2.07 | oui |
| C1 | 1 | 1594 | 2.68 | 0.00 | 4.40 |  |
| C1 | 2 | 3188 | 1.84 | 0.06 | 2.71 |  |
| C1 | 3 | 4782 | 1.06 | 0.03 | 1.63 |  |
| C1 | 4 | 6376 | 1.02 | 0.06 | 1.28 | oui |
| C2 | 1 | 1594 | 2.85 | 0.00 | 4.49 |  |
| C2 | 2 | 3188 | 2.02 | 0.06 | 3.09 |  |
| C2 | 3 | 4782 | 1.25 | 0.06 | 1.75 | oui |
| C2 | 4 | 6376 | 1.48 | 0.06 | 1.66 |  |
| V | 1 | 1594 | 24.33 | 0.00 | 46.09 | oui |
| V | 2 | 3188 | 26.00 | 0.00 | 48.75 |  |
| V | 3 | 4782 | 27.22 | 0.03 | 51.11 |  |
| V | 4 | 6376 | 27.32 | 0.00 | 52.07 |  |
| F | 1 | 1594 | 31.30 | 0.00 | 38.83 |  |
| F | 2 | 3188 | 23.39 | 0.00 | 28.48 | oui |
| F | 3 | 4782 | 24.40 | 0.00 | 30.18 |  |
| F | 4 | 6376 | 24.73 | 0.00 | 29.42 |  |
| G1 | 1 | 1594 | 10.72 | 0.08 | 20.29 |  |
| G1 | 2 | 3188 | 5.95 | 0.00 | 11.49 | oui |
| G1 | 3 | 4782 | 9.00 | 0.06 | 17.81 |  |
| G1 | 4 | 6376 | 10.08 | 0.00 | 20.41 |  |
| L20 | 1 | 1594 | 3.07 | 0.00 | 5.22 |  |
| L20 | 2 | 3188 | 2.03 | 0.00 | 2.74 |  |
| L20 | 3 | 4782 | 2.07 | 0.00 | 3.18 |  |
| L20 | 4 | 6376 | 1.80 | 0.08 | 2.62 | oui |
| G1b | 1 | 1594 | 5.34 | 0.08 | 10.09 |  |
| G1b | 2 | 3188 | 8.32 | 0.08 | 15.80 |  |
| G1b | 3 | 4782 | 4.84 | 0.06 | 8.75 |  |
| G1b | 4 | 6376 | 4.30 | 0.03 | 8.11 | oui |
| G3mix | 1 | 1594 | 4.10 | 0.06 | 6.68 |  |
| G3mix | 2 | 3188 | 2.17 | 0.06 | 3.70 | oui |
| G3mix | 3 | 4782 | 2.49 | 0.08 | 4.20 |  |
| G3mix | 4 | 6376 | 2.46 | 0.06 | 4.84 |  |
| C1_s2 | 1 | 1594 | 2.48 | 0.00 | 4.17 |  |
| C1_s2 | 2 | 3188 | 1.79 | 0.00 | 2.42 |  |
| C1_s2 | 3 | 4782 | 1.43 | 0.00 | 2.19 |  |
| C1_s2 | 4 | 6376 | 1.02 | 0.38 | 1.78 | oui |
| G1b_s2 | 1 | 1594 | 5.28 | 0.06 | 9.77 |  |
| G1b_s2 | 2 | 3188 | 5.70 | 0.03 | 11.17 |  |
| G1b_s2 | 3 | 4782 | 4.69 | 0.00 | 9.18 | oui |
| G1b_s2 | 4 | 6376 | 6.54 | 0.00 | 12.92 |  |
| C1sansM | 1 | 1594 | 3.69 | 0.00 | 6.21 |  |
| C1sansM | 2 | 3188 | 2.42 | 0.08 | 3.70 |  |
| C1sansM | 3 | 4782 | 1.44 | 0.03 | 2.13 |  |
| C1sansM | 4 | 6376 | 1.43 | 0.00 | 1.60 | oui |

### Prédictions de l'étape 6 et résultats

| Run | Groupe | Prédiction | Gain mesuré sur T (points) |
|---|---|---|---|
| T | ML-ITW | EER à ±3 pts de depart (Best_LA sans fine-tuning) | — |
| T | In-the-Wild | EER à ±3 pts de depart | — |
| T | ASVspoof eval | EER sous 1 % | — |
| C2 | ML-ITW | gain sur T de 5 à 15 pts | +7.9 [2.9 ; 13.2] |
| C2 | In-the-Wild | gain sur T de 0 à 5 pts | +9.0 [5.0 ; 12.2] |
| C2 | ASVspoof eval | EER sous 1 % (perte d'au plus 1 pt sur T) | -1.2 [-1.7 ; -0.8] |
| C2 | SpoofCeleb eval | gain sur T d'au moins 10 pts | +30.1 [27.1 ; 33.1] |
| C0_25 | ML-ITW | gain sur T d'au moins 80 % de celui de C2 | +7.0 [2.6 ; 12.0] |
| C0_25 | In-the-Wild | gain sur T à ±3 pts de celui de C2 | +9.0 [5.3 ; 12.2] |
| C1 | ML-ITW | gain sur T à ±3 pts de celui de C2 | +9.0 [3.7 ; 14.2] |
| V | ML-ITW | gain sur T d'au moins 50 % de celui de C1, et plus grand que celui de F | -0.7 [-7.2 ; 7.0] |
| F | ML-ITW | gain sur T plus petit que celui de V | -3.0 [-5.2 ; 0.1] |
| G1 | ML-ITW | gain sur T à ±3 pts de celui de C1 | +1.1 [-3.9 ; 6.7] |
| L20 | ML-ITW | gain sur T à ±3 pts de celui de C0_25 | +8.7 [3.4 ; 14.2] |

- Figures : `E7_finetuning/courbe_dose.png`, `E7_finetuning/courbes_perte.png`.
