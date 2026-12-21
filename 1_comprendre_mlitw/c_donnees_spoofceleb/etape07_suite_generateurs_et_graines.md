## Étape 7, suite

- Modèles notés : depart, T, C0_25, C1, C2, V, F, G1, L20, G1b, G3mix, C1_s2, G1b_s2, C1sansM. ML-ITW : partie diagnostic seulement.
- IC 95 % par bootstrap sur les locuteurs (1000 tirages, graine 7030), mêmes tirages que le rapport de l'étape 7 et pour tous les modèles : les différences sont appariées. La mesure « tous les extraits » redonne donc les chiffres de l'étape 7.
- Mesures. « locuteurs de même poids » donne à chaque locuteur le même poids total dans chaque classe (poids 1 / nombre de ses extraits de cette classe). « locuteurs à deux classes » ne garde que les locuteurs qui ont des vrais et des faux dans le groupe.
- Statut des comparaisons. « prévue (étape 7) » et « prévue (suite) » sont fixées avant les résultats des runs concernés. « exploratoire » est ajoutée après les résultats.
- Aucune interprétation au-delà des chiffres.

### Locuteurs à une seule classe

| Groupe | Locuteurs | dont une seule classe | Extraits | dont de locuteurs à une seule classe (vrais / faux) |
|---|---|---|---|---|
| ML-ITW | 110 | 36 | 17050 | 2813 (1644 / 1169) |
| ML-ITW anglais | 36 | 21 | 5525 | 1662 (1034 / 628) |
| ML-ITW autres langues | 82 | 23 | 11525 | 1740 (890 / 850) |
| In-the-Wild | 54 | 0 | 10000 | 0 (0 / 0) |

### Comparaisons, ML-ITW (points, négatif = le run fait mieux)

| Différence | Ce qui change | Statut | tous les extraits | locuteurs de même poids | locuteurs à deux classes |
|---|---|---|---|---|---|
| V − C1 | vrais de SpoofCeleb seuls | prévue (étape 7) | +9.6 [3.1 ; 16.1] | +7.6 [3.4 ; 11.4] | +11.9 [3.5 ; 20.0] |
| F − C1 | faux de SpoofCeleb seuls | prévue (étape 7) | +11.9 [6.5 ; 17.3] | +13.2 [7.7 ; 18.5] | +10.8 [5.0 ; 17.3] |
| G1 − C1 | une seule famille de générateurs | prévue (étape 7) | +7.9 [4.2 ; 11.7] | +7.7 [4.5 ; 10.8] | +8.5 [3.8 ; 13.7] |
| L20 − C0_25 | 20 locuteurs | prévue (étape 7) | -1.6 [-4.1 ; 0.7] | -1.4 [-3.9 ; 0.5] | -1.4 [-3.9 ; 0.7] |
| G1b − C1 | une autre famille seule | prévue (étape 7) | +2.4 [-3.3 ; 7.8] | +1.4 [-2.3 ; 4.5] | +4.2 [-2.2 ; 10.7] |
| G1b − G1 | une famille contre une autre | prévue (étape 7) | -5.5 [-9.3 ; -2.3] | -6.3 [-9.2 ; -4.3] | -4.3 [-8.6 ; -1.1] |
| G3mix − C1 | 3 générateurs de 3 familles | prévue (étape 7) | +5.1 [1.1 ; 10.0] | +4.9 [1.7 ; 8.0] | +5.7 [0.8 ; 11.4] |
| G3mix − G1 | 3 familles contre 1, à 3 générateurs | prévue (étape 7) | -2.8 [-6.4 ; 0.4] | -2.8 [-5.7 ; -0.1] | -2.9 [-7.7 ; 1.2] |
| G1b − G3mix | une famille contre trois familles, à 3 générateurs | exploratoire (ajoutée après les résultats) | -2.7 [-5.7 ; 1.1] | -3.5 [-6.6 ; -1.4] | -1.5 [-5.1 ; 2.8] |
| C1_s2 − C1 | même liste, autre graine d'entraînement | prévue (suite) | -0.6 [-3.5 ; 2.1] | -1.2 [-3.1 ; 1.0] | -0.2 [-3.4 ; 3.2] |
| G1b_s2 − G1b | même liste, autre graine d'entraînement | prévue (suite) | +3.0 [1.6 ; 4.2] | +1.3 [-0.2 ; 4.0] | +3.7 [2.1 ; 5.3] |
| G1b_s2 − G1 | une famille contre une autre (G1b, graine 2) | prévue (suite) | -2.4 [-6.6 ; 0.6] | -4.9 [-7.4 ; -2.1] | -0.6 [-4.9 ; 2.5] |
| G1b_s2 − G3mix | une famille contre trois familles (G1b, graine 2) | prévue (suite) | +0.4 [-3.0 ; 4.3] | -2.2 [-4.6 ; 0.9] | +2.2 [-1.7 ; 7.0] |
| C1sansM − C1 | C1 sans MatchaTTS | prévue (suite) | +2.0 [0.2 ; 3.1] | +2.2 [-0.5 ; 4.5] | +0.9 [-0.7 ; 2.8] |

### Comparaisons, ML-ITW anglais (points, négatif = le run fait mieux)

| Différence | Ce qui change | Statut | tous les extraits | locuteurs de même poids | locuteurs à deux classes |
|---|---|---|---|---|---|
| V − C1 | vrais de SpoofCeleb seuls | prévue (étape 7) | +6.9 [-0.3 ; 15.2] | +2.5 [-4.3 ; 9.1] | +2.8 [-2.2 ; 12.0] |
| F − C1 | faux de SpoofCeleb seuls | prévue (étape 7) | +9.9 [3.4 ; 20.3] | +13.9 [4.2 ; 22.1] | +7.7 [0.3 ; 15.0] |
| G1 − C1 | une seule famille de générateurs | prévue (étape 7) | +6.3 [1.9 ; 11.9] | +4.5 [-0.8 ; 9.8] | +2.6 [0.4 ; 8.2] |
| L20 − C0_25 | 20 locuteurs | prévue (étape 7) | -0.4 [-6.6 ; 5.8] | -5.5 [-9.1 ; 0.2] | -2.4 [-9.6 ; 1.9] |
| G1b − C1 | une autre famille seule | prévue (étape 7) | +6.2 [-2.6 ; 15.0] | -2.3 [-9.7 ; 3.4] | +3.8 [-1.9 ; 11.3] |
| G1b − G1 | une famille contre une autre | prévue (étape 7) | -0.1 [-6.0 ; 4.3] | -6.8 [-12.6 ; -1.5] | +1.2 [-4.0 ; 6.5] |
| G3mix − C1 | 3 générateurs de 3 familles | prévue (étape 7) | +6.9 [-0.5 ; 14.4] | +2.0 [-4.1 ; 7.6] | +3.0 [0.3 ; 7.3] |
| G3mix − G1 | 3 familles contre 1, à 3 générateurs | prévue (étape 7) | +0.6 [-4.2 ; 4.0] | -2.6 [-8.5 ; 3.3] | +0.5 [-4.0 ; 3.1] |
| G1b − G3mix | une famille contre trois familles, à 3 générateurs | exploratoire (ajoutée après les résultats) | -0.7 [-3.2 ; 2.2] | -4.2 [-8.4 ; -0.6] | +0.8 [-3.4 ; 4.9] |
| C1_s2 − C1 | même liste, autre graine d'entraînement | prévue (suite) | +2.0 [-3.3 ; 7.7] | -2.3 [-8.6 ; 1.4] | -0.6 [-3.3 ; 5.1] |
| G1b_s2 − G1b | même liste, autre graine d'entraînement | prévue (suite) | +1.5 [-0.2 ; 3.3] | +4.1 [-0.9 ; 6.8] | +0.8 [-1.4 ; 2.8] |
| G1b_s2 − G1 | une famille contre une autre (G1b, graine 2) | prévue (suite) | +1.4 [-4.7 ; 5.7] | -2.7 [-10.3 ; 1.4] | +2.0 [-2.7 ; 6.3] |
| G1b_s2 − G3mix | une famille contre trois familles (G1b, graine 2) | prévue (suite) | +0.8 [-1.7 ; 3.4] | -0.2 [-6.9 ; 4.0] | +1.5 [-1.8 ; 4.5] |
| C1sansM − C1 | C1 sans MatchaTTS | prévue (suite) | +2.6 [-1.3 ; 6.8] | +3.6 [-1.9 ; 7.3] | +0.4 [-5.5 ; 5.1] |

### Comparaisons, ML-ITW autres langues (points, négatif = le run fait mieux)

| Différence | Ce qui change | Statut | tous les extraits | locuteurs de même poids | locuteurs à deux classes |
|---|---|---|---|---|---|
| V − C1 | vrais de SpoofCeleb seuls | prévue (étape 7) | +11.2 [3.1 ; 20.0] | +8.8 [4.6 ; 12.8] | +14.7 [4.1 ; 24.9] |
| F − C1 | faux de SpoofCeleb seuls | prévue (étape 7) | +14.5 [8.6 ; 20.4] | +12.3 [6.5 ; 19.6] | +14.1 [7.4 ; 21.9] |
| G1 − C1 | une seule famille de générateurs | prévue (étape 7) | +8.5 [4.6 ; 13.0] | +8.8 [5.3 ; 11.7] | +10.1 [4.4 ; 15.6] |
| L20 − C0_25 | 20 locuteurs | prévue (étape 7) | -2.5 [-4.4 ; -0.5] | -1.9 [-4.2 ; 1.1] | -2.3 [-4.3 ; 0.3] |
| G1b − C1 | une autre famille seule | prévue (étape 7) | +1.3 [-4.3 ; 8.1] | +3.2 [-0.1 ; 6.5] | +2.9 [-3.8 ; 10.6] |
| G1b − G1 | une famille contre une autre | prévue (étape 7) | -7.3 [-11.5 ; -3.6] | -5.6 [-7.8 ; -2.8] | -7.2 [-12.2 ; -2.6] |
| G3mix − C1 | 3 générateurs de 3 familles | prévue (étape 7) | +3.3 [1.1 ; 5.4] | +5.0 [2.1 ; 8.4] | +3.4 [0.5 ; 6.1] |
| G3mix − G1 | 3 familles contre 1, à 3 générateurs | prévue (étape 7) | -5.2 [-9.5 ; -1.5] | -3.8 [-6.1 ; -0.7] | -6.7 [-11.9 ; -1.4] |
| G1b − G3mix | une famille contre trois familles, à 3 générateurs | exploratoire (ajoutée après les résultats) | -2.1 [-7.0 ; 3.5] | -1.8 [-4.7 ; 0.8] | -0.5 [-6.6 ; 5.8] |
| C1_s2 − C1 | même liste, autre graine d'entraînement | prévue (suite) | -1.6 [-3.5 ; 0.3] | -0.6 [-2.9 ; 1.4] | -1.1 [-3.8 ; 1.5] |
| G1b_s2 − G1b | même liste, autre graine d'entraînement | prévue (suite) | +3.2 [1.4 ; 4.6] | +2.3 [-0.5 ; 4.0] | +3.9 [2.2 ; 5.7] |
| G1b_s2 − G1 | une famille contre une autre (G1b, graine 2) | prévue (suite) | -4.1 [-8.4 ; -0.2] | -3.3 [-6.3 ; -0.8] | -3.2 [-8.0 ; 1.4] |
| G1b_s2 − G3mix | une famille contre trois familles (G1b, graine 2) | prévue (suite) | +1.1 [-4.0 ; 7.1] | +0.5 [-2.9 ; 2.9] | +3.4 [-3.0 ; 10.3] |
| C1sansM − C1 | C1 sans MatchaTTS | prévue (suite) | +1.9 [-0.0 ; 3.6] | +2.0 [-1.2 ; 5.0] | +1.2 [-1.1 ; 3.7] |

### Comparaisons, In-the-Wild (points, négatif = le run fait mieux)

| Différence | Ce qui change | Statut | tous les extraits | locuteurs de même poids | locuteurs à deux classes |
|---|---|---|---|---|---|
| V − C1 | vrais de SpoofCeleb seuls | prévue (étape 7) | +31.6 [26.7 ; 36.7] | +31.3 [26.1 ; 35.9] | +31.6 [26.7 ; 36.7] |
| F − C1 | faux de SpoofCeleb seuls | prévue (étape 7) | +11.3 [6.9 ; 15.3] | +12.9 [8.6 ; 17.5] | +11.3 [6.9 ; 15.3] |
| G1 − C1 | une seule famille de générateurs | prévue (étape 7) | +5.5 [2.9 ; 7.8] | +5.5 [2.2 ; 8.8] | +5.5 [2.9 ; 7.8] |
| L20 − C0_25 | 20 locuteurs | prévue (étape 7) | +2.0 [0.1 ; 3.7] | +2.1 [-0.1 ; 3.9] | +2.0 [0.1 ; 3.7] |
| G1b − C1 | une autre famille seule | prévue (étape 7) | +8.1 [5.5 ; 10.1] | +7.6 [5.0 ; 9.7] | +8.1 [5.5 ; 10.1] |
| G1b − G1 | une famille contre une autre | prévue (étape 7) | +2.6 [-0.1 ; 4.8] | +2.1 [-0.6 ; 4.0] | +2.6 [-0.1 ; 4.8] |
| G3mix − C1 | 3 générateurs de 3 familles | prévue (étape 7) | +1.7 [-0.2 ; 3.3] | +2.3 [0.3 ; 4.5] | +1.7 [-0.2 ; 3.3] |
| G3mix − G1 | 3 familles contre 1, à 3 générateurs | prévue (étape 7) | -3.8 [-5.7 ; -1.8] | -3.1 [-5.6 ; -1.2] | -3.8 [-5.7 ; -1.8] |
| G1b − G3mix | une famille contre trois familles, à 3 générateurs | exploratoire (ajoutée après les résultats) | +6.4 [3.9 ; 8.5] | +5.3 [2.8 ; 7.3] | +6.4 [3.9 ; 8.5] |
| C1_s2 − C1 | même liste, autre graine d'entraînement | prévue (suite) | +2.4 [1.1 ; 3.7] | +2.2 [1.2 ; 3.6] | +2.4 [1.1 ; 3.7] |
| G1b_s2 − G1b | même liste, autre graine d'entraînement | prévue (suite) | +1.0 [-0.9 ; 2.7] | +0.4 [-1.0 ; 1.7] | +1.0 [-0.9 ; 2.7] |
| G1b_s2 − G1 | une famille contre une autre (G1b, graine 2) | prévue (suite) | +3.7 [1.1 ; 5.4] | +2.5 [-0.3 ; 4.3] | +3.7 [1.1 ; 5.4] |
| G1b_s2 − G3mix | une famille contre trois familles (G1b, graine 2) | prévue (suite) | +7.4 [4.6 ; 9.5] | +5.7 [3.1 ; 7.9] | +7.4 [4.6 ; 9.5] |
| C1sansM − C1 | C1 sans MatchaTTS | prévue (suite) | +2.2 [0.3 ; 3.4] | +2.1 [-0.0 ; 3.9] | +2.2 [0.3 ; 3.4] |

### Comparaisons ajoutées, autres groupes (tous les extraits, points)

| Différence | Statut | Groupe | Points [IC] |
|---|---|---|---|
| G1b − G3mix | exploratoire (ajoutée après les résultats) | ASVspoof eval | -2.6 [-3.6 ; -1.3] |
| C1_s2 − C1 | prévue (suite) | ASVspoof eval | +1.0 [0.4 ; 1.4] |
| G1b_s2 − G1b | prévue (suite) | ASVspoof eval | -0.2 [-1.1 ; 0.6] |
| G1b_s2 − G1 | prévue (suite) | ASVspoof eval | -1.2 [-1.7 ; -0.4] |
| G1b_s2 − G3mix | prévue (suite) | ASVspoof eval | -2.8 [-3.7 ; -1.6] |
| C1sansM − C1 | prévue (suite) | ASVspoof eval | -0.3 [-0.6 ; 0.0] |
| G1b − G3mix | exploratoire (ajoutée après les résultats) | SpoofCeleb eval | +9.8 [8.7 ; 11.2] |
| C1_s2 − C1 | prévue (suite) | SpoofCeleb eval | +0.6 [-0.2 ; 1.0] |
| G1b_s2 − G1b | prévue (suite) | SpoofCeleb eval | +1.9 [0.6 ; 2.7] |
| G1b_s2 − G1 | prévue (suite) | SpoofCeleb eval | -3.5 [-5.0 ; -2.2] |
| G1b_s2 − G3mix | prévue (suite) | SpoofCeleb eval | +11.7 [10.3 ; 12.9] |
| C1sansM − C1 | prévue (suite) | SpoofCeleb eval | +4.5 [3.3 ; 6.2] |

### EER sur ML-ITW selon la mesure (%)

| Modèle | tous les extraits | locuteurs de même poids | locuteurs à deux classes |
|---|---|---|---|
| depart | 42.6 [35.5 ; 49.8] | 44.0 [39.6 ; 48.0] | 43.2 [34.9 ; 50.8] |
| T | 44.1 [37.4 ; 51.1] | 45.4 [41.3 ; 49.5] | 44.1 [36.8 ; 51.4] |
| C0_25 | 37.0 [29.3 ; 45.3] | 37.6 [33.7 ; 41.9] | 36.6 [27.6 ; 45.9] |
| C1 | 35.1 [27.8 ; 43.3] | 35.7 [31.6 ; 39.9] | 35.3 [26.5 ; 44.2] |
| C2 | 36.2 [28.7 ; 43.9] | 37.0 [32.6 ; 41.0] | 36.6 [27.9 ; 45.0] |
| V | 44.7 [38.0 ; 50.4] | 43.3 [39.2 ; 47.1] | 47.2 [40.5 ; 52.7] |
| F | 47.0 [40.0 ; 54.1] | 48.9 [44.4 ; 53.3] | 46.1 [38.0 ; 53.6] |
| G1 | 43.0 [36.7 ; 49.3] | 43.4 [39.5 ; 47.6] | 43.8 [36.2 ; 50.4] |
| L20 | 35.4 [27.8 ; 43.6] | 36.2 [32.0 ; 40.6] | 35.2 [26.4 ; 43.7] |
| G1b | 37.5 [30.6 ; 44.6] | 37.1 [32.7 ; 41.0] | 39.5 [31.3 ; 46.5] |
| G3mix | 40.2 [32.4 ; 47.5] | 40.6 [36.3 ; 44.5] | 40.9 [31.6 ; 49.0] |
| C1_s2 | 34.5 [27.7 ; 41.5] | 34.5 [30.8 ; 38.7] | 35.1 [27.0 ; 42.5] |
| G1b_s2 | 40.5 [33.5 ; 47.4] | 38.5 [34.8 ; 43.1] | 43.2 [34.8 ; 50.1] |
| C1sansM | 37.0 [29.2 ; 45.1] | 37.9 [33.9 ; 42.2] | 36.2 [27.1 ; 45.2] |
- Gains sur T sous chaque mesure et autres groupes : `suite/eer_mesures.csv`.

### ML-ITW par plateforme, G1, G1b, G3mix

| Plateforme | Locuteurs | Vrais | Faux | EER G1 % | EER G1b % | EER G3mix % | G1b − G1 (pts) [IC] | G3mix − G1 (pts) [IC] | G1b − G3mix (pts) [IC] |
|---|---|---|---|---|---|---|---|---|---|
| bilibili | 14 | 4263 | 793 | 53.5 [38.2 ; 68.1] | 51.7 [34.8 ; 64.7] | 45.6 [27.0 ; 67.2] | -1.8 [-7.4 ; 2.0] | -7.8 [-14.8 ; 0.0] | +6.1 [-4.9 ; 15.7] |
| youtube | 19 | 3763 | 186 | 41.4 [28.7 ; 49.6] | 44.1 [25.4 ; 57.8] | 43.0 [26.4 ; 54.2] | +2.7 [-5.5 ; 10.1] | +1.6 [-6.5 ; 7.8] | +1.1 [-5.2 ; 6.4] |
| x | 20 | 2504 | 695 | 43.2 [32.2 ; 53.7] | 35.2 [26.4 ; 46.5] | 42.1 [27.9 ; 52.1] | -8.0 [-18.7 ; -0.0] | -1.1 [-17.9 ; 4.9] | -6.9 [-9.9 ; -0.0] |
| facebook | 18 | 1739 | 483 | 51.7 [39.9 ; 62.9] | 47.2 [34.1 ; 59.4] | 52.8 [40.0 ; 64.8] | -4.5 [-10.5 ; 0.2] | +1.1 [-3.4 ; 7.2] | -5.6 [-11.7 ; 0.9] |
| rednote | 33 | 788 | 1030 | 44.0 [31.3 ; 56.2] | 36.7 [24.8 ; 51.1] | 45.9 [32.1 ; 58.7] | -7.4 [-13.1 ; -0.9] | +1.9 [-2.1 ; 5.1] | -9.2 [-14.2 ; -1.2] |
| douyin | 5 | 48 | 461 | 13.4 [8.3 ; 29.0] | 8.2 [1.1 ; 19.9] | 12.9 [8.2 ; 25.8] | -5.2 [-15.5 ; -1.1] | -0.5 [-8.8 ; 3.1] | -4.7 [-15.6 ; 2.6] |
| tiktok | 8 | 182 | 115 | 48.8 [32.1 ; 61.9] | 42.7 [22.3 ; 56.0] | 45.3 [32.2 ; 54.1] | -6.1 [-15.0 ; 0.0] | -3.5 [-14.5 ; 4.9] | -2.5 [-14.2 ; 7.9] |
- IC seulement si la plateforme a les deux classes et au moins 3 locuteurs. Erreurs de chaque modèle par plateforme : `suite/par_plateforme_G.csv`.

### ML-ITW par locuteur, de G1 à G1b

- Erreur d'un extrait lue au seuil d'EER de chaque modèle sur tout ML-ITW. Changement = erreurs de G1 − erreurs de G1b (positif = G1b se trompe moins).
- Changement net sur tout ML-ITW : +931 extraits (anglais -64, autres langues +995).
- Les 11 locuteurs (10 %) dont le changement est le plus grand en valeur absolue en portent +665, pour 32.0 % des extraits.

Les 15 locuteurs où G1b se trompe le moins par rapport à G1 (au moins 20 extraits) :

| Locuteur | Langue | Plateformes | Vrais | Faux | Erreurs G1 % | Erreurs G1b % | Changement (extraits) |
|---|---|---|---|---|---|---|---|
| xi | chinese | x | 840 | 110 | 47.3 | 21.7 | +243 |
| luoxiang | chinese | bilibili | 630 | 32 | 67.7 | 45.9 | +144 |
| orban | hungarian | x | 296 | 3 | 35.5 | 2.7 | +98 |
| guodegang | chinese | bilibili | 355 | 8 | 67.8 | 46.3 | +78 |
| FriedrichMerz | german | facebook | 399 | 44 | 56.4 | 39.7 | +74 |
| lula | portuguese | facebook, x | 255 | 28 | 51.2 | 29.7 | +61 |
| liuqiangdong | chinese | bilibili | 382 | 239 | 34.5 | 27.1 | +46 |
| SteveJobs | english | bilibili | 743 | 176 | 78.7 | 73.8 | +45 |
| baiyansong | chinese | bilibili | 269 | 20 | 40.5 | 28.0 | +36 |
| zhouxun | chinese | rednote | 0 | 61 | 63.9 | 4.9 | +36 |
| yilishabai | english | rednote | 0 | 156 | 67.3 | 48.1 | +30 |
| putin | russian | facebook | 257 | 42 | 27.8 | 17.7 | +30 |
| OlafScholz | german | facebook, x | 235 | 136 | 42.3 | 34.5 | +29 |
| chennian | chinese | rednote | 0 | 102 | 49.0 | 24.5 | +25 |
| zhangyi | chinese | rednote | 138 | 84 | 33.8 | 23.4 | +23 |

Les 15 locuteurs où G1b se trompe le plus par rapport à G1 (au moins 20 extraits) :

| Locuteur | Langue | Plateformes | Vrais | Faux | Erreurs G1 % | Erreurs G1b % | Changement (extraits) |
|---|---|---|---|---|---|---|---|
| milei | english | x | 7 | 264 | 42.1 | 59.0 | -46 |
| SelenaGomez | english | tiktok, youtube | 231 | 90 | 28.7 | 40.8 | -39 |
| TimCook | english | bilibili | 286 | 43 | 28.9 | 40.7 | -39 |
| sion | korean | youtube | 102 | 11 | 61.1 | 90.3 | -33 |
| ningning | korean | youtube | 153 | 13 | 9.0 | 28.3 | -32 |
| youcunjiachun | japanese | youtube | 157 | 0 | 45.9 | 65.0 | -30 |
| karina | korean | youtube | 148 | 29 | 28.2 | 39.0 | -19 |
| leijun | chinese | bilibili | 255 | 22 | 69.3 | 76.2 | -19 |
| TomHolland | english | youtube | 665 | 29 | 8.1 | 10.7 | -18 |
| dongqing | chinese | bilibili | 229 | 82 | 30.5 | 36.3 | -18 |
| Kendall | english | youtube | 432 | 1 | 2.5 | 5.5 | -13 |
| xvguanghan | chinese | rednote | 33 | 0 | 24.2 | 60.6 | -12 |
| NickiMinaj | english | tiktok | 81 | 12 | 58.1 | 65.6 | -7 |
| PrinceHarry | english | youtube | 328 | 0 | 26.5 | 28.7 | -7 |
| Ronaldo | english | facebook, rednote | 132 | 28 | 44.4 | 48.8 | -7 |

- Erreurs de tous les modèles par locuteur : `suite/par_locuteur_tous.csv`.

### Faux d'ML-ITW sous -2.5 pour G1b

- Seuil fixé avant de regarder les extraits. 766 faux sur 3763 (20.4 %). ML-ITW ne donne pas le générateur de chaque faux.

| Plateforme | Faux | dont sous le seuil | Part de ses faux % | Part du pic % |
|---|---|---|---|---|
| rednote | 1030 | 345 | 33.5 | 45.0 |
| douyin | 461 | 316 | 68.5 | 41.3 |
| x | 695 | 31 | 4.5 | 4.0 |
| facebook | 483 | 23 | 4.8 | 3.0 |
| bilibili | 793 | 19 | 2.4 | 2.5 |
| tiktok | 115 | 17 | 14.8 | 2.2 |
| youtube | 186 | 15 | 8.1 | 2.0 |

| Langue | Faux | dont sous le seuil | Part de ses faux % | Part du pic % |
|---|---|---|---|---|
| chinese | 1873 | 680 | 36.3 | 88.8 |
| english | 1133 | 39 | 3.4 | 5.1 |
| portuguese | 89 | 27 | 30.3 | 3.5 |
| hebrew | 13 | 13 | 100.0 | 1.7 |
| korean | 68 | 3 | 4.4 | 0.4 |
| spanish | 159 | 2 | 1.3 | 0.3 |
| turkish | 62 | 1 | 1.6 | 0.1 |
| russian | 35 | 1 | 2.9 | 0.1 |
| french | 12 | 0 | 0.0 | 0.0 |
| german | 241 | 0 | 0.0 | 0.0 |
| hindi | 23 | 0 | 0.0 | 0.0 |
| japanese | 35 | 0 | 0.0 | 0.0 |
| hungarian | 3 | 0 | 0.0 | 0.0 |
| ukrainian | 17 | 0 | 0.0 | 0.0 |

Les 15 locuteurs qui ont le plus de faux sous le seuil :

| Locuteur | Faux | dont sous le seuil | Part de ses faux % | Part du pic % |
|---|---|---|---|---|
| xinglu | 173 | 173 | 100.0 | 22.6 |
| mahaowen | 156 | 150 | 96.2 | 19.6 |
| zhouxiaoqi | 98 | 94 | 95.9 | 12.3 |
| fangyuan | 93 | 72 | 77.4 | 9.4 |
| yangzhao | 112 | 45 | 40.2 | 5.9 |
| youyongci | 42 | 39 | 92.9 | 5.1 |
| lula | 28 | 20 | 71.4 | 2.6 |
| songyuanyuan | 40 | 19 | 47.5 | 2.5 |
| netanyahu | 13 | 13 | 100.0 | 1.7 |
| zhangyi | 84 | 13 | 15.5 | 1.7 |
| yuhua | 45 | 9 | 20.0 | 1.2 |
| zhouxun | 61 | 8 | 13.1 | 1.0 |
| dousen | 14 | 7 | 50.0 | 0.9 |
| majiaqi | 94 | 7 | 7.4 | 0.9 |
| RM | 7 | 7 | 100.0 | 0.9 |

Ces faux selon les autres modèles (classé faux = sous le seuil d'EER du modèle sur ML-ITW) :

| Modèle | Médiane, faux du pic | Médiane, tous les faux | Classés faux, pic % | Classés faux, tous les faux % | Faux sous -2.5 | dont dans le pic de G1b |
|---|---|---|---|---|---|---|
| T | -3.78 | -3.70 | 95.7 | 55.9 | 3632 | 766 |
| C1 | -2.87 | 0.92 | 98.7 | 64.9 | 603 | 486 |
| C1_s2 | -3.04 | 1.43 | 99.0 | 65.6 | 663 | 569 |
| C1sansM | -3.06 | -0.12 | 98.3 | 63.0 | 807 | 558 |
| G1 | -2.77 | 4.13 | 97.7 | 57.0 | 513 | 461 |
| G3mix | -2.79 | 1.72 | 99.0 | 59.8 | 550 | 481 |
| G1b | -3.38 | 2.70 | 100.0 | 62.5 | 766 | 766 |
| G1b_s2 | -3.44 | 2.22 | 100.0 | 59.4 | 843 | 744 |
- Extraits concernés : `suite/pic_extraits.csv`.

### Choix du checkpoint selon la partie de la liste de choix (quart retenu)

- SpoofCeleb dev contient A06 et A07 (GradTTS), vues à l'entraînement par G1 et G3mix (A06), par C1, C2, C0_25, L20, F, C1sansM et les répétitions de C1. Sans A06 ni A07 : seulement pour les runs qui ont gardé les scores de la liste de choix (runs de la suite). Les quarts non retenus ne sont pas gardés : un autre choix n'est pas évalué.

| Run | Retenu (toute la liste) | ASVspoof dev seul | SpoofCeleb dev seul | SpoofCeleb sans A06 ni A07, avec ASVspoof dev |
|---|---|---|---|---|
| T | 1 | 1 | 1 | — |
| C0_25 | 4 | 1 | 4 | — |
| C1 | 4 | 1 | 4 | — |
| C2 | 3 | 1 | 4 | — |
| V | 1 | 1 | 1 | — |
| F | 2 | 1 | 2 | — |
| G1 | 2 | 2 | 2 | — |
| L20 | 4 | 1 | 4 | — |
| G1b | 4 | 4 | 4 | — |
| G3mix | 2 | 1 | 2 | — |
| C1_s2 | 4 | 1 | 4 | 4 |
| G1b_s2 | 3 | 3 | 3 | 3 |
| C1sansM | 4 | 1 | 4 | 3 |
- Égalité : le quart le plus tôt, comme train_mirror.py.

- Figure : `suite/histogrammes_suite.png`.
