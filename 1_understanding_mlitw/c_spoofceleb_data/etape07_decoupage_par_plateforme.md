## Découpage d'ML-ITW (evaluation)

- 17050 extraits, 110 locuteurs. Erreur d'un extrait lue au seuil d'EER du modèle sur tout ML-ITW de cette liste ; les erreurs des plateformes (ou des locuteurs) s'additionnent donc à celles du modèle.
- EER et gain par plateforme : IC 95 % par bootstrap sur les locuteurs de la plateforme (1000 tirages, mêmes tirages pour tous les modèles), seulement si la plateforme a les deux classes et au moins 3 locuteurs.
- Aucune interprétation au-delà des chiffres.

### Séparation des classes (tout ML-ITW de la liste)

| Modèle | EER % | AUC % | Seuil d'EER | Médiane des vrais | Médiane des faux |
|---|---|---|---|---|---|
| depart | 42.6 | 59.3 | -3.49 | -3.46 | -3.52 |
| T | 44.1 | 57.7 | -3.68 | -3.66 | -3.70 |
| C0_25 | 37.0 | 68.2 | 1.34 | 2.26 | -0.49 |
| C1 | 35.1 | 70.0 | 2.46 | 2.95 | 0.92 |
| C2 | 36.2 | 69.5 | 1.53 | 2.05 | 0.31 |
| V | 44.7 | 58.8 | 4.51 | 4.56 | 4.43 |
| F | 47.0 | 53.8 | -3.86 | -3.85 | -3.87 |
| G1 | 43.0 | 60.6 | 4.45 | 4.60 | 4.13 |
| L20 | 35.4 | 70.5 | 2.79 | 3.38 | 0.16 |
| G1b | 37.5 | 67.6 | 3.53 | 3.75 | 2.70 |
| G3mix | 40.2 | 64.9 | 2.41 | 2.73 | 1.72 |

- Figure : `histogrammes_mlitw.png`.

### Par plateforme

| Plateforme | Locuteurs | Vrais | Faux | EER T % [IC] | EER C1 % [IC] | Gain C1 sur T (pts) [IC] | Erreurs T % | Erreurs C1 % |
|---|---|---|---|---|---|---|---|---|
| bilibili | 14 | 4263 | 793 | 47.3 [27.1 ; 64.0] | 40.5 [20.1 ; 64.1] | +6.8 [-3.9 ; 18.7] | 42.6 | 53.1 |
| youtube | 19 | 3763 | 186 | 43.6 [33.3 ; 54.2] | 30.8 [20.3 ; 40.1] | +12.7 [5.6 ; 21.6] | 29.1 | 16.8 |
| x | 20 | 2504 | 695 | 52.6 [39.2 ; 62.6] | 33.4 [22.1 ; 51.3] | +19.3 [5.3 ; 29.9] | 56.5 | 28.1 |
| facebook | 18 | 1739 | 483 | 61.1 [46.8 ; 66.5] | 41.9 [35.9 ; 47.9] | +19.2 [7.0 ; 25.3] | 56.1 | 37.3 |
| rednote | 33 | 788 | 1030 | 48.2 [35.7 ; 60.6] | 41.9 [28.5 ; 54.8] | +6.3 [-4.5 ; 17.3] | 48.8 | 41.6 |
| douyin | 5 | 48 | 461 | 25.2 [16.0 ; 40.0] | 12.8 [5.8 ; 26.7] | +12.4 [1.3 ; 26.9] | 20.8 | 8.6 |
| tiktok | 8 | 182 | 115 | 50.5 [33.1 ; 65.8] | 41.5 [29.8 ; 52.7] | +9.0 [-13.6 ; 28.2] | 54.5 | 35.7 |

### Par locuteur

- Locuteurs d'au moins 20 extraits : 90 sur 110.
- Avec C1, 29 d'entre eux ont au moins 50 % d'extraits mal classés (39 avec T).
- Les 11 locuteurs (10 %) qui ont le plus d'erreurs de C1 en portent 48.8 %, pour 31.2 % des extraits.

Les 15 locuteurs les plus difficiles pour C1 (au moins 20 extraits) :

| Locuteur | Langue | Plateformes | Vrais | Faux | Erreurs T % | Erreurs C1 % | Vrais rejetés C1 % | Faux acceptés C1 % |
|---|---|---|---|---|---|---|---|---|
| liuyifei | chinese | rednote | 100 | 0 | 61.0 | 92.0 | 92.0 | — |
| SilvioSantos | portuguese | facebook | 112 | 13 | 85.6 | 91.2 | 97.3 | 38.5 |
| baerbock | german | x | 0 | 61 | 93.4 | 90.2 | — | 90.2 |
| yuhua | chinese | bilibili | 530 | 45 | 88.7 | 86.3 | 93.6 | 0.0 |
| malong | chinese | rednote | 80 | 5 | 43.5 | 83.5 | 88.8 | 0.0 |
| sabeining | chinese | bilibili | 123 | 10 | 51.9 | 75.9 | 82.1 | 0.0 |
| guodegang | chinese | bilibili | 355 | 8 | 44.1 | 74.7 | 76.1 | 12.5 |
| SteveJobs | english | bilibili | 743 | 176 | 34.2 | 72.6 | 70.9 | 79.5 |
| yushi | chinese | rednote | 38 | 5 | 9.3 | 72.1 | 78.9 | 20.0 |
| yilishabai | english | rednote | 0 | 156 | 71.8 | 71.2 | — | 71.2 |
| satyanadella | chinese | rednote | 0 | 24 | 62.5 | 70.8 | — | 70.8 |
| yiyao | chinese | rednote | 0 | 26 | 73.1 | 65.4 | — | 65.4 |
| xiaochibaihezi | japanese | x | 180 | 6 | 89.8 | 63.4 | 64.4 | 33.3 |
| liuyaowen | chinese | rednote | 6 | 23 | 24.1 | 62.1 | 83.3 | 56.5 |
| zhuyawen | chinese | rednote | 29 | 4 | 84.8 | 60.6 | 69.0 | 0.0 |

- Tous les locuteurs : `par_locuteur.csv` ; toutes les plateformes : `par_plateforme.csv`.
