## Étape 20, bloc A : courbe few-shot sur la couche 8 (ML-ITW diagnostic)

- 17050 extraits : 13287 vrais (86 locuteurs), 3763 faux (98 locuteurs). 5 plis externes groupés par locuteur (graine 7030).
- k locuteurs par classe tirés dans la partie entraînement de chaque pli (vrais de k locuteurs, faux de k locuteurs), 10 tirages par k ; « tous » = toute la partie entraînement. Scores hors pli des 5 plis réunis, un EER par tirage (aucune moyenne des scores entre tirages).
- Sonde de probes.py (StandardScaler, régression logistique à classes pondérées). Partie finale d'ML-ITW non lue.

- Tête de c8_mlp_temoin sur les mêmes extraits : EER 21.8 %.
- Tête du modèle sur l'entrée de c8_niveau (niveau normalisé) : EER 24.8 % ; différence avec la tête sur l'entrée brute +3.0 [0.3 ; 6.5] point (intervention « niveau » de l'étape 19 sur toute la partie diagnostic).

EER % par nombre de locuteurs par classe : médiane des tirages (plus bas – plus haut)

| k | c8_mlp_temoin | tak | c8_niveau | Vrais / faux à l'entraînement (moyenne, c8_mlp_temoin) |
|---|---|---|---|---|
| 1 | 40.1 (28.5–49.5) | 42.6 (30.2–50.4) | 39.3 (29.0–48.4) | 139 / 38 |
| 2 | 34.3 (29.5–41.6) | 34.8 (31.0–40.9) | 36.0 (29.3–41.6) | 344 / 85 |
| 4 | 27.9 (23.5–36.6) | 30.1 (25.0–35.9) | 28.1 (24.2–37.8) | 528 / 157 |
| 8 | 25.3 (19.5–32.4) | 25.9 (22.2–33.1) | 23.1 (18.2–30.8) | 1285 / 331 |
| 16 | 21.3 (17.1–30.4) | 21.9 (17.9–31.5) | 21.0 (16.2–27.8) | 2554 / 642 |
| 32 | 16.6 (14.5–18.1) | 17.2 (16.4–19.4) | 16.2 (14.7–18.5) | 4765 / 1244 |
| tous | 15.8 (15.8–15.8) | 17.3 (17.3–17.3) | 15.0 (15.0–15.0) | 10630 / 3010 |

Part des tirages sous l'EER de la tête de c8_mlp_temoin (21.8 %), en %

| k | c8_mlp_temoin | tak | c8_niveau |
|---|---|---|---|
| 1 | 0 | 0 | 0 |
| 2 | 0 | 0 | 0 |
| 4 | 0 | 0 | 0 |
| 8 | 30 | 0 | 40 |
| 16 | 50 | 50 | 60 |
| 32 | 100 | 100 | 100 |
| tous | 100 | 100 | 100 |

« tous », EER % [IC 95 %, bootstrap locuteurs, 1000 tirages] et différence avec la tête de c8_mlp_temoin (points, appariée)

| Représentation | EER | Différence |
|---|---|---|
| c8_mlp_temoin | 15.8 [12.6 ; 19.0] | -6.1 [-10.6 ; -1.8] |
| tak | 17.3 [13.8 ; 21.5] | -4.5 [-9.8 ; 0.6] |
| c8_niveau | 15.0 [11.8 ; 18.2] | -6.9 [-11.1 ; -3.1] |
| niveau seul | 39.9 [30.4 ; 49.6] | +18.1 [7.4 ; 28.8] |
| plateforme seule | 33.7 [26.4 ; 42.4] | +11.9 [2.6 ; 21.8] |

Niveau normalisé avant le réseau, « tous » : EER(normalisée) − EER(brute), points [IC 95 %, apparié]

| Normalisée | Brute | Différence |
|---|---|---|
| c8_niveau | c8_mlp_temoin | -0.8 [-2.0 ; 0.5] |

« tous », EER % par plateforme (au moins 100 extraits par classe)

| Plateforme | Vrais / faux (locuteurs) | sonde c8_mlp_temoin | sonde tak | c8_mlp_temoin |
|---|---|---|---|---|
| bilibili | 4263 / 793 (14) | 15.3 | 18.1 | 22.8 |
| facebook | 1739 / 483 (18) | 20.3 | 24.1 | 23.4 |
| rednote | 788 / 1030 (33) | 19.8 | 21.0 | 29.8 |
| tiktok | 182 / 115 (8) | 20.2 | 23.6 | 22.3 |
| x | 2504 / 695 (20) | 16.1 | 17.3 | 23.6 |
| youtube | 3763 / 186 (19) | 21.0 | 25.2 | 28.1 |

- Tableaux : `E20_adaptation/fewshot_*.csv` ; figure : `fewshot_courbe.png`.
