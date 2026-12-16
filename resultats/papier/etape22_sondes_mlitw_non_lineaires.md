## Étape 22 : sondes few-shot non linéaires sur la couche 8 figée (ML-ITW diagnostic)

- 17050 extraits : 13287 vrais (86 locuteurs), 3763 faux (98 locuteurs). Mêmes 5 plis et mêmes tirages que l'étape 20 (graine 7030, 10 tirages par k). Partie finale d'ML-ITW non lue. Analyse diagnostique, aucun choix de modèle n'en dépend.
- L : régression logistique de probes.py, refaite. Elle redonne les EER de l'étape 20 tirage par tirage (fewshot_mlp_controle_etape20.csv).
- M0 : comité de 25 MLP de 256 unités (architecture de la tête de c8_mlp_temoin, sans dropout), initialisation aléatoire, entrée standardisée sur les extraits d'entraînement du tirage.
- M1 : la tête de c8_mlp_temoin (poids appris en labo), ajustée sur ML-ITW, entrée brute (sa normalisation de labo est dans sa première couche). M1 − M0 confond l'initialisation et la normalisation de l'entrée.
- Entraînement fixé d'avance : entropie croisée pondérée par classe, Adam (M0 0.001, M1 0.0001), weight decay 0.0001 (vers 0), lots de 64, 50 passes pour tous les k, pas d'arrêt précoce. Le nombre de mises à jour croît avec k.

- Tête de c8_mlp_temoin sur les mêmes extraits : EER 21.8 %.

EER % par nombre de locuteurs par classe, couche 8 de c8_mlp_temoin : médiane des tirages (plus bas – plus haut)

| k | L | M0 | M1 | Vrais / faux à l'entraînement (moyenne) |
|---|---|---|---|---|
| 1 | 40.1 (28.5–49.5) | 41.4 (34.2–50.3) | 27.2 (20.7–28.8) | 139 / 38 |
| 2 | 34.3 (29.5–41.6) | 38.1 (27.5–40.7) | 28.7 (20.5–32.1) | 344 / 85 |
| 4 | 27.9 (23.5–36.6) | 29.7 (26.1–33.9) | 23.2 (18.4–32.4) | 528 / 157 |
| 8 | 25.3 (19.5–32.4) | 25.5 (18.9–31.8) | 21.7 (17.6–29.2) | 1285 / 331 |
| 16 | 21.3 (17.1–30.4) | 20.6 (17.8–28.9) | 18.7 (16.7–24.5) | 2554 / 642 |
| 32 | 16.6 (14.5–18.1) | 15.4 (13.8–18.2) | 14.1 (13.6–15.3) | 4765 / 1244 |
| tous | 15.8 (15.8–15.8) | 12.5 (12.5–12.5) | 11.2 (11.2–11.2) | 10630 / 3010 |

EER % par nombre de locuteurs par classe, couche 8 de tak : médiane des tirages (plus bas – plus haut)

| k | L | M0 | Vrais / faux à l'entraînement (moyenne) |
|---|---|---|---|
| 1 | 42.6 (30.2–50.4) | 44.1 (34.7–49.5) | 139 / 38 |
| 2 | 34.8 (31.0–40.9) | 37.5 (28.5–46.3) | 344 / 85 |
| 4 | 30.1 (25.0–35.9) | 30.9 (26.4–35.7) | 528 / 157 |
| 8 | 25.9 (22.2–33.1) | 27.2 (21.3–34.3) | 1285 / 331 |
| 16 | 21.9 (17.9–31.5) | 21.6 (19.0–30.6) | 2554 / 642 |
| 32 | 17.2 (16.4–19.4) | 16.9 (14.1–17.5) | 4765 / 1244 |
| tous | 17.3 (17.3–17.3) | 12.8 (12.8–12.8) | 10630 / 3010 |

Part des tirages sous l'EER de la tête de c8_mlp_temoin (21.8 %), en %

| k | L c8_mlp_temoin | M0 c8_mlp_temoin | M1 c8_mlp_temoin | L tak | M0 tak |
|---|---|---|---|---|---|
| 1 | 0 | 0 | 20 | 0 | 0 |
| 2 | 0 | 0 | 10 | 0 | 0 |
| 4 | 0 | 0 | 40 | 0 | 0 |
| 8 | 30 | 10 | 50 | 0 | 10 |
| 16 | 50 | 60 | 70 | 50 | 50 |
| 32 | 100 | 100 | 100 | 100 | 100 |
| tous | 100 | 100 | 100 | 100 | 100 |

« tous », EER % [IC 95 %, bootstrap locuteurs, 1000 tirages, les mêmes pour toutes les têtes]

| Tête | Représentation | EER |
|---|---|---|
| L | c8_mlp_temoin | 15.8 [12.6 ; 19.0] |
| M0 | c8_mlp_temoin | 12.5 [9.7 ; 15.3] |
| M1 | c8_mlp_temoin | 11.2 [8.8 ; 14.3] |
| L | tak | 17.3 [13.8 ; 21.5] |
| M0 | tak | 12.8 [10.1 ; 15.8] |
| tête de c8_mlp_temoin | — | 21.8 [17.0 ; 27.4] |

« tous », différences appariées, points [IC 95 %]. Règle fixée avant les résultats (c8_mlp_temoin) : fait mieux si sous −1.4 point avec un IC entièrement sous 0, fait pire si au-dessus de +1.4 point avec un IC entièrement au-dessus de 0, indéterminé sinon.

| Comparaison | Différence | Verdict |
|---|---|---|
| M0 − L (c8_mlp_temoin) | -3.3 [-5.2 ; -1.7] | fait mieux |
| M1 − L (c8_mlp_temoin) | -4.5 [-6.5 ; -2.5] | fait mieux |
| M1 − M0 (c8_mlp_temoin) | -1.2 [-2.7 ; 0.8] | sans verdict |
| M0 − L (tak) | -4.5 [-6.8 ; -2.3] | sans verdict |
| L (c8_mlp_temoin) − tête de c8_mlp_temoin | -6.1 [-10.6 ; -1.8] | sans verdict |
| M0 (c8_mlp_temoin) − tête de c8_mlp_temoin | -9.4 [-14.3 ; -5.7] | sans verdict |
| M1 (c8_mlp_temoin) − tête de c8_mlp_temoin | -10.6 [-15.2 ; -6.5] | sans verdict |
| L (tak) − tête de c8_mlp_temoin | -4.5 [-9.8 ; 0.6] | sans verdict |
| M0 (tak) − tête de c8_mlp_temoin | -9.0 [-14.4 ; -4.7] | sans verdict |

Peu de locuteurs, c8_mlp_temoin : M1 − M0 tirage par tirage (points). Règle fixée avant les résultats : aide si, à k = 1, 2 ou 4, la médiane des différences appariées est sous −1.4 point et si au moins 8 tirages sur 10 sont sous −1.4 point.

| k | Tirages appariés | Médiane | Plus bas – plus haut | Tirages sous le seuil | Critère rempli |
|---|---|---|---|---|---|
| 1 | 10 | -16.0 | -25.0 – -6.0 | 10 | oui |
| 2 | 10 | -9.0 | -20.1 – -1.3 | 9 | oui |
| 4 | 10 | -5.7 | -13.5 – -1.1 | 9 | oui |

**Verdict, partir de la tête de labo** : aide à peu de locuteurs.

« tous », EER % par plateforme (au moins 100 extraits par classe)

| Plateforme | Vrais / faux (locuteurs) | L sur c8_mlp_temoin | M0 sur c8_mlp_temoin | M1 sur c8_mlp_temoin | L sur tak | M0 sur tak | tête de c8_mlp_temoin |
|---|---|---|---|---|---|---|---|
| bilibili | 4263 / 793 (14) | 15.3 | 11.3 | 13.2 | 18.1 | 11.4 | 22.8 |
| facebook | 1739 / 483 (18) | 20.3 | 14.5 | 13.3 | 24.1 | 15.3 | 23.4 |
| rednote | 788 / 1030 (33) | 19.8 | 19.3 | 17.4 | 21.0 | 20.2 | 29.8 |
| tiktok | 182 / 115 (8) | 20.2 | 23.3 | 20.7 | 23.6 | 24.3 | 22.3 |
| x | 2504 / 695 (20) | 16.1 | 9.7 | 7.4 | 17.3 | 11.1 | 23.6 |
| youtube | 3763 / 186 (19) | 21.0 | 24.4 | 16.0 | 25.2 | 22.7 | 28.1 |

Sensibilité au réglage, « tous », c8_mlp_temoin (rapportée, jamais utilisée pour choisir)

| Réglage | Tête | EER | Différence avec L | Verdict |
|---|---|---|---|---|
| 50 passes, weight decay 0.0001 | M0 | 12.5 [9.7 ; 15.3] | -3.3 [-5.2 ; -1.7] | fait mieux |
| 50 passes, weight decay 0.0001 | M1 | 11.2 [8.8 ; 14.3] | -4.5 [-6.5 ; -2.5] | fait mieux |
| 25 passes, weight decay 0.0001 | M0 | 13.5 [10.0 ; 17.1] | -2.3 [-4.2 ; -0.7] | fait mieux |
| 25 passes, weight decay 0.0001 | M1 | 12.3 [9.1 ; 15.6] | -3.4 [-5.5 ; -1.8] | fait mieux |
| 100 passes, weight decay 0.0001 | M0 | 13.3 [10.1 ; 16.7] | -2.4 [-4.3 ; -0.8] | fait mieux |
| 100 passes, weight decay 0.0001 | M1 | 11.9 [9.2 ; 15.1] | -3.8 [-5.2 ; -2.3] | fait mieux |
| 50 passes, weight decay 0.001 | M0 | 11.9 [8.4 ; 16.5] | -3.9 [-6.6 ; -0.6] | fait mieux |
| 50 passes, weight decay 0.001 | M1 | 13.3 [9.5 ; 17.3] | -2.5 [-4.3 ; -0.3] | fait mieux |

- Le verdict contre L est le même pour tous les réglages.

Limites

- Mêmes réserves qu'à l'étape 20 : sondes entraînées et testées dans ML-ITW diagnostic, locuteurs différents mais plateformes et sources partagées (plateforme seule 33,7 %, niveau seul 39,9 % à l'étape 20).
- Un MLP surapprend facilement avec 1 à 8 locuteurs par classe ; aux petits k, le nombre de mises à jour est faible (passes fixes).
- Un seul réglage d'entraînement, fixé sans validation cible ; la sensibilité ne couvre que « tous ».
- Borne atteinte avec des étiquettes du domaine cible, pas un détecteur proposé.

- Tableaux : `E22_fewshot_mlp/fewshot_mlp_*.csv`, uid des tirages : `fewshot_mlp_tirages_uids.parquet`, graines : `fewshot_mlp_graines.csv`, figure : `fewshot_mlp_courbe.png`.
