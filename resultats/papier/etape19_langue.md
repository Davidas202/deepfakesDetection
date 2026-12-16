## Étape 19, bloc B : transfert d'une langue à l'autre (sondes linéaires, ML-ITW diagnostic)

- Représentation : couche 8 de XLS-R moyennée dans le temps ; tak, c8_mlp_temoin.
- Groupes : anglais 4392 vrais (22 loc.) / 1133 faux (29 loc.); autres langues 8895 vrais (67 loc.) / 2630 faux (74 loc.) ; 36 locuteurs anglais et 82 locuteurs autres langues en tout.
- Même langue : validation croisée à 5 plis groupés par locuteur ; croisé : sonde entraînée sur tout le groupe source. 5 tirages de la taille commune, score = probabilité moyenne des tirages.
- EER % [IC 95 %, bootstrap sur les locuteurs du groupe testé, 1000 tirages, graine 7030] (plus bas – plus haut des tirages).
- Écart de transfert = EER croisé − EER même langue, même groupe testé, IC apparié. Règle fixée avant les résultats : il compte s'il dépasse l'écart entre les tirages (plus haut − plus bas des écarts calculés tirage par tirage) et si son IC ne touche pas 0.
- Plateformes où les deux groupes ont au moins 3 locuteurs : bilibili, facebook, rednote, x, youtube.
- Garde-fou : sondes entraînées dans ML-ITW diagnostic, aucun choix de modèle n'en dépend.

### Périmètre : toutes les plateformes

- 17050 extraits, 36 locuteurs anglais et 82 locuteurs autres langues en tout. Chaque sonde s'entraîne sur 2230 vrais et 841 faux.

tak, EER % (lignes : langue d'entraînement, colonnes : langue testée)

| Entraînée sur | Testée sur anglais | Testée sur autres langues |
|---|---|---|
| anglais | 11.5 [8.3 ; 15.5] (11.0–12.2) | 15.8 [11.4 ; 20.8] (16.0–16.4) |
| autres langues | 12.6 [8.3 ; 17.3] (12.5–16.0) | 16.6 [11.6 ; 22.8] (16.7–18.7) |

c8_mlp_temoin, EER % (lignes : langue d'entraînement, colonnes : langue testée)

| Entraînée sur | Testée sur anglais | Testée sur autres langues |
|---|---|---|
| anglais | 10.7 [7.5 ; 14.8] (10.7–11.9) | 15.1 [10.9 ; 20.2] (15.3–15.9) |
| autres langues | 13.1 [8.7 ; 17.3] (12.2–16.3) | 15.6 [10.6 ; 22.7] (16.1–17.5) |

Écarts de transfert (points) [IC 95 %]

| Représentation | Groupe testé | Écart | Écart entre tirages | Verdict |
|---|---|---|---|---|
| tak | anglais | +1.2 [-1.3 ; 4.1] | 3.5 | ne compte pas |
| c8_mlp_temoin | anglais | +2.4 [-0.9 ; 5.8] | 3.9 | ne compte pas |
| tak | autres langues | -0.8 [-5.6 ; 3.1] | 1.7 | ne compte pas |
| c8_mlp_temoin | autres langues | -0.5 [-5.8 ; 3.6] | 1.8 | ne compte pas |

Différence des écarts de transfert entre représentations (points) [IC 95 %], sans verdict

| Différence | Groupe testé | Valeur |
|---|---|---|
| c8_mlp_temoin − tak | anglais | +1.3 [-1.1 ; 2.5] |
| c8_mlp_temoin − tak | autres langues | +0.3 [-1.1 ; 1.6] |

### Périmètre : plateformes communes aux deux groupes

- 16244 extraits, 30 locuteurs anglais et 77 locuteurs autres langues en tout. Chaque sonde s'entraîne sur 2858 vrais et 448 faux.

tak, EER % (lignes : langue d'entraînement, colonnes : langue testée)

| Entraînée sur | Testée sur anglais | Testée sur autres langues |
|---|---|---|
| anglais | 13.7 [9.3 ; 19.1] (13.4–14.6) | 19.1 [14.1 ; 25.8] (18.2–22.0) |
| autres langues | 12.9 [8.0 ; 18.7] (13.4–15.2) | 16.8 [11.8 ; 23.1] (18.4–19.9) |

c8_mlp_temoin, EER % (lignes : langue d'entraînement, colonnes : langue testée)

| Entraînée sur | Testée sur anglais | Testée sur autres langues |
|---|---|---|
| anglais | 13.0 [8.9 ; 17.0] (12.6–14.5) | 19.0 [13.6 ; 25.6] (17.5–20.9) |
| autres langues | 12.5 [7.8 ; 18.4] (13.3–14.8) | 16.5 [11.3 ; 22.3] (18.1–19.6) |

Écarts de transfert (points) [IC 95 %]

| Représentation | Groupe testé | Écart | Écart entre tirages | Verdict |
|---|---|---|---|---|
| tak | anglais | -0.8 [-5.0 ; 4.1] | 2.7 | ne compte pas |
| c8_mlp_temoin | anglais | -0.5 [-5.3 ; 5.6] | 1.9 | ne compte pas |
| tak | autres langues | +2.3 [-1.9 ; 6.5] | 4.9 | ne compte pas |
| c8_mlp_temoin | autres langues | +2.5 [-1.5 ; 6.9] | 4.2 | ne compte pas |

Différence des écarts de transfert entre représentations (points) [IC 95 %], sans verdict

| Différence | Groupe testé | Valeur |
|---|---|---|
| c8_mlp_temoin − tak | anglais | +0.3 [-1.6 ; 2.7] |
| c8_mlp_temoin − tak | autres langues | +0.2 [-1.5 ; 1.6] |

### Rappel, EER des modèles eux-mêmes sur ML-ITW diagnostic (%)

| Modèle | ML-ITW | anglais | autres langues |
|---|---|---|---|
| depart | 42.6 [35.5 ; 49.8] | 42.7 [29.7 ; 56.9] | 41.5 [33.4 ; 50.6] |
| c8_mlp_temoin | 21.8 [17.0 ; 27.4] | 20.7 [15.9 ; 29.3] | 22.4 [16.4 ; 31.1] |

- Tableaux : `E19_langue/eer.csv`, `ecarts.csv`, `differences.csv`, `eer_modeles.csv` ; tirages : `tirages.parquet`.
