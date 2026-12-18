## Étape 7, fine-tunings de validation — ML-ITW partie finale

- Extraits : ML-ITW 7479 extraits / 70 locuteurs, ML-ITW anglais 3004 extraits / 25 locuteurs, ML-ITW autres langues 4475 extraits / 51 locuteurs. ML-ITW : partie finale.
- Entrée identique à eval_eer.py (pas de RawBoost, répétition jusqu'à 64 600 échantillons). Checkpoint de chaque
  run : le quart au plus bas EER sur la liste de choix (ASVspoof dev et SpoofCeleb dev). GPU : Tesla T4.
- IC 95 % par bootstrap sur les locuteurs (1000 tirages), les mêmes tirages pour tous les modèles :
  les gains et les différences sont appariés. « depart » = Best_LA_model_for_DF.pth sans fine-tuning.

### EER (%)

| Modèle | ML-ITW | ML-ITW anglais | ML-ITW autres langues |
|---|---|---|---|
| T | 46.9 [39.5 ; 53.7] | 44.8 [33.5 ; 54.3] | 48.3 [39.6 ; 56.5] |
| C1 | 39.2 [33.0 ; 46.9] | 35.0 [25.6 ; 45.0] | 45.6 [36.5 ; 55.6] |

### Gain d'EER sur T (points, positif = mieux que T)

| Run | ML-ITW | ML-ITW anglais | ML-ITW autres langues |
|---|---|---|---|
| C1 | +7.6 [-2.5 ; 15.8] | +9.8 [-2.0 ; 19.3] | +2.7 [-10.0 ; 12.8] |

### Part du gain de C2 atteinte (%)

| Run | Groupe | Part [IC] | Tirages où le gain de C2 est positif |
|---|---|---|---|
| — | — | — | — |

### Comparaisons prévues (différence d'EER en points, négatif = le run fait mieux)

| Différence | Ce qui change | Groupe | Points [IC] |
|---|---|---|---|
| — | — | — | — |

### Au seuil d'EER de chaque modèle sur ASVspoof eval

| Modèle | Groupe | Seuil | Vrais rejetés % | Faux acceptés % |
|---|---|---|---|---|


### Choix du checkpoint (EER % sur la liste de choix, par quart)

| Run | Quart | Mise à jour | Tout | ASVspoof dev | SpoofCeleb dev | Retenu |
|---|---|---|---|---|---|---|
| T | 1 | 1594 | 23.09 | 0.00 | 33.29 | oui |
| T | 2 | 3188 | 26.42 | 0.00 | 35.80 |  |
| T | 3 | 4782 | 28.11 | 0.00 | 36.09 |  |
| T | 4 | 6376 | 29.46 | 0.00 | 40.64 |  |
| C1 | 1 | 1594 | 2.68 | 0.00 | 4.40 |  |
| C1 | 2 | 3188 | 1.84 | 0.06 | 2.71 |  |
| C1 | 3 | 4782 | 1.06 | 0.03 | 1.63 |  |
| C1 | 4 | 6376 | 1.02 | 0.06 | 1.28 | oui |

### Prédictions de l'étape 6 et résultats

| Run | Groupe | Prédiction | Gain mesuré sur T (points) |
|---|---|---|---|
| — | — | — | — |

- Figures : `E7_finetuning/evaluation_finale/courbe_dose.png`, `E7_finetuning/evaluation_finale/courbes_perte.png`.
