## Étape 26, partie finale d'ML-ITW et ML-ITW complet

- IC 95 % par bootstrap sur les locuteurs (1000 tirages demandés, graine 7030), les mêmes tirages pour tous les modèles d'un tableau, donc les différences sont appariées.
- Entrée identique à eval_eer.py (pas de RawBoost, répétition jusqu'à 64 600 échantillons).
- c8_mlp_comite : scores diagnostic en probabilités, passés en logits pour le complet. Sur la partie finale, noté par le modèle de départ de l'étape 14 (réseau de coupe8_C2 et tête comité), qui redonne ses probabilités à l'écart du GPU près.

### EER (%), ML-ITW partie finale

- Extraits : ML-ITW 7479 extraits (4881 vrais) / 70 locuteurs, ML-ITW anglais 3004 extraits (2539 vrais) / 25 locuteurs, ML-ITW autres langues 4475 extraits (2342 vrais) / 51 locuteurs.

| Modèle | ML-ITW | ML-ITW anglais | ML-ITW autres langues |
|---|---|---|---|
| c8_mlp_temoin | 28.9 [22.1 ; 37.8] | 27.8 [15.9 ; 39.5] | 29.3 [21.8 ; 39.1] |
| c8_mlp_f5c2x10 | 22.7 [17.4 ; 29.3] | 27.3 [14.4 ; 39.4] | 22.5 [16.6 ; 29.2] |
| c8_mlp_comite | 30.0 [23.9 ; 38.0] | 27.3 [16.6 ; 37.1] | 31.3 [24.6 ; 40.6] |
| coupe8_C2 | 31.1 [25.0 ; 38.4] | 30.6 [20.2 ; 40.6] | 30.2 [24.0 ; 38.5] |
| T | 46.9 [39.5 ; 53.7] | 44.8 [33.5 ; 54.3] | 48.3 [39.6 ; 56.5] |
| C1 | 39.2 [33.0 ; 46.9] | 35.0 [25.6 ; 45.0] | 45.6 [36.5 ; 55.6] |

### Différences appariées, ML-ITW partie finale (points d'EER, négatif = le premier modèle fait mieux)

| Différence | ML-ITW | ML-ITW anglais | ML-ITW autres langues |
|---|---|---|---|
| c8_mlp_f5c2x10 − c8_mlp_temoin | -6.2 [-12.2 ; -0.6] | -0.5 [-9.2 ; 7.6] | -6.8 [-15.2 ; -0.5] |
| c8_mlp_temoin − c8_mlp_comite | -1.1 [-3.2 ; 1.3] | +0.5 [-3.5 ; 6.6] | -1.9 [-4.8 ; 0.3] |
| c8_mlp_comite − coupe8_C2 | -1.0 [-3.1 ; 1.5] | -3.3 [-6.9 ; -0.3] | +1.1 [-1.3 ; 4.2] |
| coupe8_C2 − C1 | -8.2 [-14.9 ; -1.0] | -4.4 [-18.3 ; 7.0] | -15.4 [-22.0 ; -9.0] |
| c8_mlp_temoin − C1 | -10.3 [-17.3 ; -2.7] | -7.2 [-20.8 ; 4.7] | -16.3 [-22.7 ; -9.8] |
| c8_mlp_temoin − T | -18.0 [-29.5 ; -3.7] | -17.0 [-35.6 ; 1.3] | -18.9 [-31.7 ; -5.1] |
| C1 − T | -7.6 [-15.8 ; 2.5] | -9.8 [-19.3 ; 2.0] | -2.7 [-12.8 ; 10.0] |

### EER (%), ML-ITW complet (diagnostic + finale)

- Extraits : ML-ITW 24529 extraits (18168 vrais) / 180 locuteurs, ML-ITW anglais 8529 extraits (6931 vrais) / 61 locuteurs, ML-ITW autres langues 16000 extraits (11237 vrais) / 133 locuteurs.

| Modèle | ML-ITW | ML-ITW anglais | ML-ITW autres langues |
|---|---|---|---|
| c8_mlp_temoin | 25.4 [21.1 ; 30.0] | 23.4 [18.1 ; 30.5] | 26.3 [20.5 ; 32.9] |
| c8_mlp_f5c2x10 | 22.2 [18.4 ; 26.5] | 22.5 [16.5 ; 30.2] | 21.9 [16.6 ; 27.9] |
| c8_mlp_comite | 27.4 [23.2 ; 32.0] | 24.5 [19.3 ; 31.9] | 28.7 [22.8 ; 34.7] |
| coupe8_C2 | 28.3 [24.4 ; 32.6] | 29.0 [23.5 ; 34.2] | 28.1 [22.9 ; 34.1] |
| T | 45.1 [40.3 ; 49.7] | 44.8 [35.9 ; 54.0] | 46.1 [40.7 ; 52.1] |
| C1 | 38.2 [32.6 ; 43.4] | 36.9 [27.3 ; 47.7] | 38.5 [31.9 ; 45.3] |

### Différences appariées, ML-ITW complet (diagnostic + finale) (points d'EER, négatif = le premier modèle fait mieux)

| Différence | ML-ITW | ML-ITW anglais | ML-ITW autres langues |
|---|---|---|---|
| c8_mlp_f5c2x10 − c8_mlp_temoin | -3.2 [-6.0 ; -0.4] | -0.8 [-5.7 ; 4.3] | -4.3 [-7.8 ; -1.1] |
| c8_mlp_temoin − c8_mlp_comite | -2.0 [-3.2 ; -0.9] | -1.2 [-3.4 ; 0.9] | -2.5 [-4.0 ; -0.9] |
| c8_mlp_comite − coupe8_C2 | -1.0 [-2.8 ; 0.8] | -4.5 [-7.5 ; -0.1] | +0.7 [-1.3 ; 2.3] |
| coupe8_C2 − C1 | -9.9 [-14.5 ; -5.2] | -7.9 [-18.5 ; 1.7] | -10.5 [-14.7 ; -5.7] |
| c8_mlp_temoin − C1 | -12.8 [-17.7 ; -8.2] | -13.6 [-24.6 ; -3.6] | -12.3 [-16.8 ; -8.0] |
| c8_mlp_temoin − T | -19.8 [-25.8 ; -13.7] | -21.5 [-32.4 ; -11.2] | -19.8 [-26.9 ; -13.0] |
| C1 − T | -6.9 [-12.1 ; -2.1] | -7.9 [-16.4 ; -1.8] | -7.5 [-13.7 ; -1.7] |

