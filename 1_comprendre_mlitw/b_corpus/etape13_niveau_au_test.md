## Étape 13, partie A : niveau sonore ramené à -23 dBFS au scoring

- Extraits : ML-ITW 13287 vrais et 3763 faux / 110 locuteurs, ML-ITW anglais 4392 vrais et 1133 faux / 36 locuteurs, ML-ITW autres langues 8895 vrais et 2630 faux / 82 locuteurs, In-the-Wild 6282 vrais et 3718 faux / 54 locuteurs, ASVspoof eval 516 vrais et 4484 faux / 67 locuteurs, SpoofCeleb eval 500 vrais et 4500 faux / 40 locuteurs. ML-ITW : partie diagnostic seulement.
- Entrée de eval_eer.py (pas de RawBoost, répétition jusqu'à 64 600 échantillons). « -23 dBFS » : chaque
  extrait, vrai ou faux, ramené à ce niveau RMS par degrade_itw.niveau_rms (condition « niveau » de l'étape 5 ; RMS
  sur tout l'extrait, puis division par le pic s'il dépasse 1), sur l'audio décodé à 16 kHz, avant la coupe.
- Modèles : depart = Best_LA_model_for_DF.pth sans fine-tuning, C1 = run C1 de l'étape 7, coupe8_C2 = modèle coupé
  après la couche 8 de l'étape 9 (retenu.pth). Aucun réentraînement.
- Comité de MLP de l'étape 12 (c8_mlp_comite) : les 5 têtes l8_scl025_mlp_s* de head_ablation.py capacity (une couche
  cachée, ensemble scl025) sur la couche 8, moyennée dans le temps, du réseau de coupe8_C2 figé (etape9/evaluation/
  E11_tete/tetes_capacite.joblib). Sans normalisation : plongements de l'étape 9 relus ; à -23 dBFS : extraits
  de nouveau par l'export au format de Tak de coupe8_C2, audio normalisé. c8_mlp_comite = moyenne des probabilités de c8_l8_scl025_mlp_s0, c8_l8_scl025_mlp_s1, c8_l8_scl025_mlp_s2, c8_l8_scl025_mlp_s3, c8_l8_scl025_mlp_s4, comme etape12_synthese.py
  committee. Ligne principale fixée avant les résultats ; les graines sont rapportées à part.
- IC 95 % par bootstrap sur les locuteurs (1000 tirages demandés, graine 7030), les mêmes tirages
  pour toutes les lignes et les deux entrées d'un groupe : les différences sont appariées. Tirages valides : ML-ITW 1000, ML-ITW anglais 1000, ML-ITW autres langues 1000, In-the-Wild 1000, ASVspoof eval 1000, SpoofCeleb eval 1000.

### EER (%)

| Modèle | Entrée | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|---|
| depart | telle quelle | 42.6 [35.5 ; 49.8] | 42.7 [29.7 ; 56.9] | 41.5 [33.4 ; 50.6] | 13.5 [10.2 ; 17.1] | 0.1 [0.0 ; 0.6] | 32.9 [30.6 ; 35.9] |
| depart | -23 dBFS | 38.5 [31.8 ; 45.2] | 42.0 [29.1 ; 55.9] | 36.1 [28.9 ; 44.1] | 10.0 [7.3 ; 12.7] | 0.2 [0.0 ; 0.6] | 25.5 [23.1 ; 28.4] |
| C1 | telle quelle | 35.1 [27.8 ; 43.3] | 38.6 [24.3 ; 54.3] | 31.5 [23.9 ; 39.8] | 6.0 [3.9 ; 8.8] | 0.7 [0.4 ; 1.2] | 1.6 [1.2 ; 2.2] |
| C1 | -23 dBFS | 39.1 [31.1 ; 46.9] | 41.5 [25.3 ; 57.5] | 36.8 [28.9 ; 45.4] | 5.0 [2.9 ; 7.4] | 1.3 [0.6 ; 1.6] | 1.8 [1.3 ; 3.1] |
| coupe8_C2 | telle quelle | 26.1 [20.9 ; 31.5] | 28.0 [21.6 ; 34.7] | 25.4 [19.0 ; 33.6] | 6.9 [4.6 ; 9.3] | 1.0 [0.4 ; 1.9] | 1.0 [0.7 ; 1.6] |
| coupe8_C2 | -23 dBFS | 28.1 [22.6 ; 33.8] | 29.4 [23.6 ; 35.1] | 27.5 [20.1 ; 35.9] | 5.9 [3.9 ; 8.5] | 1.3 [0.8 ; 2.3] | 1.8 [1.1 ; 2.6] |
| c8_mlp_comite | telle quelle | 24.2 [19.1 ; 29.8] | 23.1 [17.2 ; 33.1] | 23.9 [17.7 ; 32.3] | 4.8 [2.8 ; 7.1] | 0.3 [0.0 ; 0.8] | 1.2 [0.8 ; 1.8] |
| c8_mlp_comite | -23 dBFS | 26.9 [21.1 ; 33.2] | 26.0 [18.9 ; 33.9] | 26.9 [19.6 ; 36.2] | 4.3 [2.2 ; 6.8] | 0.9 [0.1 ; 1.6] | 2.0 [1.2 ; 2.6] |

### Différence appariée « -23 dBFS − telle quelle » (points d'EER, négatif = la normalisation fait mieux)

| Modèle | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| depart | -4.1 [-7.3 ; -1.6] | -0.7 [-4.2 ; 1.7] | -5.3 [-8.9 ; -2.9] | -3.5 [-5.6 ; -1.5] | +0.0 [-0.1 ; 0.1] | -7.4 [-9.9 ; -5.3] |
| C1 | +4.0 [1.5 ; 6.3] | +2.9 [-0.5 ; 6.4] | +5.3 [2.5 ; 8.1] | -1.0 [-2.0 ; -0.4] | +0.5 [-0.0 ; 0.8] | +0.2 [-0.3 ; 1.4] |
| coupe8_C2 | +2.0 [0.2 ; 4.2] | +1.4 [-1.7 ; 5.6] | +2.1 [0.0 ; 4.8] | -1.0 [-1.8 ; 0.2] | +0.4 [-0.0 ; 0.8] | +0.8 [0.2 ; 1.4] |
| c8_mlp_comite | +2.8 [0.2 ; 6.2] | +2.9 [-2.2 ; 7.0] | +3.0 [0.3 ; 6.5] | -0.5 [-1.4 ; 0.1] | +0.6 [0.0 ; 1.0] | +0.8 [0.0 ; 1.2] |

### Comité de MLP, graine par graine : EER (%)

| Modèle | Entrée | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|---|
| c8_l8_scl025_mlp_s0 | telle quelle | 24.2 [19.2 ; 29.7] | 22.9 [17.0 ; 32.1] | 24.0 [17.7 ; 32.4] | 4.8 [2.8 ; 7.1] | 0.5 [0.0 ; 0.8] | 1.4 [0.9 ; 2.1] |
| c8_l8_scl025_mlp_s0 | -23 dBFS | 26.8 [20.9 ; 33.0] | 26.0 [18.8 ; 33.4] | 26.6 [19.3 ; 36.1] | 4.2 [2.1 ; 6.8] | 0.5 [0.1 ; 1.6] | 2.2 [1.4 ; 2.7] |
| c8_l8_scl025_mlp_s1 | telle quelle | 23.7 [18.8 ; 29.3] | 21.9 [15.9 ; 31.6] | 24.0 [17.9 ; 32.2] | 4.8 [2.9 ; 7.1] | 0.8 [0.0 ; 1.2] | 1.2 [0.9 ; 1.6] |
| c8_l8_scl025_mlp_s1 | -23 dBFS | 26.3 [20.7 ; 32.6] | 24.8 [17.6 ; 32.3] | 26.9 [19.6 ; 36.1] | 4.1 [2.3 ; 6.6] | 0.9 [0.2 ; 2.6] | 2.0 [1.2 ; 2.5] |
| c8_l8_scl025_mlp_s2 | telle quelle | 24.0 [19.0 ; 29.7] | 23.6 [17.4 ; 33.4] | 23.9 [17.8 ; 32.4] | 4.9 [3.0 ; 7.1] | 0.5 [0.0 ; 0.7] | 1.2 [0.8 ; 1.6] |
| c8_l8_scl025_mlp_s2 | -23 dBFS | 26.9 [21.0 ; 33.2] | 26.6 [19.1 ; 34.2] | 26.7 [19.5 ; 35.9] | 4.3 [2.3 ; 6.8] | 0.9 [0.1 ; 1.5] | 1.8 [1.0 ; 2.3] |
| c8_l8_scl025_mlp_s3 | telle quelle | 24.3 [19.2 ; 30.1] | 23.6 [17.5 ; 32.7] | 24.2 [17.8 ; 32.9] | 4.9 [3.0 ; 7.0] | 0.4 [0.0 ; 0.6] | 1.2 [0.9 ; 2.0] |
| c8_l8_scl025_mlp_s3 | -23 dBFS | 26.7 [20.7 ; 32.7] | 25.7 [18.9 ; 32.8] | 26.4 [19.4 ; 36.0] | 4.3 [2.3 ; 6.7] | 0.8 [0.1 ; 1.4] | 1.8 [1.2 ; 2.4] |
| c8_l8_scl025_mlp_s4 | telle quelle | 25.0 [19.9 ; 30.7] | 24.8 [18.6 ; 34.5] | 24.5 [18.3 ; 33.0] | 5.0 [3.0 ; 7.5] | 0.3 [0.0 ; 0.9] | 1.4 [0.9 ; 1.8] |
| c8_l8_scl025_mlp_s4 | -23 dBFS | 28.1 [22.3 ; 34.4] | 27.5 [20.4 ; 36.0] | 27.9 [20.5 ; 37.3] | 4.5 [2.3 ; 7.1] | 1.0 [0.2 ; 1.5] | 1.8 [1.2 ; 2.6] |

### Comité de MLP, graine par graine : différence appariée « -23 dBFS − telle quelle » (points)

| Modèle | ML-ITW | ML-ITW anglais | ML-ITW autres langues | In-the-Wild | ASVspoof eval | SpoofCeleb eval |
|---|---|---|---|---|---|---|
| c8_l8_scl025_mlp_s0 | +2.6 [0.1 ; 5.6] | +3.0 [-2.1 ; 6.9] | +2.7 [0.3 ; 6.1] | -0.6 [-1.3 ; 0.1] | +0.0 [-0.0 ; 1.0] | +0.8 [0.1 ; 1.2] |
| c8_l8_scl025_mlp_s1 | +2.6 [0.1 ; 5.6] | +2.9 [-2.2 ; 6.7] | +2.9 [0.1 ; 6.1] | -0.7 [-1.3 ; -0.0] | +0.1 [-0.0 ; 1.7] | +0.8 [0.1 ; 1.2] |
| c8_l8_scl025_mlp_s2 | +2.9 [0.4 ; 6.0] | +3.0 [-2.2 ; 6.9] | +2.8 [0.3 ; 6.3] | -0.6 [-1.3 ; 0.1] | +0.4 [-0.0 ; 0.9] | +0.6 [0.0 ; 1.0] |
| c8_l8_scl025_mlp_s3 | +2.4 [0.1 ; 5.2] | +2.1 [-2.3 ; 5.7] | +2.2 [0.1 ; 5.8] | -0.6 [-1.5 ; 0.2] | +0.4 [0.0 ; 0.9] | +0.6 [-0.1 ; 1.2] |
| c8_l8_scl025_mlp_s4 | +3.1 [0.5 ; 6.2] | +2.7 [-1.8 ; 7.2] | +3.4 [0.5 ; 6.7] | -0.5 [-1.5 ; 0.1] | +0.6 [-0.0 ; 0.9] | +0.4 [-0.1 ; 1.2] |
