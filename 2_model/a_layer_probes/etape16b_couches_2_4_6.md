## Étape 16, couches du modèle figé et fusion de couches, partie diagnostic d'ML-ITW

- Réseau Best_LA_model_for_DF.pth figé, sortie des couches l2, l4, l6, l8 moyennée dans le temps.
  Têtes MLP de l8_scl025_mlp (étape 11), alpha 0,1, comité A = graines 0 à 4, comité B = graines 5 à 9.
- Fusion : logits centrés-réduits sur ML-ITW diagnostic, moyenne des couches ; avec c8_mlp_temoin, témoin 1/2 et couches 1/2.
- ML-ITW diagnostic : 17050 extraits, 110 locuteurs. IC 95 % par bootstrap sur les locuteurs
  (1000 tirages, graine 7030), mêmes tirages pour tous, différences appariées.
- **Règle retenue avant la partie finale : temoin** (comité A, EER diagnostic 21.8 %),
  écrite dans regle_fusion.json. Ce chiffre est optimiste, il a servi au choix ; la partie finale le juge.

| Modèle | ML-ITW | ML-ITW anglais | ML-ITW autres langues |
|---|---|---|---|
| l2 [A] | 44.6 [36.6 ; 52.3] | 46.0 [33.6 ; 59.3] | 42.4 [33.6 ; 52.0] |
| l4 [A] | 32.0 [24.9 ; 39.7] | 35.6 [24.1 ; 48.9] | 29.0 [22.0 ; 38.7] |
| l6 [A] | 29.4 [23.3 ; 35.5] | 29.4 [21.8 ; 35.5] | 28.7 [21.4 ; 37.8] |
| l8 [A] | 26.0 [20.7 ; 31.7] | 24.8 [17.8 ; 32.5] | 25.5 [18.3 ; 33.7] |
| temoin | 21.8 [17.0 ; 27.4] | 20.7 [15.9 ; 29.3] | 22.4 [16.4 ; 31.1] |
| temoin+l2 [A] | 30.7 [24.4 ; 37.9] | 31.3 [21.7 ; 41.4] | 29.3 [21.3 ; 39.8] |
| temoin+l4 [A] | 24.7 [18.9 ; 31.2] | 26.1 [17.3 ; 38.0] | 23.7 [17.5 ; 32.9] |
| temoin+l6 [A] | 24.8 [19.6 ; 30.3] | 22.8 [17.8 ; 28.7] | 24.6 [18.1 ; 33.6] |
| temoin+l8 [A] | 23.1 [18.1 ; 28.5] | 21.8 [16.0 ; 29.9] | 23.2 [16.6 ; 31.7] |
| l2 [B] | 44.8 [36.8 ; 52.5] | 46.5 [34.2 ; 59.4] | 43.2 [33.9 ; 52.7] |
| l4 [B] | 31.9 [25.0 ; 39.8] | 36.9 [24.3 ; 49.1] | 29.2 [22.3 ; 38.7] |
| l6 [B] | 29.1 [23.2 ; 35.3] | 28.5 [20.8 ; 35.2] | 28.3 [21.1 ; 37.6] |
| l8 [B] | 26.4 [20.9 ; 32.0] | 24.2 [17.4 ; 31.9] | 26.2 [19.0 ; 34.1] |
| temoin+l2 [B] | 30.5 [24.2 ; 37.8] | 31.5 [22.2 ; 41.6] | 29.4 [21.3 ; 39.4] |
| temoin+l4 [B] | 24.4 [18.8 ; 30.9] | 26.2 [17.6 ; 37.7] | 23.4 [17.3 ; 32.4] |
| temoin+l6 [B] | 24.5 [19.3 ; 30.0] | 22.5 [17.2 ; 28.6] | 24.5 [18.0 ; 33.4] |
| temoin+l8 [B] | 23.2 [18.2 ; 28.6] | 21.5 [15.9 ; 29.6] | 23.4 [16.9 ; 31.7] |

Différences appariées (points d'EER, négatif = EER plus bas)

| Différence | ML-ITW | ML-ITW anglais | ML-ITW autres langues |
|---|---|---|---|
| l2 [A] − l8 [A] | +18.6 [12.1 ; 25.4] | +21.2 [10.5 ; 32.2] | +16.9 [9.4 ; 25.6] |
| l4 [A] − l8 [A] | +6.0 [1.2 ; 10.4] | +10.8 [1.0 ; 20.4] | +3.5 [-0.2 ; 8.4] |
| l6 [A] − l8 [A] | +3.4 [-0.3 ; 7.2] | +4.6 [-4.0 ; 10.4] | +3.2 [0.1 ; 7.1] |
