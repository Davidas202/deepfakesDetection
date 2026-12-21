## Étape 16, couches du modèle figé et fusion de couches, partie diagnostic d'ML-ITW

- Réseau Best_LA_model_for_DF.pth figé, sortie des couches l8, l14, l18, l22 moyennée dans le temps.
  Têtes MLP de l8_scl025_mlp (étape 11), alpha 0,1, comité A = graines 0 à 4, comité B = graines 5 à 9.
- Fusion : logits centrés-réduits sur ML-ITW diagnostic, moyenne des couches ; avec c8_mlp_temoin, témoin 1/2 et couches 1/2.
- ML-ITW diagnostic : 17050 extraits, 110 locuteurs. IC 95 % par bootstrap sur les locuteurs
  (1000 tirages, graine 7030), mêmes tirages pour tous, différences appariées.
- **Règle retenue avant la partie finale : temoin** (comité A, EER diagnostic 21.8 %),
  écrite dans regle_fusion.json. Ce chiffre est optimiste, il a servi au choix ; la partie finale le juge.

| Modèle | ML-ITW | ML-ITW anglais | ML-ITW autres langues |
|---|---|---|---|
| l8 [A] | 26.0 [20.7 ; 31.7] | 24.7 [17.8 ; 32.6] | 25.5 [18.3 ; 33.7] |
| l14 [A] | 32.6 [26.3 ; 38.6] | 31.5 [23.4 ; 39.6] | 32.5 [24.8 ; 41.0] |
| l18 [A] | 32.7 [26.4 ; 39.4] | 32.3 [25.1 ; 39.8] | 32.2 [24.0 ; 41.0] |
| l22 [A] | 28.1 [22.4 ; 34.0] | 26.2 [19.2 ; 34.8] | 28.2 [20.9 ; 36.1] |
| temoin | 21.8 [17.0 ; 27.4] | 20.7 [15.9 ; 29.3] | 22.4 [16.4 ; 31.1] |
| temoin+l8 [A] | 23.1 [18.1 ; 28.5] | 21.9 [16.0 ; 29.9] | 23.2 [16.6 ; 31.7] |
| temoin+l14 [A] | 25.7 [20.3 ; 31.3] | 22.7 [15.9 ; 30.1] | 26.2 [19.2 ; 34.5] |
| temoin+l18 [A] | 26.2 [20.7 ; 31.9] | 23.3 [17.2 ; 30.7] | 26.9 [19.7 ; 35.4] |
| temoin+l22 [A] | 22.7 [17.8 ; 28.1] | 20.0 [13.9 ; 28.8] | 23.4 [17.5 ; 31.6] |
| l8 [B] | 26.4 [20.9 ; 32.0] | 24.2 [17.4 ; 31.9] | 26.2 [19.0 ; 34.1] |
| l14 [B] | 33.4 [27.2 ; 39.5] | 33.3 [24.5 ; 41.0] | 33.2 [25.1 ; 41.4] |
| l18 [B] | 33.7 [27.1 ; 40.4] | 33.1 [25.3 ; 41.3] | 33.1 [24.7 ; 42.4] |
| l22 [B] | 28.4 [22.5 ; 34.0] | 26.7 [19.4 ; 35.3] | 28.4 [21.1 ; 36.2] |
| temoin+l8 [B] | 23.2 [18.3 ; 28.6] | 21.5 [15.9 ; 29.5] | 23.4 [16.9 ; 31.7] |
| temoin+l14 [B] | 26.1 [20.8 ; 31.9] | 23.3 [17.0 ; 30.9] | 26.6 [19.5 ; 35.0] |
| temoin+l18 [B] | 26.9 [21.1 ; 32.7] | 23.8 [17.8 ; 31.0] | 27.3 [19.8 ; 36.1] |
| temoin+l22 [B] | 22.9 [17.8 ; 28.3] | 20.3 [13.7 ; 28.6] | 23.8 [17.6 ; 31.8] |

Différences appariées (points d'EER, négatif = EER plus bas)

| Différence | ML-ITW | ML-ITW anglais | ML-ITW autres langues |
|---|---|---|---|
| l14 [A] − l8 [A] | +6.6 [3.1 ; 10.7] | +6.8 [-0.2 ; 13.9] | +7.0 [3.4 ; 10.7] |
| l18 [A] − l8 [A] | +6.7 [3.6 ; 10.6] | +7.6 [2.6 ; 13.0] | +6.7 [3.0 ; 10.9] |
| l22 [A] − l8 [A] | +2.1 [-0.6 ; 4.8] | +1.4 [-1.7 ; 4.8] | +2.7 [-0.8 ; 6.2] |
