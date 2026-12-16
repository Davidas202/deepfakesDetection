## Étape 16, couches du modèle figé et fusion de couches, partie diagnostic d'ML-ITW

- Réseau Best_LA_model_for_DF.pth figé, sortie des couches l8, l16, l20, l24 moyennée dans le temps.
  Têtes MLP de l8_scl025_mlp (étape 11), alpha 0,1, comité A = graines 0 à 4, comité B = graines 5 à 9.
- Fusion : logits centrés-réduits sur ML-ITW diagnostic, moyenne des couches ; avec c8_mlp_temoin, témoin 1/2 et couches 1/2.
- ML-ITW diagnostic : 17050 extraits, 110 locuteurs. IC 95 % par bootstrap sur les locuteurs
  (1000 tirages, graine 7030), mêmes tirages pour tous, différences appariées.
- **Règle retenue avant la partie finale : temoin** (comité A, EER diagnostic 21.8 %),
  écrite dans regle_fusion.json. Ce chiffre est optimiste, il a servi au choix ; la partie finale le juge.

| Modèle | ML-ITW | ML-ITW anglais | ML-ITW autres langues |
|---|---|---|---|
| l8 [A] | 26.0 [20.7 ; 31.7] | 24.7 [17.8 ; 32.6] | 25.5 [18.3 ; 33.7] |
| l16 [A] | 31.6 [25.1 ; 38.2] | 33.6 [23.2 ; 42.4] | 31.0 [23.7 ; 38.6] |
| l20 [A] | 28.7 [22.9 ; 34.9] | 26.1 [19.2 ; 34.8] | 29.1 [21.2 ; 37.6] |
| l24 [A] | 32.0 [26.0 ; 38.1] | 32.2 [24.7 ; 40.5] | 30.5 [22.6 ; 38.8] |
| temoin | 21.8 [17.0 ; 27.4] | 20.7 [15.9 ; 29.3] | 22.4 [16.4 ; 31.1] |
| temoin+l8 [A] | 23.1 [18.1 ; 28.5] | 21.9 [16.0 ; 29.9] | 23.2 [16.6 ; 31.7] |
| temoin+l16 [A] | 25.2 [20.0 ; 31.2] | 24.1 [16.5 ; 32.3] | 25.6 [18.5 ; 33.7] |
| temoin+l20 [A] | 23.3 [18.1 ; 28.9] | 20.6 [14.2 ; 29.0] | 24.5 [17.8 ; 32.9] |
| temoin+l24 [A] | 24.3 [19.3 ; 29.9] | 21.9 [15.9 ; 29.9] | 24.4 [17.9 ; 32.8] |
| l8 [B] | 26.4 [20.9 ; 32.0] | 24.2 [17.4 ; 31.9] | 26.2 [19.0 ; 34.1] |
| l16 [B] | 32.4 [25.6 ; 39.0] | 34.3 [23.3 ; 42.9] | 31.6 [24.2 ; 39.6] |
| l20 [B] | 28.8 [23.1 ; 35.0] | 26.6 [19.3 ; 35.0] | 29.5 [21.6 ; 37.8] |
| l24 [B] | 32.1 [25.8 ; 38.3] | 31.7 [24.2 ; 39.8] | 30.5 [22.4 ; 38.9] |
| temoin+l8 [B] | 23.2 [18.3 ; 28.6] | 21.5 [15.9 ; 29.5] | 23.4 [16.9 ; 31.7] |
| temoin+l16 [B] | 25.7 [20.1 ; 31.5] | 23.5 [16.3 ; 32.2] | 25.8 [19.0 ; 34.3] |
| temoin+l20 [B] | 23.7 [18.3 ; 29.4] | 19.9 [14.0 ; 28.5] | 24.8 [18.0 ; 33.3] |
| temoin+l24 [B] | 24.7 [19.4 ; 30.2] | 21.9 [15.6 ; 29.6] | 24.8 [18.2 ; 33.2] |

Différences appariées (points d'EER, négatif = EER plus bas)

| Différence | ML-ITW | ML-ITW anglais | ML-ITW autres langues |
|---|---|---|---|
| l16 [A] − l8 [A] | +5.6 [2.1 ; 10.0] | +8.8 [0.4 ; 17.1] | +5.4 [2.0 ; 8.5] |
| l20 [A] − l8 [A] | +2.7 [0.5 ; 5.3] | +1.4 [-1.7 ; 5.5] | +3.6 [0.7 ; 6.9] |
| l24 [A] − l8 [A] | +6.0 [2.7 ; 9.1] | +7.5 [2.8 ; 11.6] | +5.0 [1.2 ; 9.2] |
