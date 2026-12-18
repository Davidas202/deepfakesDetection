## Étape 16, couches du modèle figé et fusion de couches, partie diagnostic d'ML-ITW

- Réseau Best_LA_model_for_DF.pth figé, sortie des couches l8, l10, l12 moyennée dans le temps.
  Têtes MLP de l8_scl025_mlp (étape 11), alpha 0,1, comité A = graines 0 à 4, comité B = graines 5 à 9.
- Fusion : logits centrés-réduits sur ML-ITW diagnostic, moyenne des couches ; avec c8_mlp_temoin, témoin 1/2 et couches 1/2.
- ML-ITW diagnostic : 17050 extraits, 110 locuteurs. IC 95 % par bootstrap sur les locuteurs
  (1000 tirages, graine 7030), mêmes tirages pour tous, différences appariées.
- **Règle retenue avant la partie finale : temoin** (comité A, EER diagnostic 21.8 %),
  écrite dans regle_fusion.json. Ce chiffre est optimiste, il a servi au choix ; la partie finale le juge.

| Modèle | ML-ITW | ML-ITW anglais | ML-ITW autres langues |
|---|---|---|---|
| l8 [A] | 26.0 [20.7 ; 31.7] | 24.8 [17.8 ; 32.5] | 25.5 [18.3 ; 33.7] |
| l10 [A] | 29.4 [23.7 ; 35.3] | 27.7 [21.0 ; 36.4] | 29.2 [21.6 ; 38.0] |
| l12 [A] | 34.3 [27.9 ; 40.5] | 35.5 [26.1 ; 45.0] | 33.1 [25.2 ; 41.8] |
| l8+l10 [A] | 27.3 [21.5 ; 32.8] | 24.8 [18.2 ; 33.6] | 27.1 [19.4 ; 35.8] |
| l8+l12 [A] | 29.4 [23.2 ; 35.1] | 29.2 [21.0 ; 37.9] | 28.2 [20.6 ; 36.8] |
| l8+l10+l12 [A] | 29.3 [23.1 ; 35.1] | 28.1 [20.4 ; 37.2] | 28.4 [20.8 ; 37.5] |
| temoin | 21.8 [17.0 ; 27.4] | 20.7 [15.9 ; 29.3] | 22.4 [16.4 ; 31.1] |
| temoin+l8 [A] | 23.1 [18.1 ; 28.5] | 21.8 [16.0 ; 29.9] | 23.2 [16.6 ; 31.7] |
| temoin+l10 [A] | 24.7 [19.5 ; 30.2] | 21.9 [15.8 ; 31.0] | 25.3 [18.2 ; 33.7] |
| temoin+l12 [A] | 26.5 [21.3 ; 32.3] | 25.6 [18.2 ; 34.4] | 26.0 [19.3 ; 34.5] |
| temoin+l8+l10 [A] | 23.6 [18.5 ; 29.0] | 21.2 [15.3 ; 30.3] | 24.0 [17.2 ; 32.5] |
| temoin+l8+l12 [A] | 24.4 [19.3 ; 30.0] | 22.7 [16.3 ; 31.6] | 24.1 [17.6 ; 32.9] |
| temoin+l8+l10+l12 [A] | 24.3 [19.2 ; 29.7] | 22.1 [16.0 ; 31.4] | 24.5 [17.7 ; 32.9] |
| l8 [B] | 26.4 [20.9 ; 32.0] | 24.2 [17.4 ; 31.9] | 26.2 [19.0 ; 34.1] |
| l10 [B] | 28.8 [23.0 ; 34.3] | 26.8 [20.7 ; 35.3] | 28.3 [20.9 ; 36.9] |
| l12 [B] | 34.0 [27.8 ; 40.7] | 36.1 [26.0 ; 44.7] | 33.2 [25.1 ; 41.9] |
| l8+l10 [B] | 27.1 [21.4 ; 32.6] | 24.3 [18.0 ; 32.4] | 27.2 [19.4 ; 35.5] |
| l8+l12 [B] | 29.7 [23.4 ; 35.4] | 28.8 [21.1 ; 37.2] | 28.9 [21.3 ; 37.6] |
| l8+l10+l12 [B] | 29.2 [22.9 ; 34.8] | 27.4 [20.3 ; 36.2] | 28.5 [20.8 ; 37.4] |
| temoin+l8 [B] | 23.2 [18.2 ; 28.6] | 21.5 [15.9 ; 29.6] | 23.4 [16.9 ; 31.7] |
| temoin+l10 [B] | 24.2 [19.1 ; 29.7] | 21.3 [15.8 ; 29.9] | 25.0 [17.9 ; 33.5] |
| temoin+l12 [B] | 26.7 [21.3 ; 32.4] | 25.7 [18.2 ; 34.1] | 26.2 [19.2 ; 34.9] |
| temoin+l8+l10 [B] | 23.4 [18.6 ; 28.8] | 20.9 [15.3 ; 29.7] | 24.0 [17.1 ; 32.2] |
| temoin+l8+l12 [B] | 24.6 [19.4 ; 30.0] | 22.6 [16.3 ; 31.2] | 24.3 [17.7 ; 33.1] |
| temoin+l8+l10+l12 [B] | 24.2 [19.2 ; 29.6] | 21.6 [15.9 ; 30.7] | 24.7 [17.7 ; 32.9] |

Différences appariées (points d'EER, négatif = EER plus bas)

| Différence | ML-ITW | ML-ITW anglais | ML-ITW autres langues |
|---|---|---|---|
| l10 [A] − l8 [A] | +3.4 [1.1 ; 6.3] | +2.9 [-0.9 ; 7.3] | +3.7 [1.2 ; 6.5] |
| l12 [A] − l8 [A] | +8.3 [4.7 ; 12.6] | +10.7 [2.9 ; 18.4] | +7.6 [4.4 ; 11.0] |
