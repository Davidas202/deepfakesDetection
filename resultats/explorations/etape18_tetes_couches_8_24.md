## Étape 16, couches du modèle figé et fusion de couches, partie diagnostic d'ML-ITW

- Réseau Best_LA_model_for_DF.pth figé, sortie des couches l8, l24 moyennée dans le temps.
  Têtes MLP de l8_scl025_mlp (étape 11), alpha 0,1, comité A = graines 0 à 4, comité B = graines 5 à 9.
- Fusion : logits centrés-réduits sur ML-ITW diagnostic, moyenne des couches ; avec c8_mlp_temoin, témoin 1/2 et couches 1/2.
- ML-ITW diagnostic : 17050 extraits, 110 locuteurs. IC 95 % par bootstrap sur les locuteurs
  (1000 tirages, graine 7030), mêmes tirages pour tous, différences appariées.
- **Règle retenue avant la partie finale : temoin** (comité A, EER diagnostic 21.8 %),
  écrite dans regle_fusion.json. Ce chiffre est optimiste, il a servi au choix ; la partie finale le juge.

| Modèle | ML-ITW | ML-ITW anglais | ML-ITW autres langues |
|---|---|---|---|
| l8 [A] | 24.3 [19.2 ; 30.5] | 22.3 [15.5 ; 31.9] | 25.1 [18.6 ; 33.7] |
| l24 [A] | 28.1 [22.0 ; 33.7] | 28.9 [19.8 ; 38.0] | 27.0 [19.7 ; 35.0] |
| temoin | 21.8 [17.0 ; 27.4] | 20.7 [15.9 ; 29.3] | 22.4 [16.4 ; 31.1] |
| temoin+l8 [A] | 22.6 [17.9 ; 28.8] | 20.9 [14.7 ; 30.2] | 23.5 [17.3 ; 32.4] |
| temoin+l24 [A] | 23.5 [18.6 ; 29.0] | 22.1 [15.6 ; 30.1] | 23.6 [17.4 ; 32.2] |
| l8 [B] | 29.1 [23.3 ; 35.1] | 28.2 [19.4 ; 36.7] | 28.7 [20.5 ; 37.3] |
| l24 [B] | 27.5 [21.8 ; 33.1] | 27.2 [18.8 ; 36.6] | 26.8 [19.7 ; 34.7] |
| temoin+l8 [B] | 24.5 [19.5 ; 30.4] | 23.2 [16.7 ; 31.6] | 24.8 [18.1 ; 33.6] |
| temoin+l24 [B] | 23.2 [18.4 ; 28.8] | 21.5 [15.2 ; 29.5] | 23.7 [17.3 ; 32.1] |

Différences appariées (points d'EER, négatif = EER plus bas)

| Différence | ML-ITW | ML-ITW anglais | ML-ITW autres langues |
|---|---|---|---|
| l24 [A] − l8 [A] | +3.8 [-0.1 ; 7.3] | +6.6 [-0.8 ; 12.1] | +1.9 [-2.3 ; 6.3] |
