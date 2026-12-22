## Étape 21 : variété des générateurs contre F5 seul, à nombre de faux égal (sonde sur la couche 8 figée de c8_mlp_temoin)

- ML-ITW diagnostic : 17050 extraits, 110 locuteurs. Partie finale non lue.
- Base de labo commune à tous les bras : 3000 extraits (ASVspoof eval et SpoofCeleb eval, autant de vrais que de faux par corpus).
- Cibles complètes gardées : 1000 par groupe (A = F5, B = XTTS-v2, C = Seed-VC). 10 tirages de 800 cibles par groupe, les mêmes pour tous les bras ; score d'un bras = probabilité moyenne des tirages.
- Sonde de probes.py (StandardScaler, régression logistique à classes pondérées). IC 95 % par bootstrap sur les locuteurs (1000 tirages, appariés entre bras).

**Comparaison principale, variete_3000 − f5_3000** : -1.1 [-2.3 ; 0.1] point → **pas d'effet net au-delà du bruit** (règle fixée avant les résultats : aide si ≤ −1.4 point et IC sous 0).

| Bras | EER % [IC 95 %] | EER des tirages (plus bas – plus haut) | Vrais / faux à l'entraînement (tirage 0) |
|---|---|---|---|
| labo | 22.2 [17.5 ; 27.6] | 22.2 – 22.2 | 1500 / 1500 |
| f5_3000 | 22.9 [18.1 ; 28.2] | 21.9 – 25.1 | 3900 / 3900 |
| variete_3000 | 21.7 [16.9 ; 27.1] | 21.2 – 24.2 | 3900 / 3900 |
| f5_1000 | 23.3 [18.8 ; 28.8] | 22.6 – 26.4 | 2300 / 2300 |
| xtts_1000 | 23.7 [18.9 ; 29.1] | 22.9 – 25.1 | 2300 / 2300 |
| seedvc_1000 | 20.4 [15.7 ; 25.8] | 20.1 – 21.3 | 2300 / 2300 |
| c8_mlp_temoin | 21.8 [17.0 ; 27.4] | tête du modèle | — |

Différences d'EER, points [IC 95 %, apparié] et écart entre tirages (plus bas – plus haut)

| Comparaison | Différence | Tirages | Verdict |
|---|---|---|---|
| variete_3000 − f5_3000 | -1.1 [-2.3 ; 0.1] | -2.4 – -0.3 | pas d'effet net au-delà du bruit |
| f5_3000 − labo | +0.7 [-2.5 ; 3.9] | -0.3 – +3.0 | sans verdict |
| variete_3000 − labo | -0.4 [-4.0 ; 3.1] | -1.0 – +2.0 | sans verdict |
| f5_3000 − f5_1000 | -0.5 [-1.7 ; 0.6] | -2.4 – +0.6 | sans verdict |
| xtts_1000 − f5_1000 | +0.4 [-1.9 ; 2.7] | -3.5 – +1.6 | sans verdict |
| seedvc_1000 − f5_1000 | -2.9 [-4.7 ; -1.0] | -5.4 – -1.8 | sans verdict |

Les comparaisons à 1 000 (xtts_1000, seedvc_1000 contre f5_1000) portent sur des cibles différentes.

EER % par groupe de langue d'ML-ITW

| Groupe | Extraits (locuteurs) | labo | f5_3000 | variete_3000 | f5_1000 | xtts_1000 | seedvc_1000 | c8_mlp_temoin |
|---|---|---|---|---|---|---|---|---|
| anglais | 5525 (36) | 21.1 | 22.5 | 20.2 | 22.9 | 24.5 | 18.2 | 20.7 |
| autres | 11525 (82) | 22.6 | 22.5 | 22.0 | 23.4 | 23.4 | 20.5 | 22.4 |

Durée et niveau des extraits d'entraînement par source (avant la coupe de 64 600 échantillons)

| Source | Extraits | Durée médiane (s) | Niveau médian (dBFS) |
|---|---|---|---|
| f5 | 3000 | 1.73 | -26.8 |
| seedvc | 1000 | 2.14 | -27.1 |
| vrai | 3000 | 2.16 | -28.4 |
| xtts | 1000 | 3.20 | -17.7 |

- Tableaux : `E21_generateurs/*.csv`, scores par bras : `E21_generateurs/scores_bras.parquet`.
