## Étape 25 : générateurs commerciaux et canal AAC 32 kb/s (sonde sur la couche 8 figée de c8_mlp_temoin)

- ML-ITW diagnostic : 17050 extraits, 110 locuteurs. Partie finale non lue.
- Base de labo commune à tous les bras : 3000 extraits (ASVspoof eval et SpoofCeleb eval, autant de vrais que de faux par corpus, comme à l'étape 21).
- Cibles : groupe A du plan de l'étape 21, 420 cibles complètes (vraie voix, F5, eleven, openai, fish, et la version AAC de chacun). Générateurs : f5, eleven, openai, fish.
- Doses 300, 420 cibles par tirage, 5 tirages par dose, les mêmes cibles pour tous les bras d'un tirage ; score d'un bras = probabilité moyenne des tirages.
- Bras : g_p = V + g, g_r = V + g en AAC, g_rv = V en AAC + g en AAC, g_vr = V en AAC + g.
- IC 95 % par bootstrap sur les locuteurs (1000 tirages, appariés). Vrais rejetés et faux acceptés au seuil 0.5 de probabilité de bona fide.

### Verdicts (règles fixées avant les résultats, dose 420)

- **P1, eleven_p − f5_p** : -0.9 [-5.8 ; 3.9] point, vrais rejetés -5.0 points → **indéterminée**.
- **P1, openai_p − f5_p** : +0.8 [-3.4 ; 5.7] point, vrais rejetés -4.6 points → **indéterminée**.
- **P1, fish_p − f5_p** : +11.0 [5.9 ; 16.0] point, vrais rejetés +17.7 points → **contredite**.
- **P2, f5_rv − f5_p** : -0.3 [-2.0 ; 1.6] point, vrais rejetés -1.9 points → **indéterminée**.
- **P2, eleven_rv − eleven_p** : -1.6 [-2.9 ; -0.3] point, vrais rejetés +0.5 points → **EER plus bas, mais pas moins de vrais rejetés**.
- **P2, openai_rv − openai_p** : -0.4 [-2.3 ; 1.7] point, vrais rejetés -0.6 points → **indéterminée**.
- **P2, fish_rv − fish_p** : -2.2 [-5.2 ; 1.0] point, vrais rejetés -5.1 points → **indéterminée**.
- **P3, f5_r − f5_p** : -1.0 [-3.2 ; 1.5] point, vrais rejetés -0.6 points → **indéterminée**.
- **P3, eleven_r − eleven_p** : -0.2 [-3.0 ; 2.7] point, vrais rejetés +1.5 points → **indéterminée**.
- **P3, openai_r − openai_p** : +0.5 [-1.3 ; 2.3] point, vrais rejetés -0.1 points → **indéterminée**.
- **P3, fish_r − fish_p** : -5.5 [-8.3 ; -2.8] point, vrais rejetés -15.9 points → **contredite**.

### EER (%) par bras

| Bras | Dose | EER % [IC 95 %] | Tirages (plus bas – plus haut) | Vrais rejetés % | Faux acceptés % | Vrais / faux à l'entraînement (tirage 0) |
|---|---|---|---|---|---|---|
| labo | 300 | 22.2 [17.5 ; 27.6] | 22.2 – 22.2 | 6.5 | 58.5 | 1500 / 1500 |
| f5_p | 300 | 22.3 [17.5 ; 27.6] | 21.3 – 23.0 | 9.4 | 45.6 | 1800 / 1800 |
| f5_r | 300 | 21.1 [16.2 ; 26.4] | 20.7 – 22.3 | 8.7 | 47.8 | 1800 / 1800 |
| f5_rv | 300 | 22.0 [17.3 ; 27.5] | 21.7 – 22.8 | 7.3 | 49.3 | 1800 / 1800 |
| f5_vr | 300 | 22.5 [18.0 ; 28.1] | 21.9 – 23.6 | 7.9 | 49.9 | 1800 / 1800 |
| eleven_p | 300 | 21.0 [15.7 ; 27.0] | 20.7 – 21.8 | 4.9 | 51.8 | 1800 / 1800 |
| eleven_r | 300 | 21.3 [16.6 ; 26.8] | 20.9 – 22.2 | 6.2 | 52.4 | 1800 / 1800 |
| eleven_rv | 300 | 19.4 [14.7 ; 24.6] | 19.2 – 20.3 | 5.2 | 49.6 | 1800 / 1800 |
| eleven_vr | 300 | 22.4 [16.7 ; 28.7] | 22.0 – 22.9 | 4.8 | 57.9 | 1800 / 1800 |
| openai_p | 300 | 22.7 [17.6 ; 29.1] | 22.0 – 23.8 | 5.2 | 60.0 | 1800 / 1800 |
| openai_r | 300 | 23.1 [18.1 ; 28.6] | 22.5 – 24.1 | 5.2 | 62.4 | 1800 / 1800 |
| openai_rv | 300 | 22.7 [17.4 ; 28.8] | 22.6 – 23.7 | 4.6 | 63.6 | 1800 / 1800 |
| openai_vr | 300 | 23.4 [17.7 ; 29.7] | 23.0 – 24.3 | 4.6 | 64.0 | 1800 / 1800 |
| fish_p | 300 | 32.7 [26.8 ; 38.7] | 31.6 – 33.3 | 23.6 | 41.5 | 1800 / 1800 |
| fish_r | 300 | 27.6 [22.1 ; 33.1] | 26.9 – 28.8 | 10.6 | 51.2 | 1800 / 1800 |
| fish_rv | 300 | 29.6 [24.6 ; 35.2] | 27.8 – 31.4 | 15.6 | 44.6 | 1800 / 1800 |
| fish_vr | 300 | 32.4 [27.1 ; 38.2] | 30.9 – 33.7 | 16.9 | 47.7 | 1800 / 1800 |
| labo | 420 | 22.2 [17.5 ; 27.6] | 22.2 – 22.2 | 6.5 | 58.5 | 1500 / 1500 |
| f5_p | 420 | 22.4 [17.8 ; 27.6] | 22.4 – 22.4 | 9.7 | 44.4 | 1920 / 1920 |
| f5_r | 420 | 21.4 [16.5 ; 26.6] | 21.4 – 21.4 | 9.1 | 46.7 | 1920 / 1920 |
| f5_rv | 420 | 22.1 [17.5 ; 27.7] | 22.1 – 22.1 | 7.8 | 47.8 | 1920 / 1920 |
| f5_vr | 420 | 23.3 [18.6 ; 28.7] | 23.3 – 23.3 | 8.2 | 49.7 | 1920 / 1920 |
| eleven_p | 420 | 21.5 [16.0 ; 27.5] | 21.5 – 21.5 | 4.7 | 54.0 | 1920 / 1920 |
| eleven_r | 420 | 21.4 [16.6 ; 26.7] | 21.4 – 21.4 | 6.2 | 51.8 | 1920 / 1920 |
| eleven_rv | 420 | 19.9 [15.0 ; 25.4] | 19.9 – 19.9 | 5.2 | 49.1 | 1920 / 1920 |
| eleven_vr | 420 | 22.5 [16.7 ; 29.0] | 22.5 – 22.5 | 4.7 | 58.0 | 1920 / 1920 |
| openai_p | 420 | 23.2 [17.7 ; 29.6] | 23.2 – 23.2 | 5.1 | 58.7 | 1920 / 1920 |
| openai_r | 420 | 23.8 [18.7 ; 29.4] | 23.8 – 23.8 | 5.0 | 63.0 | 1920 / 1920 |
| openai_rv | 420 | 22.9 [17.4 ; 28.8] | 22.9 – 22.9 | 4.5 | 63.1 | 1920 / 1920 |
| openai_vr | 420 | 23.5 [17.8 ; 29.9] | 23.5 – 23.5 | 4.6 | 64.1 | 1920 / 1920 |
| fish_p | 420 | 33.4 [27.7 ; 39.0] | 33.4 – 33.4 | 27.4 | 39.2 | 1920 / 1920 |
| fish_r | 420 | 27.9 [22.3 ; 33.2] | 27.9 – 27.9 | 11.5 | 49.3 | 1920 / 1920 |
| fish_rv | 420 | 31.2 [25.9 ; 36.5] | 31.2 – 31.2 | 22.3 | 40.2 | 1920 / 1920 |
| fish_vr | 420 | 33.0 [28.0 ; 38.8] | 33.0 – 33.0 | 20.7 | 45.4 | 1920 / 1920 |
| c8_mlp_temoin | — | 21.8 [17.0 ; 27.4] | tête du modèle | — | — | — |

### Différences appariées, dose 420 (points d'EER, négatif = le premier bras fait mieux)

| Règle | Comparaison | Différence [IC 95 %] | Tirages | Vrais rejetés (points) | Verdict |
|---|---|---|---|---|---|
| P1 | eleven_p − f5_p | -0.9 [-5.8 ; 3.9] | -0.9 – -0.9 | -5.0 | indéterminée |
| P1 | openai_p − f5_p | +0.8 [-3.4 ; 5.7] | +0.8 – +0.8 | -4.6 | indéterminée |
| P1 | fish_p − f5_p | +11.0 [5.9 ; 16.0] | +11.0 – +11.0 | +17.7 | contredite |
| P2 | f5_rv − f5_p | -0.3 [-2.0 ; 1.6] | -0.3 – -0.3 | -1.9 | indéterminée |
| P2 | eleven_rv − eleven_p | -1.6 [-2.9 ; -0.3] | -1.6 – -1.6 | +0.5 | EER plus bas, mais pas moins de vrais rejetés |
| P2 | openai_rv − openai_p | -0.4 [-2.3 ; 1.7] | -0.4 – -0.4 | -0.6 | indéterminée |
| P2 | fish_rv − fish_p | -2.2 [-5.2 ; 1.0] | -2.2 – -2.2 | -5.1 | indéterminée |
| P3 | f5_r − f5_p | -1.0 [-3.2 ; 1.5] | -1.0 – -1.0 | -0.6 | indéterminée |
| P3 | eleven_r − eleven_p | -0.2 [-3.0 ; 2.7] | -0.2 – -0.2 | +1.5 | indéterminée |
| P3 | openai_r − openai_p | +0.5 [-1.3 ; 2.3] | +0.5 – +0.5 | -0.1 | indéterminée |
| P3 | fish_r − fish_p | -5.5 [-8.3 ; -2.8] | -5.5 – -5.5 | -15.9 | contredite |
| — | f5_vr − f5_p | +0.9 [-1.4 ; 3.2] | +0.9 – +0.9 | -1.5 | sans verdict |
| — | eleven_vr − eleven_p | +1.0 [-0.2 ; 2.4] | +1.0 – +1.0 | +0.1 | sans verdict |
| — | openai_vr − openai_p | +0.2 [-1.7 ; 2.6] | +0.2 – +0.2 | -0.5 | sans verdict |
| — | fish_vr − fish_p | -0.4 [-3.5 ; 3.1] | -0.4 – -0.4 | -6.6 | sans verdict |
| — | f5_rv − f5_vr | -1.3 [-2.7 ; 0.2] | -1.3 – -1.3 | -0.4 | sans verdict |
| — | eleven_rv − eleven_vr | -2.6 [-4.3 ; -0.8] | -2.6 – -2.6 | +0.4 | sans verdict |
| — | openai_rv − openai_vr | -0.6 [-1.5 ; 0.1] | -0.6 – -0.6 | -0.1 | sans verdict |
| — | fish_rv − fish_vr | -1.8 [-3.7 ; -0.5] | -1.8 – -1.8 | +1.6 | sans verdict |
| — | f5_p − labo | +0.2 [-2.7 ; 3.3] | +0.2 – +0.2 | +3.2 | sans verdict |
| — | eleven_p − labo | -0.7 [-4.8 ; 4.0] | -0.7 – -0.7 | -1.8 | sans verdict |
| — | openai_p − labo | +1.0 [-2.3 ; 5.1] | +1.0 – +1.0 | -1.4 | sans verdict |
| — | fish_p − labo | +11.2 [7.1 ; 15.1] | +11.2 – +11.2 | +20.8 | sans verdict |

### EER (%) par groupe de langue, dose 420

| Groupe | labo | f5_p | f5_r | f5_rv | f5_vr | eleven_p | eleven_r | eleven_rv | eleven_vr | openai_p | openai_r | openai_rv | openai_vr | fish_p | fish_r | fish_rv | fish_vr | c8_mlp_temoin |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| anglais | 21.1 | 20.8 | 19.1 | 22.4 | 25.1 | 18.1 | 17.0 | 17.5 | 21.0 | 19.4 | 21.4 | 22.0 | 22.5 | 30.2 | 26.4 | 31.7 | 34.9 | 20.7 |
| autres | 22.6 | 22.9 | 22.5 | 21.8 | 22.4 | 22.2 | 23.2 | 20.8 | 22.6 | 24.9 | 24.9 | 23.6 | 24.4 | 34.9 | 28.1 | 30.8 | 32.4 | 22.4 |

### EER (%) par plateforme (au moins 100 extraits par classe), dose 420

| Plateforme | Vrais / faux (locuteurs) | labo | f5_p | f5_r | f5_rv | f5_vr | eleven_p | eleven_r | eleven_rv | eleven_vr | openai_p | openai_r | openai_rv | openai_vr | fish_p | fish_r | fish_rv | fish_vr | c8_mlp_temoin |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bilibili | 4263 / 793 (14) | 22.6 | 23.8 | 23.1 | 21.8 | 22.8 | 16.8 | 19.5 | 17.3 | 16.6 | 19.5 | 21.6 | 18.5 | 18.7 | 34.7 | 26.0 | 33.1 | 34.9 | 22.8 |
| facebook | 1739 / 483 (18) | 23.6 | 25.7 | 25.0 | 23.7 | 23.6 | 24.4 | 24.7 | 19.2 | 21.3 | 26.3 | 26.2 | 23.7 | 24.5 | 36.4 | 30.4 | 34.2 | 35.0 | 23.4 |
| rednote | 788 / 1030 (33) | 31.2 | 27.2 | 30.6 | 27.1 | 25.2 | 31.5 | 33.1 | 27.8 | 29.8 | 35.9 | 33.5 | 32.6 | 33.3 | 44.8 | 38.1 | 39.5 | 42.1 | 29.8 |
| tiktok | 182 / 115 (8) | 25.0 | 33.7 | 21.4 | 32.0 | 36.0 | 29.2 | 25.2 | 27.6 | 33.2 | 29.2 | 29.3 | 33.7 | 34.5 | 37.4 | 27.4 | 36.8 | 39.9 | 22.3 |
| x | 2504 / 695 (20) | 22.2 | 19.8 | 22.9 | 19.5 | 17.9 | 16.4 | 20.0 | 14.1 | 15.0 | 21.5 | 24.1 | 19.4 | 19.4 | 36.5 | 30.7 | 33.1 | 32.4 | 23.6 |
| youtube | 3763 / 186 (19) | 25.8 | 26.4 | 24.8 | 26.8 | 27.4 | 25.4 | 21.3 | 22.6 | 27.4 | 23.0 | 25.3 | 24.4 | 25.9 | 26.0 | 25.6 | 25.6 | 26.8 | 28.1 |

### Durée et niveau des extraits d'entraînement par source (avant la coupe de 64 600 échantillons)

| Source | Extraits | Durée médiane (s) | Niveau médian (dBFS) |
|---|---|---|---|
| eleven | 420 | 2.33 | -27.8 |
| eleven_aac | 420 | 2.33 | -27.9 |
| f5 | 1000 | 1.78 | -26.8 |
| f5_aac | 1000 | 1.78 | -26.9 |
| fish | 1000 | 3.23 | -28.3 |
| fish_aac | 1000 | 3.23 | -28.4 |
| openai | 1000 | 3.14 | -28.3 |
| openai_aac | 1000 | 3.14 | -28.4 |
| vrai | 1000 | 2.16 | -28.3 |
| vrai_aac | 1000 | 2.16 | -28.5 |

- Tableaux : `E25_commerciaux/*.csv`, scores par bras : `E25_commerciaux/scores_bras.parquet`.
