## Étape 27 : la voix ou le générateur ?

- 417 cibles, ML-ITW diagnostic (17050 extraits, 110 locuteurs). Partie finale non lue.
- f5 = clone F5 de la cible, f5n = le même au niveau de la vraie voix, f5x = F5 avec 21 autres voix au niveau de la vraie voix, eleven = ElevenLabs. _p = propres, _rv = vrais et faux en AAC 32 kb/s.
- Dose principale 417 (toutes les cibles, un seul tirage) ; doses plus petites, 5 tirages.
- Indéterminée ne veut pas dire « aucun effet ». Les références de f5x gardent l'ambiance de SpoofCeleb, les voix d'ElevenLabs sont propres : V2 compare donc le générateur et cette ambiance ensemble.

### Verdicts (règles fixées avant les résultats)

- **V1, la voix**, f5x_rv − f5n_rv : +0.4 [-1.6 ; 2.4] point → **indéterminée**.
- **V2, le générateur**, eleven_rv − f5x_rv : -4.0 [-7.5 ; -0.7] point → **aide**.

### EER (%)

| Bras@dose | EER % [IC 95 %] | Vrais rejetés % | Faux acceptés % |
|---|---|---|---|
| labo@300 | 22.2 [17.5 ; 27.6] | 6.5 | 58.5 |
| f5_p@300 | 22.4 [17.7 ; 27.6] | 10.4 | 43.4 |
| f5_rv@300 | 21.8 [17.1 ; 27.3] | 7.7 | 48.7 |
| f5n_p@300 | 22.7 [18.1 ; 28.1] | 10.9 | 43.2 |
| f5n_rv@300 | 22.4 [17.6 ; 28.1] | 7.6 | 49.7 |
| f5x_p@300 | 22.1 [17.5 ; 27.5] | 8.4 | 46.6 |
| f5x_rv@300 | 23.5 [18.7 ; 29.2] | 6.3 | 56.8 |
| eleven_p@300 | 21.2 [15.8 ; 27.0] | 4.9 | 52.3 |
| eleven_rv@300 | 19.4 [14.7 ; 24.5] | 5.3 | 48.7 |
| labo@417 | 22.2 [17.5 ; 27.6] | 6.5 | 58.5 |
| f5_p@417 | 22.4 [17.9 ; 27.7] | 9.7 | 44.3 |
| f5_rv@417 | 21.9 [17.3 ; 27.6] | 7.8 | 47.8 |
| f5n_p@417 | 22.9 [18.3 ; 28.4] | 10.2 | 43.8 |
| f5n_rv@417 | 23.3 [18.0 ; 29.0] | 7.5 | 49.6 |
| f5x_p@417 | 21.7 [17.4 ; 27.2] | 8.2 | 47.2 |
| f5x_rv@417 | 23.7 [18.6 ; 29.1] | 5.8 | 57.5 |
| eleven_p@417 | 21.4 [16.0 ; 27.5] | 4.7 | 53.7 |
| eleven_rv@417 | 19.7 [14.9 ; 25.2] | 5.2 | 48.8 |
| c8_mlp_temoin | 21.8 [17.0 ; 27.4] | — | — |

### Différences appariées (points d'EER, négatif = le premier bras fait mieux)

| Comparaison | Dose | Différence [IC 95 %] |
|---|---|---|
| f5x_rv − f5n_rv | 300 | +1.1 [-0.3 ; 2.6] |
| f5x_rv − f5n_rv | 417 | +0.4 [-1.6 ; 2.4] |
| eleven_rv − f5x_rv | 300 | -4.1 [-7.6 ; -1.0] |
| eleven_rv − f5x_rv | 417 | -4.0 [-7.5 ; -0.7] |
| f5n_rv − f5_rv | 300 | +0.6 [-0.1 ; 1.4] |
| f5n_rv − f5_rv | 417 | +1.4 [-0.2 ; 2.7] |
| eleven_rv − f5n_rv | 300 | -3.0 [-7.5 ; 0.8] |
| eleven_rv − f5n_rv | 417 | -3.6 [-8.6 ; 0.8] |
| f5x_rv − labo | 300 | +1.4 [-1.8 ; 4.7] |
| f5x_rv − labo | 417 | +1.5 [-2.3 ; 5.0] |
| eleven_rv − labo | 300 | -2.8 [-6.4 ; 1.1] |
| eleven_rv − labo | 417 | -2.5 [-6.3 ; 1.7] |
| f5x_p − f5n_p | 300 | -0.7 [-2.5 ; 1.4] |
| f5x_p − f5n_p | 417 | -1.2 [-2.6 ; 0.5] |
| eleven_p − f5x_p | 300 | -0.8 [-4.6 ; 2.3] |
| eleven_p − f5x_p | 417 | -0.3 [-4.0 ; 3.2] |
| f5n_p − f5_p | 300 | +0.3 [-0.4 ; 1.0] |
| f5n_p − f5_p | 417 | +0.5 [-0.1 ; 1.1] |
| f5x_rv − f5x_p | 300 | +1.5 [-0.3 ; 3.5] |
| f5x_rv − f5x_p | 417 | +2.0 [-0.3 ; 4.0] |
| f5n_rv − f5n_p | 300 | -0.3 [-2.1 ; 1.5] |
| f5n_rv − f5n_p | 417 | +0.4 [-2.5 ; 3.2] |
| eleven_rv − eleven_p | 300 | -1.8 [-3.0 ; -0.4] |
| eleven_rv − eleven_p | 417 | -1.7 [-3.1 ; -0.5] |

### EER (%) par langue, dose 417

| Groupe | labo | f5_p | f5_rv | f5n_p | f5n_rv | f5x_p | f5x_rv | eleven_p | eleven_rv |
|---|---|---|---|---|---|---|---|---|---|
| anglais | 21.1 | 20.9 | 22.4 | 20.6 | 24.5 | 19.8 | 24.9 | 17.9 | 17.0 |
| autres | 22.6 | 23.1 | 21.6 | 23.8 | 22.4 | 22.7 | 23.0 | 22.3 | 20.8 |

### Durée et niveau

| Source | Extraits | Durée médiane (s) | Niveau médian (dBFS) |
|---|---|---|---|
| eleven | 420 | 2.33 | -27.8 |
| eleven_aac | 420 | 2.33 | -27.9 |
| f5 | 420 | 1.80 | -26.8 |
| f5_aac | 420 | 1.80 | -26.9 |
| f5n | 420 | 1.80 | -27.8 |
| f5n_aac | 420 | 1.80 | -27.8 |
| f5x | 417 | 1.85 | -27.8 |
| f5x_aac | 417 | 1.85 | -27.8 |
| vrai | 420 | 2.22 | -27.8 |
| vrai_aac | 420 | 2.22 | -27.9 |
