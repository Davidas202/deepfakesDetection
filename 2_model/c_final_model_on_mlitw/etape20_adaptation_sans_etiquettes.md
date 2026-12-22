## Étape 20, bloc B : adaptation sans étiquettes de la couche 8 (tête de c8_mlp_temoin inchangée)

- ML-ITW diagnostic : 17050 extraits, 110 locuteurs, aucune étiquette utilisée pour adapter. Tête comité de 25 MLP (retenu.pth), recalculée sur CPU : écart maximal 3.8e-06 avec les scores écrits à l'extraction.
- Source (couche 8 du même réseau, extraits de labo jamais vus à l'entraînement, autant de vrais que de faux par corpus) : ASVspoof eval 1000 vrais / 1000 faux, SpoofCeleb eval 500 vrais / 500 faux.
- CORAL avec rétrécissement 0.1 × trace/d vers l'identité. Inductif : statistiques d'ML-ITW sur les autres locuteurs (5 plis groupés par locuteur) ; transductif : sur tous les extraits.
- EER % [IC 95 %, bootstrap locuteurs, 1000 tirages] ; Δ = EER − EER sans adaptation, apparié. Règle fixée avant les résultats (inductif) : aide si Δ < −1.4 point et IC sous 0, nuit si Δ > +1.4 point et IC au-dessus de 0.
- Seuil : EER de la tête sans adaptation sur ASVspoof eval de la source (2.480).

| Méthode | Statistiques | EER | Δ | Verdict | Vrais rejetés % | Faux acceptés % |
|---|---|---|---|---|---|---|
| aucune | inductif | 21.8 [17.0 ; 27.4] | +0.0 [0.0 ; 0.0] | — | 7.7 | 52.3 |
| centrage | inductif | 21.7 [17.0 ; 27.2] | -0.2 [-1.8 ; 1.2] | pas au-delà du bruit | 41.6 | 9.1 |
| centrage | transductif | 21.3 [16.6 ; 26.9] | -0.5 [-1.9 ; 0.9] | — | 42.0 | 9.0 |
| standardisation | inductif | 22.6 [17.7 ; 27.9] | +0.8 [-1.0 ; 2.1] | pas au-delà du bruit | 39.2 | 10.4 |
| standardisation | transductif | 22.5 [17.7 ; 28.0] | +0.6 [-0.9 ; 1.9] | — | 39.9 | 10.6 |
| coral | inductif | 31.7 [24.8 ; 39.2] | +9.8 [5.0 ; 15.5] | nuit | 43.2 | 23.2 |
| coral | transductif | 31.9 [25.4 ; 38.6] | +10.0 [5.6 ; 14.7] | — | 43.1 | 24.0 |

Secondaire, standardisation par plateforme (transductive, plateformes d'au moins 200 extraits, 17050 extraits) : EER 30.1 % contre 21.8 % sans adaptation sur les mêmes extraits, Δ +8.3 [3.3 ; 13.3].

EER % par langue

| Groupe | aucune, inductif | centrage, inductif | centrage, transductif | standardisation, inductif | standardisation, transductif | coral, inductif | coral, transductif |
|---|---|---|---|---|---|---|---|
| anglais | 20.7 | 20.1 | 19.7 | 20.7 | 20.8 | 34.7 | 35.6 |
| autres | 22.4 | 22.4 | 22.0 | 23.3 | 23.2 | 30.3 | 29.9 |

- Tableaux : `E20_adaptation/adaptation_eer.csv`, `adaptation_plateforme.csv`, `adaptation_langues.csv`.
