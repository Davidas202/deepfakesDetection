## Étape 2, échantillons

- Graine 7030. ASVspoof train, In-the-Wild et ML-ITW diagnostic : sous-ensemble de C1, inchangé.
- SpoofCeleb train : seaux 0 à 1. 3000 vrais répartis sur le plus de locuteurs possible
  (tour de rôle entre locuteurs), puis un miroir par vrai, les attaques A01 à A10 à tour de rôle.
- Interventions (étape 5) : 1000 extraits par classe et par corpus ; ASVspoof eval à la place
  d'ASVspoof train.

### Analyse

| corpus | classe | extraits | locuteurs | videos | langues | plateformes | attaques |
|---|---|---|---|---|---|---|---|
| asv19_train | vrai | 2580 | 20 | — | 1 | — | — |
| asv19_train | faux | 3000 | 20 | — | 1 | — | 6.0 |
| scl_train | vrai | 3000 | 1063 | 2592.0 | 1 | — | — |
| scl_train | faux | 3000 | 1063 | 2592.0 | 1 | — | 10.0 |
| itw | vrai | 3000 | 54 | — | 1 | — | — |
| itw | faux | 3000 | 54 | — | 1 | — | — |
| mlitw | vrai | 3000 | 79 | — | 14 | 7.0 | — |
| mlitw | faux | 3000 | 98 | — | 14 | 7.0 | — |

### Interventions

| corpus | classe | extraits | locuteurs | videos | langues | plateformes | attaques |
|---|---|---|---|---|---|---|---|
| asv19_eval | vrai | 1000 | 67 | — | 1 | — | — |
| asv19_eval | faux | 1000 | 48 | — | 1 | — | 13.0 |
| scl_train | vrai | 1000 | 703 | 948.0 | 1 | — | — |
| scl_train | faux | 1000 | 677 | 948.0 | 1 | — | 10.0 |
| itw | vrai | 1000 | 54 | — | 1 | — | — |
| itw | faux | 1000 | 54 | — | 1 | — | — |
| mlitw | vrai | 1000 | 73 | — | 14 | 7.0 | — |
| mlitw | faux | 1000 | 82 | — | 14 | 7.0 | — |

### Locuteurs complets (4g) et courbe de dose (4h)

- complets : 20532 extraits (10266 vrais), 48 locuteurs, 836 vidéos.
- dose : 51007 extraits (4637 vrais), 1063 locuteurs, 3489 vidéos.
