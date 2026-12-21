## Étape 29 : profil par couche appris dans ML-ITW, à côté du profil appris en labo (ML-ITW diagnostic)

- 17050 extraits, 110 locuteurs. Réseau de Tak figé (Best_LA_model_for_DF.pth), sortie de chaque couche moyennée dans le temps, caches des étapes 16 à 16d. Partie finale d'ML-ITW non lue. Analyse diagnostique, aucun choix de modèle n'en dépend.
- Labo : tête MLP de la figure (comité A, graines 0 à 4), entraînée sur ASVspoof train et 0,25 % de SpoofCeleb, scores des étapes 16 à 16d.
- MLP dans ML-ITW : même recette (256 unités, alpha 0.1, Adam 0.001, lots de 256, classe minoritaire répétée), époques choisies sur 20 % des locuteurs de la partie entraînement du pli (patience 10, au plus 100), comité A. 5 plis groupés par locuteur (graine 7030), les mêmes qu'aux étapes 20 et 22.
- L dans ML-ITW : régression logistique de probes.py, mêmes plis.
- IC 95 % par bootstrap sur les locuteurs (1000 tirages, graine 7030), mêmes tirages pour toutes les colonnes, différences appariées.

EER % [IC 95 %] par couche

| Couche | Labo (MLP, sans ML-ITW) | L dans ML-ITW | MLP dans ML-ITW | Source |
|---|---|---|---|---|
| l2 | 44.6 [36.6 ; 52.3] | 25.0 [20.4 ; 29.8] | 21.4 [16.7 ; 26.5] | etape16b |
| l4 | 32.0 [24.9 ; 39.7] | 21.2 [16.6 ; 25.4] | 15.6 [11.9 ; 20.0] | etape16b |
| l6 | 29.4 [23.3 ; 35.5] | 20.5 [16.4 ; 24.4] | 14.1 [10.4 ; 18.5] | etape16b |
| l8 | 26.0 [20.7 ; 31.7] | 17.4 [13.8 ; 21.5] | 12.6 [9.7 ; 15.7] | etape16 |
| l10 | 29.4 [23.7 ; 35.3] | 15.7 [13.0 ; 18.7] | 12.0 [9.6 ; 14.7] | etape16 |
| l12 | 34.3 [27.9 ; 40.5] | 15.8 [13.0 ; 19.0] | 12.7 [9.8 ; 15.8] | etape16 |
| l14 | 32.6 [26.3 ; 38.6] | 16.0 [12.9 ; 20.4] | 12.5 [10.0 ; 15.2] | etape16d |
| l16 | 31.6 [25.1 ; 38.2] | 16.0 [12.6 ; 19.9] | 12.7 [10.1 ; 15.6] | etape16c |
| l18 | 32.7 [26.4 ; 39.4] | 15.4 [12.4 ; 18.9] | 13.8 [10.8 ; 17.3] | etape16d |
| l20 | 28.7 [22.9 ; 34.9] | 17.0 [13.6 ; 21.3] | 14.2 [11.3 ; 17.6] | etape16c |
| l22 | 28.1 [22.4 ; 34.0] | 16.5 [13.5 ; 20.2] | 15.3 [12.3 ; 18.7] | etape16d |
| l24 | 32.0 [26.0 ; 38.1] | 17.4 [14.3 ; 21.1] | 17.0 [13.4 ; 21.4] | etape16c |

- Témoin c8_mlp_temoin sur les mêmes extraits : 21.8 [17.0 ; 27.4].

Différences appariées, points [IC 95 %]. Règle fixée avant les résultats pour MLP − L : fait mieux si sous −1.4 point avec un IC entièrement sous 0, fait pire dans l'autre sens, indéterminé sinon.

| Couche | MLP − labo | L − labo | MLP − L | Verdict MLP − L |
|---|---|---|---|---|
| l2 | -23.2 [-31.7 ; -14.7] | -19.6 [-28.3 ; -10.2] | -3.7 [-6.7 ; -0.8] | fait mieux |
| l4 | -16.3 [-23.3 ; -9.6] | -10.8 [-17.9 ; -3.8] | -5.6 [-8.1 ; -2.7] | fait mieux |
| l6 | -15.3 [-21.8 ; -8.8] | -9.0 [-15.4 ; -3.0] | -6.3 [-8.9 ; -3.5] | fait mieux |
| l8 | -13.4 [-18.0 ; -9.0] | -8.7 [-14.1 ; -3.0] | -4.7 [-7.2 ; -2.8] | fait mieux |
| l10 | -17.3 [-22.8 ; -12.1] | -13.7 [-18.9 ; -8.6] | -3.7 [-5.2 ; -2.4] | fait mieux |
| l12 | -21.6 [-28.0 ; -15.9] | -18.4 [-24.8 ; -12.1] | -3.2 [-5.2 ; -1.6] | fait mieux |
| l14 | -20.1 [-25.4 ; -15.0] | -16.7 [-22.1 ; -10.3] | -3.4 [-6.5 ; -1.7] | fait mieux |
| l16 | -18.9 [-24.8 ; -13.3] | -15.6 [-21.7 ; -9.5] | -3.3 [-5.5 ; -1.4] | fait mieux |
| l18 | -18.9 [-25.2 ; -12.9] | -17.3 [-23.9 ; -11.1] | -1.6 [-3.2 ; -0.3] | fait mieux |
| l20 | -14.5 [-19.4 ; -9.7] | -11.7 [-16.9 ; -6.6] | -2.7 [-5.6 ; -0.4] | fait mieux |
| l22 | -12.8 [-17.7 ; -7.6] | -11.6 [-17.5 ; -5.7] | -1.2 [-3.4 ; 1.2] | indéterminé |
| l24 | -15.0 [-21.0 ; -8.8] | -14.6 [-20.7 ; -8.4] | -0.4 [-1.9 ; 1.3] | indéterminé |

Forme des courbes (lecture fixée d'avance)

- MLP labo (sans ML-ITW) : plus bas EER à l8 (26.0 %), étendue des couches 8 à 24 8.3 points.
- L dans ML-ITW : plus bas EER à l18 (15.4 %), étendue des couches 8 à 24 2.0 points.
- MLP dans ML-ITW : plus bas EER à l10 (12.0 %), étendue des couches 8 à 24 4.9 points.

- Époques retenues pour le MLP dans ML-ITW : 1 à 17 (médiane 1), détail dans scores/reglage_mlp.csv.

Contrôles

- L à la couche 8 contre l'étape 22 (Tak, « tous », 17.305 %) : vérifié pendant le run, arrêt si l'écart dépasse 0,05 point.
- Labo à la couche 8 (attendu 26,0 % d'après la figure) : 26.0 %.

Limites

- Sondes entraînées et testées dans ML-ITW diagnostic, locuteurs différents mais plateformes et sources partagées (plateforme seule 33,7 %, niveau seul 39,9 % à l'étape 20).
- Le MLP de labo moyennait aussi des tirages de SpoofCeleb ; ici, un seul ensemble d'entraînement par pli.
- Borne atteinte avec des étiquettes du domaine cible, pas un détecteur proposé.

- Tableaux : `E29_couches_domaine/eer_par_couche.csv`, `differences_par_couche.csv`, `scores/`, figure : `profil_couches_domaine.png` et `.pdf`.
