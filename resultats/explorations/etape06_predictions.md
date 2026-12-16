## Étape 6, prédictions pour l'étape 7 (validées par Alex le 2026-11-28, avant tout entraînement)

Gain = EER de T moins EER du run, en points, sur les mêmes extraits (positif = mieux que T). ML-ITW = partie
diagnostic. Une prédiction tient si l'estimation ponctuelle mesurée tombe dans l'intervalle ou la relation prédits ;
l'IC est rapporté à côté, sans changer cette règle. Fichier pour le notebook : `E6_synthese/predictions.csv`.

| Run | Groupe | Prédiction | D'après |
|---|---|---|---|
| T | ML-ITW | EER à ±3 pts de depart | même données qu'au départ (témoin de David : 44,7 % contre 43,6 % sur ML-ITW complet) |
| T | In-the-Wild | EER à ±3 pts de depart | idem |
| T | ASVspoof eval | EER sous 1 % | idem |
| C2 | ML-ITW | gain de 5 à 15 pts | 4h : la sonde passe de 40,8 à 28,7 % (12 pts) ; borne basse prudente, la sortie AASIST ne gagne rien avec les sondes |
| C2 | In-the-Wild | gain de 0 à 5 pts | 4h : couche 8 de 15,0 à 11,4 %, couche 24 en hausse |
| C2 | ASVspoof eval | EER sous 1 % | ASVspoof reste un tiers de chaque lot |
| C2 | SpoofCeleb eval | gain d'au moins 10 pts | entraînement sur le même corpus (autres attaques, A15 à A23) |
| C0_25 | ML-ITW | gain d'au moins 80 % de celui de C2 | 4h : 0,25 % atteint 116 à 121 % du gain de 2 % |
| C0_25 | In-the-Wild | gain à ±3 pts de celui de C2 | 4h |
| C1 | ML-ITW | gain à ±3 pts de celui de C2 | 4h : 1 % et 2 % à moins de 2 pts l'un de l'autre |
| V | ML-ITW | gain d'au moins 50 % de celui de C1, et plus grand que celui de F | synthèse : les mesures qui expliquent l'écart (silence, niveau, crête) séparent surtout les vrais d'ASVspoof des autres ; le modèle rejette 98,6 % des vrais d'ML-ITW |
| F | ML-ITW | gain plus petit que celui de V | idem |
| G1 | ML-ITW | gain à ±3 pts de celui de C1 | 4e : les familles de générateurs ne s'alignent pas sur le résidu aux couches 8 et 24 (cos ≤ 0,06) |
| L20 | ML-ITW | gain à ±3 pts de celui de C0_25 | 4g : 20 locuteurs « proche » de 400 |

Incertitude principale : les sondes linéaires portent sur un modèle figé, et la sortie AASIST n'a rien gagné avec
SpoofCeleb (4h). Si le fine-tuning ne déplace pas les couches de XLS-R, C2 peut rester sous la borne de 5 pts.
