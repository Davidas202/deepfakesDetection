# Résumé du diagnostic, XLS-R + AASIST sur ML-ITW

> Copie de `outputs/analyse_diagnostic/resume.md` (généré par `analysis/make_summary.py`). Les figures et les CSV restent dans `outputs/analyse_diagnostic/`, hors de git.

- Généré le 2026-11-11.
- Checkpoint `Best_LA_model_for_DF.pth` (sha256 des 16 premiers Mo : 0c76bb9d81a4fb3b), appareil mps, graine 7030.
- Prétraitement et score repris de `scripts/eval_eer.py` : 16 kHz, 64 600 échantillons (4 premières s, répétées si plus court),
  score = logit authentique, élevé = vrai.
- ML-ITW : copie Hugging Face `nccm2p2/ML-ITW`. Toutes les analyses n'utilisent que la partie diagnostic (60 % des locuteurs).
- Règle d'effectif : toute case de moins de 100 extraits dans une classe est marquée « petit effectif ».
- Aucune interprétation au-delà des chiffres.

## Étape 0, test de bon sens et débit

- Hypothèse visée : aucune (vérification du chargement, du prétraitement et du sens du score).
- ASVspoof 2019 LA eval, 500 vrais + 500 faux tirés au hasard (graine 7030).
- EER 0.30 % (attendu ≈ 0,15 %), AUC 99.97 %. Conforme.
- Avec 500 extraits par classe, la résolution de l'EER est d'environ 0.20 point ; aucun intervalle n'est calculé ici.
- Appareil mps, débit maximal 20.9 extraits/s (lot 8, chargement audio compris).


## A1, manifeste et découpage d'ML-ITW

- Hypothèse visée : aucune (préparation).
- Découpage par locuteur, graine 7030, strate = langue majoritaire du locuteur, 60 % diagnostic.
  Fichier `outputs/analyse_diagnostic/decoupage_mlitw_locuteurs.csv`. Toutes les analyses suivantes n'utilisent que la partie diagnostic.

| Partie | Locuteurs | Vrais | Faux |
|---|---|---|---|
| diagnostic | 110 | 13287 | 3763 |
| finale | 70 | 4881 | 2598 |

- Corpus du manifeste : asv19_dev, asv19_eval, asv19_train, itw, mlitw.
- ML-ITW est fourni à 16 kHz (WAV) : la bande passante d'origine des plateformes n'est pas observable.


## A3, EER par corpus et par condition (modèle de départ)

- Hypothèses visées : H1 (plateforme), H2 (langue), H5 et durée d'écoute (tranches de durée).
- IC 95 % : bootstrap sur les locuteurs de chaque case, 1000 tirages. « petit effectif » = moins de
  100 extraits dans une classe ; ces cases ne sont pas fiables.
- Seuil fixé à l'EER d'ASVspoof 2019 LA eval : 1.727. FA = faux acceptés comme vrais, FR = vrais rejetés.
- Figures : `outputs/analyse_diagnostic/A3_eer/histogrammes_scores.png`, `outputs/analyse_diagnostic/A3_eer/eer_mlitw_par_*.png`.

### Par corpus

| Corpus | Vrais / faux | Locuteurs | EER % [IC 95 %] | AUC % [IC 95 %] | FA au seuil ASV % | FR au seuil ASV % | Note |
|---|---|---|---|---|---|---|---|
| asv19_eval | 7355 / 63882 | 67 | 0.1 [0.1 ; 0.2] | 100.0 [100.0 ; 100.0] | 0.1 [0.1 ; 0.2] | 0.1 [0.1 ; 0.2] |  |
| itw | 19963 / 11816 | 54 | 10.5 [7.7 ; 14.2] | 95.6 [92.7 ; 97.3] | 0.1 [0.1 ; 0.3] | 70.3 [63.1 ; 79.7] |  |
| mlitw | 13287 / 3763 | 110 | 42.6 [35.5 ; 49.8] | 59.3 [49.8 ; 68.6] | 1.3 [0.5 ; 2.3] | 97.8 [95.7 ; 99.4] |  |

### ML-ITW diagnostic, par langue (H2)

| Langue | Vrais / faux | Locuteurs | EER % [IC 95 %] | AUC % [IC 95 %] | FA au seuil ASV % | FR au seuil ASV % | Note |
|---|---|---|---|---|---|---|---|
| chinese | 4762 / 1873 | 42 | 38.6 [28.6 ; 50.7] | 63.1 [47.3 ; 76.4] | 0.0 [0.0 ; 0.0] | 99.8 [99.5 ; 99.9] |  |
| english | 4392 / 1133 | 36 | 42.7 [29.7 ; 56.9] | 59.7 [43.0 ; 74.5] | 3.0 [0.9 ; 4.8] | 94.5 [89.2 ; 98.6] |  |
| french | 173 / 12 | 2 | 57.8 [56.3 ; 57.8] | 48.7 [48.7 ; 62.9] | 0.0 [0.0 ; 0.0] | 100.0 [100.0 ; 100.0] | petit effectif, 2 locuteur(s) |
| german | 449 / 241 | 4 | 62.6 [57.6 ; 70.1] | 32.9 [25.5 ; 40.0] | 5.4 [0.0 ; 25.0] | 96.4 [94.0 ; 100.0] | 4 locuteur(s) |
| hebrew | 36 / 13 | 1 | 16.0 [16.0 ; 16.0] | 91.9 [91.9 ; 91.9] | 0.0 [0.0 ; 0.0] | 100.0 [100.0 ; 100.0] | petit effectif, 1 locuteur(s) |
| hindi | 15 / 23 | 2 | 36.2 [27.5 ; 36.2] | 75.7 [65.0 ; 82.3] | 0.0 [0.0 ; 0.0] | 100.0 [100.0 ; 100.0] | petit effectif, 2 locuteur(s) |
| hungarian | 296 / 3 | 1 | 36.4 [36.4 ; 36.4] | 55.9 [55.9 ; 55.9] | 0.0 [0.0 ; 0.0] | 100.0 [100.0 ; 100.0] | petit effectif, 1 locuteur(s) |
| japanese | 1013 / 35 | 9 | 65.7 [33.4 ; 82.3] | 29.1 [11.3 ; 69.7] | 2.9 [0.0 ; 4.6] | 99.2 [98.2 ; 99.9] | petit effectif |
| korean | 577 / 68 | 4 | 33.2 [26.5 ; 42.0] | 71.5 [60.7 ; 80.2] | 0.0 [0.0 ; 0.0] | 99.3 [98.7 ; 100.0] | petit effectif, 4 locuteur(s) |
| portuguese | 715 / 89 | 6 | 42.7 [29.3 ; 58.4] | 59.4 [37.4 ; 78.3] | 0.0 [0.0 ; 0.0] | 100.0 [100.0 ; 100.0] | petit effectif |
| russian | 329 / 35 | 3 | 42.9 [40.2 ; 47.9] | 61.8 [55.3 ; 66.4] | 0.0 [0.0 ; 0.0] | 99.4 [96.9 ; 100.0] | petit effectif, 3 locuteur(s) |
| spanish | 265 / 159 | 3 | 51.4 [40.2 ; 56.1] | 50.0 [33.3 ; 71.1] | 0.0 [0.0 ; 0.0] | 98.9 [98.8 ; 100.0] | 3 locuteur(s) |
| turkish | 242 / 62 | 8 | 25.7 [15.2 ; 38.3] | 84.4 [68.7 ; 91.6] | 0.0 [0.0 ; 0.0] | 99.6 [99.4 ; 100.0] | petit effectif |
| ukrainian | 23 / 17 | 3 | 87.6 [63.3 ; 96.2] | 7.9 [3.4 ; 30.2] | 0.0 [0.0 ; 0.0] | 100.0 [100.0 ; 100.0] | petit effectif, 3 locuteur(s) |

### ML-ITW diagnostic, par plateforme (H1)

| Plateforme | Vrais / faux | Locuteurs | EER % [IC 95 %] | AUC % [IC 95 %] | FA au seuil ASV % | FR au seuil ASV % | Note |
|---|---|---|---|---|---|---|---|
| bilibili | 4263 / 793 | 14 | 48.3 [26.2 ; 64.6] | 51.6 [28.7 ; 77.7] | 1.1 [0.0 ; 2.5] | 99.5 [98.8 ; 99.9] |  |
| douyin | 48 / 461 | 5 | 23.0 [16.5 ; 34.6] | 82.3 [63.6 ; 91.6] | 0.0 [0.0 ; 0.0] | 100.0 [100.0 ; 100.0] | petit effectif |
| facebook | 1739 / 483 | 18 | 58.7 [44.4 ; 65.8] | 37.1 [30.5 ; 57.4] | 4.1 [0.0 ; 9.2] | 99.1 [97.5 ; 100.0] |  |
| rednote | 788 / 1030 | 33 | 47.3 [36.1 ; 58.9] | 52.1 [36.9 ; 66.8] | 1.0 [0.0 ; 2.5] | 99.4 [98.7 ; 100.0] |  |
| tiktok | 182 / 115 | 8 | 52.2 [34.6 ; 66.1] | 44.3 [29.6 ; 68.3] | 0.9 [0.0 ; 2.3] | 100.0 [100.0 ; 100.0] |  |
| x | 2504 / 695 | 20 | 47.2 [37.5 ; 58.6] | 54.5 [40.6 ; 66.5] | 0.1 [0.0 ; 0.8] | 99.6 [99.1 ; 100.0] |  |
| youtube | 3763 / 186 | 19 | 39.3 [29.0 ; 51.1] | 64.2 [50.4 ; 77.4] | 3.8 [0.0 ; 8.2] | 93.7 [87.8 ; 98.9] |  |

### ML-ITW diagnostic, par tranche de durée de l'extrait original

| Durée | Vrais / faux | Locuteurs | EER % [IC 95 %] | AUC % [IC 95 %] | FA au seuil ASV % | FR au seuil ASV % | Note |
|---|---|---|---|---|---|---|---|
| 2-4 s | 7729 / 2353 | 109 | 42.9 [36.1 ; 50.9] | 57.8 [48.0 ; 67.2] | 0.8 [0.2 ; 1.7] | 99.4 [98.9 ; 99.8] |  |
| 4-6 s | 2946 / 888 | 107 | 44.5 [36.6 ; 52.1] | 57.7 [47.3 ; 67.5] | 2.0 [0.6 ; 4.1] | 96.7 [94.1 ; 98.8] |  |
| > 6 s | 2612 / 522 | 97 | 38.6 [30.3 ; 47.2] | 65.2 [52.8 ; 75.5] | 1.9 [0.6 ; 3.5] | 94.3 [89.9 ; 98.7] |  |


## A4, inventaire acoustique (sans modèle)

- Hypothèses visées : H1 (canal, bande passante, niveau), H5 (silences), biais de source entre vrais et faux d'ML-ITW.
- ML-ITW diagnostic : 13287 vrais, 3763 faux. Autres corpus : au plus 3000 extraits par classe.
- Silence = trame de 25 ms plus de 35 dB sous la trame la plus forte. RSB estimé = P95 − P10 de
  l'énergie par trame (pas de bruit de référence, c'est une mesure de dynamique).
- ML-ITW est fourni à 16 kHz : bp99_hz ne peut pas dépasser 8 000 Hz.
- AUC d'une mesure seule comme score « vrai » (50 % = aucune différence ; IC 95 % bootstrap locuteurs, 1000 tirages).

| Mesure | Médiane vrais | Médiane faux | AUC % [IC 95 %] |
|---|---|---|---|
| duree_s | 3.56 | 3.47 | 52.8 [46.5 ; 58.8] |
| part_silence | 0.0176 | 0 | 58.8 [48.5 ; 68.5] |
| silence_debut_s | 0 | 0 | 55.2 [46.0 ; 64.0] |
| silence_fin_s | 0 | 0 | 52.4 [42.6 ; 61.4] |
| rms_dbfs | -21.7 | -18.1 | 33.3 [23.7 ; 42.8] |
| bp99_hz | 4.09e+03 | 4.25e+03 | 49.3 [40.2 ; 59.3] |
| rsb_db | 24 | 20.3 | 61.3 [51.0 ; 71.5] |

- Détail par plateforme (sans IC) : `outputs/analyse_diagnostic/A4_acoustique/mlitw_auc_par_mesure_et_plateforme.csv` ; cases de moins de
  100 extraits par classe marquées `non_fiable`.
- Figures : `outputs/analyse_diagnostic/A4_acoustique/spectre_moyen_long_terme.png`, `outputs/analyse_diagnostic/A4_acoustique/mesures_par_corpus_classe.png`.


## C2, PCA et t-SNE (finetune)

- Hypothèses visées : H1 à H4 (les nuages se regroupent-ils par corpus, langue ou plateforme plutôt que par classe ?).
- Standardisation et PCA ajustées sur ASVspoof seulement (50 composantes au plus), autres corpus projetés.
- Extraits : asv19_eval 6000, asv19_train 5580, itw 6000, mlitw 6000.
- « Var. gardée » = part de la variance d'un corpus (centré sur lui-même) contenue dans le sous-espace des
  composantes d'ASVspoof. Aucun intervalle n'est calculé pour ces parts.

| Représentation | Var. ASV 2 CP | Var. ASV 10 CP | Var. ASV toutes CP | Var. gardée asv19_eval | Var. gardée asv19_train | Var. gardée itw | Var. gardée mlitw |
|---|---|---|---|---|---|---|---|
| l8 | 60.3 | 74.2 | 87.4 | 85.7 | 88.5 | 61.9 | 48.4 |
| l24 | 84.4 | 92.7 | 97.1 | 96.9 | 97.3 | 87.0 | 79.1 |
| aasist | 96.1 | 99.2 | 100.0 | 99.9 | 100.0 | 99.7 | 99.3 |

- Figures : `outputs/analyse_diagnostic/C2_pca_tsne/finetune/pca_tsne_<rep>.png`, `outputs/analyse_diagnostic/C2_pca_tsne/finetune/variance_expliquee.png`.


## C2, PCA et t-SNE (pretrained)

- Hypothèses visées : H1 à H4 (les nuages se regroupent-ils par corpus, langue ou plateforme plutôt que par classe ?).
- Standardisation et PCA ajustées sur ASVspoof seulement (50 composantes au plus), autres corpus projetés.
- Extraits : asv19_eval 6000, asv19_train 5580, itw 6000, mlitw 6000.
- « Var. gardée » = part de la variance d'un corpus (centré sur lui-même) contenue dans le sous-espace des
  composantes d'ASVspoof. Aucun intervalle n'est calculé pour ces parts.

| Représentation | Var. ASV 2 CP | Var. ASV 10 CP | Var. ASV toutes CP | Var. gardée asv19_eval | Var. gardée asv19_train | Var. gardée itw | Var. gardée mlitw |
|---|---|---|---|---|---|---|---|
| l8 | 29.0 | 48.2 | 72.5 | 72.5 | 72.2 | 46.6 | 38.6 |
| l24 | 50.6 | 75.4 | 89.5 | 89.1 | 89.9 | 83.6 | 78.8 |

- Figures : `outputs/analyse_diagnostic/C2_pca_tsne/pretrained/pca_tsne_<rep>.png`, `outputs/analyse_diagnostic/C2_pca_tsne/pretrained/variance_expliquee.png`.


## C3, sondes linéaires (finetune)

- Hypothèses visées : S1 et décomposition (écart de domaine en général), S2 contre S3 (biais de source),
  S4 (H1 plateforme et H2 langue encodées dans les représentations).
- Régression logistique, standardisation ajustée sur l'entraînement seul, classes pondérées. S1 entraînée sur
  5580 extraits d'ASVspoof train. S2, S3 et S4 : validation croisée à 5 plis groupés par locuteur sur
  ML-ITW diagnostic (6000 extraits). IC 95 % : bootstrap sur les locuteurs des scores de test (1000 tirages),
  sans la variabilité de l'ajustement.
- Si S3 approche S2, la sonde S2 peut s'appuyer sur la source plutôt que sur la synthèse.

| Sonde | Repr. | Test | Vrais / faux | Locuteurs | EER % [IC] | AUC % [IC] | Note |
|---|---|---|---|---|---|---|---|
| S1 | conv | asv19_eval | 3000 / 3000 | 67 | 18.6 [16.4 ; 20.8] | 88.0 [85.7 ; 90.0] |  |
| S1 | conv | itw | 3000 / 3000 | 54 | 44.8 [39.0 ; 51.2] | 56.1 [47.7 ; 64.5] |  |
| S1 | conv | mlitw | 3000 / 3000 | 109 | 43.6 [37.2 ; 51.0] | 59.4 [49.9 ; 68.1] |  |
| S2 | conv | mlitw (VC 5 plis) | 3000 / 3000 | 109 | 24.2 [20.1 ; 29.4] | 82.2 [76.6 ; 86.7] |  |
| S1 | l4 | asv19_eval | 3000 / 3000 | 67 | 0.9 [0.5 ; 1.5] | 99.8 [99.5 ; 99.9] |  |
| S1 | l4 | itw | 3000 / 3000 | 54 | 39.3 [33.6 ; 44.6] | 63.8 [56.9 ; 71.2] |  |
| S1 | l4 | mlitw | 3000 / 3000 | 109 | 35.4 [28.1 ; 44.1] | 67.1 [56.8 ; 76.3] |  |
| S2 | l4 | mlitw (VC 5 plis) | 3000 / 3000 | 109 | 18.4 [14.6 ; 23.7] | 88.7 [83.8 ; 92.3] |  |
| S1 | l8 | asv19_eval | 3000 / 3000 | 67 | 1.1 [0.8 ; 1.4] | 100.0 [99.9 ; 100.0] |  |
| S1 | l8 | itw | 3000 / 3000 | 54 | 15.0 [11.6 ; 18.3] | 92.5 [89.8 ; 95.0] |  |
| S1 | l8 | mlitw | 3000 / 3000 | 109 | 40.8 [34.8 ; 46.4] | 62.3 [54.9 ; 70.5] |  |
| S2 | l8 | mlitw (VC 5 plis) | 3000 / 3000 | 109 | 15.4 [11.6 ; 19.4] | 92.1 [88.6 ; 94.9] |  |
| S1 | l12 | asv19_eval | 3000 / 3000 | 67 | 1.2 [0.9 ; 1.5] | 99.9 [99.9 ; 100.0] |  |
| S1 | l12 | itw | 3000 / 3000 | 54 | 12.8 [10.0 ; 16.0] | 94.3 [92.1 ; 96.4] |  |
| S1 | l12 | mlitw | 3000 / 3000 | 109 | 45.7 [38.2 ; 51.3] | 56.6 [48.1 ; 66.2] |  |
| S2 | l12 | mlitw (VC 5 plis) | 3000 / 3000 | 109 | 15.7 [11.5 ; 20.1] | 91.5 [87.5 ; 94.5] |  |
| S1 | l16 | asv19_eval | 3000 / 3000 | 67 | 1.0 [0.8 ; 1.3] | 100.0 [99.9 ; 100.0] |  |
| S1 | l16 | itw | 3000 / 3000 | 54 | 10.9 [8.2 ; 13.8] | 95.6 [93.8 ; 97.3] |  |
| S1 | l16 | mlitw | 3000 / 3000 | 109 | 44.8 [37.6 ; 51.6] | 58.0 [49.3 ; 67.3] |  |
| S2 | l16 | mlitw (VC 5 plis) | 3000 / 3000 | 109 | 14.2 [11.1 ; 17.5] | 93.4 [90.5 ; 95.6] |  |
| S1 | l20 | asv19_eval | 3000 / 3000 | 67 | 0.8 [0.5 ; 1.1] | 100.0 [100.0 ; 100.0] |  |
| S1 | l20 | itw | 3000 / 3000 | 54 | 10.8 [7.8 ; 13.5] | 95.4 [93.6 ; 97.1] |  |
| S1 | l20 | mlitw | 3000 / 3000 | 109 | 46.8 [39.4 ; 53.4] | 55.2 [46.3 ; 64.7] |  |
| S2 | l20 | mlitw (VC 5 plis) | 3000 / 3000 | 109 | 14.0 [11.1 ; 17.7] | 93.0 [89.9 ; 95.1] |  |
| S1 | l24 | asv19_eval | 3000 / 3000 | 67 | 0.1 [0.0 ; 0.3] | 100.0 [100.0 ; 100.0] |  |
| S1 | l24 | itw | 3000 / 3000 | 54 | 14.5 [11.3 ; 18.3] | 92.0 [88.3 ; 95.2] |  |
| S1 | l24 | mlitw | 3000 / 3000 | 109 | 44.5 [37.0 ; 50.6] | 58.0 [49.9 ; 67.0] |  |
| S2 | l24 | mlitw (VC 5 plis) | 3000 / 3000 | 109 | 15.1 [12.1 ; 18.8] | 91.9 [88.7 ; 94.0] |  |
| S1 | aasist | asv19_eval | 3000 / 3000 | 67 | 0.1 [0.0 ; 0.2] | 100.0 [100.0 ; 100.0] |  |
| S1 | aasist | itw | 3000 / 3000 | 54 | 17.0 [13.3 ; 21.4] | 90.0 [86.2 ; 93.5] |  |
| S1 | aasist | mlitw | 3000 / 3000 | 109 | 43.3 [36.3 ; 50.0] | 58.2 [49.8 ; 66.7] |  |
| S2 | aasist | mlitw (VC 5 plis) | 3000 / 3000 | 109 | 29.7 [23.4 ; 36.5] | 76.4 [68.4 ; 83.0] |  |
| S3 (7 mesures) | acoustique | mlitw (VC 5 plis) | 3000 / 3000 | 109 | 30.9 [24.6 ; 39.0] | 75.2 [65.5 ; 82.3] |  |
| S3+ (7 mesures + spectre) | acoustique | mlitw (VC 5 plis) | 3000 / 3000 | 109 | 29.3 [23.5 ; 35.9] | 77.4 [69.7 ; 84.0] |  |

### Décomposition à la Müller et coll. (2024)

Dureté = EER S2 − EER S1 sur ASVspoof eval. Différence = EER S1 sur ML-ITW − EER S2.

| Repr. | EER S1 ASV % | EER S1 ML-ITW % | EER S2 % | Dureté (pts) [IC] | Différence (pts) [IC] |
|---|---|---|---|---|---|
| conv | 18.6 | 43.6 | 24.2 | 5.5 [0.9 ; 12.2] | 19.5 [12.2 ; 26.4] |
| l4 | 0.9 | 35.4 | 18.4 | 17.6 [13.1 ; 23.0] | 16.9 [8.3 ; 25.7] |
| l8 | 1.1 | 40.8 | 15.4 | 14.3 [10.4 ; 18.4] | 25.4 [18.8 ; 31.9] |
| l12 | 1.2 | 45.7 | 15.7 | 14.5 [10.5 ; 18.8] | 30.0 [21.5 ; 37.5] |
| l16 | 1.0 | 44.8 | 14.2 | 13.1 [9.9 ; 16.6] | 30.6 [22.4 ; 38.3] |
| l20 | 0.8 | 46.8 | 14.0 | 13.3 [10.3 ; 16.8] | 32.7 [24.2 ; 40.3] |
| l24 | 0.1 | 44.5 | 15.1 | 15.0 [11.8 ; 18.4] | 29.4 [21.9 ; 36.0] |
| aasist | 0.1 | 43.3 | 29.7 | 29.6 [23.5 ; 35.8] | 13.6 [5.6 ; 21.3] |

### S4, langue et plateforme

| Repr. | Cible | Classes gardées | n | Exactitude équilibrée % [IC] | Hasard % | Classes écartées (< 5 locuteurs) |
|---|---|---|---|---|---|---|
| conv | language | 5 | 3794 | 37.2 [30.4 ; 44.0] | 20.0 | french, german, hebrew, hindi, hungarian, korean, russian, spanish, ukrainian |
| conv | platform | 7 | 6000 | 42.0 [34.0 ; 50.1] | 14.3 |  |
| l4 | language | 5 | 3794 | 73.5 [61.8 ; 80.6] | 20.0 | french, german, hebrew, hindi, hungarian, korean, russian, spanish, ukrainian |
| l4 | platform | 7 | 6000 | 43.8 [35.1 ; 54.0] | 14.3 |  |
| l8 | language | 5 | 3794 | 87.9 [79.9 ; 91.9] | 20.0 | french, german, hebrew, hindi, hungarian, korean, russian, spanish, ukrainian |
| l8 | platform | 7 | 6000 | 48.0 [40.0 ; 56.6] | 14.3 |  |
| l12 | language | 5 | 3794 | 93.4 [88.5 ; 95.5] | 20.0 | french, german, hebrew, hindi, hungarian, korean, russian, spanish, ukrainian |
| l12 | platform | 7 | 6000 | 46.4 [38.0 ; 55.2] | 14.3 |  |
| l16 | language | 5 | 3794 | 91.3 [85.6 ; 93.8] | 20.0 | french, german, hebrew, hindi, hungarian, korean, russian, spanish, ukrainian |
| l16 | platform | 7 | 6000 | 46.0 [38.0 ; 54.4] | 14.3 |  |
| l20 | language | 5 | 3794 | 84.2 [74.2 ; 88.0] | 20.0 | french, german, hebrew, hindi, hungarian, korean, russian, spanish, ukrainian |
| l20 | platform | 7 | 6000 | 46.1 [37.4 ; 54.2] | 14.3 |  |
| l24 | language | 5 | 3794 | 80.3 [71.4 ; 84.6] | 20.0 | french, german, hebrew, hindi, hungarian, korean, russian, spanish, ukrainian |
| l24 | platform | 7 | 6000 | 43.3 [35.5 ; 52.1] | 14.3 |  |
| aasist | language | 5 | 3794 | 41.0 [33.6 ; 44.9] | 20.0 | french, german, hebrew, hindi, hungarian, korean, russian, spanish, ukrainian |
| aasist | platform | 7 | 6000 | 33.3 [27.1 ; 37.1] | 14.3 |  |

- Figure : `outputs/analyse_diagnostic/C3_sondes/finetune/sondes_eer_par_couche.png`.


## C3, sondes linéaires (pretrained)

- Hypothèses visées : S1 et décomposition (écart de domaine en général), S2 contre S3 (biais de source),
  S4 (H1 plateforme et H2 langue encodées dans les représentations).
- Régression logistique, standardisation ajustée sur l'entraînement seul, classes pondérées. S1 entraînée sur
  5580 extraits d'ASVspoof train. S2, S3 et S4 : validation croisée à 5 plis groupés par locuteur sur
  ML-ITW diagnostic (6000 extraits). IC 95 % : bootstrap sur les locuteurs des scores de test (1000 tirages),
  sans la variabilité de l'ajustement.
- Si S3 approche S2, la sonde S2 peut s'appuyer sur la source plutôt que sur la synthèse.

| Sonde | Repr. | Test | Vrais / faux | Locuteurs | EER % [IC] | AUC % [IC] | Note |
|---|---|---|---|---|---|---|---|
| S1 | conv | asv19_eval | 3000 / 3000 | 67 | 18.6 [16.6 ; 20.7] | 88.0 [85.7 ; 90.0] |  |
| S1 | conv | itw | 3000 / 3000 | 54 | 44.2 [38.4 ; 50.5] | 56.0 [47.6 ; 64.5] |  |
| S1 | conv | mlitw | 3000 / 3000 | 109 | 44.7 [38.2 ; 52.3] | 57.9 [48.2 ; 66.9] |  |
| S2 | conv | mlitw (VC 5 plis) | 3000 / 3000 | 109 | 24.1 [20.1 ; 29.5] | 82.4 [76.6 ; 86.8] |  |
| S1 | l4 | asv19_eval | 3000 / 3000 | 67 | 0.9 [0.5 ; 1.6] | 99.7 [99.5 ; 99.9] |  |
| S1 | l4 | itw | 3000 / 3000 | 54 | 39.8 [33.7 ; 45.5] | 64.2 [56.7 ; 71.8] |  |
| S1 | l4 | mlitw | 3000 / 3000 | 109 | 34.9 [27.5 ; 43.6] | 68.6 [58.7 ; 77.5] |  |
| S2 | l4 | mlitw (VC 5 plis) | 3000 / 3000 | 109 | 18.2 [14.2 ; 23.0] | 88.9 [84.3 ; 92.3] |  |
| S1 | l8 | asv19_eval | 3000 / 3000 | 67 | 0.9 [0.6 ; 1.2] | 100.0 [99.9 ; 100.0] |  |
| S1 | l8 | itw | 3000 / 3000 | 54 | 36.0 [30.2 ; 41.4] | 68.6 [61.6 ; 76.0] |  |
| S1 | l8 | mlitw | 3000 / 3000 | 109 | 35.0 [29.1 ; 41.4] | 69.8 [62.1 ; 76.9] |  |
| S2 | l8 | mlitw (VC 5 plis) | 3000 / 3000 | 109 | 15.1 [11.3 ; 19.0] | 92.4 [88.9 ; 95.0] |  |
| S1 | l12 | asv19_eval | 3000 / 3000 | 67 | 1.7 [1.2 ; 2.2] | 99.8 [99.7 ; 99.9] |  |
| S1 | l12 | itw | 3000 / 3000 | 54 | 33.2 [27.9 ; 39.2] | 70.1 [62.8 ; 77.2] |  |
| S1 | l12 | mlitw | 3000 / 3000 | 109 | 39.9 [34.5 ; 45.0] | 63.9 [56.6 ; 71.1] |  |
| S2 | l12 | mlitw (VC 5 plis) | 3000 / 3000 | 109 | 15.7 [11.9 ; 20.2] | 91.9 [88.1 ; 94.8] |  |
| S1 | l16 | asv19_eval | 3000 / 3000 | 67 | 2.1 [1.7 ; 2.8] | 99.7 [99.5 ; 99.8] |  |
| S1 | l16 | itw | 3000 / 3000 | 54 | 30.8 [25.6 ; 36.5] | 74.3 [67.9 ; 80.7] |  |
| S1 | l16 | mlitw | 3000 / 3000 | 109 | 44.1 [36.8 ; 51.1] | 59.5 [50.8 ; 68.5] |  |
| S2 | l16 | mlitw (VC 5 plis) | 3000 / 3000 | 109 | 16.1 [11.9 ; 20.5] | 92.2 [88.2 ; 95.1] |  |
| S1 | l20 | asv19_eval | 3000 / 3000 | 67 | 1.9 [1.3 ; 2.4] | 99.8 [99.7 ; 99.9] |  |
| S1 | l20 | itw | 3000 / 3000 | 54 | 29.9 [24.9 ; 35.3] | 75.9 [69.5 ; 81.8] |  |
| S1 | l20 | mlitw | 3000 / 3000 | 109 | 51.6 [43.9 ; 59.7] | 46.6 [36.9 ; 56.6] |  |
| S2 | l20 | mlitw (VC 5 plis) | 3000 / 3000 | 109 | 14.9 [11.8 ; 19.2] | 92.3 [89.0 ; 94.6] |  |
| S1 | l24 | asv19_eval | 3000 / 3000 | 67 | 1.9 [1.4 ; 2.3] | 99.8 [99.7 ; 99.9] |  |
| S1 | l24 | itw | 3000 / 3000 | 54 | 25.3 [20.6 ; 29.9] | 82.2 [77.4 ; 87.2] |  |
| S1 | l24 | mlitw | 3000 / 3000 | 109 | 48.4 [42.0 ; 54.5] | 52.3 [44.2 ; 60.9] |  |
| S2 | l24 | mlitw (VC 5 plis) | 3000 / 3000 | 109 | 15.1 [12.1 ; 18.3] | 92.1 [88.9 ; 94.5] |  |
| S3 (7 mesures) | acoustique | mlitw (VC 5 plis) | 3000 / 3000 | 109 | 30.9 [24.6 ; 39.0] | 75.2 [65.5 ; 82.3] |  |
| S3+ (7 mesures + spectre) | acoustique | mlitw (VC 5 plis) | 3000 / 3000 | 109 | 29.3 [23.5 ; 35.9] | 77.4 [69.7 ; 84.0] |  |

### Décomposition à la Müller et coll. (2024)

Dureté = EER S2 − EER S1 sur ASVspoof eval. Différence = EER S1 sur ML-ITW − EER S2.

| Repr. | EER S1 ASV % | EER S1 ML-ITW % | EER S2 % | Dureté (pts) [IC] | Différence (pts) [IC] |
|---|---|---|---|---|---|
| conv | 18.6 | 44.7 | 24.1 | 5.5 [0.8 ; 12.0] | 20.6 [12.8 ; 28.1] |
| l4 | 0.9 | 34.9 | 18.2 | 17.2 [12.9 ; 22.3] | 16.8 [8.0 ; 25.3] |
| l8 | 0.9 | 35.0 | 15.1 | 14.2 [10.5 ; 18.2] | 19.9 [12.0 ; 27.1] |
| l12 | 1.7 | 39.9 | 15.7 | 14.1 [10.1 ; 18.4] | 24.2 [17.3 ; 30.3] |
| l16 | 2.1 | 44.1 | 16.1 | 14.0 [9.7 ; 18.1] | 28.0 [18.8 ; 36.7] |
| l20 | 1.9 | 51.6 | 14.9 | 13.0 [9.9 ; 17.1] | 36.6 [27.4 ; 45.7] |
| l24 | 1.9 | 48.4 | 15.1 | 13.2 [10.2 ; 16.8] | 33.3 [25.8 ; 41.2] |

### S4, langue et plateforme

| Repr. | Cible | Classes gardées | n | Exactitude équilibrée % [IC] | Hasard % | Classes écartées (< 5 locuteurs) |
|---|---|---|---|---|---|---|
| conv | language | 5 | 3794 | 37.1 [30.5 ; 44.3] | 20.0 | french, german, hebrew, hindi, hungarian, korean, russian, spanish, ukrainian |
| conv | platform | 7 | 6000 | 41.3 [33.2 ; 49.3] | 14.3 |  |
| l4 | language | 5 | 3794 | 74.0 [62.5 ; 80.8] | 20.0 | french, german, hebrew, hindi, hungarian, korean, russian, spanish, ukrainian |
| l4 | platform | 7 | 6000 | 43.6 [34.5 ; 53.9] | 14.3 |  |
| l8 | language | 5 | 3794 | 90.7 [81.4 ; 94.0] | 20.0 | french, german, hebrew, hindi, hungarian, korean, russian, spanish, ukrainian |
| l8 | platform | 7 | 6000 | 47.5 [39.8 ; 56.1] | 14.3 |  |
| l12 | language | 5 | 3794 | 94.8 [89.4 ; 96.5] | 20.0 | french, german, hebrew, hindi, hungarian, korean, russian, spanish, ukrainian |
| l12 | platform | 7 | 6000 | 47.7 [39.8 ; 55.8] | 14.3 |  |
| l16 | language | 5 | 3794 | 93.7 [87.7 ; 95.9] | 20.0 | french, german, hebrew, hindi, hungarian, korean, russian, spanish, ukrainian |
| l16 | platform | 7 | 6000 | 49.0 [41.1 ; 58.0] | 14.3 |  |
| l20 | language | 5 | 3794 | 87.3 [76.2 ; 91.4] | 20.0 | french, german, hebrew, hindi, hungarian, korean, russian, spanish, ukrainian |
| l20 | platform | 7 | 6000 | 46.7 [38.4 ; 55.4] | 14.3 |  |
| l24 | language | 5 | 3794 | 82.5 [71.0 ; 87.3] | 20.0 | french, german, hebrew, hindi, hungarian, korean, russian, spanish, ukrainian |
| l24 | platform | 7 | 6000 | 43.7 [35.8 ; 52.1] | 14.3 |  |

- Figure : `outputs/analyse_diagnostic/C3_sondes/pretrained/sondes_eer_par_couche.png`.


## C4, groupes d'erreurs sur ML-ITW (finetune)

- Hypothèses visées : H1 à H4 (les erreurs se concentrent-elles dans des groupes d'une langue, d'une plateforme ou d'un locuteur ?).
- ML-ITW diagnostic, sous-échantillon C1 (6000 extraits). Standardisation, PCA 50, k-means k = 10, graine 7030.
- Erreurs du modèle au seuil EER d'ASVspoof (1.727). Sans intervalle de confiance.

### Représentation l8

| Groupe | Vrais / faux | Erreur % | FR % | FA % | EER interne % | Locuteurs (part du 1er) | Langues | Plateformes | Note |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 307 / 4 | 98.7 | 100.0 | 0.0 | 70.9 | 10 (90 %) | hungarian 90 %, turkish 3 %, japanese 3 % | x 92 %, facebook 5 %, youtube 3 % | petit effectif |
| 5 | 387 / 22 | 94.6 | 100.0 | 0.0 | 29.7 | 35 (41 %) | french 41 %, japanese 27 %, russian 12 % | x 58 %, youtube 19 %, facebook 17 % | petit effectif |
| 1 | 798 / 89 | 89.6 | 99.6 | 0.0 | 51.9 | 56 (29 %) | spanish 29 %, russian 21 %, german 13 % | x 49 %, facebook 40 %, youtube 7 % | petit effectif |
| 3 | 703 / 289 | 69.2 | 97.2 | 1.0 | 56.5 | 56 (24 %) | german 31 %, turkish 22 %, english 17 % | facebook 42 %, x 32 %, bilibili 16 % |  |
| 8 | 12 / 60 | 30.6 | 91.7 | 18.3 | 33.3 | 9 (62 %) | chinese 65 %, german 15 %, japanese 12 % | bilibili 65 %, facebook 17 %, youtube 11 % | petit effectif |
| 2 | 267 / 638 | 29.5 | 100.0 | 0.0 | 49.5 | 84 (25 %) | english 42 %, chinese 26 %, portuguese 8 % | x 37 %, bilibili 20 %, facebook 18 % |  |
| 6 | 328 / 841 | 29.3 | 97.3 | 2.9 | 46.1 | 74 (9 %) | english 47 %, chinese 18 %, korean 14 % | youtube 31 %, rednote 19 %, bilibili 19 % |  |
| 7 | 92 / 277 | 24.9 | 100.0 | 0.0 | 48.5 | 53 (14 %) | chinese 58 %, english 11 %, portuguese 11 % | bilibili 27 %, x 25 %, facebook 17 % | petit effectif |
| 9 | 85 / 308 | 24.2 | 100.0 | 3.2 | 54.7 | 48 (12 %) | english 38 %, chinese 30 %, korean 13 % | rednote 35 %, youtube 21 %, bilibili 19 % | petit effectif |
| 4 | 21 / 472 | 4.3 | 100.0 | 0.0 | 47.1 | 37 (18 %) | chinese 84 %, english 10 %, spanish 2 % | rednote 49 %, douyin 40 %, youtube 3 % | petit effectif |
### Représentation l24

| Groupe | Vrais / faux | Erreur % | FR % | FA % | EER interne % | Locuteurs (part du 1er) | Langues | Plateformes | Note |
|---|---|---|---|---|---|---|---|---|---|
| 5 | 144 / 22 | 86.7 | 100.0 | 0.0 | 54.7 | 21 (64 %) | french 64 %, chinese 12 %, hungarian 11 % | x 78 %, bilibili 11 %, youtube 5 % | petit effectif |
| 9 | 23 / 43 | 63.6 | 8.7 | 93.0 | 52.8 | 19 (17 %) | english 62 %, german 27 %, spanish 5 % | facebook 30 %, youtube 26 %, rednote 15 % | petit effectif |
| 3 | 874 / 562 | 60.9 | 100.0 | 0.0 | 43.9 | 83 (15 %) | chinese 20 %, english 19 %, hungarian 15 % | x 48 %, facebook 22 %, bilibili 12 % |  |
| 0 | 713 / 512 | 58.2 | 100.0 | 0.0 | 52.9 | 83 (8 %) | english 27 %, german 15 %, spanish 10 % | x 35 %, facebook 26 %, youtube 16 % |  |
| 4 | 242 / 209 | 53.7 | 100.0 | 0.0 | 55.9 | 62 (12 %) | english 35 %, turkish 15 %, german 10 % | facebook 31 %, x 29 %, youtube 21 % |  |
| 2 | 152 / 145 | 51.2 | 100.0 | 0.0 | 57.2 | 52 (14 %) | english 33 %, german 21 %, korean 14 % | youtube 30 %, facebook 22 %, x 21 % |  |
| 8 | 39 / 39 | 50.0 | 100.0 | 0.0 | 44.9 | 13 (35 %) | chinese 36 %, french 35 %, english 13 % | bilibili 38 %, x 36 %, youtube 10 % | petit effectif |
| 6 | 73 / 72 | 47.6 | 83.6 | 11.1 | 45.5 | 32 (12 %) | english 53 %, german 12 %, spanish 10 % | youtube 31 %, facebook 29 %, bilibili 17 % | petit effectif |
| 7 | 473 / 576 | 45.1 | 100.0 | 0.0 | 48.9 | 91 (8 %) | english 26 %, chinese 24 %, german 14 % | facebook 24 %, x 20 %, bilibili 19 % |  |
| 1 | 267 / 820 | 24.6 | 100.0 | 0.0 | 45.0 | 88 (9 %) | chinese 58 %, english 12 %, portuguese 10 % | rednote 31 %, douyin 19 %, x 16 % |  |
### Représentation aasist

| Groupe | Vrais / faux | Erreur % | FR % | FA % | EER interne % | Locuteurs (part du 1er) | Langues | Plateformes | Note |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 16 / 36 | 69.2 | 0.0 | 100.0 | 46.9 | 15 (21 %) | english 67 %, german 27 %, turkish 2 % | facebook 33 %, youtube 29 %, rednote 17 % | petit effectif |
| 4 | 881 / 627 | 58.4 | 100.0 | 0.0 | 47.6 | 99 (10 %) | english 25 %, chinese 16 %, spanish 12 % | x 41 %, facebook 22 %, youtube 15 % |  |
| 9 | 585 / 437 | 57.2 | 100.0 | 0.0 | 53.8 | 83 (9 %) | english 27 %, german 18 %, chinese 12 % | facebook 28 %, x 28 %, youtube 16 % |  |
| 3 | 241 / 220 | 52.3 | 100.0 | 0.0 | 55.3 | 65 (13 %) | english 29 %, german 19 %, turkish 10 % | facebook 28 %, x 25 %, youtube 19 % |  |
| 2 | 56 / 55 | 50.5 | 100.0 | 0.0 | 52.3 | 37 (13 %) | english 35 %, german 14 %, chinese 13 % | youtube 25 %, x 23 %, facebook 20 % | petit effectif |
| 6 | 25 / 26 | 49.0 | 100.0 | 0.0 | 47.1 | 27 (12 %) | english 53 %, turkish 12 %, spanish 8 % | x 25 %, facebook 24 %, youtube 24 % | petit effectif |
| 8 | 114 / 122 | 48.3 | 100.0 | 0.0 | 53.4 | 48 (9 %) | english 32 %, german 16 %, chinese 14 % | youtube 26 %, x 24 %, facebook 20 % |  |
| 5 | 19 / 12 | 45.2 | 10.5 | 100.0 | 58.1 | 10 (32 %) | english 58 %, german 32 %, spanish 10 % | facebook 45 %, youtube 32 %, x 10 % | petit effectif |
| 7 | 38 / 51 | 42.7 | 100.0 | 0.0 | 50.5 | 26 (11 %) | english 48 %, german 12 %, japanese 10 % | youtube 27 %, facebook 26 %, bilibili 24 % | petit effectif |
| 0 | 1025 / 1414 | 42.0 | 100.0 | 0.0 | 43.3 | 102 (7 %) | chinese 39 %, english 16 %, portuguese 9 % | x 30 %, rednote 20 %, facebook 17 % |  |


## C4, groupes d'erreurs sur ML-ITW (pretrained)

- Hypothèses visées : H1 à H4 (les erreurs se concentrent-elles dans des groupes d'une langue, d'une plateforme ou d'un locuteur ?).
- ML-ITW diagnostic, sous-échantillon C1 (6000 extraits). Standardisation, PCA 50, k-means k = 10, graine 7030.
- Erreurs du modèle au seuil EER d'ASVspoof (1.727). Sans intervalle de confiance.

### Représentation l8

| Groupe | Vrais / faux | Erreur % | FR % | FA % | EER interne % | Locuteurs (part du 1er) | Langues | Plateformes | Note |
|---|---|---|---|---|---|---|---|---|---|
| 9 | 294 / 1 | 99.7 | 100.0 | 0.0 | 92.9 | 5 (95 %) | hungarian 95 %, turkish 3 %, portuguese 2 % | x 96 %, facebook 4 % | petit effectif |
| 2 | 638 / 63 | 90.6 | 99.5 | 0.0 | 53.2 | 43 (25 %) | french 26 %, russian 21 %, japanese 20 % | x 52 %, facebook 26 %, youtube 18 % | petit effectif |
| 4 | 1151 / 113 | 90.3 | 99.2 | 0.0 | 45.9 | 53 (17 %) | german 22 %, spanish 18 %, turkish 18 % | facebook 48 %, x 45 %, youtube 3 % |  |
| 5 | 573 / 565 | 50.0 | 99.3 | 0.0 | 29.4 | 84 (14 %) | chinese 52 %, korean 20 %, japanese 8 % | bilibili 31 %, youtube 29 %, x 15 % |  |
| 8 | 11 / 58 | 30.4 | 90.9 | 19.0 | 31.1 | 7 (65 %) | chinese 65 %, german 16 %, japanese 13 % | bilibili 68 %, facebook 17 %, youtube 12 % | petit effectif |
| 3 | 129 / 318 | 30.2 | 99.2 | 2.2 | 48.4 | 54 (10 %) | chinese 31 %, english 29 %, korean 19 % | rednote 30 %, youtube 29 %, bilibili 15 % |  |
| 1 | 134 / 631 | 17.5 | 88.8 | 2.4 | 33.0 | 41 (34 %) | english 87 %, german 7 %, turkish 3 % | x 40 %, facebook 23 %, youtube 18 % |  |
| 0 | 37 / 570 | 8.2 | 100.0 | 2.3 | 62.4 | 39 (19 %) | english 67 %, spanish 17 %, portuguese 6 % | bilibili 33 %, rednote 23 %, x 18 % | petit effectif |
| 7 | 32 / 558 | 5.6 | 100.0 | 0.2 | 39.9 | 34 (16 %) | chinese 92 %, japanese 2 %, portuguese 2 % | rednote 54 %, douyin 40 %, facebook 2 % | petit effectif |
| 6 | 1 / 123 | 1.6 | 100.0 | 0.8 | 94.7 | 3 (90 %) | german 90 %, hebrew 10 %, english 1 % | facebook 90 %, x 10 % | petit effectif |
### Représentation l24

| Groupe | Vrais / faux | Erreur % | FR % | FA % | EER interne % | Locuteurs (part du 1er) | Langues | Plateformes | Note |
|---|---|---|---|---|---|---|---|---|---|
| 5 | 315 / 62 | 85.4 | 100.0 | 11.3 | 50.4 | 37 (39 %) | french 40 %, hungarian 22 %, english 7 % | x 73 %, facebook 13 %, youtube 8 % | petit effectif |
| 4 | 314 / 192 | 62.1 | 98.4 | 2.6 | 46.7 | 79 (11 %) | english 26 %, turkish 16 %, chinese 13 % | x 44 %, facebook 23 %, youtube 13 % |  |
| 8 | 414 / 300 | 57.8 | 98.6 | 1.7 | 46.2 | 81 (15 %) | english 22 %, russian 16 %, chinese 16 % | x 42 %, facebook 23 %, youtube 15 % |  |
| 7 | 405 / 302 | 57.3 | 98.8 | 1.7 | 44.4 | 86 (11 %) | english 30 %, chinese 18 %, spanish 12 % | x 44 %, facebook 21 %, youtube 14 % |  |
| 3 | 395 / 431 | 47.7 | 99.5 | 0.2 | 44.2 | 87 (5 %) | chinese 28 %, english 18 %, german 9 % | x 24 %, facebook 23 %, rednote 17 % |  |
| 6 | 314 / 404 | 44.0 | 97.8 | 2.2 | 47.5 | 81 (11 %) | english 29 %, chinese 25 %, german 19 % | facebook 23 %, rednote 22 %, bilibili 18 % |  |
| 2 | 488 / 682 | 41.5 | 98.6 | 0.7 | 44.1 | 95 (8 %) | chinese 31 %, english 20 %, german 14 % | facebook 25 %, rednote 22 %, x 16 % |  |
| 1 | 199 / 319 | 39.6 | 100.0 | 1.9 | 39.8 | 59 (18 %) | english 35 %, chinese 27 %, hungarian 11 % | x 39 %, bilibili 23 %, youtube 17 % |  |
| 9 | 21 / 47 | 35.3 | 95.2 | 8.5 | 62.9 | 11 (60 %) | chinese 62 %, japanese 19 %, german 6 % | bilibili 62 %, youtube 19 %, facebook 10 % | petit effectif |
| 0 | 135 / 261 | 34.3 | 100.0 | 0.4 | 42.9 | 70 (12 %) | chinese 31 %, english 26 %, german 17 % | facebook 24 %, bilibili 20 %, rednote 19 % |  |
