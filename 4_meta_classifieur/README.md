# 4. Méta-classifieur multi-experts

Code, résultats de synthèse et figures permettant de reproduire l'évaluation du méta-classifieur multi-experts sur ML-ITW (24 529 extraits, 180 locuteurs) et In-the-Wild (1 500 extraits).

Le protocole suit [`splits/mlitw_speaker_split.csv`](../splits/mlitw_speaker_split.csv) (normalisation Unicode NFC, 110 locuteurs *diagnostic*, 70 locuteurs *finale*, bootstrap apparié par locuteur à 1 000 tirages, graine `7030`). Les modèles acoustiques `E1` sont décrits dans [`docs/MODELES.md`](../docs/MODELES.md).

## Contenu

```text
4_meta_classifieur/
├── README.md
├── scripts/
│   ├── extract_aux_features.py    # Descripteurs E2A (Silero VAD + RMS), E2B (FFT) et E3 (Whisper-tiny)
│   ├── xlsr_layer8_model.py       # Chargeur PyTorch/ONNX FP32 pour XLS-R couche 8 + comité de 25 MLP
│   ├── extract_e1_new_models.py   # Scores E1 (ML-ITW 24k, glissant > 6 s, l8, ITW 1 500)
│   ├── run_meta_experiments.py    # Expériences A–D (IC 95 % bootstrap par locuteur)
│   └── generate_figures.py        # Génération des 4 figures PNG (300 DPI)
├── resultats/                     # 15 CSV de synthèse
└── figures/                       # 4 figures PNG (fig_meta_synthese_article.png en anglais)
```

Les poids `.pth`, fichiers audio, caches `.npz`/`.onnx` et CSV bruts par extrait (24 529 lignes) ne sont pas inclus dans ce dépôt.

## Résultats principaux

| Expérience | Résumé (EER %, IC 95 %) | Fichier |
|---|---|---|
| Validation `f5eleven_s1235` | Complet **18,94 %** (réf. 18,9), diagnostic **16,69 %** (réf. 16,7), finale **21,45 %** (réf. 21,4), ITW 1,5k **6,00 %** | `scripts/extract_e1_new_models.py` |
| Fuite locuteur (CV aléat. vs GroupKFold) | Tak LA **+6,87 pts**, `sc_aug` **+3,40**, `coupe8_C2` **+3,71**, `f5eleven` **+1,40** | [`resultats/expA_fuite_locuteur.csv`](resultats/expA_fuite_locuteur.csv), [`figures/fig_fuite_locuteur.png`](figures/fig_fuite_locuteur.png) |
| Rendement décroissant (24k, GBDT 15 v.) | Tak LA **−15,31** [−22,03 ; −8,66], `sc_aug` **−3,77**, `coupe8_C2` **−2,18**, `f5eleven` **−0,17** [−1,49 ; +1,36] (Monotone 13 v. : **18,56 %**) | [`resultats/expA_progression_et_architectures.csv`](resultats/expA_progression_et_architectures.csv), [`resultats/expA_diag_vers_finale.csv`](resultats/expA_diag_vers_finale.csv) |
| Fusion multi-E1 | Sans étiquettes (z-score) : +2,06 pts ; supervisé `Diag→Finale` : **20,31 %** (−1,13 [−1,89 ; +0,03]) ; calibré ITW : **24,11 %** (+5,18) | [`resultats/expA_multi_e1.csv`](resultats/expA_multi_e1.csv) |
| Extraits > 6 s (`f5eleven`, fenêtres glissantes) | 4 s → glissant 0-shot : **21,79 → 19,06 %** (−2,74 [−4,22 ; −1,02]) sur 4,6k ; **20,97 → 18,80 %** (−2,17 [−5,20 ; −0,45]) sur finale (1,5k) ; GBDT ajouté en finale : **24,84 %** (+6,04) | [`resultats/expB_sliding_long6s.csv`](resultats/expB_sliding_long6s.csv), [`resultats/expB_sliding_long6s_finale.csv`](resultats/expB_sliding_long6s_finale.csv), [`figures/fig_duree_et_sliding_f5eleven.png`](figures/fig_duree_et_sliding_f5eleven.png) |
| Transfert hors-domaine (`f5eleven`) | LOLO (11 langues) : **+2,41 pts** avec Whisper, **+1,15** sans, **+0,44** monotone ; EN→10 langues : **+1,64** [+0,18 ; +2,86] ; LOPO : **+0,81** ; ITW→ML : aucun gain | [`resultats/expC_lolo_resume.csv`](resultats/expC_lolo_resume.csv), [`resultats/expC_en_vers_autres_langues.csv`](resultats/expC_en_vers_autres_langues.csv), [`resultats/expC_lopo_resume.csv`](resultats/expC_lopo_resume.csv), [`resultats/expC_zeroshot_itw_to_mlitw.csv`](resultats/expC_zeroshot_itw_to_mlitw.csv), [`figures/fig_meta_synthese_article.png`](figures/fig_meta_synthese_article.png) |
| Sondes couche 8 et *few-shot* (`f5eleven`) | Finale : **21,45 → 14,75 %** (−6,70 [−12,14 ; −2,14]) ; E2A/E3 saturent à 14,63 %. En *few-shot* (`k = 32` loc./classe), fusion sonde + méta LogReg : **16,08 %** | [`resultats/expD_plafond_multimodal.csv`](resultats/expD_plafond_multimodal.csv), [`resultats/expD_fewshot_sondes_vs_meta.csv`](resultats/expD_fewshot_sondes_vs_meta.csv), [`figures/fig_fewshot_sondes_vs_meta.png`](figures/fig_fewshot_sondes_vs_meta.png) |

*Note : conformément à `docs/MODELES.md`, les évaluations de `f5eleven_s1235` sur la partie finale sont exploratoires.*

## Reproduction

```bash
# 1. Descripteurs auxiliaires E2A, E2B et E3 (ML-ITW)
python 4_meta_classifieur/scripts/extract_aux_features.py \
  --data-dir <dossier_parquets_mlitw> \
  --out-csv work_meta/csv/aux_features_mlitw.csv

# 2. Scores E1 (ex. f5eleven_s1235), fenêtres glissantes > 6 s, couche 8 et ITW 1 500
python 4_meta_classifieur/scripts/extract_e1_new_models.py \
  --ckpt <f5eleven_s1235_MEILLEUR.pth> \
  --data-dir <dossier_parquets_mlitw> \
  --ref-csv <raw_features_mlitw_full_24k_alex_coupe8_c2.csv> \
  --itw-prev-csv <itw_external_1500.csv> \
  --cache-dir work_meta/cache \
  --out-dir work_meta/csv

# 3. Expériences A–D (génère resultats/*.csv)
python 4_meta_classifieur/scripts/run_meta_experiments.py \
  --csv-dir work_meta/csv \
  --cache-dir work_meta/cache

# 4. Figures PNG (génère figures/*.png ; fig_meta_synthese_article.png est en anglais)
python 4_meta_classifieur/scripts/generate_figures.py
```
