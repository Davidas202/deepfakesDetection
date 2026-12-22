# 4. Multi-expert meta-classifier

Code, summary results and figures to reproduce the evaluation of the multi-expert meta-classifier on ML-ITW (24,529 clips, 180 speakers) and In-the-Wild (1,500 clips).

The protocol follows [`splits/mlitw_speaker_split.csv`](../splits/mlitw_speaker_split.csv) (Unicode NFC normalization, 110 *diagnostic* speakers, 70 *final* speakers, paired bootstrap over speakers with 1,000 draws, seed `7030`). The `E1` acoustic models are described in [`docs/MODELES.md`](../docs/MODELES.md).

## Contents

```text
4_meta_classifier/
├── README.md
├── scripts/
│   ├── extract_aux_features.py    # E2A (Silero VAD + RMS), E2B (FFT) and E3 (Whisper-tiny) features
│   ├── xlsr_layer8_model.py       # PyTorch/ONNX FP32 loader for XLS-R layer 8 + committee of 25 MLPs
│   ├── extract_e1_new_models.py   # E1 scores (ML-ITW 24k, sliding > 6 s, l8, ITW 1,500)
│   ├── run_meta_experiments.py    # Experiments A–D (95% CI, bootstrap over speakers)
│   └── generate_figures.py        # Generation of the 4 PNG figures (300 DPI)
├── results/                       # 15 summary CSV files
└── figures/                       # 4 PNG figures (fig_meta_synthese_article.png in English)
```

The `.pth` weights, audio files, `.npz`/`.onnx` caches and raw per-clip CSV files (24,529 rows) are not included in this repository.

## Main results

| Experiment | Summary (EER %, 95% CI) | File |
|---|---|---|
| Validation of `f5eleven_s1235` | Full **18.94%** (ref. 18.9), diagnostic **16.69%** (ref. 16.7), final **21.45%** (ref. 21.4), ITW 1.5k **6.00%** | `scripts/extract_e1_new_models.py` |
| Speaker leakage (random CV vs GroupKFold) | Tak LA **+6.87 pts**, `sc_aug` **+3.40**, `coupe8_C2` **+3.71**, `f5eleven` **+1.40** | [`results/expA_fuite_locuteur.csv`](results/expA_fuite_locuteur.csv), [`figures/fig_fuite_locuteur.png`](figures/fig_fuite_locuteur.png) |
| Diminishing returns (24k, GBDT 15 v.) | Tak LA **−15.31** [−22.03; −8.66], `sc_aug` **−3.77**, `coupe8_C2` **−2.18**, `f5eleven` **−0.17** [−1.49; +1.36] (Monotone 13 v.: **18.56%**) | [`results/expA_progression_et_architectures.csv`](results/expA_progression_et_architectures.csv), [`results/expA_diag_vers_finale.csv`](results/expA_diag_vers_finale.csv) |
| Multi-E1 fusion | Without labels (z-score): +2.06 pts; supervised `Diag→Final`: **20.31%** (−1.13 [−1.89; +0.03]); calibrated on ITW: **24.11%** (+5.18) | [`results/expA_multi_e1.csv`](results/expA_multi_e1.csv) |
| Clips > 6 s (`f5eleven`, sliding windows) | 4 s → zero-shot sliding: **21.79 → 19.06%** (−2.74 [−4.22; −1.02]) on 4.6k; **20.97 → 18.80%** (−2.17 [−5.20; −0.45]) on the final part (1.5k); GBDT added on the final part: **24.84%** (+6.04) | [`results/expB_sliding_long6s.csv`](results/expB_sliding_long6s.csv), [`results/expB_sliding_long6s_finale.csv`](results/expB_sliding_long6s_finale.csv), [`figures/fig_duree_et_sliding_f5eleven.png`](figures/fig_duree_et_sliding_f5eleven.png) |
| Out-of-domain transfer (`f5eleven`) | LOLO (11 languages): **+2.41 pts** with Whisper, **+1.15** without, **+0.44** monotone; EN→10 languages: **+1.64** [+0.18; +2.86]; LOPO: **+0.81**; ITW→ML: no gain | [`results/expC_lolo_resume.csv`](results/expC_lolo_resume.csv), [`results/expC_en_vers_autres_langues.csv`](results/expC_en_vers_autres_langues.csv), [`results/expC_lopo_resume.csv`](results/expC_lopo_resume.csv), [`results/expC_zeroshot_itw_to_mlitw.csv`](results/expC_zeroshot_itw_to_mlitw.csv), [`figures/fig_meta_synthese_article.png`](figures/fig_meta_synthese_article.png) |
| Layer-8 and few-shot probes (`f5eleven`) | Final part: **21.45 → 14.75%** (−6.70 [−12.14; −2.14]); E2A/E3 saturate at 14.63%. In few-shot (`k = 32` speakers/class), probe + meta LogReg fusion: **16.08%** | [`results/expD_plafond_multimodal.csv`](results/expD_plafond_multimodal.csv), [`results/expD_fewshot_sondes_vs_meta.csv`](results/expD_fewshot_sondes_vs_meta.csv), [`figures/fig_fewshot_sondes_vs_meta.png`](figures/fig_fewshot_sondes_vs_meta.png) |

*Note: in accordance with `docs/MODELES.md`, the evaluations of `f5eleven_s1235` on the final part are exploratory.*

## Reproduction

```bash
# 1. Auxiliary features E2A, E2B and E3 (ML-ITW)
python 4_meta_classifier/scripts/extract_aux_features.py \
  --data-dir <mlitw_parquet_folder> \
  --out-csv work_meta/csv/aux_features_mlitw.csv

# 2. E1 scores (e.g. f5eleven_s1235), sliding windows > 6 s, layer 8 and ITW 1,500
python 4_meta_classifier/scripts/extract_e1_new_models.py \
  --ckpt <f5eleven_s1235_MEILLEUR.pth> \
  --data-dir <mlitw_parquet_folder> \
  --ref-csv <raw_features_mlitw_full_24k_alex_coupe8_c2.csv> \
  --itw-prev-csv <itw_external_1500.csv> \
  --cache-dir work_meta/cache \
  --out-dir work_meta/csv

# 3. Experiments A–D (writes results/*.csv)
python 4_meta_classifier/scripts/run_meta_experiments.py \
  --csv-dir work_meta/csv \
  --cache-dir work_meta/cache

# 4. PNG figures (writes figures/*.png; fig_meta_synthese_article.png is in English)
python 4_meta_classifier/scripts/generate_figures.py
```
