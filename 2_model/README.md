# 2. The model (section 4.2 of the paper)

Can the model already separate the real and fake clips of ML-ITW, and what prevents it from doing so? We look at each layer of XLS-R, truncate the network at layer 8 with a simple head, then test the resulting model.

EER in %, 95% CI by bootstrap over speakers. The code is in `analysis/` (notably `truncated_model.py`, `linear_head.py`, `probes.py`). The model guide is in [`docs/MODELE_FINAL.md`](../docs/MODELE_FINAL.md). The reports and notebooks are in French.

## a. Per-layer probes ([`a_layer_probes/`](a_layer_probes/))

Figure 1 of the paper. Notebooks [16](a_layer_probes/etape16_couches_colab.ipynb), [17](a_layer_probes/etape17_profondeur_aasist_colab.ipynb), [18](a_layer_probes/etape18_coupe24_mlp_colab.ipynb) and [29b](a_layer_probes/etape29b_couches_domaine_colab.ipynb).

| Report | Question | Short answer |
|---|---|---|
| [Step 16](a_layer_probes/etape16_couches_8_10_12.md), [16b](a_layer_probes/etape16b_couches_2_4_6.md), [16c](a_layer_probes/etape16c_couches_16_20_24.md), [16d](a_layer_probes/etape16d_couches_14_18_22.md) | Which layer of XLS-R separates best? | Layer 8, at 26.0 |
| [Step 17](a_layer_probes/etape17_profondeur_ou_aasist.md) | Does the gain come from the truncation or from removing AASIST? | From removing AASIST |
| [Step 18](a_layer_probes/etape18_24_couches_avec_mlp.md), [heads](a_layer_probes/etape18_tetes_couches_8_24.md) | Does the recipe of the final model work with 24 layers? | No, 31.7 against 21.8 |
| [Step 29b](a_layer_probes/etape29b_couches_dans_mlitw.md) ([figure](a_layer_probes/figures/etape29b_profil_labo_et_mlitw.png)) | And if the probe is trained within ML-ITW? | Between 12.0 and 12.7 from layer 8 to layer 16, so the information is already there |

The report on the heads of step 18 has the header of step 16, because the same script wrote it. It describes the `coupe24_C2` network, not the network of Tak et al.

## b. The model truncated at layer 8 ([`b_truncated_model/`](b_truncated_model/))

From the linear head (`coupe8_C2`, steps 8 and 9) to the committee head of MLPs (`c8_mlp_temoin`, step 14). Notebooks [8](b_truncated_model/etape08_tete_lineaire_colab.ipynb), [8b](b_truncated_model/etape08b_tetes_dose_augmentation_colab.ipynb), [11](b_truncated_model/etape11_tete_capacite_regroupement_colab.ipynb), [12](b_truncated_model/etape12_comite_erreurs_graine2_colab.ipynb) and [14](b_truncated_model/etape14_augmentation_colab.ipynb).

| Report | Question | Short answer |
|---|---|---|
| [Step 11](b_truncated_model/etape11_tete_capacite_regroupement.md), [11b](b_truncated_model/etape11b_tete_modele_coupe.md) | Does a larger head or another pooling help? | An MLP does better than a linear head |
| [Step 12, committee](b_truncated_model/etape12_comite_et_erreurs.md), [seeds](b_truncated_model/etape12_deux_graines.md), [head](b_truncated_model/etape12_tete_seconde_graine.md) | How much noise is there between two training runs? | 1.4 points between the two seeds of `coupe8_C2` |
| [Step 14](b_truncated_model/etape14_modele_final_et_augmentation.md) | Does augmentation help the truncated model? | No, 28.5 against 21.8 for the control, `c8_mlp_temoin` |
| [Step 14b](b_truncated_model/etape14b_canal_audio.md) | Does the audio channel explain the loss due to augmentation? | Channel measures alone, AUC of 0.76 on ML-ITW |

Steps 8 and 9 have no separate report. Their models are the `lin_l8_…` rows of the [step 7 report](../1_understanding_mlitw/c_spoofceleb_data/etape07_finetuning.md).

## c. The final model on ML-ITW ([`c_final_model_on_mlitw/`](c_final_model_on_mlitw/))

Tests on `c8_mlp_temoin`. Notebooks [19 (blocks A and B)](c_final_model_on_mlitw/etape19_AB_colab.ipynb), [20](c_final_model_on_mlitw/etape20_adaptation_colab.ipynb) and [22](c_final_model_on_mlitw/etape22_fewshot_mlp_colab.ipynb).

| Report | Question | Short answer |
|---|---|---|
| [Step 19, interventions](c_final_model_on_mlitw/etape19_interventions_modele_final.md) | Does the final model rely on the same shortcuts? | Loudness normalization hurts it (+8.2 points) |
| [Step 19, language](c_final_model_on_mlitw/etape19_langue.md) | Does a probe trained on English work elsewhere? | Yes, no clear transfer gap |
| [Step 20](c_final_model_on_mlitw/etape20_sondes_mlitw.md) | What does a linear probe trained on ML-ITW give? | 15.8 with all the training speakers |
| [Step 20, adaptation](c_final_model_on_mlitw/etape20_adaptation_sans_etiquettes.md), [control](c_final_model_on_mlitw/etape20_controle_extraction.md) | Can we adapt to ML-ITW without labels? | No, no gain beyond noise |
| [Step 22](c_final_model_on_mlitw/etape22_sondes_mlitw_non_lineaires.md) | And a nonlinear probe? | 12.5, and 11.2 when starting from the head of the final model |
