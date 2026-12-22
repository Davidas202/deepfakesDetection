# 3. The generators (section 4.3 and Table 3 of the paper)

Does the model truncated at layer 8 see enough different generators? We add F5-TTS clones, then fakes from commercial generators (ElevenLabs), and measure the gain on the final part of ML-ITW.

EER in %, 95% CI by bootstrap over speakers. The released models and their weights are described in [`docs/MODELES.md`](../docs/MODELES.md). The reports and notebooks are in French.

## a. F5-TTS clones ([`a_f5/`](a_f5/))

Notebooks [10](a_f5/etape10_f5_spoofceleb_colab.ipynb), [21](a_f5/etape21_generateurs_colab.ipynb) and [24](a_f5/etape24_generateurs_ft_colab.ipynb). The clones come from `scripts/build_spoofceleb_clones.py` and `scripts/build_generator_clones.py`.

| Report | Question | Short answer |
|---|---|---|
| [Step 10](a_f5/etape10_clones_f5_spoofceleb.md) | Do F5-TTS clones of SpoofCeleb help a linear head? | 31.7 to 28.2 with 2% of SpoofCeleb |
| [Step 10, small dose](a_f5/etape10_clones_f5_petite_dose.md), [truncated model](a_f5/etape10b_clones_f5_modele_coupe.md) | Variants of step 10 | See the tables |
| [Step 14c](a_f5/etape14c_clones_f5_forte_dose.md) | And a high dose of clones (4,498 clones repeated 10 times, `c8_mlp_f5c2x10`)? | No clear effect on the diagnostic part (−0.4 points) |
| [Step 21](a_f5/etape21_variete_des_generateurs.md) | Does generator variety help, with an equal number of fakes? | No clear effect (−1.1 points) |
| [Step 24](a_f5/etape24_trois_generateurs_finetuning.md) | And during retraining? | No clear effect (−0.1 points) |

## b. Commercial generators and ElevenLabs ([`b_commercial/`](b_commercial/))

Notebooks [25](b_commercial/etape25_generateurs_colab.ipynb), [27](b_commercial/etape27_voix_colab.ipynb), [29](b_commercial/etape29_f5_elevenlabs_colab.ipynb) and [30](b_commercial/etape30_controles_colab.ipynb). The audio players were removed from notebooks 25 and 27.

| Report | Question | Short answer |
|---|---|---|
| [Step 25](b_commercial/etape25_generateurs_commerciaux.md), [without Fish Audio](b_commercial/etape25_generateurs_commerciaux_sans_fish.md) | Do commercial generators help a probe? | ElevenLabs and OpenAI inconclusive, Fish Audio hurts |
| [Step 27](b_commercial/etape27_voix_ou_generateur.md) | Is it the voice or the generator that matters? | The voice, inconclusive (+0.4). The generator helps (ElevenLabs −4.0 against F5 with other voices) |
| [Step 29](b_commercial/etape29_f5_et_elevenlabs.md) | Do F5 and ElevenLabs help in fine-tuning, with two new seeds? | Yes, F5 −3.5 over the control, ElevenLabs a further −2.7 over F5 (full ML-ITW) |
| [Step 30](b_commercial/etape30_controles_elevenlabs.md) | Does the gain really come from ElevenLabs? | Yes for the three controls (−2.9, −3.1 and −3.1). `f5eleven` reaches 18.9 on the full ML-ITW |

Steps 29 and 30 were done after the final part had been read (step 26), on the same speakers. Their results are exploratory. In the training lists, the F5 clones are repeated 10 times and the ElevenLabs fakes 40 times, so that they carry enough weight next to C2.

## c. Final part of ML-ITW ([`c_final_part/`](c_final_part/))

| Report | Question | Short answer |
|---|---|---|
| [Step 26](c_final_part/etape26_partie_finale.md) ([notebook](c_final_part/etape26_finale_colab.ipynb)) | How good are the selected models on the 70 held-out speakers, read only once? | `c8_mlp_temoin` 28.9, `c8_mlp_f5c2x10` 22.7 (−6.2 [−12.2; −0.6]). On the full ML-ITW, 25.4 and 22.2 |
