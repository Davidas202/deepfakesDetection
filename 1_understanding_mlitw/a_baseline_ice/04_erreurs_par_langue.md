# Errors of `sc_aug` by language on ML-ITW (section 4.1)

Written by `analysis/erreurs_par_langue.py` from `scores/sc_aug_mlitw.csv`. Diagnostic part, 17,050 clips and 110 speakers, EER 29.8%.

The EER column uses a separate threshold for each language. The last two columns use the single threshold at the EER of the whole diagnostic part.

| Language | Speakers | Real | Fake | EER % | Real rejected % | Fake accepted % |
|---|---|---|---|---|---|---|
| hebrew | 1 | 36 | 13 | 0.0 | 5.6 | 0.0 |
| hungarian | 1 | 296 | 3 | 6.6 | 1.0 | 33.3 |
| spanish | 3 | 265 | 159 | 14.4 | 0.4 | 71.1 |
| **chinese** | 42 | 4,762 | 1,873 | 21.6 | 45.2 | 10.3 |
| **japanese** | 9 | 1,013 | 35 | 31.4 | 45.2 | 25.7 |
| **english** | 36 | 4,392 | 1,133 | 31.6 | 15.3 | 43.0 |
| hindi | 2 | 15 | 23 | 34.1 | 20.0 | 34.8 |
| **turkish** | 8 | 242 | 62 | 37.4 | 13.6 | 66.1 |
| german | 4 | 449 | 241 | 39.7 | 21.2 | 64.7 |
| korean | 4 | 577 | 68 | 41.2 | 40.7 | 41.2 |
| french | 2 | 173 | 12 | 41.6 | 1.2 | 83.3 |
| **portuguese** | 6 | 715 | 89 | 42.7 | 41.1 | 42.7 |
| russian | 3 | 329 | 35 | 45.7 | 3.3 | 71.4 |
| ukrainian | 3 | 23 | 17 | 52.6 | 0.0 | 82.4 |

- In bold, the 5 languages with at least 5 speakers, the only ones cited in the paper. Their EER goes from 21.6% (chinese) to 42.7% (portuguese). The other languages have too few speakers for their EER to describe the language.
- Recalibrating by language (each score minus the EER threshold of its language) gives 27.9% on the whole diagnostic part, against 29.8%. These thresholds are set on the same clips, so this is an optimistic figure.
- Speaker `DobbyLee` has 123 fakes and 0 real clips, platform facebook. 123 of them are accepted at the single threshold.
- With the threshold of the SpoofCeleb development set (EER 0.8% there), the model rejects 3.8% of the real clips of the full ML-ITW and accepts 62.8% of its fakes.
