# Résultats — Étape 2 · fine-tuning avec les paires miroir

Modèle XLS-R + AASIST (Tak et al., 2022), même évaluation que l'étape 1 (`scripts/eval_eer.py`, 16 kHz, ~4 s). Valeurs en **EER (%) / AUC (%)**. Les chiffres de l'étape 1 et du témoin viennent de `RESULTATS.md` (branche `david`).

## Entraînement

Scripts `scripts/build_mirror_pairs.py`, `scripts/build_protocol.py`, `scripts/train_mirror.py`, `slurm/train_mirror.sh`.

| Réglage | Valeur |
|---|---|
| Point de départ | `Best_LA_model_for_DF.pth` |
| Données | ASVspoof 2019 LA train + paires miroir F5-TTS (30 526 extraits en entraînement, 25 436 en dev) |
| RawBoost | `--algo 3` (comme `main_SSL_DF.py`) |
| Optimisation | Adam 8 bits, lr 1e-6, lot 4 × accumulation 3 (lot effectif 12), bf16, poids de classes 0,1 / 0,9 |
| Époques | 5 (perte dev minimale à l'époque 0, remonte dès l'époque 3) |
| Sélection | époque 0 |
| Durée | ~32 min par époque (tranche MIG H100 1g.12gb, 5,4 Go GPU) |

| Époque | Perte entraînement | Perte dev |
|---|---|---|
| 0 | 0,0543 | 0,0089 |
| 1 | 0,0311 | 0,0099 |
| 2 | 0,0190 | 0,0105 |
| 3 | 0,0132 | 0,0249 |
| 4 | 0,0132 | 0,0242 |

**Différences avec le témoin de David** (« sans augmentation »). RawBoost activé ici (`--algo 3`, désactivé chez lui), lot effectif 12 au lieu de 16, et sélection sur les paires dev au lieu du dev augmenté. L'écart avec le témoin ne vient donc pas seulement des paires.

## Évaluation

| Corpus | Étape 1 | Témoin sans augmentation | Avec augmentation | Paires miroir |
|---|---|---|---|---|
| Paires miroir eval | À COMPLÉTER | — | — | 0,15 / 99,99 |
| ASVspoof 2019 LA eval | 0,15 / 99,99 | 0,47 / 99,85 | 0,40 / 99,97 | 0,78 / 99,92 |
| In-the-Wild | 10,48 / 95,54 | 12,63 / 93,26 | **7,93 / 97,17** | 9,85 / 96,48 |
| ML-ITW complet | 43,59 / 58,37 | 44,69 / 59,05 | 46,07 / 57,66 | **41,92 / 60,48** |
| ML-ITW anglais (6 931 / 1 598) | 43,30 / 58,40 | **42,10 / 59,67** | 43,98 / 59,83 | 44,44 / 57,33 |

Job `eval_mirror` 23239 (`runs/mirror/epoch_0.pth`).

### Durée d'écoute (ML-ITW anglais, `--crop center`)

| Durée | Étape 1 | Témoin sans augmentation | Avec augmentation | Paires miroir |
|---|---|---|---|---|
| 1 s | 50,67 / 48,72 | 47,27 / 53,00 | 48,68 / 51,76 | 47,74 / 52,19 |
| 2 s | 48,07 / 52,52 | 44,87 / 57,12 | 46,12 / 55,64 | 46,92 / 54,92 |
| ~4 s | 43,30 / 58,40 | 42,10 / 59,67 | 43,98 / 59,83 | 44,44 / 57,33 |

## Analyse des erreurs sur ML-ITW anglais

Scores par extrait avec plateforme, langue, locuteur et durée (`eval_eer.py --out`), puis `scripts/analyze_errors.py` (job `analyze_mlitw` 23245). Tableaux complets dans `analyses/mirror_mlitw_english/analyse.md`. FA = vraies voix jugées fausses, FN = faux jugés vrais, au seuil EER global de chaque modèle. « EER intra » = EER calculé à l'intérieur de la plateforme seulement.

| Plateforme | Authentiques | Synthétiques | Départ EER intra | Départ FA / FN | Paires EER intra | Paires FA / FN |
|---|---|---|---|---|---|---|
| YouTube | 4 202 | 222 | 40,1 | 32,8 / 45,0 | 41,3 | 36,1 / 45,9 |
| X | 454 | 335 | 38,4 | 53,3 / 16,7 | 34,6 | 49,3 / 21,8 |
| TikTok | 369 | 305 | 51,8 | 74,0 / 37,4 | 56,4 | 77,5 / 35,1 |
| Rednote | 54 | 243 | 49,9 | 51,9 / 48,1 | 42,7 | 59,3 / 33,7 |
| Facebook | 687 | 195 | 59,4 | 69,3 / 49,2 | 62,8 | 65,1 / 60,0 |
| Bilibili | 1 165 | 298 | 61,1 | 51,8 / 70,1 | 65,5 | 49,4 / 76,8 |

**Locuteurs ayant des extraits des deux classes** (31 sur 61). EER sur leurs extraits de 47,57 % au départ et 50,31 % avec les paires.

**Écoute des pires erreurs.** À COMPLÉTER (`analyses/mirror_mlitw_english/*_pires_*.csv`).

## Lecture

- **Le modèle ne détecte presque pas la synthèse sur ML-ITW.** À l'intérieur d'une même plateforme, l'EER est proche du hasard ou le dépasse (Bilibili, Facebook, TikTok au-dessus de 50 %, donc les faux y reçoivent des scores plus « authentiques » que les vrais). Pour un même locuteur, il est d'environ 50 %.
- **L'EER global est en partie un effet de composition.** YouTube réunit 61 % des vraies voix mais 14 % des faux, et ses extraits reçoivent des scores plus authentiques que ceux des autres plateformes (au départ, 32,8 % de fausses alarmes, contre 52 à 74 % ailleurs). Le modèle reconnaît en partie la plateforme plutôt que la synthèse. L'EER par plateforme est donc à rapporter à côté de l'EER global.
- **Ce n'est pas la plateforme qui fait échouer le modèle.** Sur YouTube, l'EER est d'environ 40 % dans ML-ITW, contre environ 10 % sur In-the-Wild, qui vient aussi de YouTube. Ça désigne plutôt les faux eux-mêmes (générateurs plus récents), avec la réserve que les deux corpus diffèrent aussi par les locuteurs et l'époque de collecte. C'est cohérent avec l'absence d'effet de l'augmentation et des paires, qui ne montrent pas au modèle les traces des générateurs récents.
- **Effet des paires.** ML-ITW complet passe à 41,92 % (−1,7 point par rapport à l'étape 1, −2,8 par rapport au témoin), mais ML-ITW anglais recule (44,44 % contre 42,10 % pour le témoin). Vu l'analyse ci-dessus, ces écarts reflètent surtout des déplacements de scores entre plateformes et ne sont pas interprétables comme un gain de détection. Sur In-the-Wild, les paires font 9,85 % contre 12,63 % pour le témoin (−2,8 points sur 31 779 extraits), un gain plus solide, mais une partie peut venir de RawBoost, activé ici et pas chez le témoin.
- **ASVspoof 2019.** Légère perte (0,15 → 0,78 %), comme pour les autres fine-tunings.
- **Hypothèse non confirmée.** On s'attendait à ce que les paires resserrent la définition du « vrai » et augmentent les fausses alarmes. Par plateforme, les fausses alarmes varient dans les deux sens.

## Reproduire

```bash
sbatch slurm/train_mirror.sh --corpus data/LA_mirror --out runs/mirror --num-epochs 5 --accumulation 3 --adam-8bit --bf16
sbatch slurm/select_mirror.sh runs/mirror
sbatch slurm/eval_mirror.sh runs/mirror/epoch_0.pth mirror
sbatch slurm/analyze_mlitw.sh runs/mirror/epoch_0.pth mirror english
```
