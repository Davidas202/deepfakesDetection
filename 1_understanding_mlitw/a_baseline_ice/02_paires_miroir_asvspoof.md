# Résultats — Étape 2 · fine-tuning avec les paires miroir

Modèle XLS-R + AASIST (Tak et al., 2022), même évaluation que l'étape 1 (`scripts/eval_eer.py`, 16 kHz, ~4 s). Valeurs en **EER (%) / AUC (%)**. Les chiffres de l'étape 1 et du témoin viennent du [rapport 00](00_depart_augmentation_spoofceleb.md).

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
| Paires miroir eval | non mesuré | — | — | 0,15 / 99,99 |
| ASVspoof 2019 LA eval | 0,15 / 99,99 | 0,47 / 99,85 | 0,40 / 99,97 | 0,78 / 99,92 |
| In-the-Wild | 10,48 / 95,54 | 12,63 / 93,26 | 7,93 / 97,17 | 9,85 / 96,48 |
| ML-ITW complet | 43,59 / 58,37 | 44,69 / 59,05 | 46,07 / 57,66 | **41,92 / 60,48** |
| ML-ITW anglais (6 931 / 1 598) | 43,30 / 58,40 | 42,10 / 59,67 | 43,98 / 59,83 | 44,44 / 57,33 |
| ML-ITW anglais, 2 s | 48,07 / 52,52 | — | — | 46,92 / 54,92 |
| ML-ITW anglais, 1 s | 50,67 / 48,72 | — | — | 47,74 / 52,19 |

## Analyse des erreurs sur ML-ITW

Scores par extrait avec plateforme, langue, locuteur et durée (`eval_eer.py --out`), puis `scripts/analyze_errors.py`. Lancement `sbatch slurm/analyze_mlitw.sh runs/mirror/epoch_N.pth mirror english`. Tableaux complets dans `analyses/mirror_mlitw_english/analyse.md`.

ML-ITW anglais, au seuil d'EER de chaque modèle. EER calculé dans chaque plateforme.

| Plateforme | Vrais | Faux | EER départ (%) | EER paires miroir (%) |
|---|---|---|---|---|
| bilibili | 1 165 | 298 | 61,1 | 65,5 |
| facebook | 687 | 195 | 59,4 | 62,8 |
| rednote | 54 | 243 | 49,9 | 42,7 |
| tiktok | 369 | 305 | 51,8 | 56,4 |
| x | 454 | 335 | 38,4 | 34,6 |
| youtube | 4 202 | 222 | 40,1 | 41,3 |

## Lecture

- **ML-ITW complet.** Les paires gagnent 1,7 point sur le départ et 2,8 points sur le témoin sans augmentation.
- **ML-ITW anglais.** Elles perdent 1,1 point sur le départ et 2,3 points sur le témoin.
- **In-the-Wild.** Elles gagnent 0,6 point sur le départ.
- Ces écarts sont petits, sans intervalle de confiance, et les réglages diffèrent du témoin (voir plus haut).

## Reproduire

```bash
sbatch slurm/train_mirror.sh --corpus data/LA_mirror --out runs/mirror --num-epochs 5 --accumulation 3 --adam-8bit --bf16
sbatch slurm/select_mirror.sh runs/mirror
sbatch slurm/eval_mirror.sh runs/mirror/epoch_N.pth mirror
sbatch slurm/analyze_mlitw.sh runs/mirror/epoch_N.pth mirror english
```
