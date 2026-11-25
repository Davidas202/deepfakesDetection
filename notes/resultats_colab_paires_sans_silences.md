# Résultats : paires miroir sans silences (run Colab du 2026-11-25)

Note de passation. Elle résume un run terminé et ce qu'il reste à faire. Le contexte complet est dans le dépôt
`deepfakesDetection`, branche `f5-paire-miroir-sans-silences` : `RESULTATS_SANS_SILENCES.md` (protocole,
découpage) et `RESULTATS_PAIRES_MIROIR.md` (ancien run avec silences). Le notebook qui a produit ces chiffres est
`outputs/colab/silence_test_colab.ipynb`.

## Question testée

Le modèle XLS-R + AASIST (Tak et al., 2022) s'appuie sur les longs silences des vraies voix d'ASVspoof 2019. Dans
l'ancien run miroir, seules les paires étaient découpées, et les extraits d'ASVspoof, environ 90 % du corpus,
gardaient leurs silences. Ici, **les silences de début et de fin sont retirés de tous les extraits**, avec Silero
VAD et `speech_pad_ms=0`. La question : une fois le raccourci retiré partout, le fine-tuning avec les paires
améliore-t-il ML-ITW ?

## Réglages du run

| Réglage | Valeur |
|---|---|
| Script | `scripts/train_mirror.py` (modifié localement, non commité) |
| Données | `data/no_silence/LA_mirror`, `--la-root data/no_silence/LA` : 30 526 extraits en entraînement, 25 436 en dev, tous découpés |
| Point de départ | `Best_LA_model_for_DF.pth` (317 837 834 paramètres, tous entraînés) |
| Optimisation | Adam 8 bits, lr 1e-6, lot 4 × accumulation 3 (lot effectif 12), RawBoost `--algo 3`, seed 1234 |
| Précision | **fp16** : le GPU Colab n'avait pas de bf16 natif. L'ancien run sur ICE était en bf16, et c'est la seule différence de réglage. |
| Époques | 5 (0 à 4), 7 631 lots par époque, environ 50 min par époque, pic GPU 5,35 Gio |
| Nom du run | `mirror_no_silence_fp16` (le notebook ajoute `_fp16` sans bf16), checkpoints dans `MyDrive/deepfakesDetection/runs/` |

## Entraînement

| Époque | Perte d'entraînement | Perte de dev (découpé) |
|---|---|---|
| 0 | 0,0662 | 0,0333 |
| 1 | 0,0280 | 0,0270 |
| 2 | 0,0183 | 0,0294 |
| 3 | 0,0203 | 0,0234 |
| 4 | 0,0153 | 0,0254 |

Pour comparaison, l'ancien run avec silences avait sa perte de dev minimale à l'époque 0 (0,0089), puis elle
remontait. Sans silences, la perte de dev baisse jusqu'à l'époque 3, mais en dents de scie. Les deux pertes de dev
ne portent pas sur le même dev (avec ou sans silences) et ne se comparent pas directement.

## Choix de l'époque

La règle était fixée avant de voir les résultats : le plus bas EER sur les paires dev découpées, avec ASVspoof dev
découpé qui doit rester près de 0 %. Ni ML-ITW ni In-the-Wild ne servent au choix.

| Époque | EER ASVspoof dev | EER paires dev | Erreurs environ (592 fichiers, 296 paires) |
|---|---|---|---|
| 0 | 0,27 % | 0,51 % | 3 |
| 1 | 0,36 % | 0,68 % | 4 |
| **2** | 0,40 % | **0,17 %** | **1** |
| 3 | 0,29 % | 0,68 % | 4 |
| 4 | 0,24 % | 0,34 % | 2 |

**L'époque retenue est la 2.** Une erreur vaut environ 0,17 % d'EER sur les paires dev, donc les époques se
séparent par 1 à 4 erreurs seulement. Le choix suit la règle, mais ce n'est pas une gagnante nette. L'époque 3
avait la meilleure perte de dev, et la règle ne la retient pas.

L'AUC est de 99,97 à 100 % partout.

## Évaluation de l'époque 2

Corpus tels que distribués, non découpés. Valeurs en EER (%) / AUC (%).

| Corpus | Extraits | Étape 1 (départ) | Témoin sans augmentation (David) | Ancien run miroir, avec silences (époque 0) | **Sans silences (époque 2)** |
|---|---|---|---|---|---|
| ML-ITW complet | 24 529 | 43,59 / 58,37 | 44,69 / 59,05 | inconnu ici | **42,12 / 59,82** |
| ML-ITW anglais | 8 529 (6 931 vrais / 1 598 faux) | 43,30 / 58,40 | 42,10 / 59,67 | 46,92 / 54,92 | **à calculer** |
| In-the-Wild | 31 779 | 10,48 / 95,54 | 12,63 / 93,26 | inconnu ici | **13,45 / 94,05** |
| Paires miroir eval découpées | 668 (334 paires) | — | — | — | **manquant** (la sortie s'arrête après le nombre d'extraits) |

Les chiffres de l'étape 1 et du témoin viennent de `RESULTATS_PAIRES_MIROIR.md`. Ceux de l'ancien run sur ML-ITW
complet et sur In-the-Wild ne sont ni dans le dépôt ni dans les notes. Alex les a peut-être sur ICE.

## Lecture provisoire

- **ML-ITW complet : 1,5 point de mieux que le départ et 2,6 de mieux que le témoin.** Le gain est petit. Avec
  environ 6 400 faux, il reste près de la marge d'erreur. L'AUC reste à 60 % : le modèle est encore à peine
  meilleur que le hasard sur ML-ITW.
- **In-the-Wild : 3 points de moins bien que le départ.** Hypothèse non vérifiée : les vraies voix d'In-the-Wild
  gardent un peu de silence au début (0,38 s en moyenne, contre 0,09 s pour ML-ITW), et le raccourci du silence
  aidait sur ce corpus. Le retirer coûterait donc sur In-the-Wild.
- **Alex a l'impression que c'est pire que l'ancien run miroir.** Ce n'est pas encore vérifiable. Le seul chiffre
  connu de l'ancien run est ML-ITW anglais (46,92), et il ne se compare pas au 42,12 de ML-ITW complet.

## À faire

1. **EER en anglais sur ML-ITW** avec la colonne `language` de
   `MyDrive/deepfakesDetection/scores/silence_test/mirror_no_silence_fp16_mlitw.csv` (colonnes : `utt`, `label`,
   `score_authentique`, `duree_s`, `speaker`, `language`, `platform` ; `label` = 1 pour vrai). Sous 46,92, le
   nouveau run fait mieux que l'ancien.
2. **EER des paires d'eval découpées** : relancer ou relire la sortie de `pairs_trimmed` dans la section 6 du
   notebook.
3. **Ancien run (`runs/mirror/epoch_0.pth`) sur ML-ITW complet et In-the-Wild**, pour avoir la comparaison où seuls
   les silences changent. Sur ICE : `sbatch slurm/eval_no_silence.sh runs/mirror/epoch_0.pth mirror`.
4. **Vérifier l'hypothèse sur In-the-Wild** : comparer les erreurs de l'étape 1 et du nouveau run par durée de
   silence initial des vraies voix (`data/no_silence/itw_durations.csv`). Si la hausse des fausses alarmes se
   concentre sur les vraies voix avec du silence au début, l'hypothèse tient.
5. **Remplir le tableau « Évaluation » de `RESULTATS_SANS_SILENCES.md`.**

## Limites à garder en tête

- La seule différence de réglage avec l'ancien run est la précision : fp16 ici, bf16 sur ICE.
- Les paires dev ne contiennent que 296 paires, donc le choix de l'époque est peu résolu.
- Après découpage, la parole des faux d'ASVspoof dure plus longtemps que celle des vrais (2,42 s contre 1,98 s), et
  les clones parlent plus vite. La durée reste donc un indice possible pour le modèle.
- Dans ML-ITW, la langue vient avec ses propres sources et générateurs, donc un écart entre langues n'est pas
  seulement un effet de langue.
