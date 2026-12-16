# Résultats — paires miroir sans silences

Même essai que [le rapport 02](../papier/02_paires_miroir_asvspoof.md) (ASVspoof 2019 LA + paires miroir F5-TTS, mêmes réglages), avec **une seule différence : les silences de début et de fin sont retirés de tous les extraits**, et pas seulement des paires.

## Question

La piste B ([rapport 00](../papier/00_depart_augmentation_spoofceleb.md)) a montré que découper In-the-Wild par VAD fait rejeter 63 à 90 % des vraies voix : le modèle s'appuie sur les longs silences des vraies voix d'ASVspoof 2019, absents d'ML-ITW. Dans l'essai précédent, les paires étaient déjà découpées, mais les 25 380 extraits d'ASVspoof (environ 90 % du corpus) gardaient leurs silences, donc le raccourci restait. Une fois le raccourci retiré partout, le fine-tuning avec les paires améliore-t-il ML-ITW ?

## Découpage

Script `scripts/remove_silences.py` (sur Mac, environ 6 min pour tous les corpus). Réglages de la condition `vad` de la piste B :

| Réglage | Valeur |
|---|---|
| VAD | Silero VAD 6.2.3, seuils par défaut, `speech_pad_ms=0` |
| Coupe | du début de la première parole à la fin de la dernière ; pauses internes gardées ; ni marge ni fondu |
| Lecture | comme `eval_eer.py` : mono, 16 kHz (ML-ITW rééchantillonné avec librosa) |
| Écriture | FLAC mono 16 bits, 16 kHz, une seule fois (pas de découpage à la volée) |
| Sans parole détectée | fichier gardé tel quel, marqué `speech_found = 0` |
| Paires miroir | le vrai d'une paire pointe vers son enregistrement d'ASVspoof découpé (identique au sample près au vrai de la paire sans sa marge de 30 ms) ; le clone, dont la version non coupée n'a pas été gardée, est redécoupé |

Tableaux par fichier dans `data/no_silence/<corpus>_durations.csv`, réglages dans `data/no_silence/runs.jsonl` (non versionnés).

Silences moyens retirés (s) :

| Corpus | Classe | Extraits | Durée avant | Durée après | Début | Fin | Sans parole |
|---|---|---|---|---|---|---|---|
| ASVspoof train | vrai | 2 580 | 3,39 | 1,98 | 1,07 | 0,34 | 1 |
| ASVspoof train | faux | 22 800 | 3,43 | 2,42 | 0,69 | 0,32 | 0 |
| ASVspoof dev | vrai | 2 548 | 3,51 | 1,94 | 1,18 | 0,39 | 0 |
| ASVspoof dev | faux | 22 296 | 3,47 | 2,45 | 0,69 | 0,33 | 0 |
| ASVspoof eval | vrai | 7 355 | 3,40 | 1,84 | 1,13 | 0,42 | 1 |
| ASVspoof eval | faux | 63 882 | 3,07 | 2,54 | 0,33 | 0,20 | 5 |
| In-the-Wild | vrai | 19 963 | 3,74 | 3,17 | 0,38 | 0,20 | 283 |
| In-the-Wild | faux | 11 816 | 5,21 | 4,76 | 0,32 | 0,12 | 36 |
| ML-ITW | vrai | 18 168 | 4,22 | 4,11 | 0,09 | 0,01 | 29 |
| ML-ITW | faux | 6 361 | 4,01 | 3,92 | 0,09 | 0,01 | 6 |
| Clones des paires (train) | faux | 2 573 | 1,72 | 1,67 | 0,05 | 0,00 | 3 |

Contrôle sur 600 extraits du train d'ASVspoof, avec la règle de silence de `analysis/acoustic_inventory.py` (trame de 25 ms à plus de 35 dB sous la plus forte) : après découpage, il reste 1 ms au début et environ 68 ms à la fin, autant pour les vrais que pour les faux (la fin du dernier mot qui s'éteint, comptée comme parole par Silero). Avant : 927 / 416 ms pour les vrais, 582 / 346 ms pour les faux.

## Entraînement

Mêmes réglages que `runs/mirror` (voir le rapport 02), seules les données changent :

| Réglage | Paires miroir | Paires miroir sans silences |
|---|---|---|
| Données | `data/LA_mirror` (avec silences) | `data/no_silence/LA_mirror` |
| Extraits | 30 526 train / 25 436 dev | 30 526 train / 25 436 dev |
| Point de départ | `Best_LA_model_for_DF.pth` | idem |
| RawBoost | `--algo 3` | idem |
| Optimisation | Adam 8 bits, lr 1e-6, lot 4 × accumulation 3, bf16 | idem |
| Époques | 5 | 5 |
| Sélection | EER des paires dev (ASVspoof dev doit rester près de 0 %) | idem, sur les dev **découpés** |

## Évaluation

Valeurs en **EER (%) / AUC (%)**. Corpus tels que distribués (le chiffre qui compte), puis découpés (contrôle).

| Corpus | Étape 1 | Paires miroir (époque 0) | Paires miroir sans silences (époque 2) |
|---|---|---|---|
| ML-ITW complet | 43,59 / 58,37 | 41,92 / 60,48 | 42,12 / 59,82 |
| ML-ITW anglais | 43,30 / 58,40 | 44,44 / 57,33 | non mesuré |
| In-the-Wild | 10,48 / 95,54 | 9,85 / 96,48 | 13,45 / 94,05 |

L'époque 2 a le plus bas EER sur les paires dev découpées (0,17 %). Le run a tourné sur Colab en fp16, celui avec silences sur ICE en bf16. Carnet [`paires_miroir_sans_silences_colab.ipynb`](../../notebooks/explorations/paires_miroir_sans_silences_colab.ipynb).

Retirer les silences partout ne change presque rien sur ML-ITW (+0,2 point) et fait perdre 3,6 points sur In-the-Wild par rapport au run avec silences.

## Limites

- **Durée de la parole.** Après découpage, la parole des faux d'ASVspoof train dure plus longtemps que celle des vrais (2,42 s contre 1,98 s) et les clones parlent plus vite que les vrais (1,67 s contre 1,98 s). Ce n'est plus un raccourci de silence, mais la durée (et la répétition de `pad` jusqu'à 4 s) reste un indice possible.
- **Pauses internes** gardées : elles font partie du débit de parole, donc de la synthèse.
- **Dev** : il ne contient que des faux d'ASVspoof et des clones F5-TTS ; le choix de l'époque peut favoriser ce qui ressemble au train.
- **ML-ITW** : la langue vient avec ses propres sources et générateurs ; un écart entre langues n'est pas qu'un effet de langue.

## Reproduire

Sur le Mac (découpage et corpus ; tout va dans `data/no_silence/`, non versionné) :

```bash
python scripts/remove_silences.py --corpus asvspoof
python scripts/remove_silences.py --corpus itw
python scripts/remove_silences.py --corpus mlitw
python scripts/remove_silences.py --corpus mirror
python scripts/build_protocol.py --la-root data/no_silence/LA --manifest data/no_silence/mirror_pairs/manifest.csv --out data/no_silence/LA_mirror
```

Copie vers ICE, sans ASVspoof eval ni In-the-Wild découpés (limite de 250 000 fichiers) ; les liens des paires sont relatifs et restent valides :

```bash
rsync -a --exclude 'LA/ASVspoof2019_LA_eval' --exclude 'release_in_the_wild' data/no_silence <ice>:~/deepfakesDetection/data/
```

Sur ICE (depuis `~/deepfakesDetection`, `logs/` doit exister) :

```bash
TRAIN=$(sbatch --parsable slurm/train_mirror.sh --corpus data/no_silence/LA_mirror --la-root data/no_silence/LA \
    --out runs/mirror_no_silence --num-epochs 5 --accumulation 3 --adam-8bit --bf16)
sbatch --dependency=afterok:$TRAIN slurm/select_mirror.sh runs/mirror_no_silence \
    data/no_silence/LA data/no_silence/mirror_pairs/manifest.csv
sbatch slurm/eval_no_silence.sh runs/mirror/epoch_0.pth mirror
# après le choix de l'époque N (EER des paires dev dans logs/select_mirror_<job>.out) :
sbatch slurm/eval_no_silence.sh runs/mirror_no_silence/epoch_N.pth mirror_no_silence
```

EER en anglais et dans les autres langues à partir de `scores/silence_test/<modèle>_mlitw.csv` (colonne `language`).
