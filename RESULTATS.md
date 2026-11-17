# Résultats — Étape 1 : mesurer la chute

Modèle : XLS-R + AASIST (Tak et al., 2022), poids publics des auteurs.
Prétraitement identique à Li et al. (2026) [ML-ITW] : 16 kHz, 64 600 échantillons (~4 s), coupé si plus long, répété si plus court.
Script : `scripts/eval_eer.py`. Valeurs : **EER (%) / AUC (%)**.

| Poids | ASVspoof 2019 LA eval | In-the-Wild | ML-ITW complet | ML-ITW anglais |
|---|---|---|---|---|
| `LA_model.pth` | 0,22 / 99,97 | 11,20 / 95,72 | 50,35 / 49,56 | 44,66 / 55,88 |
| `Best_LA_model_for_DF.pth` | **0,15 / 99,99** | **10,48 / 95,54** | **43,59 / 58,37** | **43,30 / 58,40** |
| Li et al. (2026), tableau 3 | 0,15 / 99,99 | 7,25 / 97,30 | 49,40 / 51,37 | non rapporté |

## Corpus

| Corpus | Source | Extraits (authentiques / synthétiques) |
|---|---|---|
| ASVspoof 2019 LA eval | Edinburgh DataShare (`LA.zip`), protocole `ASVspoof2019.LA.cm.eval.trl.txt` | 71 237 (7 355 / 63 882) |
| In-the-Wild | Hugging Face `mueller91/In-The-Wild` | 31 779 (19 963 / 11 816) |
| ML-ITW complet | Hugging Face `nccm2p2/ML-ITW` (le lien `chlo1/ML-ITW` de l'article ne fonctionne plus) | 24 529 (18 168 / 6 361) |
| ML-ITW anglais | idem, filtre `language == "english"` | 8 529 (6 931 / 1 598) |

## Durée d'écoute (ML-ITW anglais, `Best_LA_model_for_DF.pth`)

| Durée | EER / AUC |
|---|---|
| 1 s | 50,67 / 48,72 |
| 2 s | 48,07 / 52,52 |
| ~4 s (extrait complet) | 43,30 / 58,40 |

À 1 et 2 s, le segment est pris au centre de l'extrait (`--crop center`), puis répété jusqu'à ~4 s. La ligne « ~4 s » utilise le traitement par défaut (4 premières secondes, comme Li et al.).

## Constats

1. **Pipeline validé** : on reproduit exactement Li et al. sur ASVspoof 2019 (0,15 %) avec `Best_LA_model_for_DF.pth`.
2. **Chute progressive** : ~0,15 % en laboratoire, ~10 % sur In-the-Wild (YouTube, anglais), ~43 % sur ML-ITW (7 plateformes, 14 langues).
3. **L'augmentation semble déjà aider** : même architecture et mêmes données d'entraînement, mais le modèle choisi par les auteurs pour la tâche DF (audio compressé), entraîné avec une autre configuration de RawBoost, fait environ 7 points de mieux sur ML-ITW.
4. **Pour le modèle DF, la langue n'explique pas l'échec** : même EER en anglais et sur le corpus complet. Pour le modèle LA, environ 6 points d'écart.
5. **La durée d'écoute compte** : 50,67 % à 1 s (hasard), 48,07 % à 2 s, 43,30 % à ~4 s. Plus le modèle entend de parole, mieux il décide, ce qui confirme la prédiction de la proposition.
6. **Écarts avec Li et al.** : sur ML-ITW, causes possibles : version du corpus (copie publique, le lien original ne fonctionne plus) et choix des poids (non précisé dans l'article). Sur In-the-Wild (corpus officiel), l'écart d'environ 3 points reste inexpliqué ; le protocole de Li et al. n'est pas entièrement décrit.

## Point de départ de l'étape 2

`Best_LA_model_for_DF.pth`. Chiffres à battre : **43,59 %** (ML-ITW complet) et **43,30 %** (anglais), en restant proche de 0,15 % sur ASVspoof 2019.

## Reproduire

```bash
S=external/SSL_Anti-spoofing ; W=poids/Best_LA_model_for_DF.pth
python scripts/eval_eer.py --corpus asv19 --root data/LA --repo $S --weights $W
python scripts/eval_eer.py --corpus itw --root data/release_in_the_wild --repo $S --weights $W
python scripts/eval_eer.py --corpus mlitw --repo $S --weights $W
python scripts/eval_eer.py --corpus mlitw --lang english --repo $S --weights $W
for d in 1 2; do python scripts/eval_eer.py --corpus mlitw --lang english --duration $d --repo $S --weights $W; done
```

---

## Étape 2 : fine-tuning avec augmentation (témoin)
 
### Entraînement
 
Scripts : `scripts/train_aug.py`, `scripts/augment.py`, `slurm/train_aug.sh`.
Deux modèles, mêmes réglages et même règle de sélection ; seule différence : `--no_augment` (aucune dégradation à l'entraînement).
 
| Réglage | Valeur |
|---|---|
| Point de départ | `Best_LA_model_for_DF.pth` |
| Données | ASVspoof 2019 LA train (25 380 extraits) |
| Salle (RIR) | RIRS_NOISES `simulated_rirs`, 6 000 tirées au hasard (4 800 entraînement / 1 200 test), p = 0,3 |
| Bruit | MUSAN `noise` + `music` (1 272 entraînement / 318 test), RSB 0 à 20 dB, p = 0,5 |
| Codec | MP3 (32 à 128 kb/s) ou Opus (12 à 64 kb/s, encodeur interne de ffmpeg), p = 0,3 |
| RawBoost | désactivé (`--algo 0`) |
| Optimisation | Adam, lr 1e-6, lot 4 × accumulation 4 (lot effectif 16), bf16 |
| Sélection | EER sur 5 000 extraits du dev 2019 LA, augmentés avec les bruits et RIR d'entraînement |
| Durée | 22 min par époque (tranche MIG H100, 7,2 Go GPU) |
| Arrêt | après 3 époques sans amélioration du dev augmenté |
 
Les bruits et RIR de test (`runs/aug/bruits_test.txt`, `runs/aug/rir_test.txt`) n'ont jamais été vus à l'entraînement.
 
| Modèle | Époques | Époque retenue | Dev propre | Dev augmenté |
|---|---|---|---|---|
| Avant fine-tuning | — | — | 0,00 % | 6,94 % |
| Sans augmentation | 4 | 0 | 0,02 % | 4,84 % |
| Avec augmentation | 10 | 8 | 0,00 % | 0,19 % |
 
Sans augmentation, la perte d'entraînement part de 0,012 (contre 0,24 avec augmentation) : le modèle connaît déjà ces données propres, et le dev augmenté se dégrade après la première époque (4,84 → 6,7 à 7,8 %).
Avec ~500 vraies voix dans les 5 000 extraits de dev, 0,19 % correspond à une ou deux erreurs : les écarts entre époques (0,19 à 0,64 %) ne sont pas significatifs.
 
### Évaluation
 
| Corpus | Étape 1 | Sans augmentation | Avec augmentation |
|---|---|---|---|
| ASVspoof 2019 LA eval | 0,15 / 99,99 | 0,47 / 99,85 | 0,40 / 99,97 |
| In-the-Wild | 10,48 / 95,54 | 12,63 / 93,26 | **7,93 / 97,17** |
| ML-ITW complet | 43,59 / 58,37 | 44,69 / 59,05 | 46,07 / 57,66 |
| ML-ITW anglais | 43,30 / 58,40 | 42,10 / 59,67 | 43,98 / 59,83 |
 
### Durée d'écoute (ML-ITW anglais, `--crop center`)
 
| Durée | Étape 1 | Sans augmentation | Avec augmentation |
|---|---|---|---|
| 1 s | 50,67 / 48,72 | 47,27 / 53,00 | 48,68 / 51,76 |
| 2 s | 48,07 / 52,52 | 44,87 / 57,12 | 46,12 / 55,64 |
| ~4 s | 43,30 / 58,40 | 42,10 / 59,67 | 43,98 / 59,83 |
 
### Lecture
 
- **In-the-Wild** : le fine-tuning seul dégrade le modèle (10,48 → 12,63 %) ; avec augmentation, il passe à 7,93 %. L'écart entre les deux modèles fine-tunés (−4,7 points, 31 779 extraits) est attribuable à l'augmentation.
- **ML-ITW** : les trois modèles restent proches du hasard (AUC 52 à 60), à toutes les durées. Les écarts de 1 à 3 points entre eux ne sont pas interprétables (1 598 extraits synthétiques en anglais). La robustesse aux conditions d'enregistrement ne suffit pas sur ce corpus.
- **ASVspoof 2019** : la légère perte (0,15 → 0,40 à 0,47 %) vient du fine-tuning, pas de l'augmentation : elle apparaît aussi sans augmentation.
