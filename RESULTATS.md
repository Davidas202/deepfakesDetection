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
