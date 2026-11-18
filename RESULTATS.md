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

### Taux d'erreur à seuil fixe

L'EER fixe le seuil après coup, sur chaque corpus de test. Ici, le seuil est fixé une seule fois, au point EER du dev 2019 LA propre, puis appliqué tel quel aux corpus de test, comme dans un système déployé.
Valeurs : **vraies voix rejetées (%) / synthétiques acceptées (%)**. Scripts : `scripts/seuil_fixe.py`, `slurm/eval_scores.sh`.

| Corpus | Étape 1 | Sans augmentation | Avec augmentation |
|---|---|---|---|
| ASVspoof 2019 LA eval | 0,05 / 0,49 | 0,04 / 1,38 | 0,04 / 4,89 |
| In-the-Wild | 49,73 / 0,43 | 22,21 / 6,19 | 29,26 / 2,43 |
| ML-ITW complet | 92,21 / 5,25 | 89,67 / 6,43 | 78,32 / 16,19 |
| ML-ITW anglais | 84,55 / 9,07 | 80,28 / 15,02 | 65,21 / 21,96 |
| *Seuil (EER du dev)* | *−1,77 (0,00 %)* | *5,31 (0,04 %)* | *−2,28 (0,04 %)* |

- **ML-ITW** : les trois modèles rejettent la grande majorité des vraies voix. Avec augmentation, le modèle en rejette moins (78 % contre 92 %), mais accepte trois fois plus de synthétiques : il déplace le compromis sans mieux séparer les classes (EER inchangé).
- **Seuil instable** : l'EER du dev vaut 0,00 à 0,04 %, soit zéro ou une erreur sur ~25 000 extraits. Le seuil peut tomber n'importe où dans l'écart entre les classes (de −2,28 à 5,31 selon le modèle), ce qui rend les comparaisons **entre** modèles fragiles. L'EER reste la mesure principale ; ce tableau illustre le sens des erreurs.

---

## Piste B : dégradation contrôlée d'In-the-Wild

### Question

Le modèle fonctionne sur In-the-Wild (~10 %) et s'effondre sur ML-ITW (~44 %). On applique à In-the-Wild **une transformation à la fois**, qui imite une différence avec ML-ITW, pour trouver laquelle reproduit l'échec. Chaque transformation est appliquée de la même façon aux vraies et aux fausses voix.

### Méthode

Script : `scripts/degrade_itw.py`, `slurm/degrade_itw.sh`. Aucun entraînement.

| Condition | Transformation | Ce qu'elle imite |
|---|---|---|
| `ref` | aucune | point de comparaison |
| `aac128`, `aac64` | encodage puis décodage AAC (ffmpeg) | réencodage des plateformes vidéo |
| `mp3_32` | MP3 32 kb/s | compression forte |
| `opus_16` | Opus 16 kb/s (encodeur interne de ffmpeg) | messages vocaux d'applications |
| `bande_8k` | rééchantillonné à 8 kHz puis ramené à 16 kHz | audio de faible qualité, téléphone |
| `niveau` | même niveau RMS (−23 dBFS) pour tous les extraits | écart de volume entre vrais et faux de ML-ITW |
| `vad` | Silero VAD : du début de la première parole à la fin de la dernière (réglages par défaut, `speech_pad_ms=0`, comme `build_mirror_pairs.py`) | découpage par VAD de ML-ITW |
| `vad_aac64` | VAD puis AAC 64 kb/s | combinaison des deux |

- **Sous-ensemble** : 8 000 extraits d'In-the-Wild, même fraction pour chacun des 54 locuteurs, graine fixe (1234). La référence de l'étape 1 y donne 10,88 % (10,48 % sur le corpus complet) : le sous-ensemble est représentatif.
- **Intervalles** : IC à 95 % de l'EER par bootstrap sur les locuteurs (200 tirages).
- **Seuil** : le même seuil EER du dev 2019 LA que dans le tableau précédent, propre à chaque modèle.

### Résultats

Valeurs : **EER (%) [IC 95 %] / vraies voix rejetées (%)** au seuil du dev.

| Condition | Étape 1 | Sans augmentation | Avec augmentation |
|---|---|---|---|
| `ref` | 10,88 [7,8 ; 14,5] / 49,0 | 12,96 [9,9 ; 16,8] / 22,0 | 8,51 [6,0 ; 10,9] / 29,0 |
| `aac128` | 10,74 [6,8 ; 14,6] / 39,1 | 12,14 [9,4 ; 15,8] / 30,3 | 8,64 [5,7 ; 11,3] / 18,8 |
| `aac64` | 9,73 [6,3 ; 13,5] / 37,5 | 12,32 [9,5 ; 15,8] / 31,4 | 8,54 [5,7 ; 11,0] / 18,5 |
| `mp3_32` | 12,24 [8,7 ; 16,5] / 48,6 | 13,54 [10,5 ; 17,1] / 42,4 | 10,00 [6,9 ; 13,2] / 24,1 |
| `opus_16` | **29,05 [24,0 ; 35,2] / 97,6** | **22,72 [18,3 ; 27,8] / 81,6** | 13,60 [10,7 ; 16,9] / 32,7 |
| `bande_8k` | 13,09 [9,7 ; 17,3] / 58,5 | 14,57 [11,0 ; 18,5] / 26,8 | 10,68 [7,4 ; 13,8] / 26,2 |
| `niveau` | 7,29 [5,2 ; 9,8] / 41,7 | 7,97 [5,7 ; 10,9] / 21,5 | 6,00 [3,9 ; 7,9] / 25,8 |
| `vad` | 13,66 [11,0 ; 17,0] / **90,0** | 12,22 [9,7 ; 15,6] / **90,1** | 9,70 [7,2 ; 12,3] / **63,3** |
| `vad_aac64` | 16,75 [12,5 ; 21,5] / **84,2** | 19,19 [14,1 ; 24,8] / **85,1** | 8,91 [6,8 ; 11,5] / **82,8** |

Synthétiques acceptées (%) :

| Condition | Étape 1 | Sans augmentation | Avec augmentation |
|---|---|---|---|
| `ref` | 0,51 | 7,07 | 2,89 |
| `opus_16` | 0,24 | 0,78 | 5,17 |
| `vad` | 0,10 | 0,48 | 1,43 |
| `vad_aac64` | 0,41 | 0,71 | 0,99 |

### Lecture

On compare surtout chaque condition à `ref` **pour un même modèle** (même seuil), ce qui évite l'instabilité du seuil entre modèles.

- **Opus 16 kb/s casse les modèles non augmentés.** Pour le modèle de l'étape 1, l'EER triple (10,9 → 29,1 %) et 98 % des vraies voix sont rejetées ; sans augmentation, 13,0 → 22,7 % et 82 %. Avec augmentation, l'effet est faible (8,5 → 13,6 %, 33 %). La robustesse à Opus vient donc de l'augmentation, pas du fine-tuning seul. Réserve : Opus 16 kb/s fait partie des débits vus pendant l'entraînement augmenté.
- **Le découpage par VAD reproduit le symptôme de ML-ITW pour tous les modèles.** L'EER bouge peu (les classes restent séparables), mais tous les scores glissent vers « synthétique » : 90 %, 90 % et 63 % de vraies voix rejetées, et 83 à 85 % pour les trois modèles avec l'AAC en plus. Ni le fine-tuning ni l'augmentation actuelle ne corrigent cet effet. Interprétation : le modèle s'appuie sur les silences de début et de fin, plus longs chez les vraies voix d'ASVspoof 2019 (Müller et al.) ; ML-ITW, découpé par VAD, n'en a presque pas.
- **AAC, MP3 et bande passante ne sont pas en cause** : effets faibles, et l'AAC réduit même un peu l'EER.
- **Normaliser le niveau améliore les trois modèles** (EER de 6,0 à 8,0 %) : le volume semble brouiller un peu leurs décisions.
- **Aucune condition n'atteint l'EER de ML-ITW (~44 %).** La pire, Opus pour le modèle de l'étape 1, s'arrête à 29 %. Le canal et le découpage expliquent le biais vers « synthétique », mais pas toute la perte de séparation ; restent probablement les générateurs récents, la langue et le style de parole.

### Limites

- Les taux à seuil fixe dépendent d'un seuil mal déterminé (voir plus haut) ; l'EER et l'AUC sont plus fiables.
- In-the-Wild sert ici à orienter la piste D : son chiffre d'évaluation n'est plus tout à fait indépendant. Le chiffre de référence du rapport reste la partie finale de ML-ITW.
- Une seule transformation à la fois (sauf `vad_aac64`) : les interactions entre conditions ne sont pas mesurées.

### Suite (piste D)

Cible la plus claire : **le découpage par VAD**. Fine-tuner avec les silences retirés des extraits d'ASVspoof 2019 (mêmes réglages Silero), en gardant la même augmentation, les mêmes réglages et la même sélection que le modèle augmenté, qui sert de témoin. Évaluer sur `vad` et `vad_aac64` d'In-the-Wild, puis sur la partie diagnostic de ML-ITW.

### Reproduire

```bash
sbatch slurm/degrade_itw.sh poids/Best_LA_model_for_DF.pth tak
sbatch slurm/degrade_itw.sh runs/noaug/best.pth noaug
sbatch slurm/degrade_itw.sh runs/aug/best.pth aug
```

Chaque job lit le seuil dans `scores/<modèle>_dev.csv` (produit par `slurm/eval_scores.sh`) et écrit ses scores dans `scores/piste_b/` (~50 min par modèle, tranche MIG H100).