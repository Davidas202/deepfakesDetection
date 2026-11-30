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
---

## Piste D : retirer les silences de début et de fin

### Question

La Piste B montre que le découpage par VAD fait rejeter 63 à 90 % des vraies voix d'In-the-Wild. Hypothèse (Müller et al., 2021) : dans ASVspoof 2019, les vraies voix commencent par un long silence et les fausses presque pas ; le modèle a appris ce raccourci.

### Silences mesurés

Script : `scripts/vad_bounds.py` (Silero VAD, `speech_pad_ms=0`, mêmes réglages que la Piste B). Train : médiane (moyenne : 1,07 s contre 0,69 s).

| Corpus | Silence initial, vraies voix | Silence initial, synthétiques |
|---|---|---|
| ASVspoof 2019 LA train | 0,99 s | 0,51 s |
| ASVspoof 2019 LA eval | 1,02 s | 0,10 s |
| SpoofCeleb | ~0,03 s | ~0,03 s |

ML-ITW et SpoofCeleb sont déjà découpés par VAD : le raccourci n'y existe pas.

### Contrôle : ASVspoof 2019 eval sans silences

Même eval, silences de début et de fin retirés (`slurm/eval_asv19_vad.sh`, `data/vad_asv19_eval.json`). EER (%) / AUC (%) :

| Modèle | Avec silences | Sans silences |
|---|---|---|
| Étape 1 | 0,15 / 99,99 | 5,77 / 98,58 |
| Avec augmentation | 0,40 / 99,97 | 8,41 / 96,84 |

Sans les silences, l'EER est multiplié par 20 à 40 : une grande partie du score « parfait » sur ASVspoof 2019 vient du silence.

### Modèle `aug_vad`

Mêmes réglages que le modèle avec augmentation (témoin), avec une seule différence : silences de début et de fin retirés des extraits de train et de dev **avant** l'augmentation (`--vad data/vad_asv19.json`).

EER (%) / AUC (%) :

| Corpus | Avec augmentation | `aug_vad` |
|---|---|---|
| ASVspoof 2019 LA eval | 0,40 / 99,97 | 9,73 / 92,31 |
| ASVspoof 2019 LA eval sans silences | 8,41 / 96,84 | 6,74 / 97,18 |
| In-the-Wild | 7,93 / 97,17 | **6,74 / 98,08** |
| ML-ITW complet | 46,07 / 57,66 | 44,85 / 57,70 |
| ML-ITW anglais | 43,98 / 59,83 | 48,45 / 52,05 |

Coïncidence vérifiée dans les logs : 6,74 % sur ASVspoof 2019 sans silences et 6,74 % sur In-the-Wild.

### Piste B refaite avec `aug_vad`

Même protocole que la Piste B (8 000 extraits d'In-the-Wild, IC bootstrap sur les locuteurs, seuil du dev ASVspoof 2019 propre de chaque modèle). Valeurs : **EER (%) [IC 95 %] / vraies voix rejetées (%)**.

| Condition | Avec augmentation | `aug_vad` |
|---|---|---|
| `ref` | 8,51 [6,0 ; 10,9] / 29,0 | 7,33 [5,1 ; 9,9] / 38,7 |
| `aac128` | 8,64 [5,7 ; 11,3] / 18,8 | 6,81 [4,8 ; 9,1] / 41,7 |
| `aac64` | 8,54 [5,7 ; 11,0] / 18,5 | 6,82 [4,8 ; 9,2] / 42,3 |
| `mp3_32` | 10,00 [6,9 ; 13,2] / 24,1 | 7,86 [5,6 ; 10,8] / 54,0 |
| `opus_16` | 13,60 [10,7 ; 16,9] / 32,7 | 10,61 [8,5 ; 13,2] / 38,5 |
| `bande_8k` | 10,68 [7,4 ; 13,8] / 26,2 | 7,80 [5,9 ; 10,5] / 36,6 |
| `niveau` | 6,00 [3,9 ; 7,9] / 25,8 | **4,94 [3,5 ; 6,8]** / 36,0 |
| `vad` | 9,70 [7,2 ; 12,3] / **63,3** | 8,28 [5,9 ; 11,1] / **55,7** |
| `vad_aac64` | 8,91 [6,8 ; 11,5] / **82,8** | 7,59 [5,6 ; 10,1] / **53,6** |

Synthétiques acceptées par `aug_vad` : 0,4 à 2,1 % selon la condition.

- **EER** : `aug_vad` est meilleur que le témoin dans toutes les conditions (de 1 à 3 points), mais les intervalles se chevauchent.
- **Effet du VAD sur le même modèle** : pour le témoin, `ref` → `vad` fait passer les vraies voix rejetées de 29 à 63 % (+34 points) ; pour `aug_vad`, de 39 à 56 % (+17 points), et `vad_aac64` passe de 83 à 54 %. Retirer les silences à l'entraînement **réduit de moitié** le glissement vers « synthétique », sans l'éliminer.
- **Seuil** : `aug_vad` rejette déjà 39 % des vraies voix sur `ref` (seuil 2,95, EER du dev 0,08 %). Le seuil reste mal déterminé : on compare donc chaque condition à `ref` pour un même modèle.

### Lecture

- **Le raccourci existait** : le modèle `aug_vad` ne l'utilise plus (meilleur sans silences qu'avec), et il devient le meilleur modèle ASVspoof sur In-the-Wild.
- **Il n'explique pas ML-ITW** : retirer les silences corrige le biais vers « synthétique » (vraies voix rejetées : 66 % au lieu de 80 % sur la partie diagnostic, voir plus bas), mais l'EER reste vers 43 à 45 %. La séparation manque toujours : reste l'hypothèse des générateurs récents.

---

## Étape 3 : fine-tuning sur SpoofCeleb

### Pourquoi

ASVspoof 2019 date de 2019 (générateurs anciens, voix lues en studio). SpoofCeleb (Jung et al., 2024, `jungjee/spoofceleb`, CC BY 4.0) contient des générateurs récents et de vraies voix de VoxCeleb1 (entrevues, conditions réelles).

### Données

Sous-ensemble choisi par `scripts/spoofceleb_select.py` (`subset_*.csv`).

| Partition | Extraits (authentiques / synthétiques) | Générateurs |
|---|---|---|
| Train | 49 616 (9 921 / 39 695) | a01 à a10 |
| Dev | 9 800 (2 000 / 7 800) | a06, a07, a11 à a14 |
| Eval | 91 130 (9 113 / 82 017) | a15 à a23, **jamais vus à l'entraînement** |

- **Locuteurs exclus** : 9 locuteurs de VoxCeleb1 présents aussi dans ML-ITW (5) ou In-the-Wild (4), retirés du train (`scripts/locuteurs_communs.py`, `exclus_train.txt`, via `vox1_meta.csv`).
- **Silences** : retirés au train et au dev (`--vad vad_spoofceleb.json`), par cohérence avec `aug_vad` ; l'effet est faible puisque SpoofCeleb n'a presque pas de silence.

### Entraînement

Mêmes réglages que l'étape 2 (Adam, lr 1e-6, lot effectif 16, bf16, sélection sur 5 000 extraits du dev **augmentés**, arrêt après 3 époques sans amélioration, 10 époques au maximum). Deux modèles : `sc_aug` (avec augmentation) et `sc_noaug` (témoin, `--no_augment`). ~41 min par époque, 7 à 8 Go GPU.

| Modèle | Époque retenue | Dev propre | Dev augmenté |
|---|---|---|---|
| Avant fine-tuning | — | 30,3 % | 41,3 % |
| `sc_noaug` | 8 | 0,98 % | 10,35 % |
| `sc_aug` | 9 (dernière) | 0,89 % | **3,22 %** |

- Sur le dev propre, les deux modèles sont équivalents ; sur le dev augmenté, `sc_aug` fait 3 fois mieux.
- `sc_noaug` mémorise le train (perte 0,008) alors que son dev augmenté stagne vers 11 % dès l'époque 1 : l'augmentation sert aussi de régularisation.
- `sc_aug` s'améliorait encore à la dernière époque, mais lentement (3,46 → 3,22 %).
- `sc_aug` a été interrompu après l'époque 0 (disque plein) et repris depuis `last.pth` (`--resume`).

### Évaluation (EER % / AUC %)

| Corpus | Étape 1 | `aug_vad` | `sc_noaug` | `sc_aug` |
|---|---|---|---|---|
| ASVspoof 2019 LA eval | 0,15 / 99,99 | 9,73 / 92,31 | 8,61 / 93,42 | 4,10 / 97,76 |
| ASVspoof 2019 LA eval sans silences | 5,77 / 98,58 | 6,74 / 97,18 | 4,58 / 98,09 | 6,54 / 97,83 |
| In-the-Wild | 10,48 / 95,54 | 6,74 / 98,08 | **2,77 / 99,46** | 3,76 / 99,37 |
| ML-ITW complet | 43,59 / 58,37 | 44,85 / 57,70 | 36,28 / 69,39 | **29,93 / 77,28** |
| ML-ITW anglais | 43,30 / 58,40 | 48,45 / 52,05 | 39,11 / 67,08 | **30,92 / 73,81** |
| SpoofCeleb eval | 33,08 / 72,84 | 20,94 / 85,66 | 0,61 / 99,95 | 0,60 / 99,98 |

### SpoofCeleb eval par générateur (EER %)

Chaque attaque est comparée à toutes les vraies voix de l'eval (`scripts/eer_par_attaque.py`).

| Attaque | Étape 1 | Avec augmentation | `aug_vad` | `sc_noaug` | `sc_aug` |
|---|---|---|---|---|---|
| a15 | 40,32 | 20,73 | 24,62 | 0,99 | 1,32 |
| a16 | 40,82 | 33,13 | 31,76 | 0,61 | 0,26 |
| a17 | 24,60 | 20,10 | 18,80 | 0,83 | 0,45 |
| a18 | 25,27 | 21,74 | 18,59 | 0,07 | 0,14 |
| a19 | 31,94 | 24,33 | 20,01 | 0,66 | 0,40 |
| a20 | 35,40 | 27,77 | 24,98 | 1,01 | 0,60 |
| a21 | 21,94 | 14,44 | 9,19 | 0,07 | 0,09 |
| a22 | 34,02 | 30,02 | 19,50 | 0,03 | 0,02 |
| a23 | 42,30 | 33,35 | 18,07 | 0,02 | 0,08 |
| **Tout** | 33,08 | 25,63 | 20,94 | 0,61 | 0,60 |

### Lecture

- **ML-ITW : −13 points.** C'est le premier changement qui améliore vraiment la séparation sur ML-ITW (AUC 58 → 77). Les générateurs récents étaient la pièce manquante principale ; on rejoint l'ordre de grandeur de Li et al. (~28 %).
- **L'augmentation aide sur ML-ITW** (29,9 contre 36,3 %, et 30,9 contre 39,1 % en anglais), où les enregistrements passent par des plateformes variées.
- **In-the-Wild** : les deux modèles SpoofCeleb sont les meilleurs (2,8 à 3,8 %). Réserve : les vraies voix de SpoofCeleb (VoxCeleb, célébrités sur YouTube) ressemblent à celles d'In-the-Wild. Les locuteurs communs ont été exclus, donc ce n'est pas une fuite, mais une proximité de domaine.
- **SpoofCeleb eval presque parfait** malgré des générateurs jamais vus. Réserve : les vraies voix de l'eval viennent du même domaine que celles du train ; le modèle peut en partie reconnaître ce domaine. ML-ITW reste le juge de la généralisation.
- **ASVspoof 2019** : l'oubli reste modéré (4 à 9 %). `sc_noaug` est meilleur **sans** silences (4,6 contre 8,6 %) : il n'a pas appris le raccourci, et les longs silences le trompent.

---

## ML-ITW : partie diagnostic

Toutes les décisions de ce document se basent sur cette partie (110 locuteurs, 17 050 extraits ; `splits/mlitw_speaker_split.csv`, `scripts/scores_par_partie.py`). La partie finale (70 locuteurs) n'a pas été regardée : elle sera évaluée une seule fois, une fois le modèle final choisi.

Valeurs : EER (%) / AUC (%) ; taux au seuil du dev ASVspoof 2019 propre de chaque modèle.

| Modèle | Complet | Anglais | Vraies rejetées | Synthétiques acceptées |
|---|---|---|---|---|
| Étape 1 | 42,67 / 59,33 | 42,56 / 59,68 | 92,68 % | 4,81 % |
| Sans augmentation | 43,00 / 60,74 | 43,00 / 57,53 | 91,33 % | 6,17 % |
| Avec augmentation | 43,87 / 60,26 | 43,24 / 60,92 | 80,14 % | 15,09 % |
| `aug_vad` | 43,05 / 59,82 | 47,21 / 53,14 | 66,28 % | 27,56 % |
| `sc_noaug` | 33,39 / 72,17 | 39,71 / 65,82 | 26,01 % | 38,03 % |
| **`sc_aug`** | **29,82 / 77,14** | **31,79 / 71,99** | 56,06 % | 15,33 % |

Mêmes conclusions que sur le corpus complet : seuls les modèles SpoofCeleb améliorent la séparation, et `sc_aug` est le meilleur.

---

## Le seuil ne se transfère pas d'un domaine à l'autre

Pour les modèles SpoofCeleb, le seuil naturel vient du dev SpoofCeleb (point EER : −0,11 pour `sc_aug`, 0,03 pour `sc_noaug`). Valeurs : **vraies voix rejetées (%) / synthétiques acceptées (%)**.

| Corpus | `sc_noaug` | `sc_aug` |
|---|---|---|
| SpoofCeleb eval | 0,61 / 0,61 | 0,58 / 0,63 |
| In-the-Wild | 2,35 / 3,24 | 3,47 / 4,03 |
| ASVspoof 2019 LA eval | 0,24 / 23,44 | 0,33 / 26,62 |
| ASVspoof 2019 LA eval sans silences | 0,53 / 16,43 | 0,64 / 22,74 |
| ML-ITW complet | 4,61 / **70,24** | 3,80 / **62,82** |
| ML-ITW anglais | 0,97 / **87,80** | 1,31 / **83,42** |

Pour `sc_aug` sur ML-ITW, selon le seuil choisi :

| Seuil pris sur… | Vraies rejetées | Synthétiques acceptées |
|---|---|---|
| dev ASVspoof 2019 | 56 % | 15 % |
| dev SpoofCeleb | 4 % | 63 % |
| ML-ITW lui-même (point EER) | ~30 % | ~30 % |

### Lecture

- **Le seuil fonctionne dans le domaine d'origine et à proximité** (SpoofCeleb, In-the-Wild : 3 à 4 % d'erreurs de chaque type).
- **Sur ML-ITW, tous les scores sont décalés vers « vrai »** : avec le seuil du dev SpoofCeleb, la majorité des synthétiques passent. Avec le seuil d'ASVspoof, c'est l'inverse. Le bon seuil pour ML-ITW se situe entre les deux.
- **Conséquence** : l'EER mesure la séparation, pas un détecteur prêt à déployer. Dans un nouveau domaine (langue, plateforme), il faudrait recalibrer le seuil sur un petit échantillon étiqueté de ce domaine.
- **ASVspoof 2019** : avec ce seuil, un quart des anciennes attaques passent, ce qui mesure concrètement l'oubli.

### Reproduire

```bash
R=/project/ens-a26-ift7030-eq02/runs ; D=/project/ens-a26-ift7030-eq02/data
# Piste D
sbatch slurm/vad_bounds.sh --parts train dev --out data/vad_asv19.json
sbatch slurm/vad_bounds.sh --parts eval --out data/vad_asv19_eval.json
sbatch slurm/train_aug.sh --vad data/vad_asv19.json --out_dir runs/aug_vad
sbatch slurm/eval_asv19_vad.sh poids/Best_LA_model_for_DF.pth:tak runs/aug/best.pth:aug runs/aug_vad/best.pth:aug_vad
sbatch slurm/degrade_itw.sh runs/aug_vad/best.pth aug_vad
# Préparation SpoofCeleb (jeton Hugging Face dans ~/.hf_token, chmod 600)
sbatch slurm/spoofceleb.sh                                   # passe 1 : métadonnées et comptes
python scripts/spoofceleb_select.py --meta $D/spoofceleb/metadata --out $D/spoofceleb
sbatch slurm/spoofceleb.sh --keep $D/spoofceleb/spoofceleb_keep.txt   # passe 2 : extraits retenus
python scripts/locuteurs_communs.py --vox_meta data/vox1_meta.csv \
  --subsets $D/spoofceleb/subset_*.csv --mlitw scores/tak_mlitw.csv \
  --itw data/release_in_the_wild/meta.csv --exclude_out $D/spoofceleb/exclus_train.txt
sbatch slurm/vad_spoofceleb.sh                               # vad_spoofceleb.json
# SpoofCeleb
ARGS="--train_csv $D/spoofceleb/subset_train.csv --dev_csv $D/spoofceleb/subset_development.csv --audio_root $D --vad $D/spoofceleb/vad_spoofceleb.json --exclude_speakers $D/spoofceleb/exclus_train.txt --epochs 10"
sbatch --mem=32G slurm/train_aug.sh $ARGS --out_dir $R/sc_aug
sbatch --mem=32G slurm/train_aug.sh $ARGS --no_augment --out_dir $R/sc_noaug
for m in sc_aug sc_noaug; do sbatch slurm/eval_scores.sh $R/$m/best.pth $m; done
sbatch slurm/eval_spoofceleb.sh $R/sc_aug/best.pth:sc_aug $R/sc_noaug/best.pth:sc_noaug
sbatch slurm/eval_asv19_vad.sh $R/sc_aug/best.pth:sc_aug $R/sc_noaug/best.pth:sc_noaug  
sbatch slurm/eval_spoofceleb.sh $R/sc_aug/best.pth:sc_aug $R/sc_noaug/best.pth:sc_noaug
sbatch slurm/eval_spoofceleb_dev.sh poids/Best_LA_model_for_DF.pth:tak runs/aug/best.pth:aug runs/aug_vad/best.pth:aug_vad $R/sc_aug/best.pth:sc_aug $R/sc_noaug/best.pth:sc_noaug
# Analyses
python scripts/scores_par_partie.py --models tak noaug aug aug_vad sc_aug sc_noaug
for m in sc_aug sc_noaug; do python scripts/seuil_fixe.py --dev scores/${m}_scdev.csv --test scores/${m}_{asv19,asv19_vad,itw,mlitw,mlitw_en,sc_eval}.csv; done
python scripts/eer_par_attaque.py scores/{tak,aug,aug_vad,sc_aug,sc_noaug}_sc_eval.csv --dev_dir scores --dev_suffix scdev
```
