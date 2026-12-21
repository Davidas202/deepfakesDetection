# Modèles fournis

Tous les modèles ci-dessous, sauf `coupe8_C2` (tête linéaire), ont la même architecture que `c8_mlp_temoin` (voir [MODELE_FINAL.md](MODELE_FINAL.md)), soit le front-end et les couches 1 à 8 de XLS-R du détecteur de Tak, suivis d'une tête comité de 25 MLP. Seules les données de fine-tuning changent. Chaque fichier `.pth` (490 Mo) contient tous les poids et se charge de la même façon, avec `load_run` ou `analysis/score_audio.py`.

**Le meilleur modèle est `f5eleven`.** Les quatre premiers modèles correspondent aux lignes du modèle coupé à la couche 8 du tableau 3 du papier, dans le même ordre.

Les poids des cinq modèles sont sur Hugging Face, https://huggingface.co/lab-to-wild-deepfakes/xlsr-l8-detectors. Ce dépôt est privé pour l'instant, il faut être invité dans l'organisation. En attendant, tous sauf `coupe8_C2` sont aussi dans un dossier Google Drive public (lecture avec le lien), https://drive.google.com/drive/folders/1sBqj85J5ZVbHTG2ElcLdAxx-znj-odvz

## Résultats (EER en %, ML-ITW)

| Modèle | Données de fine-tuning | Complet | Partie finale | Diagnostic | Poids |
|---|---|---|---|---|---|
| `coupe8_C2` | C2, tête linéaire au lieu de la tête comité (étape 9) | 28,3 | 31,1 | 26,1 | [`xlsr-l8-linear.pth`](https://huggingface.co/lab-to-wild-deepfakes/xlsr-l8-detectors/blob/main/xlsr-l8-linear.pth) |
| `temoin` | C2 seul (recette de `c8_mlp_temoin`) | 24,6 | 27,9 | 21,9 | [temoin_s1235.pth](https://drive.google.com/file/d/1EBxei4MzGzl4SmIvnmCvY1gn6rVzZS_k/view), [`xlsr-l8-mlp.pth`](https://huggingface.co/lab-to-wild-deepfakes/xlsr-l8-detectors/blob/main/xlsr-l8-mlp.pth) |
| `f5` | C2 + clones F5-TTS ×10 (recette de `c8_mlp_f5c2x10`) | 21,9 | 23,1 | 20,6 | [f5_s1235.pth](https://drive.google.com/file/d/1pIhN1xacjuTwZ5Lg3R9cnKQmWtmoWJIR/view), [`xlsr-l8-mlp-f5.pth`](https://huggingface.co/lab-to-wild-deepfakes/xlsr-l8-detectors/blob/main/xlsr-l8-mlp-f5.pth) |
| **`f5eleven`** (meilleur) | C2 + clones F5-TTS ×10 + ElevenLabs et ses vraies voix en AAC | **18,9** | **21,4** | **16,7** | [f5eleven_s1235_MEILLEUR.pth](https://drive.google.com/file/d/1QxGWKcMUSIWqGi80VXr-JKMsw8q75PZG/view), [`xlsr-l8-mlp-f5-elevenlabs.pth`](https://huggingface.co/lab-to-wild-deepfakes/xlsr-l8-detectors/blob/main/xlsr-l8-mlp-f5-elevenlabs.pth) |
| `c8_mlp_temoin` | C2 seul, graine 1234 (étape 14) | 25,4 | 28,9 | 21,8 | [c8_mlp_temoin.pth](https://drive.google.com/file/d/1ARAzIxVhuIr_1lDfdePA5Zt-N7Dul-34/view), [`xlsr-l8-mlp-seed1234.pth`](https://huggingface.co/lab-to-wild-deepfakes/xlsr-l8-detectors/blob/main/xlsr-l8-mlp-seed1234.pth) |

- ML-ITW complet = diagnostic + finale, 24 529 extraits et 180 locuteurs, le chiffre comparable à Li et al. Intervalles de confiance à 95 % (bootstrap sur les locuteurs) dans les rapports [étape 26](../3_generateurs/c_partie_finale/etape26_partie_finale.md), [étape 29](../3_generateurs/b_commerciaux/etape29_f5_et_elevenlabs.md) et [étape 30](../3_generateurs/b_commerciaux/etape30_controles_elevenlabs.md).
- C2 = ASVspoof 2019 LA train et 2 % de SpoofCeleb train (liste C2 de l'étape 7). Même recette de fine-tuning que `c8_mlp_temoin` pour tous (RawBoost algo 3), seules les listes de données et la graine changent.
- Les modèles `f5eleven`, `f5` et `temoin` fournis sont ceux de la graine 1235. La graine 1236 donne presque les mêmes chiffres (`f5eleven` 19,0 % sur le complet), et moyenner les scores des deux graines n'apporte rien. Le tableau 3 du papier rapporte la moyenne des graines 1235 et 1236 (25,2, 21,7 et 19,0 % sur le complet), d'où les petits écarts avec ce tableau-ci.

## Ce que fait chaque modèle

- **`coupe8_C2`**. Même réseau coupé à la couche 8, avec une simple tête linéaire.
- **`temoin` et `c8_mlp_temoin`**. La tête comité de MLP, données de labo seulement. `c8_mlp_temoin` est celui sur lequel portent les analyses de la section 4.2 du papier (sondes, figure 1).
- **`f5`**. Ajoute des clones F5-TTS de vraies voix de SpoofCeleb (paires miroir), soit 4 498 clones répétés 10 fois dans la liste d'entraînement pour qu'ils pèsent assez à côté de C2. Gain d'environ 3,5 points sur `temoin`.
- **`f5eleven`**. Ajoute en plus 420 faux ElevenLabs et les vraies voix correspondantes, tous recompressés en AAC 32 kb/s et suréchantillonnés pour faire environ 15 % des faux vus à l'entraînement. Gain d'environ 6 points sur `temoin` et 2,7 points sur `f5`. Remplacer ElevenLabs par autant de clones F5 d'autres voix ne donne rien, le gain vient donc du générateur et non du simple ajout de faux.

## Réserve sur `f5eleven`, `f5` et `temoin` (étapes 29 et 30)

Ces modèles ont été entraînés après la lecture de la partie finale d'ML-ITW à l'étape 26, et évalués sur les mêmes locuteurs. Aucun extrait d'ML-ITW n'a servi à l'entraînement, mais l'équipe connaissait déjà les résultats sur cette partie au moment de choisir ces variantes. Leur EER sur la partie finale est donc moins indépendant que celui de `c8_mlp_temoin` et de `c8_mlp_f5c2x10`, mesurés une seule fois. L'idée d'ajouter ElevenLabs vient de l'étape 27, faite sur la partie diagnostic seulement, et le gain se voit aussi sur cette partie.

## Licences

Les clones F5-TTS viennent de poids sous licence non commerciale (CC-BY-NC). Vérifier les licences de F5-TTS, de SpoofCeleb, du checkpoint de Tak et des conditions d'ElevenLabs avant toute diffusion ou usage hors recherche.
