# Résumé des erreurs sur ML-ITW anglais

Modèle de départ (`Best_LA_model_for_DF.pth`) → modèle fine-tuné avec les paires miroir (`runs/mirror/epoch_0.pth`). Valeurs en %. Source `analyses/mirror_mlitw_english/analyse.md` (job `analyze_mlitw` 23245, `scripts/analyze_errors.py`).

- **Vrais jugés faux** (fausses alarmes) et **faux jugés vrais** (faux négatifs) sont mesurés au seuil EER global de chaque modèle.
- **EER interne** est l'EER calculé à l'intérieur du groupe seulement. Au-dessus de 50 %, le modèle classe les faux comme plus authentiques que les vrais.

## Par plateforme

| Plateforme | Vrais / faux | Vrais jugés faux | Faux jugés vrais | EER interne | Ce que fait le modèle |
|---|---|---|---|---|---|
| YouTube | 4 202 / 222 | 33 → 36 | 45 → 46 | 40 → 41 | Reconnaît bien les vrais, manque la moitié des faux |
| X | 454 / 335 | 53 → 49 | 17 → 22 | 38 → 35 | Juge presque tout faux, donc attrape les faux |
| TikTok | 369 / 305 | **74 → 78** | 37 → 35 | 52 → 56 | Juge presque tout faux, pire cas pour les vrais |
| Rednote | 54 / 243 | 52 → 59 | 48 → 34 | 50 → 43 | Hasard (seulement 54 vrais) |
| Facebook | 687 / 195 | 69 → 65 | 49 → 60 | **59 → 63** | Erreurs dans les deux sens, faux plus « vrais » que les vrais |
| Bilibili | 1 165 / 298 | 52 → 49 | **70 → 77** | **61 → 66** | Pire cas pour les faux, ils passent pour vrais |

## Par durée de l'extrait original

| Durée | Vrais / faux | Vrais jugés faux | Faux jugés vrais | EER interne |
|---|---|---|---|---|
| 2 à 4 s | 3 166 / 952 | **57 → 52** | 38 → 41 | 47 → 46 |
| 4 à 8 s | 2 995 / 608 | 34 → 40 | 52 → 50 | 44 → 46 |
| Plus de 8 s | 770 / 38 | 22 → 31 | 45 → 37 | 33 → 40 |

Aucun extrait de moins de 2 s en anglais.

## Locuteurs

31 des 61 locuteurs ont des extraits vrais et faux. Sur leurs extraits, l'EER est de 47,6 → 50,3 %. Pour une même voix, le modèle ne distingue pas le vrai du faux.

## Lecture rapide

- **Pires vraies voix**, courtes et publiées sur TikTok ou Facebook.
- **Pires faux**, ceux de Bilibili et de Facebook.
- **Groupe le plus fiable**, les extraits de plus de 8 s, mais avec seulement 38 faux.
- **Entre les deux modèles**, les écarts vont dans les deux sens selon la plateforme, et aucun ne domine.
- **YouTube contre In-the-Wild.** Environ 40 % d'EER interne sur la partie YouTube d'ML-ITW, contre environ 10 % sur In-the-Wild, qui vient aussi de YouTube. L'échec ne vient donc pas de la plateforme, mais plutôt des faux eux-mêmes.

## À écouter en priorité

1. Les faux de Bilibili les mieux notés (`mirror_pires_faux_negatifs.csv`, filtre `platform == bilibili`).
2. Les vraies voix TikTok les plus mal notées (`mirror_pires_fausses_alarmes.csv`, filtre `platform == tiktok`).
