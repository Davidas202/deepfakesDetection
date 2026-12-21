# 3. Les générateurs (section 4.3 et tableau 3 du papier)

Le modèle coupé à la couche 8 voit-il assez de générateurs différents ? On ajoute des clones F5-TTS, puis des faux de générateurs commerciaux (ElevenLabs), et on mesure le gain sur la partie finale d'ML-ITW.

EER en %, IC à 95 % par bootstrap sur les locuteurs. Les modèles fournis et leurs poids sont décrits dans [`docs/MODELES.md`](../docs/MODELES.md).

## a. Clones F5-TTS ([`a_f5/`](a_f5/))

Carnets [10](a_f5/etape10_f5_spoofceleb_colab.ipynb), [21](a_f5/etape21_generateurs_colab.ipynb) et [24](a_f5/etape24_generateurs_ft_colab.ipynb). Les clones viennent de `scripts/build_spoofceleb_clones.py` et `scripts/build_generator_clones.py`.

| Rapport | Question | Réponse courte |
|---|---|---|
| [Étape 10](a_f5/etape10_clones_f5_spoofceleb.md) | Des clones F5-TTS de SpoofCeleb aident-ils une tête linéaire ? | 31,7 à 28,2 avec 2 % de SpoofCeleb |
| [Étape 10, petite dose](a_f5/etape10_clones_f5_petite_dose.md), [modèle coupé](a_f5/etape10b_clones_f5_modele_coupe.md) | Variantes de l'étape 10 | Voir les tableaux |
| [Étape 14c](a_f5/etape14c_clones_f5_forte_dose.md) | Et une forte dose de clones (4 498 clones répétés 10 fois, `c8_mlp_f5c2x10`) ? | Pas d'effet net sur la partie diagnostic (−0,4 point) |
| [Étape 21](a_f5/etape21_variete_des_generateurs.md) | La variété des générateurs aide-t-elle, à nombre de faux égal ? | Pas d'effet net (−1,1 point) |
| [Étape 24](a_f5/etape24_trois_generateurs_finetuning.md) | Et pendant le réentraînement ? | Pas d'effet net (−0,1 point) |

## b. Générateurs commerciaux et ElevenLabs ([`b_commerciaux/`](b_commerciaux/))

Carnets [25](b_commerciaux/etape25_generateurs_colab.ipynb), [27](b_commerciaux/etape27_voix_colab.ipynb), [29](b_commerciaux/etape29_f5_elevenlabs_colab.ipynb) et [30](b_commerciaux/etape30_controles_colab.ipynb). Les lecteurs audio ont été retirés des carnets 25 et 27.

| Rapport | Question | Réponse courte |
|---|---|---|
| [Étape 25](b_commerciaux/etape25_generateurs_commerciaux.md), [sans Fish Audio](b_commerciaux/etape25_generateurs_commerciaux_sans_fish.md) | Des générateurs commerciaux aident-ils une sonde ? | ElevenLabs et OpenAI indéterminés, Fish Audio nuit |
| [Étape 27](b_commerciaux/etape27_voix_ou_generateur.md) | Est-ce la voix ou le générateur qui compte ? | La voix, indéterminée (+0,4). Le générateur aide (ElevenLabs −4,0 contre F5 avec d'autres voix) |
| [Étape 29](b_commerciaux/etape29_f5_et_elevenlabs.md) | F5 et ElevenLabs aident-ils en fine-tuning, avec deux nouvelles graines ? | Oui, F5 −3,5 sur le témoin, ElevenLabs encore −2,7 sur F5 (ML-ITW complet) |
| [Étape 30](b_commerciaux/etape30_controles_elevenlabs.md) | Le gain vient-il vraiment d'ElevenLabs ? | Oui pour les trois contrôles (−2,9, −3,1 et −3,1). `f5eleven` atteint 18,9 sur ML-ITW complet |

Les étapes 29 et 30 ont été faites après la lecture de la partie finale (étape 26), sur les mêmes locuteurs. Leurs résultats sont exploratoires. Dans les listes d'entraînement, les clones F5 sont répétés 10 fois et les faux ElevenLabs 40 fois, pour qu'ils pèsent assez à côté de C2.

## c. Partie finale d'ML-ITW ([`c_partie_finale/`](c_partie_finale/))

| Rapport | Question | Réponse courte |
|---|---|---|
| [Étape 26](c_partie_finale/etape26_partie_finale.md) ([carnet](c_partie_finale/etape26_finale_colab.ipynb)) | Que valent les modèles retenus sur les 70 locuteurs gardés à part, lus une seule fois ? | `c8_mlp_temoin` 28,9, `c8_mlp_f5c2x10` 22,7 (−6,2 [−12,2 ; −0,6]). Sur ML-ITW complet, 25,4 et 22,2 |
