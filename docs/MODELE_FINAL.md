# Modèle final, `c8_mlp_temoin` (étape 14)

> **Ce n'est plus le meilleur modèle.** Le meilleur est maintenant `f5eleven` (18,9 % sur ML-ITW complet contre 25,4 % pour celui-ci). La liste des modèles fournis, leurs résultats et leurs liens sont dans [MODELES.md](MODELES.md). Tout ce qui suit (chargement, script, plongements, seuil) vaut aussi pour eux, puisqu'ils ont la même architecture.

C'était le modèle retenu à l'étape 14, et c'est sur lui que portent les analyses de [`2_le_modele/`](../2_le_modele/README.md). Il garde le front-end convolutif et les couches 1 à 8 de XLS-R du détecteur de Tak (`Best_LA_model_for_DF.pth`, point de départ de l'entraînement). AASIST et les couches 9 à 24 sont remplacés par une moyenne dans le temps de la sortie de la couche 8, suivie d'une tête comité, soit 25 petits MLP (une couche cachée de 256 unités) placés côte à côte, dont on moyenne les probabilités.

Il remplace `coupe8_C2` (étape 9, tête linéaire). Il gagne environ 4 points sur ML-ITW diagnostic et 2 points sur In-the-Wild.

## Comment il a été obtenu

- Départ, `c8_mlp_comite`, c'est-à-dire le réseau de `coupe8_C2` avec la tête comité apprise sur sa couche 8 figée.
- Fine-tuning de tout le modèle (122 M de paramètres) avec la recette de `coupe8_C2`, soit ASVspoof 2019 LA train et 2 % de SpoofCeleb train (liste C2 de l'étape 7), RawBoost algo 3, lr 1e-6, 6 376 mises à jour, graine 1234.
- Point de sauvegarde choisi sur `selection.csv` (EER 0,36 %, 3e quart de l'entraînement), sans regarder les jeux de test.

## Résultats (EER en %)

| Modèle | ML-ITW diagnostic | Anglais | Autres langues | In-the-Wild | SpoofCeleb eval | ASVspoof eval |
| --- | --- | --- | --- | --- | --- | --- |
| Modèle de départ (Tak) | 42,6 | 42,7 | 41,5 | 13,5 | 32,9 | 0,1 |
| `coupe8_C2` (tête linéaire) | 26,1 | 28,0 | 25,4 | 6,9 | 1,0 | 1,0 |
| **`c8_mlp_temoin`** | **21,8** | **20,7** | **22,4** | **5,1** | 1,1 | 0,4 |

ML-ITW diagnostic compte 17 050 extraits et 110 locuteurs. L'intervalle de confiance à 95 % de `c8_mlp_temoin` (bootstrap sur les locuteurs) va de 17,0 à 27,4 %. La partie finale d'ML-ITW a été lue une seule fois pour ce modèle, à l'étape 26 ([rapport](../3_generateurs/c_partie_finale/etape26_partie_finale.md)), avec 28,9 % sur la partie finale et 25,4 % sur ML-ITW complet.

## Fichiers à télécharger

Un seul fichier de poids, `retenu.pth` (490 Mo), [sur le Drive](https://drive.google.com/file/d/1ARAzIxVhuIr_1lDfdePA5Zt-N7Dul-34/view) (copie publique de `etape14/runs/c8_mlp_temoin/retenu.pth`) ou sur Hugging Face sous le nom [`xlsr-l8-mlp-seed1234.pth`](https://huggingface.co/lab-to-wild-deepfakes/xlsr-l8-detectors/blob/main/xlsr-l8-mlp-seed1234.pth) (dépôt privé pour l'instant). Il contient tous les poids du modèle, du front-end à la tête. Le modèle de Tak n'est pas nécessaire.

Il faut aussi le dépôt de Tak, qui fournit l'architecture, et le XLS-R pré-entraîné, que son code lit pour construire le modèle.

```bash
git clone https://github.com/TakHemlata/SSL_Anti-spoofing.git
git -C SSL_Anti-spoofing checkout 4acaa61dcef5f7610f43aa4d0b29c4559b970cd2
pip install --no-build-isolation --editable SSL_Anti-spoofing/fairseq-a54021305d6b3c4c5959ac9395135f63202db8f1
wget -O SSL_Anti-spoofing/xlsr2_300m.pt https://dl.fbaipublicfiles.com/fairseq/wav2vec/xlsr2_300m.pt
pip install librosa soundfile scikit-learn
```

L'environnement de nos notebooks fonctionne tel quel (Python 3.10, `torch==2.5.1`, `numpy==1.23.5`, `pip<24.1`, `setuptools<70`). Les cellules d'installation des notebooks Colab des étapes 7 à 22 l'installent.

## Noter des fichiers audio (script)

```bash
python analysis/score_audio.py --tak-repo SSL_Anti-spoofing --weights retenu.pth --out scores.csv mes_extraits/
```

Les entrées peuvent être des fichiers, des dossiers (parcourus récursivement) ou des listes (`.txt`, un chemin par ligne, ou `.csv` avec une colonne `path`). Le CSV de sortie a une ligne par fichier, avec `path`, `duree_s`, `logit`, `probabilite_vrai` et `erreur`. Un fichier illisible est signalé dans `erreur`, et les autres sont quand même notés. `--device` choisit `cuda`, `mps` ou `cpu` (par défaut, le plus rapide disponible), et `--batch` règle la taille des lots.

Le logit est celui de la classe « vraie voix ». Plus il est haut, plus l'extrait est probablement vrai. Pour la tête comité, `probabilite_vrai` est la moyenne des probabilités des 25 MLP.

## Charger le modèle en Python

Depuis la racine de ce dépôt.

```python
import sys, torch
sys.path[:0] = ["analysis", "scripts"]
from truncated_model import load_run
import eval_eer, librosa

model = load_run("SSL_Anti-spoofing", "retenu.pth", device="cuda")

waveform, _ = librosa.load("extrait.flac", sr=16000)
batch = torch.tensor(eval_eer.pad(waveform), dtype=torch.float32)[None].to("cuda")
with torch.no_grad():
    logit = model(batch)[:, 1]           # logit « vraie voix »
    probability = torch.sigmoid(logit)
```

Le modèle attend la même entrée que celui de Tak, de l'audio à 16 kHz ramené à 64 600 échantillons (environ 4 s). `eval_eer.pad` garde le début de l'extrait et le répète s'il est plus court. Le reste d'un extrait plus long n'est pas regardé. C'est ainsi que tous nos chiffres ont été obtenus.

## Représentation pour un méta-classifieur

`model.embed` renvoie le vecteur de 1 024 nombres que reçoit la tête, soit la sortie de la couche 8 moyennée dans le temps. Le script l'écrit avec `--embeddings plongements.npz` (clés `path` et `l8`).

```python
with torch.no_grad():
    features = model.embed(batch)        # batch x 1024
    logit = model.head(features)[:, 0]   # même logit que model(batch)[:, 1]
```

Nos analyses (étapes 20 et 22, partie diagnostic d'ML-ITW) montrent que cette représentation contient bien plus que ce que la tête de labo en tire. Une tête réapprise avec des étiquettes du domaine visé descend vers 11 à 16 % d'EER sur ML-ITW, contre 21,8 % pour la tête du modèle, et il suffit de 16 à 32 locuteurs étiquetés par classe pour passer sous 20 %. Un méta-classifieur entraîné sur des données proches du domaine visé a donc de la marge. Ces sondes ont été entraînées et testées dans ML-ITW diagnostic (locuteurs différents), ce sont des bornes et non des détecteurs.

## Choisir un seuil

Le script ne tranche pas, il renvoie un score. Le seuil appris en labo transfère mal. Au seuil de l'EER sur ASVspoof eval (logit 2,48), le modèle rejette 7,7 % des vraies voix d'ML-ITW diagnostic, mais il accepte 52,3 % des faux. Choisissez le seuil sur des données étiquetées proches de celles à traiter, jamais sur le jeu de test.

## Mises en garde

- **Ne pas entraîner ni régler sur ML-ITW ou In-the-Wild.** Ce sont nos jeux de test. La partie finale d'ML-ITW n'a servi à aucun choix jusqu'à l'étape 26. Les étapes 29 et 30 ont été faites après l'avoir lue (voir [MODELES.md](MODELES.md)).
- **Un seul run.** Entre deux graines de `coupe8_C2`, l'écart était de 1,4 point sur ML-ITW. Un run proche (`c8_mlp_f5c2x10`, mêmes réglages avec des clones F5-TTS en plus) donne 21,4 %, ce qui va dans le même sens.
- **Les 4 premières secondes seulement.** Le score d'un long enregistrement ne regarde que son début.
- **Augmentations de David.** Les mettre à la place de RawBoost pendant ce fine-tuning a nui sur ML-ITW (28,5 % contre 21,8 %). Ce modèle utilise RawBoost.

## Réentraîner

Le chargement et la notation ne demandent que `analysis/truncated_model.py`, `analysis/score_audio.py` et `scripts/eval_eer.py`. Le réentraînement passe par `analysis/truncated_model.py train`, qui reprend `scripts/train_mirror.py` (options `--extra-list`, `--selection-list`), avec en plus `--start-weights` (réseau de `coupe8_C2`), `--committee-heads-file` et `--committee-names` (la tête comité de départ). La commande exacte est dans le carnet [`etape14_augmentation_colab.ipynb`](../2_le_modele/b_modele_coupe/etape14_augmentation_colab.ipynb).
