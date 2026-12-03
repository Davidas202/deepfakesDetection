# Modèle coupé à la couche 8 (étape 9)

Ce modèle reprend le détecteur XLS-R + AASIST de Tak (`Best_LA_model_for_DF.pth`, utilisé comme point de départ de l'entraînement), coupé après la couche 8 de XLS-R. AASIST et les couches 9 à 24 sont remplacés par une moyenne dans le temps et une seule couche linéaire. Il a été fine-tuné sur ASVspoof 2019 LA train et 2 % de SpoofCeleb train (liste C2 de l'étape 7), avec les mêmes réglages que le run C2.

## Résultats (EER en %)

| Modèle | ML-ITW diagnostic | Anglais | Autres langues | In-the-Wild | SpoofCeleb eval | ASVspoof eval |
| --- | --- | --- | --- | --- | --- | --- |
| Modèle de départ (Tak) | 42,6 | 42,7 | 41,5 | 13,5 | 32,9 | 0,1 |
| C2, fine-tuning complet, mêmes données | 36,2 | 39,0 | 32,4 | 6,3 | 2,2 | 1,5 |
| **Coupé à la couche 8 (`coupe8_C2`)** | **26,1** | **28,0** | **25,4** | 6,9 | **1,0** | 1,0 |

ML-ITW diagnostic compte 17 050 extraits et 110 locuteurs. L'intervalle de confiance à 95 % par bootstrap des locuteurs va de 21,5 à 32,2 %. La partie finale d'ML-ITW n'a pas encore été utilisée.

## Fichiers à télécharger

Un seul fichier de poids est nécessaire, `retenu.pth` ([lien Drive](LIEN_DRIVE_RETENU)). Il contient tous les poids du modèle coupé, du front-end convolutif à la tête (116 M de paramètres). Le modèle de Tak n'est pas nécessaire.

Il faut aussi le dépôt de Tak, qui fournit l'architecture, et le XLS-R pré-entraîné, que son code lit pour construire le modèle.

```bash
git clone https://github.com/TakHemlata/SSL_Anti-spoofing.git
git -C SSL_Anti-spoofing checkout 4acaa61dcef5f7610f43aa4d0b29c4559b970cd2
pip install --no-build-isolation --editable SSL_Anti-spoofing/fairseq-a54021305d6b3c4c5959ac9395135f63202db8f1
wget -O SSL_Anti-spoofing/xlsr2_300m.pt https://dl.fbaipublicfiles.com/fairseq/wav2vec/xlsr2_300m.pt
```

L'environnement de l'étape 7 fonctionne tel quel (Python 3.10, `torch==2.5.1`, `numpy==1.23.5`, `pip<24.1`, `setuptools<70`). Les cellules 2 et 3 de `etape8b_tetes_dose_augmentation_colab.ipynb` l'installent sur Colab.

## Charger le modèle

Depuis la racine de ce dépôt, avec `analysis/` et `scripts/` dans le chemin.

```python
import sys, torch
sys.path[:0] = ["analysis", "scripts", "SSL_Anti-spoofing"]
from truncated_model import load_truncated

model = load_truncated("SSL_Anti-spoofing", "retenu.pth", layers=8, device="cuda")
```

## Scorer un fichier audio

Le modèle attend la même entrée que celui de Tak, de l'audio à 16 kHz ramené à 64 600 échantillons (environ 4 s, répété si plus court, coupé si plus long).

```python
import librosa
from data_utils_SSL import pad

waveform, _ = librosa.load("extrait.flac", sr=16000)
batch = torch.tensor(pad(waveform, 64600), dtype=torch.float32)[None].to("cuda")
with torch.no_grad():
    logit = model(batch)[:, 1]        # logit « vraie voix », plus haut = plus probablement vrai
    probability = torch.sigmoid(logit)
```

## Extraire la représentation pour un méta-classifieur

`model.embed` renvoie le vecteur de 1 024 nombres que la tête linéaire reçoit, soit la sortie de la couche 8 moyennée dans le temps.

```python
with torch.no_grad():
    features = model.embed(batch)     # batch x 1024
```

## Mises en garde

- **Le seuil dépend de la langue.** Avec un seul seuil, le modèle rejette trop de vraies voix chinoises et japonaises (30 à 38 %) et accepte trop de faux en allemand, en espagnol et en turc (55 à 70 %). Un méta-classifieur qui recalibre les scores pourrait justement corriger ça.
- **Ne pas entraîner ni régler sur ML-ITW ou In-the-Wild.** Ce sont nos jeux de test. La partie finale d'ML-ITW doit rester intacte pour une seule évaluation, à la fin.
- **Un seul run.** Une deuxième graine de C1 donnait 34,5 % contre 35,1 %, ce qui suggère une faible variation, mais `coupe8_C2` n'a pas encore été répété.

## Réentraîner

Le chargement et le scoring ne demandent que `scripts/eval_eer.py`, déjà sur `main`. Le réentraînement demande en plus la version de `scripts/train_mirror.py` de l'étape 7 (options `--extra-list`, `--selection-list` et autres), qui n'est pas encore sur `main`.

`analysis/truncated_model.py train` reprend `scripts/train_mirror.py` en remplaçant le modèle. Les options en plus sont `--layers`, `--heads-file`, `--head-name` et `--head-lr`. La commande exacte du run est dans la section « Étape 9 » du notebook `etape8b_tetes_dose_augmentation_colab.ipynb`, avec `--layers 8 --heads-file tetes.joblib --head-name l8_scl025 --head-lr 1e-5` en plus des options du run C2.
