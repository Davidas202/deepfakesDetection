# Détection de deepfakes audio en conditions réelles

Projet IFT-7030 (Université Laval)

## Installation (Linux ou WSL2)

Prérequis : GPU NVIDIA à jour, [Miniconda](https://docs.conda.io/en/latest/miniconda.html), Git.

```bash
git clone --recursive https://github.com/Davidas202/deepfakesDetection.git
cd deepfakesDetection
conda create -n deepfake python=3.9 -y
conda activate deepfake
bash setup.sh
```

`setup.sh` installe PyTorch, le code de XLS-R + AASIST (sous-module `external/SSL_Anti-spoofing`)
et les dépendances, puis télécharge les poids : `xlsr2_300m.pt`, ainsi que `LA_model.pth` et
`Best_LA_model_for_DF.pth` dans `poids/`.
Si `gdown` échoue (limite de Google Drive pour les gros fichiers), télécharger les deux fichiers `.pth`
avec le navigateur depuis le [Drive des auteurs](https://drive.google.com/drive/folders/1c4ywztEVlYVijfwbGLl9OEa1SNtFKppB)
et les placer dans `poids/`.
Les poids et les données ne sont **pas** dans le dépôt (voir `.gitignore`).

## Données

À placer dans `data/` (non versionné) :

| Corpus | Source | Taille |
|---|---|---|
| ASVspoof 2019 LA | https://datashare.ed.ac.uk/handle/10283/3336 (`LA.zip`, à télécharger avec le navigateur) | 7,1 Go |
| In-the-Wild | https://huggingface.co/datasets/mueller91/In-The-Wild | 8,2 Go |
| ML-ITW | https://huggingface.co/datasets/nccm2p2/ML-ITW (téléchargé automatiquement par `eval_eer.py` au premier lancement) | 3,3 Go |

```bash
mkdir -p data && cd data
unzip -q LA.zip
wget https://huggingface.co/datasets/mueller91/In-The-Wild/resolve/main/release_in_the_wild.zip && unzip -q release_in_the_wild.zip
cd ..
```

## Étape 1 : évaluer XLS-R + AASIST

Point de départ retenu : `Best_LA_model_for_DF.pth`.

```bash
S=external/SSL_Anti-spoofing ; W=poids/Best_LA_model_for_DF.pth
mkdir -p scores

python scripts/eval_eer.py --corpus asv19 --root data/LA --repo $S --weights $W --out scores/asv19.csv
python scripts/eval_eer.py --corpus itw --root data/release_in_the_wild --repo $S --weights $W --out scores/itw.csv
python scripts/eval_eer.py --corpus mlitw --repo $S --weights $W --out scores/mlitw.csv
python scripts/eval_eer.py --corpus mlitw --lang english --repo $S --weights $W --out scores/mlitw_en.csv
for d in 1 2; do python scripts/eval_eer.py --corpus mlitw --lang english --duration $d --repo $S --weights $W; done
```

Sans `--duration`, chaque extrait est ramené à ~4 s (coupé ou répété), comme dans Li et al. (2026).
Ajouter `--limit 200` pour un test rapide.

### Résultats attendus (EER / AUC, `Best_LA_model_for_DF.pth`)

| Corpus | Nos résultats | Li et al. (2026), tableau 3 |
|---|---|---|
| ASVspoof 2019 LA eval | 0,15 % / 99,99 | 0,15 % / 99,99 |
| In-the-Wild | 10,48 % / 95,54 | 7,25 % / 97,30 |
| ML-ITW (complet) | 43,59 % / 58,37 | 49,40 % / 51,37 |
| ML-ITW (anglais) | 43,30 % / 58,40 | non rapporté |

Valider d'abord ASVspoof 2019 : un EER proche de 50 % sur ML-ITW ne prouve pas que le code fonctionne.
Tous les résultats (deux fichiers de poids, durées 1 et 2 s) et leur analyse sont dans [`RESULTATS.md`](RESULTATS.md).

## Structure

```
scripts/eval_eer.py         évaluation EER / AUC (ASVspoof 2019, In-the-Wild, ML-ITW, durées 1/2/4 s)
external/SSL_Anti-spoofing  code de Tak et al. (sous-module, non modifié)
poids/                      poids téléchargés (non versionné)
data/                       corpus (non versionné)
scores/                     sorties des évaluations (non versionné)
RESULTATS.md                résultats de l'étape 1
```
