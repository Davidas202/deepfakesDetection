# Installation sur la plateforme de calcul du cours (ICE, Université Laval)

Ces commandes remplacent `setup.sh`, qui est prévu pour un ordinateur personnel (WSL2/Linux avec conda).


## 0. Se connecter

- **Jupyter** (sans VPN) : https://jupyter.ice.ulaval.ca, puis *File → New → Terminal*.

## 1. Accès au dépôt privé (une seule fois)

```bash
ssh-keygen -t ed25519 -C "plateforme-ulaval"   # appuyer 3 fois sur Entrée, sans rien taper
cat ~/.ssh/id_ed25519.pub                      # copier toute la ligne
```

Sur GitHub : photo de profil → *Settings* → *SSH and GPG keys* → *New SSH key* → coller → *Add SSH key*.

```bash
ssh -T git@github.com    # répondre yes ; doit afficher « Hi <utilisateur>! »
```

## 2. Cloner le dépôt

```bash
cd ~
git clone --recursive git@github.com:Davidas202/deepfakesDetection.git
cd deepfakesDetection
git checkout <branche>            # ex. main ou david
git submodule update --init       # indispensable : sinon external/SSL_Anti-spoofing est vide
ls external/SSL_Anti-spoofing     # doit montrer model.py, main_SSL_LA.py, fairseq-a5402.../
```

## 3. Environnement Python (une seule fois)

```bash
module --force purge
module load StdEnv/2023 python/3.10.13 arrow/15.0.1
python -m venv ~/env_deepfake
source ~/env_deepfake/bin/activate
mkdir -p ~/tmp && export TMPDIR=~/tmp          # /tmp ne fait que 4 Go sur les nœuds

# PyTorch fourni par la plateforme (compilé pour la H100)
pip install --no-index torch==2.5.1 torchaudio==2.5.1

# Bibliothèques du projet
pip install "numpy==1.22.4" cython wheel setuptools
pip install librosa soundfile scikit-learn tqdm gdown "numpy==1.22.4" "datasets==2.21.0"

# fairseq de Tak et al. (version de 2021 incluse dans le sous-module)
cd ~/deepfakesDetection/external/SSL_Anti-spoofing/fairseq-a54021305d6b3c4c5959ac9395135f63202db8f1
pip install --no-build-isolation --editable ./
cd ~/deepfakesDetection
```

Vérification :

```bash
python -c "import torch, numpy, pyarrow, datasets, fairseq; print('torch', torch.__version__, '| numpy', numpy.__version__, '| pyarrow', pyarrow.__version__, '| datasets', datasets.__version__, '| fairseq OK')"
python -c "import torch; x=torch.randn(512,512,device='cuda'); print(torch.cuda.get_device_name(0), (x@x).sum().item())"
```

Attendu : `torch 2.5.1 | numpy 1.22.4 | pyarrow 15.0.1 | datasets 2.21.0 | fairseq OK`, puis le nom du GPU et un nombre, **sans** avertissement « not compatible ».

## 4. Script d'activation (une seule fois)

```bash
cat > ~/activer_deepfake.sh <<'EOF'
module --force purge
module load StdEnv/2023 python/3.10.13 arrow/15.0.1
source ~/env_deepfake/bin/activate
export TMPDIR=~/tmp
EOF
```

**À chaque nouvelle session** (terminal Jupyter, SSH ou script Slurm) :

```bash
source ~/activer_deepfake.sh
```

L'ordre compte : le module `arrow` doit être chargé **avant** d'activer l'environnement.

## 5. Poids des modèles

```bash
cd ~/deepfakesDetection
wget -O external/SSL_Anti-spoofing/xlsr2_300m.pt https://dl.fbaipublicfiles.com/fairseq/wav2vec/xlsr2_300m.pt
mkdir -p poids
gdown --folder https://drive.google.com/drive/folders/1c4ywztEVlYVijfwbGLl9OEa1SNtFKppB -O poids
ls -lh poids external/SSL_Anti-spoofing/xlsr2_300m.pt   # 3 fichiers d'environ 1,2 Go
```

Si `gdown` échoue (limite de Google Drive), télécharger `LA_model.pth` et `Best_LA_model_for_DF.pth`
avec le navigateur, puis les téléverser dans `deepfakesDetection/poids/` avec le bouton *Upload* de Jupyter.

Test de chargement :

```bash
cd ~/deepfakesDetection/external/SSL_Anti-spoofing
python -c "
import torch
from model import Model
m = Model(None, 'cuda')
s = torch.load('$HOME/deepfakesDetection/poids/Best_LA_model_for_DF.pth', map_location='cuda')
s = {k.replace('module.', '', 1): v for k, v in s.items()}
m.load_state_dict(s); m = m.to('cuda').eval()
with torch.no_grad(): print('Sortie :', m(torch.randn(1, 64600, device='cuda')))
"
cd ~/deepfakesDetection
```

Attendu : `Sortie : tensor([[..., ...]], device='cuda:0')`.

## 6. Données

En attendant un espace d'équipe partagé, dans `~/deepfakesDetection/data/` (quota personnel : 50 Go).

```bash
mkdir -p ~/deepfakesDetection/data && cd ~/deepfakesDetection/data

# In-the-Wild (8,2 Go)
wget https://huggingface.co/datasets/mueller91/In-The-Wild/resolve/main/release_in_the_wild.zip
unzip -q release_in_the_wild.zip && rm release_in_the_wild.zip

# ASVspoof 2019 LA (7,1 Go) : le serveur d'Édimbourg est très lent.
# Le plus simple : téléverser LA.zip avec Jupyter, puis :
unzip -q LA.zip && rm LA.zip
cd ~/deepfakesDetection
```

ML-ITW est téléchargé automatiquement par `eval_eer.py` au premier lancement (3,3 Go, dans `~/.cache/huggingface`).
**Faire ce premier lancement dans un terminal Jupyter** (par ex. avec `--limit 200`), au cas où les nœuds Slurm n'auraient pas accès à Internet.

## 7. Lancer une évaluation avec Slurm

Fichier `eval_asv19.sh` :

```bash
#!/bin/bash
#SBATCH --job-name=eval_asv19
#SBATCH --partition=batch_gpu
#SBATCH --gres=shard:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-01:00:00
#SBATCH --output=logs/%x_%j.out

source ~/activer_deepfake.sh
cd ~/deepfakesDetection
python scripts/eval_eer.py --corpus asv19 --root data/LA \
  --repo external/SSL_Anti-spoofing --weights poids/Best_LA_model_for_DF.pth \
  --batch 8 --workers 4 --out scores/asv19.csv
```

```bash
mkdir -p logs scores
sbatch eval_asv19.sh
sq                         # suivre ses tâches
cat logs/eval_asv19_*.out  # résultat ; attendu : EER ≈ 0,15 %
```

Annuler une tâche : `scancel <JobID>`.

## Règles de la plateforme à respecter

- **Maximum 8 Go de mémoire GPU par tâche** : utiliser `--batch 8` (ou moins) pour l'évaluation.
- **1 GPU par tâche**, en *shards* (1 à 4) ; commencer avec 2.
- Les longs calculs passent par **Slurm** (48 h max), pas par Jupyter (sessions de 24 h max, fermées après 2 h d'inactivité).
- **Aucune sauvegarde** : rapatrier les résultats et les modèles entraînés.
- 50 Go par personne ; plus d'espace sur demande à `sse.aide@ulaval.ca`.