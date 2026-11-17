set -e

if [ "$CONDA_DEFAULT_ENV" != "deepfake" ]; then
  echo "Active d'abord l'environnement :  conda create -n deepfake python=3.9 -y && conda activate deepfake"
  exit 1
fi

echo "== PyTorch (CUDA 12.1) =="
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

echo "== Code de XLS-R + AASIST (Tak et al., 2022) =="
git submodule update --init --recursive
# pip >= 24.1 refuse les métadonnées d'omegaconf 2.0.x, exigé par la vieille fairseq
pip install "pip<24.1"
cd external/SSL_Anti-spoofing/fairseq-a54021305d6b3c4c5959ac9395135f63202db8f1
pip install --editable ./
cd ../../..

echo "== Autres dépendances =="
pip install -r requirements.txt

echo "== Modèle XLS-R de base (~1,2 Go) =="
if [ ! -f external/SSL_Anti-spoofing/xlsr2_300m.pt ]; then
  wget -O external/SSL_Anti-spoofing/xlsr2_300m.pt https://dl.fbaipublicfiles.com/fairseq/wav2vec/xlsr2_300m.pt
fi

echo "== Poids de détection (Google Drive des auteurs) =="
mkdir -p poids
gdown --folder https://drive.google.com/drive/folders/1c4ywztEVlYVijfwbGLl9OEa1SNtFKppB -O poids

echo "== Vérification =="
python -c "import torch; print('GPU :', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
python -c "import fairseq; print('fairseq OK')"
echo "Installation terminée."
