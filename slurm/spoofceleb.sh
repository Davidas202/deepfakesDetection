#!/bin/bash
#SBATCH --job-name=spoofceleb
#SBATCH --partition=batch_gpu
#SBATCH --gres=shard:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=0-06:00:00
#SBATCH --output=logs/%x_%j.out

# Téléchargement de SpoofCeleb en flux (rien n'est stocké à part ce qui est gardé).
# Le jeton Hugging Face est lu dans ~/.hf_token (chmod 600), jamais dans ce fichier.
#
# Passe 1 (metadata, protocoles, comptes) : sbatch slurm/spoofceleb.sh
# Passe 2 (audio choisi)                  : sbatch slurm/spoofceleb.sh --keep <liste.txt>

set -euo pipefail
cd ~/deepfakesDetection

module --force purge
module load StdEnv/2023 python/3.10.13
source ~/env_deepfake/bin/activate
mkdir -p logs

HF_TOKEN=$(cat ~/.hf_token)
URL=https://huggingface.co/datasets/jungjee/spoofceleb/resolve/main
OUT=/project/ens-a26-ift7030-eq02/data

# Vérification avant les 134 Go : jeton valide, accès au corpus, réseau depuis ce nœud
# (on lit 100 octets du premier morceau : le README seul reste lisible même sans accès)
code=$(curl -sL -r 0-99 -o /dev/null -w "%{http_code}" -H "Authorization: Bearer $HF_TOKEN" \
       "$URL/spoofceleb.tar.gzaa" || true)
echo "Nœud $(hostname) : accès à SpoofCeleb, code HTTP $code"
case $code in
    200|206) ;;
    401) echo "Jeton refusé (401) : réécrire ~/.hf_token avec un jeton valide"; exit 1 ;;
    403) echo "Accès refusé (403) : ce compte n'a pas accepté la licence de SpoofCeleb"; exit 1 ;;
    000) echo "Pas de réseau depuis ce nœud (000)"; exit 1 ;;
    *)   echo "Réponse inattendue ($code)"; exit 1 ;;
esac

for p in a{a..z} ba; do
    curl -sSfL --retry 5 -H "Authorization: Bearer $HF_TOKEN" "$URL/spoofceleb.tar.gz$p" \
        || { echo "Échec du téléchargement de spoofceleb.tar.gz$p" >&2; exit 1; }
done | python scripts/spoofceleb_stream.py --out "$OUT" "$@"