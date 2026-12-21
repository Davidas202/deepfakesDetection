# Diagnostic de XLS-R + AASIST sur ML-ITW

Scripts d'analyse, sans entraînement du réseau, pour comprendre pourquoi XLS-R + AASIST
(`Best_LA_model_for_DF.pth`, Tak et coll., 2022) passe de 0,15 % d'EER sur ASVspoof 2019 LA
à environ 43 % sur ML-ITW. Résultats chiffrés : [`1_comprendre_mlitw/a_depart_ice/01_diagnostic_mlitw.md`](../1_comprendre_mlitw/a_depart_ice/01_diagnostic_mlitw.md).

Le chargement du modèle, le prétraitement (16 kHz, 64 600 échantillons, répétés si plus court)
et le score (`out[:, 1]`, élevé = authentique) sont importés de `scripts/eval_eer.py`.

## Seulement séparer ML-ITW (diagnostic / finale)

Pas besoin du modèle ni de l'environnement fairseq : `datasets` et `pandas` suffisent, et le `.venv`
du projet les a déjà (`uv sync`). Le découpage par locuteur est versionné dans
[`splits/mlitw_speaker_split.csv`](../splits/mlitw_speaker_split.csv) (110 locuteurs en
diagnostic, 70 en finale, graine 7030). Colonnes : `speaker`, `majority_language`, `clip_count`,
`bona_fide_count`, `spoof_count`, `part` (`diagnostic` ou `final`).

```bash
uv sync    # ou, dans un autre environnement : pip install pandas datasets
.venv/bin/python analysis/split_mlitw.py --save-to outputs/mlitw
```

Les deux parties sont écrites dans `outputs/mlitw/diagnostic/` et `outputs/mlitw/final/`. Pour une seule
partie : `--part diagnostic` ou `--part final`, et `--save-to` est alors le dossier de cette partie
(ex. `--part final --save-to outputs/mlitw_final`). `--limit 5` fait un essai sans rien sauvegarder.

Au premier lancement, ML-ITW (`nccm2p2/ML-ITW`, 3,3 Go) est téléchargé dans le cache Hugging Face.
Chaque partie est ensuite sauvegardée en fichiers `.arrow` d'environ 500 Mo (5 pour diagnostic, 2,1 Go ;
2 pour finale, 1 Go). Une partie déjà sauvegardée est relue et jamais écrasée.

Effectifs attendus : 17 050 extraits en diagnostic (13 287 vrais, 3 763 faux), 7 479 en finale
(4 881 vrais, 2 598 faux). Un autre nombre affiche un avertissement (version d'ML-ITW différente).

Puis, dans le code :

```python
from datasets import load_from_disk
mlitw_diagnostic = load_from_disk("outputs/mlitw/diagnostic")
```

Sans `--save-to`, une partie peut aussi être filtrée directement, à chaque exécution :

```python
import sys
sys.path.insert(0, "analysis")
from split_mlitw import DEFAULT_SPLIT_FILE, load_mlitw_part
mlitw_diagnostic = load_mlitw_part(DEFAULT_SPLIT_FILE, "diagnostic")
```

**La partie finale est réservée au test final** : ni analyse, ni choix de modèle ou de seuil dessus.

## Installation

Le fairseq de 2021 fourni avec SSL_Anti-spoofing exige Python 3.10 et numpy < 1.24, incompatibles
avec le `.venv` du projet (Python 3.11, F5-TTS). Il faut donc un environnement séparé.
Tout ce qui suit va dans `outputs/analyse_diagnostic/`, ignoré par git.

### Sur ICE

L'environnement de [`docs/INSTALL_PLATEFORME.md`](../docs/INSTALL_PLATEFORME.md) a déjà fairseq, torch et le checkpoint.
Il manque seulement :

```bash
source ~/activer_deepfake.sh
pip install pandas pyarrow matplotlib
```

Puis passer à chaque script qui charge le modèle (`check_setup`, `score`, `extract_embeddings`) :
`--ssl-repo external/SSL_Anti-spoofing --weights poids/Best_LA_model_for_DF.pth --workers 4`.
Ces scripts n'ont été testés que sur Mac (MPS) : faire d'abord un essai avec `--limit 50`.

### Sur un Mac Apple Silicon (testé sur M2 Pro, 16 Go)

Depuis la racine du dépôt, avec [uv](https://docs.astral.sh/uv/) :

```bash
D=outputs/analyse_diagnostic
mkdir -p $D/external $D/poids

# Code de Tak et coll., au même commit que le sous-module de la branche david
git clone https://github.com/TakHemlata/SSL_Anti-spoofing.git $D/external/SSL_Anti-spoofing
git -C $D/external/SSL_Anti-spoofing checkout 4acaa61dcef5f7610f43aa4d0b29c4559b970cd2

# Environnement Python 3.10 (même configuration que sur ICE)
uv venv --no-project --python 3.10 $D/env
VIRTUAL_ENV=$PWD/$D/env uv pip install "pip<24.1" "numpy==1.23.5" cython wheel "setuptools<70" \
    "torch==2.5.1" "torchaudio==2.5.1"

# fairseq de 2021 ; le drapeau contourne un refus du clang récent de Xcode sur les en-têtes de torch 2.5.1
cd $D/external/SSL_Anti-spoofing/fairseq-a54021305d6b3c4c5959ac9395135f63202db8f1
CFLAGS="-Wno-invalid-specialization" CXXFLAGS="-Wno-invalid-specialization" \
    ../../../env/bin/python -m pip install --no-build-isolation --editable ./
cd -

# Bibliothèques d'analyse
VIRTUAL_ENV=$PWD/$D/env uv pip install "numpy==1.23.5" "pandas<2.3" pyarrow "scikit-learn<1.7" \
    "librosa==0.10.2.post1" "matplotlib<3.10" soundfile tqdm "datasets==2.21.0" gdown

# Poids : XLS-R 300M non affiné (3,8 Go, exigé par model.py) et checkpoint (1,3 Go)
curl -L -o $D/external/SSL_Anti-spoofing/xlsr2_300m.pt https://dl.fbaipublicfiles.com/fairseq/wav2vec/xlsr2_300m.pt
$D/env/bin/gdown --no-cookies 1JHBClArVdM-Cr1b8In1iakTV_TvC3HvG -O $D/poids/Best_LA_model_for_DF.pth
```

### Données

| Corpus | Où | Comment |
|---|---|---|
| ASVspoof 2019 LA | `data/LA` | `unzip data/LA.zip -d data/` (`LA.zip` d'Edinburgh DataShare, 7,6 Go) |
| In-the-Wild | `data/release_in_the_wild` | `release_in_the_wild.zip` de Hugging Face `mueller91/In-The-Wild` (8,2 Go), à décompresser dans `data/` |
| ML-ITW | cache Hugging Face | téléchargé au premier usage (`nccm2p2/ML-ITW`, 3,3 Go) |

## Exécution

Tous les scripts se lancent depuis la racine du dépôt, avec l'interpréteur de l'environnement :

```bash
P=outputs/analyse_diagnostic/env/bin/python
```

Ordre, avec la durée mesurée sur M2 Pro (MPS, 21 extraits/s) :

| Étape | Commande | Durée |
|---|---|---|
| 0. Test de bon sens (EER ≈ 0,15 à 0,3 % attendu) | `$P analysis/check_setup.py` | 2 min |
| A1. Manifeste et découpage | `$P analysis/build_manifest.py --itw-root data/release_in_the_wild` | 1 min |
| A2. Scores du modèle | `$P analysis/score.py` | 1 h 40 |
| A3. EER par corpus, langue, plateforme, durée | `$P analysis/eer_breakdown.py` | 1 min |
| A4. Mesures acoustiques (sans modèle) | `$P analysis/acoustic_inventory.py` | 1 min |
| C1. Embeddings | `$P analysis/extract_embeddings.py --model finetune` puis `--model pretrained` | 2 × 20 min |
| C2. PCA et t-SNE | `$P analysis/pca_tsne.py --model finetune` (puis `pretrained`) | 2 min |
| C3. Sondes linéaires | `$P analysis/probes.py --model finetune` (puis `pretrained`) | 10 min |
| C4. Groupes d'erreurs | `$P analysis/cluster_errors.py --model finetune` (puis `pretrained`) | < 1 min |
| Résumé | `$P analysis/make_summary.py` | < 1 s |

Chaque script décrit ses options avec `--help`. Toutes les options communes :

- `--limit 50` : essai rapide, 50 extraits par groupe, sorties dans `outputs/analyse_diagnostic/essai_limit50/`.
  Lancer toute la chaîne ainsi avant les vraies exécutions.
- `--out` : dossier de sorties (défaut `outputs/analyse_diagnostic`).
- `--seed` : graine (défaut 7030).
- Les calculs par extrait (scores, mesures, embeddings) sont mis en cache dans `outputs/analyse_diagnostic/cache/`.
  Un script interrompu reprend où il s'était arrêté ; un essai `--limit` remplit déjà ce cache.

Sur Mac, garder `--workers 0` (défaut) : avec des processus de chargement, le débit tombe de 21 à 9 extraits/s.
Sur un GPU CUDA, `--workers 4` est préférable.

Le découpage d'ML-ITW est écrit une seule fois dans `outputs/analyse_diagnostic/decoupage_mlitw_locuteurs.csv`,
puis réutilisé. `splits/mlitw_speaker_split.csv` contient le même découpage avec des noms de colonnes en
anglais : `build_manifest.py` ne le lit pas, et il ne faut pas le copier tel quel à la place de son fichier.

## Sorties

Dans `outputs/analyse_diagnostic/` : `resume.md` (chiffres, intervalles à 95 % par bootstrap sur les locuteurs,
effectifs, cases de moins de 100 extraits par classe signalées), puis un dossier par analyse avec les tableaux
en CSV et les figures en PNG (`A3_eer/`, `A4_acoustique/`, `C2_pca_tsne/`, `C3_sondes/`, `C4_groupes/`).

## Autres étapes

Les scripts des étapes 2 à 30 sont reliés à leurs carnets et à leurs rapports dans le [README principal](../README.md#du-papier-au-code) et dans le README de chaque dossier de contexte (`1_comprendre_mlitw/`, `2_le_modele/`, `3_generateurs/`).

## Étape 19, tests sur le modèle final

Modèle final : `c8_mlp_temoin` (étape 14), réseau de Tak coupé après la couche 8 de XLS-R, tête comité de MLP.
Rien dans cette étape ne change le modèle final. Les blocs A et B ne lisent que la partie diagnostic d'ML-ITW ; la partie
finale n'est lue qu'au bloc D, une seule fois. Les scripts tournent sur Colab (carnets `etape19_AB_colab.ipynb` et
`etape19_D_colab.ipynb`), sorties dans `MyDrive/deepfakesDetection/etape19/{A,B,D}/`.

Règles communes : même entrée que `scripts/eval_eer.py` ; IC 95 % par bootstrap sur les locuteurs (1000 tirages, graine
7030), mêmes tirages pour tous les modèles d'un tableau, donc différences appariées (`finetune_eval.eer_draws`) ; bruit
d'entraînement de référence 1,4 point (écart entre les deux graines de coupe8_C2).

| Bloc | Script | Ce qu'il mesure | Règle fixée avant les résultats |
|---|---|---|---|
| A, interventions | `analysis/etape19_interventions.py` | Conditions de l'étape 5 (`interventions.py`, même code), mêmes extraits ASVspoof eval, In-the-Wild et ML-ITW ; SpoofCeleb eval (liste de l'étape 7) à la place de SpoofCeleb train, dont les extraits sont tous dans la liste C2. Δ EER, déplacement moyen des scores (brut et divisé par l'écart-type des scores ref), erreurs au seuil du modèle. Scores de l'étape 5 repris avec `--reuse-scores`. | Sur ML-ITW, une intervention fait réagir un modèle si \|Δ\| > 1,4 point et si l'IC de Δ ne touche pas 0. Δ(modèle) − Δ(départ) rapporté sans verdict. |
| B, langue | `analysis/etape19_langue.py extract`, puis `probes` | Sondes linéaires (recette de `probes.py`) sur la couche 8 moyennée du réseau de Tak (cache de l'étape 16) et de c8_mlp_temoin : anglais → anglais et autres → autres (5 plis groupés par locuteur), anglais → autres et autres → anglais. Toutes les sondes d'un périmètre s'entraînent sur le même nombre de vrais et de faux (le plus petit ensemble d'entraînement), 5 tirages écrits dans `tirages.parquet`. Analyse secondaire sur les plateformes où les deux groupes ont au moins 3 locuteurs. | L'écart de transfert (EER croisé − EER même langue, même groupe testé) compte s'il dépasse l'écart entre les tirages et si son IC ne touche pas 0. Aucun choix de modèle n'en dépend. |
| D, partie finale | `analysis/finetune_eval.py score` puis `analysis/etape15_finale.py` | EER sur la partie finale seule (7 479 extraits, 70 locuteurs) et sur ML-ITW complet (24 529 extraits, 180 locuteurs), en entier, anglais et autres langues, différences appariées contre le départ et contre C2. | Liste des modèles confirmée avant la lecture ; rapport écrit une seule fois. |

Essais rapides en local (sorties dans un dossier `essai_limit<n>`) :

```bash
P=outputs/analyse_diagnostic/env/bin/python
$P analysis/etape19_interventions.py --out <dossier> --limit 3 --n-boot 20 --clips <intervention.parquet> \
    --pack outputs/analyse_corpus/paquet_audio --manifest outputs/analyse_corpus/manifest.parquet \
    --ssl-repo <SSL_Anti-spoofing> --weights <Best_LA_model_for_DF.pth> \
    --model Best_LA_model_for_DF=<Best_LA_model_for_DF.pth> --truncated-model <nom>=<retenu.pth>
$P analysis/etape19_langue.py extract --out <dossier> --limit 3 --clips <extraits.parquet> \
    --ssl-repo <SSL_Anti-spoofing> --weights <Best_LA_model_for_DF.pth> --truncated-model <nom>=<retenu.pth>
$P analysis/etape19_langue.py probes --out <dossier> --limit 6 --n-boot 20 --clips <extraits.parquet> \
    --platforms <mlitw_plateformes.csv> --representation tak=<plongements/diagnostic> --jobs 8
```

Rapports : `resume/190_interventions.md` (A), `resume/191_langue.md` (B), `resume/150_finale.md` (D). Les blocs A et B ont été exécutés, pas le bloc D.
