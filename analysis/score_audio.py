"""Note des fichiers audio avec un modèle coupé (le retenu.pth d'un run, par exemple c8_mlp_temoin).

Entrées : des fichiers audio, des dossiers (parcourus récursivement, extensions de --extensions) ou des listes (.txt, un
chemin par ligne ; .csv avec une colonne « path », chemins relatifs au dossier de la liste). Chaque fichier est lu en
mono à 16 kHz (librosa), puis ramené à 64 600 échantillons comme à notre évaluation (eval_eer.pad : les 4,04 premières
secondes, répétées si l'extrait est plus court). Le reste d'un extrait plus long n'est pas regardé.

Sortie (--out, CSV) : path, duree_s, logit (logit « vraie voix » de la tête, plus haut = plus probablement vrai),
probabilite_vrai (sigmoïde du logit ; pour la tête comité, c'est la moyenne des probabilités de ses MLP), erreur (vide si
le fichier a été noté). Aucun seuil n'est appliqué : voir MODELE_C8_MLP_TEMOIN.md, « Choisir un seuil ».
Option --embeddings fichier.npz : la représentation de 1 024 nombres que reçoit la tête (sortie de la couche 8 moyennée
dans le temps), clés path et l8, pour un méta-classifieur.

Exemples :
  python analysis/score_audio.py --tak-repo SSL_Anti-spoofing --weights retenu.pth --out scores.csv mes_extraits/
  python analysis/score_audio.py --tak-repo SSL_Anti-spoofing --weights retenu.pth --out scores.csv \\
      --embeddings plongements.npz liste.csv --device cuda --batch 32
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "scripts"))
sys.path.insert(0, str(REPOSITORY / "analysis"))

DEFAULT_EXTENSIONS = ".wav,.flac,.mp3,.m4a,.ogg,.opus"


# Every audio path named by the inputs, in order, without duplicates
def collect_paths(inputs: list[str], extensions: set[str]) -> list[Path]:
    paths: list[Path] = []
    for text in inputs:
        item = Path(text).expanduser()
        if item.is_dir():
            paths += sorted(path for path in item.rglob("*") if path.is_file() and path.suffix.lower() in extensions)
        elif item.suffix.lower() == ".txt":
            lines = [line.strip() for line in item.read_text(encoding="utf-8").splitlines()]
            paths += [resolve(item.parent, line) for line in lines if line and not line.startswith("#")]
        elif item.suffix.lower() == ".csv":
            with open(item, newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                if "path" not in (reader.fieldnames or []):
                    raise SystemExit(f"{item} : colonne « path » attendue (colonnes : {reader.fieldnames})")
                paths += [resolve(item.parent, row["path"]) for row in reader if row["path"].strip()]
        elif item.is_file():
            paths.append(item)
        else:
            raise SystemExit(f"Introuvable : {item}")
    return list(dict.fromkeys(paths))


def resolve(folder: Path, text: str) -> Path:
    path = Path(text.strip()).expanduser()
    return path if path.is_absolute() else folder / path


def pick_device(requested: str | None) -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# Model input of one file (64 600 samples) and the duration of the decoded audio, as in our evaluation
def read_clip(path: Path) -> tuple[np.ndarray, float]:
    import librosa
    import eval_eer

    waveform, _ = librosa.load(str(path), sr=eval_eer.SR, mono=True)
    if len(waveform) == 0:
        raise ValueError("audio vide")
    return eval_eer.pad(np.asarray(waveform, dtype=np.float32)).astype(np.float32), len(waveform) / eval_eer.SR


def score_batch(model: torch.nn.Module, clips: list[np.ndarray], device: str) -> tuple[np.ndarray, np.ndarray | None]:
    batch = torch.from_numpy(np.stack(clips)).to(device)
    with torch.no_grad():
        if hasattr(model, "embed"):
            features = model.embed(batch)
            logits = model.head(features)[:, 0]
            return logits.float().cpu().numpy(), features.float().cpu().numpy()
        return model(batch)[:, 1].float().cpu().numpy(), None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", help="fichiers audio, dossiers, listes .txt ou .csv (colonne path)")
    parser.add_argument("--tak-repo", required=True, help="dépôt SSL_Anti-spoofing de Tak, avec xlsr2_300m.pt dedans")
    parser.add_argument("--weights", required=True, help="retenu.pth du run (par exemple c8_mlp_temoin)")
    parser.add_argument("--out", required=True, help="CSV des scores")
    parser.add_argument("--embeddings", default=None, help="fichier .npz pour la représentation de la couche 8 (optionnel)")
    parser.add_argument("--device", default=None, help="cuda, mps ou cpu (défaut : le plus rapide disponible)")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--extensions", default=DEFAULT_EXTENSIONS, help="extensions lues dans les dossiers")
    arguments = parser.parse_args()

    from truncated_model import load_run

    start = time.time()
    extensions = {extension.strip().lower() for extension in arguments.extensions.split(",") if extension.strip()}
    paths = collect_paths(arguments.inputs, extensions)
    if not paths:
        raise SystemExit("Aucun fichier audio trouvé")
    device = pick_device(arguments.device)
    model = load_run(arguments.tak_repo, arguments.weights, device)
    if arguments.embeddings and not hasattr(model, "embed"):
        raise SystemExit("--embeddings : ce modèle garde AASIST, il n'a pas de représentation de couche 8 à part")
    print(f"{len(paths)} fichiers ; modèle {arguments.weights} sur {device} ({time.time() - start:.0f} s)", flush=True)

    rows: list[dict] = []
    embedded_paths: list[str] = []
    embedded: list[np.ndarray] = []
    pending: list[tuple[Path, np.ndarray, float]] = []

    def flush() -> None:
        if not pending:
            return
        logits, features = score_batch(model, [clip for _, clip, _ in pending], device)
        for position, (path, _, duration) in enumerate(pending):
            logit = float(logits[position])
            rows.append({"path": str(path), "duree_s": round(duration, 3), "logit": logit,
                         "probabilite_vrai": float(1.0 / (1.0 + np.exp(-logit))), "erreur": ""})
            if features is not None and arguments.embeddings:
                embedded_paths.append(str(path))
                embedded.append(features[position])
        pending.clear()

    for number, path in enumerate(paths, start=1):
        try:
            clip, duration = read_clip(path)
            pending.append((path, clip, duration))
        except Exception as error:  # an unreadable file is reported, the others are still scored
            rows.append({"path": str(path), "duree_s": "", "logit": "", "probabilite_vrai": "", "erreur": f"{type(error).__name__}: {error}"})
        if len(pending) >= arguments.batch:
            flush()
        if number % 200 == 0:
            print(f"{number} / {len(paths)} ({time.time() - start:.0f} s)", flush=True)
    flush()

    order = {str(path): position for position, path in enumerate(paths)}
    rows.sort(key=lambda row: order[row["path"]])
    Path(arguments.out).expanduser().parent.mkdir(parents=True, exist_ok=True)
    with open(Path(arguments.out).expanduser(), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "duree_s", "logit", "probabilite_vrai", "erreur"])
        writer.writeheader()
        writer.writerows(rows)
    if arguments.embeddings:
        np.savez(Path(arguments.embeddings).expanduser(), path=np.array(embedded_paths), l8=np.stack(embedded) if embedded else np.zeros((0, 1024), np.float32))
    failed = sum(1 for row in rows if row["erreur"])
    print(f"Écrit : {arguments.out} ({len(rows) - failed} notés, {failed} en erreur) | {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
