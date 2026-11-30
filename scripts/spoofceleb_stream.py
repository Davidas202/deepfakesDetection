"""Lit l'archive SpoofCeleb en flux (stdin) et n'écrit que ce qui est demandé.

L'archive (134 Go, 2,5 M de fichiers) ne tient pas dans le quota de fichiers : on ne la
stocke jamais. Les morceaux sont téléchargés l'un après l'autre et envoyés à ce script.

Passe 1 (sans --keep) : écrit README, metadata/ et protocol/ (quelques fichiers), et compte
les .flac par partition et par attaque (comptes.csv). Aucun audio n'est écrit.
Passe 2 (--keep liste.txt) : écrit en plus les .flac dont le chemin est dans la liste.

Exemple (voir slurm/spoofceleb.sh) :
  for p in aa ab ... ba; do curl -sL -H "Authorization: Bearer $HF_TOKEN" $URL/spoofceleb.tar.gz$p; done \\
      | python scripts/spoofceleb_stream.py --out /project/.../data
"""
import argparse
import collections
import csv
import sys
import tarfile
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="dossier où écrire (spoofceleb/ y sera créé)")
    p.add_argument("--keep", default=None, help="liste des .flac à garder (un chemin d'archive par ligne)")
    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    keep = None
    if a.keep:
        keep = {line.strip() for line in open(a.keep) if line.strip()}
        print(f"{len(keep)} fichiers audio à garder", flush=True)

    counts = collections.Counter()
    written, audio, seen, t0 = 0, 0, 0, time.time()
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz") as tar:
        for m in tar:
            if not m.isfile():
                continue
            seen += 1
            parts = m.name.split("/")
            if m.name.endswith(".flac"):
                # spoofceleb/flac/<partition>/<attaque>/<locuteur>/<fichier>.flac
                if len(parts) >= 5:
                    counts[(parts[2], parts[3])] += 1
                if keep is None or m.name not in keep:
                    continue
                audio += 1
            tar.extract(m, out, set_attrs=False)
            written += 1
            if seen % 100_000 == 0:
                print(f"  {seen} fichiers lus, {written} écrits, {(time.time() - t0) / 60:.1f} min", flush=True)

    with open(out / "spoofceleb_comptes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["partition", "attaque", "extraits"])
        for (part, att), n in sorted(counts.items()):
            w.writerow([part, att, n])
    print(f"\nTerminé : {seen} fichiers lus, {written} écrits, {(time.time() - t0) / 60:.1f} min")
    for part in sorted({k[0] for k in counts}):
        tot = sum(n for (pp, _), n in counts.items() if pp == part)
        bona = counts.get((part, "a00"), 0)
        atts = sorted(att for pp, att in counts if pp == part)
        print(f"{part:<12} {tot:>9} extraits  (a00 : {bona})  attaques : {', '.join(atts)}")
    if keep is not None:
        print(f"Audio : {audio} écrits sur {len(keep)} demandés")


if __name__ == "__main__":
    main()