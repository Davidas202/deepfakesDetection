"""Locuteurs de SpoofCeleb (VoxCeleb1) présents aussi dans ML-ITW ou In-the-Wild.

SpoofCeleb, ML-ITW et In-the-Wild contiennent tous des voix de personnalités. Si une même
personne est dans le train de SpoofCeleb et dans un corpus de test, le modèle a pu apprendre
sa vraie voix : le test serait plus facile qu'il n'y paraît. Les noms sont comparés après
normalisation (minuscules, sans accents ni ponctuation).

vox1_meta.csv (public, tabulé) : VoxCeleb1 ID, VGGFace1 ID (nom), Gender, Nationality, Set.

Exemple :
  python scripts/locuteurs_communs.py --vox_meta data/vox1_meta.csv \\
      --subsets /project/ens-a26-ift7030-eq02/data/spoofceleb/subset_*.csv \\
      --mlitw scores/tak_mlitw.csv --itw data/release_in_the_wild/meta.csv \\
      --exclude_out /project/ens-a26-ift7030-eq02/data/spoofceleb/exclus_train.txt
"""
import argparse
import csv
import re
import unicodedata
from collections import defaultdict
from pathlib import Path


def norm(name):
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    name = re.sub(r"[_\.\-']", " ", name.lower())
    return " ".join(re.sub(r"[^a-z0-9 ]", "", name).split())


def read_column(path, col):
    with open(path, newline="") as f:
        return {r[col] for r in csv.DictReader(f) if r.get(col)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vox_meta", required=True)
    p.add_argument("--subsets", nargs="+", required=True, help="subset_*.csv de SpoofCeleb")
    p.add_argument("--mlitw", help="un CSV de scores ML-ITW avec la colonne speaker")
    p.add_argument("--itw", help="meta.csv d'In-the-Wild (colonne speaker)")
    p.add_argument("--exclude_out", help="écrit les identifiants VoxCeleb du train à exclure")
    a = p.parse_args()

    id2name = {}
    with open(a.vox_meta, newline="") as f:
        for r in csv.reader(f, delimiter="\t"):
            if r and r[0].startswith("id"):
                id2name[r[0].strip()] = r[1].strip()
    print(f"VoxCeleb1 : {len(id2name)} identités")

    parts = defaultdict(set)  # identifiant -> partitions SpoofCeleb
    for sub in a.subsets:
        part = Path(sub).stem.replace("subset_", "")
        for spk in read_column(sub, "speaker"):
            parts[spk].add(part)
    # Deux clés par personne : le nom complet collé (ML-ITW écrit « BradPitt ») et le nom de
    # famille seul (ML-ITW écrit parfois « bolsonaro », « erdogan »). Le second est moins sûr.
    by_name, by_last = defaultdict(set), defaultdict(set)
    for spk in parts:
        if spk in id2name:
            n = norm(id2name[spk])
            by_name[n.replace(" ", "")].add(spk)
            if " " in n:
                by_last[n.split()[-1]].add(spk)
    print(f"SpoofCeleb : {len(parts)} locuteurs dans les sous-ensembles, {len(by_name)} noms retrouvés")

    tests = {}
    if a.mlitw:
        tests["ML-ITW"] = read_column(a.mlitw, "speaker")
    if a.itw:
        tests["In-the-Wild"] = read_column(a.itw, "speaker")

    exclude = set()
    for corpus, names in tests.items():
        hits = []
        for n in sorted(names):
            key = norm(n).replace(" ", "")
            sure = by_name.get(key, set())
            maybe = set() if sure else by_last.get(key, set())
            for spk, kind in [(s, "nom complet") for s in sure] + [(s, "nom de famille, à vérifier") for s in maybe]:
                hits.append((n, spk, ",".join(sorted(parts[spk])), kind))
                if "train" in parts[spk]:
                    exclude.add(spk)
        print(f"\n{corpus} : {len(names)} locuteurs, {len(hits)} correspondances avec SpoofCeleb")
        for n, spk, pp, kind in hits:
            print(f"  {n:<22} {spk}  ({id2name[spk]:<24}) partitions : {pp:<12} [{kind}]")

    if a.exclude_out:
        Path(a.exclude_out).write_text("".join(f"{s}\n" for s in sorted(exclude)))
        print(f"\n{len(exclude)} locuteurs du train à exclure -> {a.exclude_out}")


if __name__ == "__main__":
    main()