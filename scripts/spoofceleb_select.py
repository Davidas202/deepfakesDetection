"""Choisit le sous-ensemble de SpoofCeleb à extraire (passe 2), à partir des métadonnées.

- evaluation : tout (91 130 extraits, attaques a15 à a23, jamais vues au train) ;
- train : --n_train_bona vraies voix + --n_train_spoof par attaque (a01 à a10) ;
- development : --n_dev_bona vraies voix + --n_dev_spoof par attaque.

Le tirage est fait à graine fixe et réparti sur les locuteurs (chaque locuteur contribue
à tour de rôle), pour garder tous les locuteurs représentés.

Écrit :
  <out>/spoofceleb_keep.txt          chemins d'archive à garder (pour spoofceleb_stream.py --keep)
  <out>/subset_<partition>.csv       file, speaker, attack, label (1 = authentique), path

Exemple :
  python scripts/spoofceleb_select.py --meta /project/ens-a26-ift7030-eq02/data/spoofceleb/metadata \\
      --out /project/ens-a26-ift7030-eq02/data/spoofceleb
"""
import argparse
import collections
import csv
import random
from pathlib import Path


def read_meta(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def spread_sample(rows, n, rng):
    # Tour de rôle entre locuteurs (ordre aléatoire), puis entre leurs extraits.
    if n <= 0 or n >= len(rows):
        return list(rows)
    by_spk = collections.defaultdict(list)
    for r in rows:
        by_spk[r["speaker"]].append(r)
    spks = sorted(by_spk)
    rng.shuffle(spks)
    for s in spks:
        rng.shuffle(by_spk[s])
    out, i = [], 0
    while len(out) < n:
        progressed = False
        for s in spks:
            if i < len(by_spk[s]):
                out.append(by_spk[s][i])
                progressed = True
                if len(out) == n:
                    break
        if not progressed:
            break
        i += 1
    return out


def select(rows, n_bona, n_spoof, rng):
    by_att = collections.defaultdict(list)
    for r in rows:
        by_att[r["attack"]].append(r)
    out = []
    for att in sorted(by_att):
        n = n_bona if att == "a00" else n_spoof
        out += spread_sample(by_att[att], n, rng)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--meta", required=True, help="dossier metadata/ (train.csv, development.csv, evaluation.csv)")
    p.add_argument("--out", required=True)
    p.add_argument("--n_train_bona", type=int, default=10000)
    p.add_argument("--n_train_spoof", type=int, default=4000, help="par attaque (a01 à a10)")
    p.add_argument("--n_dev_bona", type=int, default=2000)
    p.add_argument("--n_dev_spoof", type=int, default=1300, help="par attaque")
    p.add_argument("--seed", type=int, default=1234)
    a = p.parse_args()

    meta, out = Path(a.meta), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    plan = {
        "train": (a.n_train_bona, a.n_train_spoof),
        "development": (a.n_dev_bona, a.n_dev_spoof),
        "evaluation": (0, 0),  # 0 = tout garder
    }
    keep, total = [], 0
    for part, (nb, ns) in plan.items():
        rows = read_meta(meta / f"{part}.csv")
        chosen = select(rows, nb, ns, rng) if part != "evaluation" else rows
        with open(out / f"subset_{part}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file", "speaker", "attack", "label", "path"])
            for r in chosen:
                path = f"spoofceleb/flac/{part}/{r['file']}"
                w.writerow([r["file"], r["speaker"], r["attack"], int(r["attack"] == "a00"), path])
                keep.append(path)
        cnt = collections.Counter(r["attack"] for r in chosen)
        n_spk = len({r["speaker"] for r in chosen})
        total += len(chosen)
        print(f"{part:<12} {len(chosen):>7} extraits sur {len(rows):>8}, {n_spk} locuteurs, "
              f"a00 : {cnt.get('a00', 0)}, attaques : {len(cnt) - ('a00' in cnt)}")
    (out / "spoofceleb_keep.txt").write_text("\n".join(keep) + "\n")
    print(f"\nTotal : {total} fichiers -> {out / 'spoofceleb_keep.txt'}")


if __name__ == "__main__":
    main()