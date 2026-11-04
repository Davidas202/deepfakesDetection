import argparse
import io
import json
import random
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000


def is_tar(path):
    return path.name.endswith((".tar.gz", ".tgz", ".tar"))


def keep(name, prefixes):
    return name.lower().endswith(".wav") and (not prefixes or name.startswith(tuple(prefixes)))


class Source:
    def __init__(self, path, prefixes):
        self.path = Path(path)
        self.prefixes = prefixes
        if is_tar(self.path):
            self.kind = "tar"
        elif self.path.suffix == ".zip":
            self.kind = "zip"
            self.zf = zipfile.ZipFile(self.path)
        else:
            self.kind = "dir"

    def items(self):
        if self.kind == "tar":
            with tarfile.open(self.path, "r:*") as tf:
                for m in tf:
                    if m.isfile() and keep(m.name, self.prefixes):
                        yield m.name, io.BytesIO(tf.extractfile(m).read())
        elif self.kind == "zip":
            for n in sorted(self.zf.namelist()):
                if keep(n, self.prefixes):
                    yield n, io.BytesIO(self.zf.read(n))
        else:
            roots = [self.path / p for p in self.prefixes] if self.prefixes else [self.path]
            for n in sorted(str(p) for r in roots for p in r.rglob("*.wav")):
                yield n, n


def main():
    ap = argparse.ArgumentParser(
        description="Regroupe des milliers de .wav (zip, tar.gz ou dossier) en une banque .npy + .json",
        epilog="ex. : python scripts/pack_audio.py data/musan.tar.gz --prefix musan/noise/ musan/music/ "
               "--out data/bruits/musan.npy")
    ap.add_argument("source", help="archive .zip, .tar.gz ou dossier de .wav")
    ap.add_argument("--prefix", nargs="*", default=[],
                    help="sous-dossiers à garder (dans l'archive : chemin complet, ex. musan/noise/ ; "
                         "dans un dossier : nom relatif, ex. noise music)")
    ap.add_argument("--subdirs", nargs="*", default=None, help="synonyme de --prefix pour un dossier")
    ap.add_argument("--out", required=True, help="fichier .npy de sortie")
    ap.add_argument("--max_files", type=int, default=0, help="échantillon aléatoire (0 = tout)")
    ap.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    src = Source(a.source, a.subdirs if a.subdirs is not None else a.prefix)
    print("Lecture des en-têtes (1er passage)...", flush=True)
    lengths = {}
    for n, f in src.items():
        info = sf.info(f)
        if info.samplerate != SR:
            raise SystemExit(f"{n} : {info.samplerate} Hz, attendu {SR} Hz")
        lengths[n] = info.frames
    if not lengths:
        raise SystemExit("Aucun .wav trouvé : vérifie --prefix")
    names = sorted(lengths)
    if a.max_files and len(names) > a.max_files:
        names = sorted(random.Random(a.seed).sample(names, a.max_files))
    print(f"{len(names)} sons à regrouper")

    offsets = np.concatenate([[0], np.cumsum([lengths[n] for n in names])]).astype(np.int64)
    total = int(offsets[-1])
    print(f"{total / SR / 3600:.1f} h d'audio, "
          f"{total * np.dtype(a.dtype).itemsize / 1e9:.2f} Go sur le disque", flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pos = {n: i for i, n in enumerate(names)}
    arr = np.lib.format.open_memmap(out, mode="w+", dtype=a.dtype, shape=(total,))
    done = 0
    print("Écriture (2e passage)...", flush=True)
    for n, f in src.items():
        i = pos.get(n)
        if i is None:
            continue
        x, _ = sf.read(f, dtype="float32", always_2d=True)
        arr[offsets[i]:offsets[i + 1]] = x.mean(axis=1)
        done += 1
        if done % 500 == 0 or done == len(names):
            print(f"  {done}/{len(names)}", flush=True)
    arr.flush()
    del arr
    if done != len(names):
        raise SystemExit(f"Seulement {done}/{len(names)} sons écrits")
    out.with_suffix(".json").write_text(json.dumps(
        {"source": str(src.path), "prefix": src.prefixes, "sr": SR, "dtype": a.dtype,
         "names": names, "offsets": offsets.tolist()}))
    print(f"Écrit : {out} et {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()