import argparse
import json
import random
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve

SR = 16000
MP3_BITRATES = ["32k", "64k", "96k", "128k"]
OPUS_BITRATES = ["12k", "16k", "24k", "32k", "64k"]


def list_audio(root, subdirs=None):
    roots = [Path(root) / s for s in subdirs] if subdirs else [Path(root)]
    return sorted(str(p) for r in roots for p in r.rglob("*.wav"))


def _read_mono(path, start=0, frames=-1):
    x, sr = sf.read(path, start=start, frames=frames, dtype="float32", always_2d=True)
    if sr != SR:
        raise ValueError(f"{path} : {sr} Hz, attendu {SR} Hz")
    return x.mean(axis=1)


class AudioBank:

    def __init__(self, path, subdirs=None):
        path = Path(path)
        if path.suffix == ".npy":
            meta = json.loads(path.with_suffix(".json").read_text())
            self.npy = str(path)
            self.names = meta["names"]
            self.offsets = np.asarray(meta["offsets"], dtype=np.int64)
        else:
            self.npy, self.offsets = None, None
            self.names = list_audio(path, subdirs)
        self.keep = list(range(len(self.names)))
        self._data = None

    def __len__(self):
        return len(self.keep)

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_data"] = None
        return state

    def _arr(self):
        if self._data is None:
            self._data = np.load(self.npy, mmap_mode="r")
        return self._data

    def item_names(self):
        return [self.names[j] for j in self.keep]

    def _length(self, j):
        if self.npy:
            return int(self.offsets[j + 1] - self.offsets[j])
        return sf.info(self.names[j]).frames

    def _read(self, j, start=0, frames=None):
        if self.npy:
            a = self.offsets[j] + start
            b = self.offsets[j + 1] if frames is None else a + frames
            return np.asarray(self._arr()[a:b], dtype=np.float32)
        return _read_mono(self.names[j], start=start, frames=-1 if frames is None else frames)

    def read(self, i):
        return self._read(self.keep[i])

    def segment(self, i, n):
        j = self.keep[i]
        total = self._length(j)
        if total > n:
            return self._read(j, start=random.randint(0, total - n), frames=n)
        x = self._read(j)
        return np.tile(x, n // max(len(x), 1) + 1)[:n]

    def subset(self, positions):
        new = AudioBank.__new__(AudioBank)
        new.__dict__.update(self.__getstate__())
        new.keep = [self.keep[p] for p in positions]
        return new

    def split(self, test_frac=0.2, seed=0):
        pos = list(range(len(self)))
        random.Random(seed).shuffle(pos)
        n_test = int(len(pos) * test_frac)
        return self.subset(pos[n_test:]), self.subset(pos[:n_test])


def split_train_test(bank, test_frac=0.2, seed=0):
    return bank.split(test_frac, seed)


def noise_bank(path):
    root = Path(path)
    if root.suffix == ".npy":
        return AudioBank(root)
    subdirs = [s for s in ("noise", "music") if (root / s).is_dir()]
    return AudioBank(root, subdirs or None)


def rir_bank(path):
    root = Path(path)
    if root.suffix == ".npy":
        return AudioBank(root)
    if (root / "simulated_rirs").is_dir():
        root = root / "simulated_rirs"
    return AudioBank(root)


musan_files, rir_files = noise_bank, rir_bank


def _rms(x):
    return np.sqrt(np.mean(x ** 2) + 1e-10)


def apply_rir(x, rir):
    rir = rir / (np.linalg.norm(rir) + 1e-10)
    d = int(np.argmax(np.abs(rir)))
    y = fftconvolve(x, rir)[d:d + len(x)]
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    return y * (_rms(x) / _rms(y))


def add_noise(x, noise, snr_db):
    scale = _rms(x) / (_rms(noise) * 10 ** (snr_db / 20))
    return x + scale * noise


def apply_codec(x, codec, bitrate, ffmpeg="ffmpeg", opus_encoder="libopus"):
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
    raw_in = ["-f", "s16le", "-ar", str(SR), "-ac", "1"]
    if opus_encoder == "libopus":
        opus = ["-c:a", "libopus", "-f", "ogg"]
    else:
        opus = ["-ar", "48000", "-c:a", "opus", "-strict", "-2", "-f", "ogg"]
    fmt = {"mp3": ["-c:a", "libmp3lame", "-f", "mp3"], "opus": opus}[codec]
    run = lambda args, data: subprocess.run(
        [ffmpeg, "-loglevel", "error", *args], input=data,
        capture_output=True, check=True).stdout
    enc = run([*raw_in, "-i", "pipe:0", *fmt, "-b:a", bitrate, "pipe:1"], pcm)
    dec = run(["-i", "pipe:0", *raw_in, "pipe:1"], enc)
    y = np.frombuffer(dec, dtype="<i2").astype(np.float32) / 32768
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    return y[:len(x)]


def _encoders(ffmpeg):
    try:
        out = subprocess.run([ffmpeg, "-hide_banner", "-encoders"],
                             capture_output=True, text=True).stdout
    except OSError:
        return set()
    return {line.split()[1] for line in out.splitlines()
            if len(line.split()) > 1 and line.startswith(" A")}


def find_ffmpeg():
    candidates = [shutil.which("ffmpeg")]
    try:
        import imageio_ffmpeg
        candidates.append(imageio_ffmpeg.get_ffmpeg_exe())
    except ImportError:
        pass
    found = [(p, _encoders(p)) for p in candidates if p]
    for path, enc in found:
        if {"libmp3lame", "libopus"} <= enc:
            return path, "libopus"
    for path, enc in found:
        if {"libmp3lame", "opus"} <= enc:
            return path, "opus"
    return None, None


class Augmenter:

    def __init__(self, noises=None, rirs=None, p_rir=0.3, p_noise=0.5,
                 p_codec=0.3, snr_db=(0.0, 20.0), ffmpeg=None):
        self.noises = noises if noises is not None and len(noises) else None
        self.rirs = rirs if rirs is not None and len(rirs) else None
        self.p_rir, self.p_noise, self.p_codec = p_rir, p_noise, p_codec
        self.snr_db = snr_db
        if ffmpeg:
            self.ffmpeg = ffmpeg
            self.opus_encoder = "libopus" if "libopus" in _encoders(ffmpeg) else "opus"
        else:
            self.ffmpeg, self.opus_encoder = find_ffmpeg()
        if p_codec > 0 and self.ffmpeg is None:
            raise RuntimeError("aucun ffmpeg avec MP3 et Opus : "
                               "module load ffmpeg/7.1.1")

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float32)
        n = len(x)
        if self.rirs is not None and random.random() < self.p_rir:
            x = apply_rir(x, self.rirs.read(random.randrange(len(self.rirs))))
        if self.noises is not None and random.random() < self.p_noise:
            noise = self.noises.segment(random.randrange(len(self.noises)), n)
            x = add_noise(x, noise, random.uniform(*self.snr_db))
        if self.ffmpeg and random.random() < self.p_codec:
            if random.random() < 0.5:
                x = apply_codec(x, "mp3", random.choice(MP3_BITRATES), self.ffmpeg)
            else:
                x = apply_codec(x, "opus", random.choice(OPUS_BITRATES),
                                self.ffmpeg, self.opus_encoder)
        peak = np.max(np.abs(x))
        if peak > 1.0:
            x = x / peak
        assert len(x) == n and np.isfinite(x).all()
        return x.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--musan", required=True)
    ap.add_argument("--rirs", required=True)
    ap.add_argument("--wav", required=True, help="un extrait ASVspoof (flac ou wav)")
    ap.add_argument("--out", default="demo_aug")
    ap.add_argument("--n", type=int, default=50, help="tirages pour le chronométrage")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    x = _read_mono(a.wav)
    x = np.tile(x, 64600 // len(x) + 1)[:64600]

    noise_tr, noise_te = noise_bank(a.musan).split()
    rir_tr, rir_te = rir_bank(a.rirs).split()
    print(f"Bruits : {len(noise_tr)} entraînement / {len(noise_te)} test")
    print(f"RIR   : {len(rir_tr)} entraînement / {len(rir_te)} test")

    ff, opus_enc = find_ffmpeg()
    print(f"ffmpeg : {ff} (Opus via {opus_enc})")
    random.seed(0)
    sf.write(out / "00_original.wav", x, SR)
    sf.write(out / "01_rir.wav", apply_rir(x, rir_tr.read(random.randrange(len(rir_tr)))), SR)
    noise = noise_tr.segment(random.randrange(len(noise_tr)), len(x))
    for snr in (0, 10, 20):
        sf.write(out / f"02_bruit_{snr}dB.wav", add_noise(x, noise, snr), SR)
    sf.write(out / "03_mp3_32k.wav", apply_codec(x, "mp3", "32k", ff), SR)
    sf.write(out / "04_opus_12k.wav", apply_codec(x, "opus", "12k", ff, opus_enc), SR)

    aug = Augmenter(noise_tr, rir_tr, ffmpeg=ff)
    t0 = time.perf_counter()
    for i in range(a.n):
        y = aug(x)
        if i < 5:
            sf.write(out / f"10_chaine_{i}.wav", y, SR)
    ms = (time.perf_counter() - t0) / a.n * 1000
    print(f"OK : longueur conservée, pas de NaN. {ms:.0f} ms par extrait en moyenne.")
    print(f"Extraits à écouter dans {out}/")


if __name__ == "__main__":
    main()