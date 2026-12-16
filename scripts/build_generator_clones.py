"""Étape 21. Clones XTTS-v2 et Seed-VC des vraies voix SpoofCeleb du plan, pour la comparaison F5 seul / variété.

Chaque générateur tourne dans son propre environnement (voir le carnet de l'étape 21) :
  xtts    coqui-tts (XTTS-v2, tts_models/multilingual/multi-dataset/xtts_v2), TTS autorégressif avec clonage de voix.
          Même texte et même référence que le clone F5 de la cible (colonnes texte et reference_cle de clones.csv de
          l'étape 10), langue « en », graine par cible. Sortie 24 kHz.
  seedvc  Seed-VC (dépôt Plachtaa/seed-vc, modèle DiT whisper-small wavenet, BigVGAN 22 kHz), conversion de voix.
          Source = la vraie voix cible elle-même, timbre = la même référence que F5 (un autre segment du même
          locuteur). Le clone garde donc le contenu, la prosodie et la durée de la cible, comme une paire miroir ;
          seuls les artefacts de la conversion le distinguent. 25 pas de diffusion, cfg 0,7, sans F0, graine par cible.
          Sortie 22,05 kHz.

Post-traitement identique à celui des clones F5 (scripts/build_spoofceleb_clones.py) : rééchantillonnage vers 16 kHz par
soxr VHQ, silences de début et de fin retirés par Silero VAD (remove_silences.trim_edge_silences, speech_pad_ms=0), FLAC
mono 16 bits. Pas de bruit, pas de changement de niveau, pas d'augmentation.

Entrée : plan.csv de analysis/etape21_generateurs.py plan (une ligne par cible, colonne groupe). Le générateur ne prend que
les lignes de son groupe (--group, par défaut B pour xtts et C pour seedvc).

Sorties (--out-dir) :
  audio/<locuteur>/<segment>.flac   les clones
  clones.csv                        une ligne par clone (uid <générateur>/<clé>, uid_source, chemin relatif à --out-dir)
  echecs.csv                        une ligne par cible sans clone, avec sa raison
  runs.jsonl                        code, environnement, réglages et comptes de chaque run (run_log.py)
  ecoute/                           --listen triplets (vrai, clone, référence) à écouter
Une cible déjà dans clones.csv, ou dans echecs.csv pour une autre raison qu'une exception, est sautée : un run coupé
reprend où il était ; les cibles en exception sont retentées.

Exemple (Colab) :
  COQUI_TOS_AGREED=1 /content/env_xtts/bin/python scripts/build_generator_clones.py --generator xtts \\
      --plan <drive>/etape21/plan.csv --audio-root /content/spoofceleb_train --out-dir <drive>/etape21/clones_xtts
  /content/env_seedvc/bin/python scripts/build_generator_clones.py --generator seedvc --seedvc-repo /content/seed-vc \\
      --plan <drive>/etape21/plan.csv --audio-root /content/spoofceleb_train --out-dir <drive>/etape21/clones_seedvc
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import time
import traceback
import zlib
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import soxr
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_log  # noqa: E402
from remove_silences import trim_edge_silences  # noqa: E402

SAMPLE_RATE = 16000
DEFAULT_GROUP = {"xtts": "B", "seedvc": "C"}
XTTS_MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"
XTTS_LANGUAGE = "en"
SEEDVC_COMMIT = "51383efd921027683c89e5348211d93ff12ac2a8"
CLONE_COLUMNS = [
    "run_id", "uid", "uid_source", "cle_source", "locuteur", "chemin", "label", "generateur", "groupe", "texte",
    "reference_cle", "duree_vrai_s", "duree_clone_brute_s", "silence_debut_s", "silence_fin_s", "duree_clone_s",
    "crete_db", "echantillons_ecretes", "duree_generation_s", "seed",
]
FAILURE_COLUMNS = ["run_id", "cle", "uid_source", "locuteur", "raison", "detail"]
EXCEPTION_REASON = "exception"



# ================================================================ audio


def read_mono_16k(path: Path) -> np.ndarray:
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sample_rate != SAMPLE_RATE:
        audio = soxr.resample(audio, sample_rate, SAMPLE_RATE, quality="VHQ")
    return np.ascontiguousarray(audio, dtype=np.float32)


def to_16k(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if sample_rate != SAMPLE_RATE:
        audio = soxr.resample(audio, sample_rate, SAMPLE_RATE, quality="VHQ")
    return np.ascontiguousarray(audio, dtype=np.float32)


def to_decibels(value: float) -> float:
    return float(20 * np.log10(max(value, 1e-10)))


# Seed of one target, the same on every run (crc32 of the key, not Python's salted hash).
def target_seed(seed: int, key: str) -> int:
    return (seed * 1_000_003 + zlib.crc32(key.encode("utf-8"))) % (2**31 - 1)



# ================================================================ generators


class XttsGenerator:
    name = "xtts"

    def __init__(self, device: str) -> None:
        if os.environ.get("COQUI_TOS_AGREED") != "1":
            raise SystemExit("XTTS-v2 : COQUI_TOS_AGREED=1 attendu (licence CPML, usage de recherche non commercial)")
        from TTS.api import TTS

        self.tts = TTS(XTTS_MODEL).to(device)
        self.sample_rate = int(self.tts.synthesizer.output_sample_rate)

    def settings(self) -> dict:
        return {"model": XTTS_MODEL, "language": XTTS_LANGUAGE, "sample_rate": self.sample_rate,
                "split_sentences": True, "sampling": "réglages par défaut du modèle (température, top-k, top-p)"}

    def generate(self, row: pd.Series, target_path: Path, reference_path: Path) -> np.ndarray:
        waveform = self.tts.tts(text=row.texte, speaker_wav=str(reference_path), language=XTTS_LANGUAGE,
                                split_sentences=True)
        return to_16k(np.asarray(waveform, dtype=np.float32), self.sample_rate)


class SeedVcGenerator:
    name = "seedvc"

    def __init__(self, device: str, repository: Path, diffusion_steps: int, cfg_rate: float) -> None:
        # The wrapper downloads its checkpoints under ./checkpoints: run from the repository
        os.chdir(repository)
        sys.path.insert(0, str(repository))
        from seed_vc_wrapper import SeedVCWrapper

        class LeanSeedVC(SeedVCWrapper):
            """SeedVCWrapper without the F0 model, the 44 kHz BigVGAN and RMVPE (unused with f0_condition=False)."""

            def _load_f0_model(self) -> None:
                self.model_f0, self.to_mel_f0 = None, None

            def _load_additional_modules(self) -> None:
                from hf_utils import load_custom_model_from_hf
                from modules.bigvgan import bigvgan
                from modules.campplus.DTDNN import CAMPPlus

                campplus_path = load_custom_model_from_hf("funasr/campplus", "campplus_cn_common.bin", config_filename=None)
                self.campplus_model = CAMPPlus(feat_dim=80, embedding_size=192)
                self.campplus_model.load_state_dict(torch.load(campplus_path, map_location="cpu"))
                self.campplus_model.eval().to(self.device)
                self.bigvgan_model = bigvgan.BigVGAN.from_pretrained("nvidia/bigvgan_v2_22khz_80band_256x", use_cuda_kernel=False)
                self.bigvgan_model.remove_weight_norm()
                self.bigvgan_model = self.bigvgan_model.eval().to(self.device)
                self.bigvgan_44k_model, self.rmvpe = None, None

        self.wrapper = LeanSeedVC(device=torch.device(device))
        self.sample_rate = int(self.wrapper.sr)
        self.diffusion_steps, self.cfg_rate = diffusion_steps, cfg_rate

    def settings(self) -> dict:
        return {"repository": "https://github.com/Plachtaa/seed-vc", "commit": SEEDVC_COMMIT,
                "model": "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth (Plachta/Seed-VC)",
                "vocoder": "nvidia/bigvgan_v2_22khz_80band_256x", "sample_rate": self.sample_rate,
                "diffusion_steps": self.diffusion_steps, "inference_cfg_rate": self.cfg_rate, "length_adjust": 1.0,
                "f0_condition": False, "source": "la vraie voix cible elle-même",
                "timbre": "la référence du clone F5 (autre segment du même locuteur)"}

    def generate(self, row: pd.Series, target_path: Path, reference_path: Path) -> np.ndarray:
        # convert_voice is a generator function (it holds a yield): with stream_output=False it yields nothing and
        # returns the audio, which arrives as the value of StopIteration
        conversion = self.wrapper.convert_voice(str(target_path), str(reference_path), diffusion_steps=self.diffusion_steps,
                                                length_adjust=1.0, inference_cfg_rate=self.cfg_rate, f0_condition=False,
                                                auto_f0_adjust=False, pitch_shift=0, stream_output=False)
        try:
            while True:
                next(conversion)
        except StopIteration as stop:
            waveform = stop.value
        if waveform is None or (isinstance(waveform, tuple) and waveform[0] is None):
            raise RuntimeError("Seed-VC n'a rendu aucun audio")
        return to_16k(np.asarray(waveform, dtype=np.float32), self.sample_rate)



# ================================================================ run


def read_done_keys(clone_path: Path, failure_path: Path) -> set[str]:
    done: set[str] = set()
    if clone_path.exists():
        done |= set(pd.read_csv(clone_path, dtype=str, keep_default_na=False).cle_source)
    if failure_path.exists():
        failures = pd.read_csv(failure_path, dtype=str, keep_default_na=False)
        done |= set(failures[failures.raison != EXCEPTION_REASON].cle)
    return done


def open_csv_writer(path: Path, columns: list[str]):
    write_header = not path.exists()
    file = path.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(file, fieldnames=columns)
    if write_header:
        writer.writeheader()
    return writer, file


def select_rows(arguments: argparse.Namespace) -> pd.DataFrame:
    plan = pd.read_csv(arguments.plan, dtype=str, keep_default_na=False)
    rows = plan[plan.groupe == arguments.group].sort_values("cle_source").reset_index(drop=True)
    if rows.empty:
        raise SystemExit(f"Aucune ligne du groupe {arguments.group} dans {arguments.plan}")
    if arguments.limit:
        rows = rows.head(arguments.limit)
    return rows


def make_clone(row: pd.Series, generator, vad_model, arguments: argparse.Namespace, run_id: str) -> dict | tuple[str, str]:
    audio_root = Path(arguments.audio_root)
    target_path, reference_path = audio_root / row.chemin_vrai, audio_root / row.chemin_reference
    for path in (target_path, reference_path):
        if not path.exists():
            return "audio absent", str(path)
    if arguments.generator == "xtts" and not row.texte.strip():
        return "texte vide", ""
    target_audio = read_mono_16k(target_path)

    seed = target_seed(arguments.seed, row.cle_source)
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))
    start = time.perf_counter()
    raw_clone = generator.generate(row, target_path, reference_path)
    generation_seconds = time.perf_counter() - start
    if not len(raw_clone) or not np.isfinite(raw_clone).all():
        return "audio vide ou non fini", ""
    trimmed = trim_edge_silences(raw_clone, vad_model)
    if not trimmed.speech_found:
        return "pas de parole dans le clone", ""

    relative_path = Path("audio") / f"{row.cle_source}.flac"
    clone_path = Path(arguments.out_dir) / relative_path
    clone_path.parent.mkdir(parents=True, exist_ok=True)
    clipped = int((np.abs(trimmed.trimmed_audio) > 1.0).sum())
    temporary_path = clone_path.with_name(clone_path.stem + ".tmp.flac")
    sf.write(temporary_path, np.clip(trimmed.trimmed_audio, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16", format="FLAC")
    temporary_path.replace(clone_path)
    written = read_mono_16k(clone_path)
    return {
        "run_id": run_id, "uid": f"{arguments.generator}/{row.cle_source}", "uid_source": row.uid_vrai,
        "cle_source": row.cle_source, "locuteur": row.locuteur, "chemin": str(relative_path), "label": 0,
        "generateur": arguments.generator, "groupe": row.groupe, "texte": row.texte, "reference_cle": row.reference_cle,
        "duree_vrai_s": f"{len(target_audio) / SAMPLE_RATE:.3f}", "duree_clone_brute_s": f"{len(raw_clone) / SAMPLE_RATE:.3f}",
        "silence_debut_s": f"{trimmed.speech_start_sample / SAMPLE_RATE:.3f}",
        "silence_fin_s": f"{(len(raw_clone) - trimmed.speech_end_sample) / SAMPLE_RATE:.3f}",
        "duree_clone_s": f"{len(written) / SAMPLE_RATE:.3f}",
        "crete_db": f"{to_decibels(float(np.abs(written).max())):.2f}", "echantillons_ecretes": clipped,
        "duree_generation_s": f"{generation_seconds:.2f}", "seed": seed,
    }


def copy_listening_triplets(arguments: argparse.Namespace) -> None:
    clone_path = Path(arguments.out_dir) / "clones.csv"
    if not arguments.listen or not clone_path.exists():
        return
    plan = pd.read_csv(arguments.plan, dtype=str, keep_default_na=False).set_index("cle_source")
    listening_directory = Path(arguments.out_dir) / "ecoute"
    listening_directory.mkdir(exist_ok=True)
    clones = pd.read_csv(clone_path, dtype=str, keep_default_na=False).head(arguments.listen)
    lines = []
    for number, clone in enumerate(clones.itertuples(), start=1):
        row = plan.loc[clone.cle_source]
        shutil.copyfile(Path(arguments.audio_root) / row.chemin_vrai, listening_directory / f"{number:02d}_vrai.flac")
        shutil.copyfile(Path(arguments.out_dir) / clone.chemin, listening_directory / f"{number:02d}_clone.flac")
        shutil.copyfile(Path(arguments.audio_root) / row.chemin_reference, listening_directory / f"{number:02d}_reference.flac")
        lines.append(f"{number:02d}  {clone.cle_source}  référence {clone.reference_cle}\n    texte : {clone.texte}\n"
                     f"    durée vrai {clone.duree_vrai_s} s, clone {clone.duree_clone_s} s")
    (listening_directory / "triplets.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(clones)} triplets à écouter dans {listening_directory}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--generator", required=True, choices=sorted(DEFAULT_GROUP))
    parser.add_argument("--plan", required=True, help="plan.csv de etape21_generateurs.py plan")
    parser.add_argument("--audio-root", required=True, help="copie locale des vraies voix (plan --audio-root)")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--group", default=None, help="groupe du plan (défaut : B pour xtts, C pour seedvc)")
    parser.add_argument("--limit", type=int, default=None, help="essai : les N premières cibles du groupe")
    parser.add_argument("--listen", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7030)
    parser.add_argument("--seedvc-repo", default="/content/seed-vc")
    parser.add_argument("--diffusion-steps", type=int, default=25)
    parser.add_argument("--cfg-rate", type=float, default=0.7)
    parser.add_argument("--note", default="")
    arguments = parser.parse_args()
    arguments.group = arguments.group or DEFAULT_GROUP[arguments.generator]
    for name in ("plan", "audio_root", "out_dir", "seedvc_repo"):
        setattr(arguments, name, str(Path(getattr(arguments, name)).resolve()))

    run_id = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    run_start = time.perf_counter()
    code = run_log.code_state([Path(__file__), HERE / "remove_silences.py", Path(run_log.__file__)])
    out_directory = Path(arguments.out_dir)
    out_directory.mkdir(parents=True, exist_ok=True)
    clone_path, failure_path = out_directory / "clones.csv", out_directory / "echecs.csv"
    rows = select_rows(arguments)
    done = read_done_keys(clone_path, failure_path)
    pending = rows[~rows.cle_source.isin(done)].reset_index(drop=True)
    print(f"{arguments.generator}, groupe {arguments.group} : {len(rows)} cibles, dont {len(pending)} à traiter", flush=True)

    from silero_vad import load_silero_vad

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if arguments.generator == "xtts":
        generator = XttsGenerator(device)
    else:
        generator = SeedVcGenerator(device, Path(arguments.seedvc_repo), arguments.diffusion_steps, arguments.cfg_rate)
    vad_model = load_silero_vad()
    counts: dict = {"clones": 0, "echecs": {}}

    def run_record(status: str) -> dict:
        return {"kind": "generator_clones", "run_id": run_id, "status": status, "note": arguments.note,
                "command": " ".join(sys.argv), "code": code, "arguments": vars(arguments),
                "environment": {**run_log.environment(), "compute_device": device,
                                "torch": torch.__version__},
                "generation": generator.settings(),
                "post_processing": {"resampling": "soxr VHQ vers 16 kHz",
                                    "silences": "Silero VAD, début et fin, speech_pad_ms=0 (remove_silences.py)",
                                    "noise": "aucun", "loudness": "inchangé", "output_format": "FLAC, mono, PCM 16 bits"},
                "results": {**counts, "elapsed_seconds": round(time.perf_counter() - run_start, 1)}}

    run_log.append_record(out_directory / "runs.jsonl", run_record("started"))
    status = "interrupted"
    clone_writer, clone_file = open_csv_writer(clone_path, CLONE_COLUMNS)
    failure_writer, failure_file = open_csv_writer(failure_path, FAILURE_COLUMNS)
    try:
        for position, row in pending.iterrows():
            try:
                result = make_clone(row, generator, vad_model, arguments, run_id)
            except Exception as error:  # noté, puis retenté au run suivant
                result = (EXCEPTION_REASON, f"{type(error).__name__}: {error} | {traceback.format_exc(limit=2)[-300:]}")
            if isinstance(result, dict):
                clone_writer.writerow(result)
                clone_file.flush()
                counts["clones"] += 1
                summary = f"{result['duree_clone_s']} s (vrai {result['duree_vrai_s']} s), {result['duree_generation_s']} s de calcul"
            else:
                reason, detail = result
                failure_writer.writerow({"run_id": run_id, "cle": row.cle_source, "uid_source": row.uid_vrai,
                                         "locuteur": row.locuteur, "raison": reason, "detail": detail})
                failure_file.flush()
                counts["echecs"][reason] = counts["echecs"].get(reason, 0) + 1
                summary = f"sauté : {reason} {detail}"
            print(f"[{position + 1}/{len(pending)}] {row.cle_source} : {summary} | "
                  f"{time.perf_counter() - run_start:.0f} s", flush=True)
        status = "completed"
    finally:
        clone_file.close()
        failure_file.close()
        run_log.append_record(out_directory / "runs.jsonl", run_record(status))
        print(f"Run {run_id} ({status}) : {counts['clones']} clones, échecs {counts['echecs']}")
    copy_listening_triplets(arguments)


if __name__ == "__main__":
    main()
