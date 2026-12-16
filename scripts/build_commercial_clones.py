"""Étape 25. Faux de trois générateurs commerciaux (ElevenLabs, OpenAI, Fish Audio) sur les textes du groupe A de l'étape 21.

Les mêmes textes que les clones F5 du groupe A (colonne texte de etape21/plan.csv), lus par des voix toutes faites de la
plateforme. Aucun clonage de personne réelle : la voix n'est pas celle du locuteur de la cible, seul le texte est commun.
Les voix sont réparties à parts égales sur les cibles (cible i, voix i modulo le nombre de voix), dans l'ordre des clés.

  eleven  ElevenLabs, POST /v1/text-to-speech/<voix>?output_format=pcm_16000, modèle --eleven-model
          (défaut eleven_multilingual_v2), graine par cible. Voix : les voix « premade » du compte (GET /v1/voices),
          ou --voices.
  openai  OpenAI, POST /v1/audio/speech, modèle --openai-model (défaut gpt-4o-mini-tts), response_format pcm (24 kHz),
          voix --voices (défaut : les voix intégrées listées dans OPENAI_VOICES).
  fish    Fish Audio, POST /v1/tts, en-tête model --fish-model (défaut s2-pro), format wav (44,1 kHz). Sans --voices,
          aucune reference_id : le modèle tire un timbre à chaque appel. Avec --voices, des identifiants de voix de la
          bibliothèque Fish Audio (reference_id), répartis à parts égales.

Clés lues dans l'environnement (ELEVENLABS_API_KEY, OPENAI_API_KEY, FISH_API_KEY), jamais écrites ni affichées.

Post-traitement : rééchantillonnage vers 16 kHz (soxr VHQ), silences de début et de fin retirés par Silero VAD
(remove_silences.trim_edge_silences, comme les clones des étapes 10 et 21), puis niveau RMS ramené à celui de la vraie
voix de la cible (--level vrai, comme à l'étape 24 ; la crête est limitée à −0,1 dBFS si besoin). FLAC mono 16 bits.

Sorties (--out-dir) : audio/<clé>.flac, clones.csv (mêmes colonnes que build_generator_clones.py, plus voix, modèle,
caractères et niveaux), echecs.csv, runs.jsonl, ecoute/. Une cible déjà dans clones.csv est sautée : un run coupé reprend
où il était. --max-chars arrête le run avant de dépasser un budget de caractères (compté sur ce run seulement).

Exemple (Colab) :
  python scripts/build_commercial_clones.py --generator eleven --plan <drive>/etape21/plan.csv \\
      --audio-root /content/spoofceleb_train --out-dir <drive>/etape25/clones_eleven --limit 10 --listen 5
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_log  # noqa: E402
from build_generator_clones import (CLONE_COLUMNS, EXCEPTION_REASON, FAILURE_COLUMNS, SAMPLE_RATE,  # noqa: E402
                                    open_csv_writer, read_done_keys, read_mono_16k, select_rows, target_seed,
                                    to_16k, to_decibels)
from remove_silences import trim_edge_silences  # noqa: E402

ELEVEN_URL = "https://api.elevenlabs.io/v1"
OPENAI_URL = "https://api.openai.com/v1/audio/speech"
OPENAI_VOICES = ["alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer", "verse"]
FISH_URL = "https://api.fish.audio/v1/tts"
RANDOM_VOICE = "aleatoire"
KEY_VARIABLE = {"eleven": "ELEVENLABS_API_KEY", "openai": "OPENAI_API_KEY", "fish": "FISH_API_KEY"}
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
FATAL_STATUS = {400, 401, 402, 403, 404, 422}
PEAK_LIMIT = 10 ** (-0.1 / 20)
EXTRA_COLUMNS = ["voix", "modele", "caracteres", "niveau_vrai_dbfs", "niveau_brut_dbfs", "niveau_dbfs", "gain_db",
                 "crete_limitee"]


class ApiStop(Exception):
    """An answer that retrying will not fix (key, quota, voice, model): the run stops."""



# ================================================================ generators


def api_key(generator: str) -> str:
    key = os.environ.get(KEY_VARIABLE[generator], "").strip()
    if not key:
        raise SystemExit(f"{KEY_VARIABLE[generator]} absente de l'environnement (secrets du carnet)")
    return key


def post_with_retries(url: str, headers: dict, payload: dict, params: dict | None = None, tries: int = 6) -> bytes:
    import requests

    for attempt in range(tries):
        try:
            answer = requests.post(url, headers=headers, json=payload, params=params, timeout=120)
        except requests.RequestException as error:
            if attempt == tries - 1:
                raise
            print(f"    réseau ({type(error).__name__}), nouvel essai dans {2 ** attempt} s", flush=True)
            time.sleep(2 ** attempt)
            continue
        if answer.status_code == 200:
            return answer.content
        detail = answer.text[:300].replace("\n", " ")
        if answer.status_code in FATAL_STATUS:
            raise ApiStop(f"HTTP {answer.status_code} : {detail}")
        if answer.status_code in RETRY_STATUS and attempt < tries - 1:
            wait = float(answer.headers.get("retry-after", 2 ** attempt))
            print(f"    HTTP {answer.status_code}, nouvel essai dans {wait:.0f} s", flush=True)
            time.sleep(wait)
            continue
        raise RuntimeError(f"HTTP {answer.status_code} : {detail}")
    raise RuntimeError("aucune réponse")


def pcm16_to_float(content: bytes) -> np.ndarray:
    if len(content) % 2:
        content = content[:-1]
    return np.frombuffer(content, dtype="<i2").astype(np.float32) / 32768


class ElevenGenerator:
    name = "eleven"

    def __init__(self, model: str, voices: list[str] | None) -> None:
        import requests

        self.model, self.key = model, api_key("eleven")
        if voices:
            self.voices = voices
        else:
            answer = requests.get(f"{ELEVEN_URL}/voices", headers={"xi-api-key": self.key}, timeout=60)
            if answer.status_code != 200:
                raise SystemExit(f"ElevenLabs, liste des voix : HTTP {answer.status_code} {answer.text[:200]}")
            listed = answer.json().get("voices", [])
            premade = sorted(voice["voice_id"] for voice in listed if voice.get("category") == "premade")
            self.voices = premade or sorted(voice["voice_id"] for voice in listed)
            self.names = {voice["voice_id"]: voice.get("name", "") for voice in listed}
        if not self.voices:
            raise SystemExit("ElevenLabs : aucune voix disponible")

    def generate(self, text: str, voice: str, seed: int) -> np.ndarray:
        content = post_with_retries(f"{ELEVEN_URL}/text-to-speech/{voice}",
                                    {"xi-api-key": self.key, "Content-Type": "application/json"},
                                    {"text": text, "model_id": self.model, "seed": seed % 4294967295},
                                    params={"output_format": "pcm_16000"})
        return to_16k(pcm16_to_float(content), 16000)

    def settings(self) -> dict:
        return {"api": "ElevenLabs text-to-speech", "model": self.model, "output_format": "pcm_16000",
                "voices": self.voices, "voice_names": getattr(self, "names", {})}


class OpenAiGenerator:
    name = "openai"

    def __init__(self, model: str, voices: list[str] | None) -> None:
        self.model, self.key = model, api_key("openai")
        self.voices = voices or OPENAI_VOICES

    def generate(self, text: str, voice: str, seed: int) -> np.ndarray:
        content = post_with_retries(OPENAI_URL, {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
                                    {"model": self.model, "voice": voice, "input": text, "response_format": "pcm"})
        return to_16k(pcm16_to_float(content), 24000)

    def settings(self) -> dict:
        return {"api": "OpenAI audio/speech", "model": self.model, "response_format": "pcm (24 kHz)", "voices": self.voices,
                "seed": "non pris en charge par l'API"}


class FishGenerator:
    name = "fish"

    def __init__(self, model: str, voices: list[str] | None) -> None:
        self.model, self.key = model, api_key("fish")
        self.voices = voices or [RANDOM_VOICE]

    def generate(self, text: str, voice: str, seed: int) -> np.ndarray:
        payload = {"text": text, "format": "wav", "latency": "normal"}
        if voice != RANDOM_VOICE:
            payload["reference_id"] = voice
        content = post_with_retries(FISH_URL, {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                                               "model": self.model}, payload)
        audio, sample_rate = sf.read(io.BytesIO(content), dtype="float32", always_2d=True)
        return to_16k(audio.mean(axis=1), sample_rate)

    def settings(self) -> dict:
        return {"api": "Fish Audio v1/tts", "model": self.model, "format": "wav (44,1 kHz)", "voices": self.voices,
                "seed": "non pris en charge par l'API"}


class LocalTrialGenerator:
    """No network: a synthetic voiced sound with silences, to test the pipeline (--generator essai)."""
    name = "essai"

    def __init__(self, model: str, voices: list[str] | None) -> None:
        self.model, self.voices = "synthétique", voices or ["a", "b"]

    def generate(self, text: str, voice: str, seed: int) -> np.ndarray:
        generator = np.random.default_rng(seed)
        duration = 0.6 + 0.05 * len(text.split())
        time_axis = np.arange(int(duration * SAMPLE_RATE)) / SAMPLE_RATE
        voiced = 0.3 * np.sin(2 * np.pi * (120 + 40 * np.sin(2 * np.pi * 3 * time_axis)) * time_axis)
        voiced = voiced * (1 + 0.5 * np.sin(2 * np.pi * 5 * time_axis)) + 0.01 * generator.standard_normal(len(time_axis))
        silence = np.zeros(int(0.4 * SAMPLE_RATE), dtype=np.float32)
        return np.concatenate([silence, voiced.astype(np.float32), silence])

    def settings(self) -> dict:
        return {"api": "aucune (essai local)"}


GENERATORS = {"eleven": ElevenGenerator, "openai": OpenAiGenerator, "fish": FishGenerator, "essai": LocalTrialGenerator}



# ================================================================ one clone


def rms_dbfs(audio: np.ndarray) -> float:
    return to_decibels(float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))))


def make_clone(row: pd.Series, voice: str, generator, vad_model, arguments: argparse.Namespace, run_id: str):
    target_path = Path(arguments.audio_root) / row.chemin_vrai
    if not target_path.exists():
        return "audio absent", str(target_path)
    text = row.texte.strip()
    if not text:
        return "texte vide", ""
    target_audio = read_mono_16k(target_path)
    seed = target_seed(arguments.seed, row.cle_source)
    start = time.perf_counter()
    raw_clone = generator.generate(text, voice, seed)
    generation_seconds = time.perf_counter() - start
    if not len(raw_clone) or not np.isfinite(raw_clone).all():
        return "audio vide ou non fini", ""
    trimmed = trim_edge_silences(raw_clone, vad_model)
    if not trimmed.speech_found:
        return "pas de parole dans le clone", ""
    clone = trimmed.trimmed_audio.astype(np.float32)
    raw_level, real_level = rms_dbfs(clone), rms_dbfs(target_audio)
    gain_db, limited = 0.0, False
    if arguments.level == "vrai":
        gain_db = real_level - raw_level
        clone = clone * np.float32(10 ** (gain_db / 20))
        peak = float(np.abs(clone).max())
        if peak > PEAK_LIMIT:
            clone, limited = clone * np.float32(PEAK_LIMIT / peak), True
            gain_db += to_decibels(PEAK_LIMIT / peak)

    relative_path = Path("audio") / f"{row.cle_source}.flac"
    clone_path = Path(arguments.out_dir) / relative_path
    clone_path.parent.mkdir(parents=True, exist_ok=True)
    clipped = int((np.abs(clone) > 1.0).sum())
    temporary_path = clone_path.with_name(clone_path.stem + ".tmp.flac")
    sf.write(temporary_path, np.clip(clone, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16", format="FLAC")
    temporary_path.replace(clone_path)
    written = read_mono_16k(clone_path)
    return {
        "run_id": run_id, "uid": f"{arguments.generator}/{row.cle_source}", "uid_source": row.uid_vrai,
        "cle_source": row.cle_source, "locuteur": row.locuteur, "chemin": str(relative_path), "label": 0,
        "generateur": arguments.generator, "groupe": row.groupe, "texte": text, "reference_cle": "",
        "duree_vrai_s": f"{len(target_audio) / SAMPLE_RATE:.3f}", "duree_clone_brute_s": f"{len(raw_clone) / SAMPLE_RATE:.3f}",
        "silence_debut_s": f"{trimmed.speech_start_sample / SAMPLE_RATE:.3f}",
        "silence_fin_s": f"{(len(raw_clone) - trimmed.speech_end_sample) / SAMPLE_RATE:.3f}",
        "duree_clone_s": f"{len(written) / SAMPLE_RATE:.3f}",
        "crete_db": f"{to_decibels(float(np.abs(written).max())):.2f}", "echantillons_ecretes": clipped,
        "duree_generation_s": f"{generation_seconds:.2f}", "seed": seed,
        "voix": voice, "modele": generator.model, "caracteres": len(text),
        "niveau_vrai_dbfs": f"{real_level:.2f}", "niveau_brut_dbfs": f"{raw_level:.2f}",
        "niveau_dbfs": f"{rms_dbfs(written):.2f}", "gain_db": f"{gain_db:.2f}", "crete_limitee": int(limited),
    }


def copy_listening_pairs(arguments: argparse.Namespace) -> None:
    import shutil

    clone_path = Path(arguments.out_dir) / "clones.csv"
    if not arguments.listen or not clone_path.exists():
        return
    plan = pd.read_csv(arguments.plan, dtype=str, keep_default_na=False).set_index("cle_source")
    listening_directory = Path(arguments.out_dir) / "ecoute"
    listening_directory.mkdir(exist_ok=True)
    clones = pd.read_csv(clone_path, dtype=str, keep_default_na=False).head(arguments.listen)
    lines = []
    for number, clone in enumerate(clones.itertuples(), start=1):
        shutil.copyfile(Path(arguments.audio_root) / plan.loc[clone.cle_source].chemin_vrai,
                        listening_directory / f"{number:02d}_vrai.flac")
        shutil.copyfile(Path(arguments.out_dir) / clone.chemin, listening_directory / f"{number:02d}_clone.flac")
        lines.append(f"{number:02d}  {clone.cle_source}  voix {clone.voix}\n    texte : {clone.texte}\n"
                     f"    durée vrai {clone.duree_vrai_s} s, clone {clone.duree_clone_s} s, gain {clone.gain_db} dB")
    (listening_directory / "paires.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(clones)} paires à écouter dans {listening_directory}")



# ================================================================ main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--generator", required=True, choices=sorted(GENERATORS))
    parser.add_argument("--plan", required=True, help="etape21/plan.csv")
    parser.add_argument("--audio-root", required=True, help="copie locale des vraies voix (etape25 vrais)")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--group", default="A")
    parser.add_argument("--limit", type=int, default=None, help="pilote : les N premières cibles du groupe")
    parser.add_argument("--listen", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7030)
    parser.add_argument("--voices", default="", help="voix séparées par des virgules (défaut : voir le haut du fichier)")
    parser.add_argument("--eleven-model", default="eleven_multilingual_v2")
    parser.add_argument("--openai-model", default="gpt-4o-mini-tts")
    parser.add_argument("--fish-model", default="s2-pro", help="en-tête model de Fish Audio (s1, s2-pro, s3-pro, ...)")
    parser.add_argument("--level", choices=["vrai", "aucun"], default="vrai")
    parser.add_argument("--max-chars", type=int, default=0, help="budget de caractères de ce run (0 = sans limite)")
    parser.add_argument("--max-consecutive-failures", type=int, default=5,
                        help="arrêt après N cibles de suite en erreur (quota ou limite de débit probable)")
    parser.add_argument("--note", default="")
    arguments = parser.parse_args()
    for name in ("plan", "audio_root", "out_dir"):
        setattr(arguments, name, str(Path(getattr(arguments, name)).resolve()))

    run_id = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    run_start = time.perf_counter()
    code = run_log.code_state([Path(__file__), HERE / "build_generator_clones.py", HERE / "remove_silences.py",
                               Path(run_log.__file__)])
    out_directory = Path(arguments.out_dir)
    out_directory.mkdir(parents=True, exist_ok=True)
    clone_path, failure_path = out_directory / "clones.csv", out_directory / "echecs.csv"
    rows = select_rows(arguments)
    model = {"eleven": arguments.eleven_model, "openai": arguments.openai_model, "fish": arguments.fish_model}.get(
        arguments.generator, "")
    generator = GENERATORS[arguments.generator](model, [v.strip() for v in arguments.voices.split(",") if v.strip()])
    # Voice of every target of the group (not only the pending ones), so that a resumed run keeps the same voices
    voice_of = {key: generator.voices[position % len(generator.voices)] for position, key in enumerate(rows.cle_source)}
    absent = [path for path in rows.chemin_vrai if not (Path(arguments.audio_root) / path).exists()]
    if absent:
        raise SystemExit(f"{len(absent)} vraies voix absentes de {arguments.audio_root}, par exemple {absent[0]} "
                         "(lancer d'abord etape25_commerciaux.py vrais)")
    done = read_done_keys(clone_path, failure_path)
    pending = rows[~rows.cle_source.isin(done)].reset_index(drop=True)
    characters_needed = int(pending.texte.str.strip().str.len().sum())
    print(f"{arguments.generator}, groupe {arguments.group} : {len(rows)} cibles, dont {len(pending)} à traiter "
          f"({characters_needed} caractères), {len(generator.voices)} voix, modèle {model}", flush=True)

    from silero_vad import load_silero_vad
    import torch

    vad_model = load_silero_vad()
    counts: dict = {"clones": 0, "caracteres": 0, "echecs": {}}

    def run_record(status: str) -> dict:
        return {"kind": "commercial_clones", "run_id": run_id, "status": status, "note": arguments.note,
                "command": " ".join(sys.argv), "code": code, "arguments": vars(arguments),
                "environment": {**run_log.environment(), "torch": torch.__version__},
                "generation": generator.settings(),
                "post_processing": {"resampling": "soxr VHQ vers 16 kHz",
                                    "silences": "Silero VAD, début et fin, speech_pad_ms=0 (remove_silences.py)",
                                    "loudness": "RMS de la vraie voix de la cible" if arguments.level == "vrai" else "inchangé",
                                    "output_format": "FLAC, mono, PCM 16 bits"},
                "results": {**counts, "elapsed_seconds": round(time.perf_counter() - run_start, 1)}}

    run_log.append_record(out_directory / "runs.jsonl", run_record("started"))
    status = "interrupted"
    consecutive_failures = 0
    clone_writer, clone_file = open_csv_writer(clone_path, CLONE_COLUMNS + EXTRA_COLUMNS)
    failure_writer, failure_file = open_csv_writer(failure_path, FAILURE_COLUMNS)
    try:
        for position, row in pending.iterrows():
            characters = len(row.texte.strip())
            if arguments.max_chars and counts["caracteres"] + characters > arguments.max_chars:
                print(f"Budget de {arguments.max_chars} caractères atteint, arrêt.", flush=True)
                status = "budget"
                break
            try:
                result = make_clone(row, voice_of[row.cle_source], generator, vad_model, arguments, run_id)
            except ApiStop as error:
                print(f"Arrêt, réponse de l'API : {error}", flush=True)
                status = "api_stop"
                break
            except Exception as error:  # noté, puis retenté au run suivant
                result = (EXCEPTION_REASON, f"{type(error).__name__}: {error} | {traceback.format_exc(limit=2)[-300:]}")
            if isinstance(result, dict):
                clone_writer.writerow(result)
                clone_file.flush()
                counts["clones"] += 1
                counts["caracteres"] += characters
                consecutive_failures = 0
                summary = (f"{result['duree_clone_s']} s (vrai {result['duree_vrai_s']} s), voix {result['voix']}, "
                           f"gain {result['gain_db']} dB")
            else:
                reason, detail = result
                failure_writer.writerow({"run_id": run_id, "cle": row.cle_source, "uid_source": row.uid_vrai,
                                         "locuteur": row.locuteur, "raison": reason, "detail": detail})
                failure_file.flush()
                counts["echecs"][reason] = counts["echecs"].get(reason, 0) + 1
                summary = f"sauté : {reason} {detail}"
                consecutive_failures = consecutive_failures + 1 if reason == EXCEPTION_REASON else 0
            print(f"[{position + 1}/{len(pending)}] {row.cle_source} : {summary} | "
                  f"{time.perf_counter() - run_start:.0f} s", flush=True)
            if arguments.max_consecutive_failures and consecutive_failures >= arguments.max_consecutive_failures:
                print(f"Arrêt : {consecutive_failures} cibles de suite en erreur (quota ou limite de débit probable). "
                      "Les cibles en erreur seront retentées au prochain run.", flush=True)
                status = "failures"
                break
        else:
            status = "completed"
    finally:
        clone_file.close()
        failure_file.close()
        run_log.append_record(out_directory / "runs.jsonl", run_record(status))
        print(f"Run {run_id} ({status}) : {counts['clones']} clones, {counts['caracteres']} caractères, "
              f"échecs {counts['echecs']}")
    copy_listening_pairs(arguments)
    if clone_path.exists():
        made = pd.read_csv(clone_path, dtype=str, keep_default_na=False)
        total = pd.to_numeric(made.caracteres, errors="coerce").sum()
        print(f"Total dans clones.csv : {len(made)} clones, {int(total)} caractères ; durée médiane "
              f"{pd.to_numeric(made.duree_clone_s).median():.2f} s (vraies voix "
              f"{pd.to_numeric(made.duree_vrai_s).median():.2f} s)")


if __name__ == "__main__":
    main()
