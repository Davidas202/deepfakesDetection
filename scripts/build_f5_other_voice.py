"""Étape 27. Clones F5-TTS des textes des cibles, dits par une AUTRE voix que celle de la cible (f5x).

But : séparer la voix du générateur dans la comparaison ElevenLabs / F5 de l'étape 25. Les faux ElevenLabs y sont dits par
21 voix de la plateforme, les clones F5 par la voix de la cible. Ici, F5 dit les mêmes textes avec 21 voix fixes
(references.csv de analysis/etape27_voix.py plan), prises chez des locuteurs SpoofCeleb qui ne sont pas des cibles, et
données à tour de rôle dans l'ordre des cibles, comme les voix d'ElevenLabs.

Réglages des clones F5 de l'étape 10 (F5TTS_v1_Base, nfe_step 32, graine 7030, texte en une passe, soxr VHQ vers 16 kHz,
silences de bord retirés par Silero VAD), puis niveau RMS de la vraie voix de la cible, comme build_commercial_clones.py.
similarite_cible (ECAPA, clone contre vraie voix) sert de contrôle : elle doit être basse, la voix a changé.

Environnement F5 (carnet de l'étape 10, section 6). Reprend après une coupure : une cible déjà dans clones.csv est sautée.
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_mirror_pairs as mirror  # noqa: E402
import run_log  # noqa: E402
from build_spoofceleb_clones import EXCEPTION_REASON, open_csv_writer, read_done_keys, read_mono_16k  # noqa: E402
from remove_silences import trim_edge_silences  # noqa: E402

SAMPLE_RATE = 16000
PEAK_LIMIT = 10 ** (-0.1 / 20)
COLUMNS = ["run_id", "uid", "uid_source", "cle_source", "locuteur", "chemin", "label", "generateur", "texte", "reference_cle",
           "locuteur_reference", "duree_vrai_s", "duree_clone_s", "gain_db", "crete_limitee", "similarite_cible",
           "duree_generation_s", "nfe_step", "seed"]
FAILURES = ["run_id", "cle", "uid_source", "locuteur", "raison", "detail"]


def level(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))


def make_clone(row, reference, models: dict, arguments: argparse.Namespace, run_id: str):
    root = Path(arguments.audio_root)
    target = read_mono_16k(root / row.chemin_vrai)
    start = time.perf_counter()
    recording = mirror.BonafideRecording("train", reference.locuteur, reference.reference_cle,
                                         root / reference.chemin_reference, float(reference.reference_s))
    raw = mirror.generate_clone(models["tts"], recording, reference.texte_reference, row.texte.strip(), arguments)
    seconds = time.perf_counter() - start
    trimmed = trim_edge_silences(raw, models["vad"])
    if not trimmed.speech_found:
        return "pas de parole dans le clone", ""
    clone = trimmed.trimmed_audio.astype(np.float32)
    clone_level, target_level = level(clone), level(target)
    if min(clone_level, target_level) < 1e-6:
        return "audio silencieux", ""
    gain = target_level / clone_level
    peak = float(np.abs(clone).max()) * gain
    limited = peak > PEAK_LIMIT
    if limited:
        gain *= PEAK_LIMIT / peak
    relative = Path("audio") / f"{row.cle_source}.flac"
    path = Path(arguments.out_dir) / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.flac")
    sf.write(temporary, np.clip(clone * gain, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16", format="FLAC")
    temporary.replace(path)
    written = read_mono_16k(path)
    similarity = mirror.cosine_similarity(mirror.speaker_embedding(models["speaker"], written),
                                          mirror.speaker_embedding(models["speaker"], target))
    return {"run_id": run_id, "uid": f"f5x/{row.cle_source}", "uid_source": row.uid_vrai, "cle_source": row.cle_source,
            "locuteur": row.locuteur, "chemin": str(relative), "label": 0, "generateur": "f5x", "texte": row.texte.strip(),
            "reference_cle": reference.reference_cle, "locuteur_reference": reference.locuteur,
            "duree_vrai_s": f"{len(target) / SAMPLE_RATE:.3f}", "duree_clone_s": f"{len(written) / SAMPLE_RATE:.3f}",
            "gain_db": f"{20 * np.log10(gain):.2f}", "crete_limitee": int(limited), "similarite_cible": f"{similarity:.4f}",
            "duree_generation_s": f"{seconds:.2f}", "nfe_step": arguments.nfe_step, "seed": arguments.seed}


def copy_listening(arguments: argparse.Namespace, plan: pd.DataFrame) -> None:
    import shutil

    made = pd.read_csv(Path(arguments.out_dir) / "clones.csv", dtype=str, keep_default_na=False).head(arguments.listen)
    folder = Path(arguments.out_dir) / "ecoute"
    folder.mkdir(exist_ok=True)
    real_of = plan.set_index("cle_source").chemin_vrai
    for number, clone in enumerate(made.itertuples(), start=1):
        shutil.copyfile(Path(arguments.audio_root) / real_of[clone.cle_source], folder / f"{number:02d}_vrai.flac")
        shutil.copyfile(Path(arguments.out_dir) / clone.chemin, folder / f"{number:02d}_clone.flac")
        print(f"{number:02d} {clone.cle_source}, texte : {clone.texte}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", required=True, help="plan.csv de etape27_voix.py plan")
    parser.add_argument("--references", required=True, help="references.csv de etape27_voix.py plan")
    parser.add_argument("--audio-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--listen", type=int, default=0)
    parser.add_argument("--nfe-step", type=int, default=32)
    parser.add_argument("--seed", type=int, default=7030)
    parser.add_argument("--note", default="")
    arguments = parser.parse_args()
    run_id, start = datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), time.perf_counter()
    out = Path(arguments.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plan = pd.read_csv(arguments.plan, dtype=str, keep_default_na=False).sort_values("cle_source").reset_index(drop=True)
    references = pd.read_csv(arguments.references, dtype=str, keep_default_na=False)
    if set(references.locuteur) & set(plan.locuteur):
        raise SystemExit("Une voix de référence est aussi une cible")
    # Voice by position in the whole plan, so that a resumed run keeps the same voices
    voice_of = {key: references.iloc[position % len(references)] for position, key in enumerate(plan.cle_source)}
    done = read_done_keys(out / "clones.csv", out / "echecs.csv")
    pending = plan[~plan.cle_source.isin(done)].reset_index(drop=True)
    print(f"f5x : {len(plan)} cibles, dont {len(pending)} à traiter, {len(references)} voix", flush=True)
    counts = {"clones": 0, "echecs": {}}
    if len(pending):
        from f5_tts.api import F5TTS
        from silero_vad import load_silero_vad
        from speechbrain.inference.speaker import EncoderClassifier

        device = "cuda" if torch.cuda.is_available() else "cpu"
        models = {"tts": F5TTS(model=mirror.TTS_MODEL, device=device), "vad": load_silero_vad(),
                  "speaker": EncoderClassifier.from_hparams(
                      source=mirror.SPEAKER_MODEL, savedir=Path.home() / ".cache" / "speechbrain" / "spkrec-ecapa-voxceleb")}
        code = run_log.code_state([Path(__file__), Path(mirror.__file__), HERE / "remove_silences.py"])
        clone_writer, clone_file = open_csv_writer(out / "clones.csv", COLUMNS)
        failure_writer, failure_file = open_csv_writer(out / "echecs.csv", FAILURES)
        status = "interrupted"
        try:
            for position, row in pending.iterrows():
                try:
                    result = make_clone(row, voice_of[row.cle_source], models, arguments, run_id)
                except Exception as error:  # noted, tried again on the next run
                    result = (EXCEPTION_REASON, f"{type(error).__name__}: {error} | {traceback.format_exc(limit=2)[-300:]}")
                if isinstance(result, dict):
                    clone_writer.writerow(result)
                    clone_file.flush()
                    counts["clones"] += 1
                    text = f"{result['duree_clone_s']} s (vrai {result['duree_vrai_s']} s), similarité {result['similarite_cible']}"
                else:
                    failure_writer.writerow({"run_id": run_id, "cle": row.cle_source, "uid_source": row.uid_vrai,
                                             "locuteur": row.locuteur, "raison": result[0], "detail": result[1]})
                    failure_file.flush()
                    counts["echecs"][result[0]] = counts["echecs"].get(result[0], 0) + 1
                    text = f"sauté : {result[0]} {result[1]}"
                print(f"[{position + 1}/{len(pending)}] {row.cle_source} : {text} | {time.perf_counter() - start:.0f} s", flush=True)
            status = "completed"
        finally:
            clone_file.close()
            failure_file.close()
            run_log.append_record(out / "runs.jsonl", {
                "kind": "f5_autre_voix", "run_id": run_id, "status": status, "note": arguments.note, "command": " ".join(sys.argv),
                "code": code, "arguments": vars(arguments), "environment": run_log.environment(), "results": counts})
    print(f"Run {run_id} : {counts['clones']} clones, échecs {counts['echecs']}")
    made = pd.read_csv(out / "clones.csv", dtype=str, keep_default_na=False)
    if len(made):
        number = lambda column: pd.to_numeric(made[column])  # noqa: E731
        print(f"Total : {len(made)} clones, durée médiane {number('duree_clone_s').median():.2f} s (vraies voix "
              f"{number('duree_vrai_s').median():.2f} s), similarité médiane avec la cible {number('similarite_cible').median():.2f}")
    if arguments.listen:
        copy_listening(arguments, plan)


if __name__ == "__main__":
    main()