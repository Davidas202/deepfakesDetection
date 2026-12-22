"""Extraction des descripteurs auxiliaires (E2A, E2B, E3) pour le méta-classifieur.

- E2A (pauses/rythme, 4 variables) : union des pauses Silero VAD (>= 40 ms) et des
  creux RMS (< 8 % du pic, >= 40 ms).
- E2B (indices spectraux, 2 variables) : rapport d'énergie [3-7 kHz] / [0,1-3 kHz]
  et proportion de segments plats (variance < 1e-8) dans les pauses.
- E3 (ASR/alignement, 7 variables) : métriques Whisper-tiny et alignement des mots
  avec les intervalles de pause.

Usage :
  python extract_aux_features.py --data-dir <parquets> --out-csv work_meta/csv/aux_features.csv
"""
from __future__ import annotations

import argparse
import io
import string
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from tqdm import tqdm


def _load_vad():
    try:
        from silero_vad import get_speech_timestamps, load_silero_vad

        return load_silero_vad(), get_speech_timestamps
    except Exception:
        model, utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad", model="silero_vad", force_reload=False
        )
        return model, utils[0]


def _decode_audio(raw_bytes: bytes, target_sr: int = 16000) -> np.ndarray:
    wav, sr = sf.read(io.BytesIO(raw_bytes))
    if wav.ndim > 1:
        wav = np.mean(wav, axis=1)
    if sr != target_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
    return np.asarray(wav, dtype=np.float32)


def extract_e2a_e2b_physiology(
    wav_16k: np.ndarray, vad_model, get_speech_timestamps, sr: int = 16000
) -> tuple[dict[str, float], list[tuple[float, float]]]:
    """Calcule les descripteurs E2A (pauses) et E2B (respiration/spectre) sur un signal 16 kHz."""
    audio = np.asarray(wav_16k, dtype=np.float32)
    if len(audio) < 1600:
        audio = np.pad(audio, (0, 1600 - len(audio)))
    total_dur_s = max(len(audio) / sr, 0.2)

    try:
        speech_ts = get_speech_timestamps(
            torch.from_numpy(audio),
            vad_model,
            sampling_rate=sr,
            threshold=0.35,
            min_speech_duration_ms=100,
            min_silence_duration_ms=40,
        )
    except Exception:
        speech_ts = []

    frame_len, hop_len = int(sr * 0.020), int(sr * 0.010)
    n_frames = max(1, int((len(audio) - frame_len) / hop_len))
    frames = np.lib.stride_tricks.as_strided(
        audio,
        shape=(n_frames, frame_len),
        strides=(audio.strides[0] * hop_len, audio.strides[0]),
    )
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    is_valley = rms < max(np.max(rms) * 0.08, 1e-4)

    valleys: list[tuple[int, int]] = []
    in_v, st_v = False, 0
    for i, flag in enumerate(is_valley):
        if flag and not in_v:
            in_v, st_v = True, i
        elif not flag and in_v:
            in_v = False
            if (i - st_v) >= 4:
                valleys.append((st_v * hop_len, min(len(audio), i * hop_len + frame_len)))
    if in_v and (len(is_valley) - st_v) >= 4:
        valleys.append((st_v * hop_len, len(audio)))

    prev_end, min_sil = 0, int(0.040 * sr)
    for ch in speech_ts:
        if ch["start"] - prev_end >= min_sil:
            valleys.append((prev_end, ch["start"]))
        prev_end = ch["end"]
    if len(audio) - prev_end >= min_sil:
        valleys.append((prev_end, len(audio)))

    merged: list[list[int]] = []
    for vs, ve in sorted(valleys):
        if not merged or vs > merged[-1][1]:
            merged.append([vs, ve])
        else:
            merged[-1][1] = max(merged[-1][1], ve)

    pauses_s = [(s / sr, e / sr) for s, e in merged]
    total_pause_s = sum(e - s for s, e in pauses_s)
    speech_segs, prev_t = [], 0.0
    for ps, pe in pauses_s:
        speech_segs.append(ps - prev_t)
        prev_t = pe
    speech_segs.append(total_dur_s - prev_t)

    breath_ratios, flat_flags = [], []
    for st_samp, end_samp in merged:
        seg = audio[st_samp:end_samp]
        if len(seg) >= 256:
            flat_flags.append(1.0 if np.var(seg) < 1e-8 else 0.0)
            fft_mag = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
            freqs = np.fft.rfftfreq(len(seg), 1.0 / sr)
            e_breath = np.sum(fft_mag[(freqs >= 3000) & (freqs <= 7000)] ** 2)
            e_low = np.sum(fft_mag[(freqs >= 100) & (freqs < 3000)] ** 2) + 1e-12
            breath_ratios.append(e_breath / e_low)

    feats = {
        "e2a_pause_ratio": float(total_pause_s / total_dur_s),
        "e2a_pause_rate_min": float((len(merged) / total_dur_s) * 60.0),
        "e2a_n_pauses": float(len(merged)),
        "e2a_max_speech_s": float(max(speech_segs) if speech_segs else total_dur_s),
        "e2b_breath_ratio": float(np.mean(breath_ratios)) if breath_ratios else 0.0,
        "e2b_flatness_ratio": float(np.mean(flat_flags)) if flat_flags else 0.0,
    }
    return feats, pauses_s


def extract_e3_whisper(
    wav_16k: np.ndarray,
    pause_intervals: list[tuple[float, float]],
    whisper_model,
    sr: int = 16000,
) -> dict[str, float]:
    """Calcule les 7 descripteurs ASR/alignement (E3) à partir de Whisper et des pauses."""
    audio = np.asarray(wav_16k, dtype=np.float32)
    if len(audio) < 1600:
        audio = np.pad(audio, (0, 1600 - len(audio)))
    duration_s = max(len(audio) / sr, 0.2)

    with torch.no_grad():
        res = whisper_model.transcribe(
            audio, word_timestamps=True, fp16=torch.cuda.is_available(), language=None
        )

    segs = res.get("segments", [])
    avg_logprob = float(np.mean([s.get("avg_logprob", -0.5) for s in segs])) if segs else -0.5
    comp_ratio = float(np.mean([s.get("compression_ratio", 1.0) for s in segs])) if segs else 1.0
    no_speech = float(np.mean([s.get("no_speech_prob", 0.0) for s in segs])) if segs else 0.0

    words_info = [w for s in segs for w in s.get("words", [])]
    clean_words = [
        w["word"].strip(string.punctuation).lower()
        for w in words_info
        if w.get("word", "").strip()
    ]
    n_words = len(clean_words)

    markers = ("uh", "um", "er", "ah", "euh", "hum", "mm", "hmm", "like", "you know")
    disfl = sum(1 for w in clean_words if any(m in w for m in markers))
    reps = sum(
        1 for i in range(n_words - 1) if clean_words[i] == clean_words[i + 1] and len(clean_words[i]) > 1
    )

    midword_cuts, punct_dists = 0, []
    for w in words_info:
        ws, we = w.get("start", 0.0), w.get("end", 0.0)
        if (we - ws) > 0.150:
            for ps, pe in pause_intervals:
                if ps > (ws + 0.040) and pe < (we - 0.040) and (pe - ps) >= 0.040:
                    midword_cuts += 1
        if any(p in w.get("word", "") for p in {".", ",", "!", "?", ";", ":"}):
            if pause_intervals:
                punct_dists.append(
                    min(
                        0.0 if (ps <= we <= pe) else min(abs(we - ps), abs(we - pe))
                        for ps, pe in pause_intervals
                    )
                )
            else:
                punct_dists.append(1.5)

    return {
        "e3_avg_logprob": avg_logprob,
        "e3_compression_ratio": comp_ratio,
        "e3_no_speech_prob": no_speech,
        "e3_wps": float(n_words / duration_s),
        "e3_disfluency_rate": float((disfl + reps) / max(n_words, 1)),
        "e3_midword_pause_ratio": float(midword_cuts / max(n_words, 1)),
        "e3_punct_dist_s": float(np.mean(punct_dists)) if punct_dists else 0.30,
    }


def main() -> None:
    import whisper

    parser = argparse.ArgumentParser(
        description="Extrait les descripteurs E2A, E2B et E3 depuis des fichiers Parquet ML-ITW."
    )
    parser.add_argument("--data-dir", required=True, help="Dossier contenant eval_0..3.parquet")
    parser.add_argument("--out-csv", default="work_meta/csv/aux_features_mlitw.csv")
    parser.add_argument("--whisper-model", default="tiny")
    parser.add_argument("--limit", type=int, default=0, help="Limite d'extraits (0 = tous)")
    args = parser.parse_args()

    vad_model, get_speech_timestamps = _load_vad()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    asr_model = whisper.load_model(args.whisper_model, device=device)

    parquet_files = sorted(Path(args.data_dir).glob("eval_*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"Aucun fichier eval_*.parquet dans {args.data_dir}")

    rows: list[dict] = []
    for pf in parquet_files:
        df = pd.read_parquet(pf)
        for _, r in tqdm(df.iterrows(), total=len(df), desc=pf.name):
            raw_b = r["file"]["bytes"] if isinstance(r["file"], dict) else r["file.bytes"]
            wav = _decode_audio(raw_b, 16000)
            dur_s = float(len(wav) / 16000.0)
            e2, pauses_s = extract_e2a_e2b_physiology(wav, vad_model, get_speech_timestamps, 16000)
            e3 = extract_e3_whisper(wav, pauses_s, asr_model, 16000)
            rec = {
                "speaker": str(r.get("speaker", "")),
                "language": str(r.get("language", "")),
                "platform": str(r.get("platform", "")),
                "label": 1 if "spoof" in str(r["label"]).lower() else 0,
                "duration_s": dur_s,
            }
            rec.update(e2)
            rec.update(e3)
            rows.append(rec)
            if args.limit > 0 and len(rows) >= args.limit:
                break
        if args.limit > 0 and len(rows) >= args.limit:
            break

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"Sauvegardé ({len(rows)} lignes) : {out_path}")


if __name__ == "__main__":
    main()
