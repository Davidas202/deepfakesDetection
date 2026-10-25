"""End-to-end test: one reference recording, one text, one clone.

Pipeline: reference transcription (mlx-whisper) -> F5-TTS clone (24 kHz)
-> 16 kHz resampling (soxr) -> mono 16-bit FLAC, like ASVspoof.

Example:
    uv run python scripts/test_clone.py data/perso/my_voice.m4a \
        --text "The quick brown fox jumps over the lazy dog."
"""

import argparse
import time
from pathlib import Path

import mlx_whisper
import numpy as np
import soundfile as sf
import soxr
import torch
from f5_tts.api import F5TTS

WHISPER_MODEL = "mlx-community/whisper-large-v3-turbo"
OUTPUT_SAMPLE_RATE = 16000


def transcribe(audio_path: Path, language: str = "en") -> str:
    transcription_result = mlx_whisper.transcribe(
        str(audio_path), path_or_hf_repo=WHISPER_MODEL, language=language
    )
    transcribed_text = transcription_result["text"]
    assert isinstance(transcribed_text, str)
    return transcribed_text.strip()


def main() -> None:
    argument_parser = argparse.ArgumentParser(description="Test clone with F5-TTS.")
    argument_parser.add_argument("reference", type=Path, help="reference recording (5 to 15 s)")
    argument_parser.add_argument("--text", required=True, help="text the clone should say")
    argument_parser.add_argument("--ref-text", help="reference transcription (Whisper otherwise)")
    argument_parser.add_argument("--out", type=Path, default=Path("outputs/test_clone.flac"))
    argument_parser.add_argument("--nfe-step", type=int, default=32)
    argument_parser.add_argument("--seed", type=int, default=7030)
    arguments = argument_parser.parse_args()

    compute_device = "mps" if torch.backends.mps.is_available() else "cpu"
    arguments.out.parent.mkdir(parents=True, exist_ok=True)

    # 1. Transcribe the reference: F5-TTS needs its exact text
    reference_text = arguments.ref_text or transcribe(arguments.reference)
    print(f"Reference    : {reference_text!r}")

    # 2. F5-TTS clone
    tts_model = F5TTS(model="F5TTS_v1_Base", device=compute_device)
    generation_start = time.perf_counter()
    clone_audio_24k, clone_sample_rate, _ = tts_model.infer(
        ref_file=str(arguments.reference),
        ref_text=reference_text,
        gen_text=arguments.text,
        nfe_step=arguments.nfe_step,
        seed=arguments.seed,
        show_info=lambda *_: None,
    )
    generation_duration = time.perf_counter() - generation_start

    # 3. Resample with an anti-aliasing filter (24 kHz -> 16 kHz)
    clone_audio_24k = np.asarray(clone_audio_24k, dtype=np.float32)
    clone_audio_16k = soxr.resample(
        clone_audio_24k,
        clone_sample_rate,
        OUTPUT_SAMPLE_RATE,
        quality="VHQ",
    )

    # 4. Export to 16-bit FLAC, avoiding clipping
    peak_amplitude = float(np.abs(clone_audio_16k).max())
    if peak_amplitude > 1.0:
        print(f"Warning      : peak at {peak_amplitude:.2f}, normalizing to 0.99")
        clone_audio_16k = clone_audio_16k / peak_amplitude * 0.99

    sf.write(
        arguments.out,
        clone_audio_16k,
        OUTPUT_SAMPLE_RATE,
        subtype="PCM_16",
        format="FLAC",
    )

    # 5. First checks
    clone_duration = len(clone_audio_16k) / OUTPUT_SAMPLE_RATE
    real_time_factor = generation_duration / clone_duration
    print(f"Clone        : {arguments.out} ({clone_duration:.2f} s, {OUTPUT_SAMPLE_RATE} Hz)")
    print(f"Generation   : {generation_duration:.1f} s on {compute_device} (RTF {real_time_factor:.2f})")
    print(f"Whisper hears: {transcribe(arguments.out)!r}")
    print(f"Parameters   : F5TTS_v1_Base, nfe_step={arguments.nfe_step}, seed={arguments.seed}")


if __name__ == "__main__":
    main()
