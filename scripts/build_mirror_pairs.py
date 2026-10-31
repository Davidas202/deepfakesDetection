"""Build mirror pairs from ASVspoof 2019 LA: each bonafide recording gets an
F5-TTS clone saying the same text in the same speaker's voice.

Goal: the bonafide and the clone should differ by the synthesis (rate, prosody,
pauses, voice rendering), not by the recording chain (edge silences, digitally
perfect silences, loudness). Synthesis traces are kept as they are; the clone is
not forced to follow the bonafide's timing, so this is not a resynthesis.

Pipeline, per bonafide utterance:
  1. Transcribe it with Whisper to get the text the clone must say (mlx-whisper
     on Apple Silicon, transformers elsewhere).
  2. Reference voice: an *other* bonafide utterance of the same speaker in the
     same split (so the clone never sees its target audio), from 3 s (F5-TTS
     clones a voice poorly from less) to 12 s (F5-TTS clips longer references),
     with no pause longer than 1 s inside its speech (F5-TTS would read it as a
     very slow speaker). --reference-rule random (default) draws it uniformly
     among those, with a seed made of --seed and the target's id, so each speaker's
     clones come from many recordings and a resumed run draws the same reference;
     --reference-rule longest takes the longest one, as v1 did (one reference per
     speaker), to compare both rules.
  3. F5-TTS clone at its natural rate, resampled to 16 kHz.
  4. Speech bounds of both files (silero-vad, same settings): first speech
     start, last speech end.
  5. Clone speech RMS matched to the bonafide speech RMS, which sets the level
     of the noise added next relative to the clone's speech.
  6. Background noise taken from the bonafide's silences added under the clone
     (F5-TTS silences are near digital zero, the bonafide's are around -55 dBFS).
     The leading and trailing silences are joined, then looped to the clone's
     length, with an equal-power crossfade at every junction so the noise has no
     jump. Real noise is kept rather than synthesized from its spectrum, which would
     be stationary and Gaussian, unlike a room. A bonafide with too little silence
     to sample its noise is skipped, so every clone gets the noise.
  7. Both files trimmed to their speech, with the same padding and the same
     fades. The clone's peak is then normalized to full scale, as every file of
     ASVspoof 2019 is (one sample at full scale). This undoes step 5's match, so the
     remaining speech RMS gap comes from the synthetic voice's peak-to-RMS ratio and
     is reported as a synthesis trace. Both written as mono 16-bit FLAC at 16 kHz.
  8. Quality and gap measurements: word error rate of the clone, speaker
     similarity (ECAPA) of clone vs bonafide next to the similarity of two real
     utterances of the speaker, and clone - bonafide gaps. The background noise
     gap compares the edge silences of both files before trimming (bonafide
     silences vs F5-TTS pauses with the added noise); the other gaps are
     measured on the written files.

Every pair goes through the same steps: an utterance that a step cannot handle
(no speech detected, no usable reference, too little silence for the noise) is
skipped and listed with its reason in the run's skipped_utterances, never processed
differently (no fallback to another reference rule).

Outputs:
  outputs/mirror_pairs_v2/<split>/<utterance_id>_bonafide.flac
  outputs/mirror_pairs_v2/<split>/<utterance_id>_clone.flac
  outputs/mirror_pairs_v2/manifest.csv  (one row per pair with its measurements and run_id)
  outputs/mirror_pairs_v2/runs.jsonl    (per run: a "started" line once the models are
                                         loaded, then a line with the final status and results;
                                         code, environment and every parameter in both; see run_log.py)
  outputs/mirror_pairs/ holds v1 (clone peak left below full scale), kept for traceability.

Bonafide utterances per split (SAMPLES_PER_SPEAKER_BY_SPLIT): all of train
(2580), 15 per speaker in dev (20 speakers, 300) and 5 per speaker in eval
(67 speakers, 335). The sample is drawn with --seed from the full protocol, before
removing the pairs already generated, so a resumed run finishes the same sample.

Already generated pairs are skipped, so the script can be stopped and resumed.
scripts/summarize_mirror_pairs.py applies the quality filter and reports the gaps.

Example (20 random pairs from train to check everything works):
    uv run python scripts/build_mirror_pairs.py --splits train --limit 20 --shuffle \
        --note "test of the pipeline"

Full dataset, all of it on the same machine so every pair has the same Whisper
backend and numerics (on ICE: slurm/build_mirror_pairs.sh):
    uv run python scripts/build_mirror_pairs.py --note "mirror pairs v2"
"""

import argparse
import csv
import math
import random
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import f5_tts.infer.utils_infer as f5_inference_utilities
import torch
from f5_tts.api import F5TTS
from silero_vad import get_speech_timestamps, load_silero_vad
from speechbrain.inference.speaker import EncoderClassifier

import run_log

DATASET_VERSION = "v2"  # bump whenever the pipeline changes the audio it writes
MLX_WHISPER_MODEL = "mlx-community/whisper-large-v3-turbo"
TRANSFORMERS_WHISPER_MODEL = "openai/whisper-large-v3-turbo"
WHISPER_LANGUAGE = "en"
TTS_MODEL = "F5TTS_v1_Base"
SPEAKER_MODEL = "speechbrain/spkrec-ecapa-voxceleb"
OUTPUT_SAMPLE_RATE = 16000
ASVSPOOF_ROOT = Path("data/LA")
PROTOCOL_FILE_BY_SPLIT = {
    "train": "ASVspoof2019.LA.cm.train.trn.txt",
    "dev": "ASVspoof2019.LA.cm.dev.trl.txt",
    "eval": "ASVspoof2019.LA.cm.eval.trl.txt",
}
# None keeps every bonafide utterance of the split
SAMPLES_PER_SPEAKER_BY_SPLIT = {"train": None, "dev": 15, "eval": 5}

# F5-TTS splits a text longer than its reference allows into chunks generated in
# parallel threads, which crashes PyTorch on MPS and leaves junctions in the clone.
# Reference plus target stays well under F5's 30 s limit for ASVspoof sentences,
# so every sentence is generated in one pass.
f5_inference_utilities.chunk_text = lambda text, max_chars=135: [text]

SPEECH_PADDING_SECONDS = 0.03  # kept around the speech when trimming, same for both files
FADE_SECONDS = 0.01  # fade in and out applied to both files after trimming
NOISE_SAFETY_MARGIN_SECONDS = 0.1  # distance from speech before a sample counts as background noise
MINIMUM_NOISE_SECONDS = 0.1  # below this, a file has too little silence to sample or measure noise
NOISE_CROSSFADE_SECONDS = 0.03  # overlap at each junction of the looped noise
MINIMUM_REFERENCE_SECONDS = 3.0  # F5-TTS clones a voice poorly from a shorter sample
MAXIMUM_REFERENCE_SECONDS = 12.0  # F5-TTS clips longer references, which no longer match their text
MAXIMUM_REFERENCE_PAUSE_SECONDS = 1.0  # longest pause allowed between speech segments of a reference

MANIFEST_COLUMNS = [
    "run_id",
    "split",
    "speaker_id",
    "utterance_id",
    "source_path",
    "bonafide_path",
    "clone_path",
    "transcription",
    "clone_transcription",
    "word_error_rate",
    "reference_utterance_id",
    "reference_rule",
    "reference_seconds",
    "reference_transcription",
    "clone_similarity",
    "bonafide_reference_similarity",
    "noise_source_seconds",
    "bonafide_speech_seconds",
    "clone_speech_seconds",
    "speech_duration_gap_ms",
    "bonafide_length_seconds",
    "clone_length_seconds",
    "length_gap_ms",
    "bonafide_speech_rms_db",
    "clone_speech_rms_db",
    "speech_rms_gap_db",
    "bonafide_peak_db",
    "clone_peak_db",
    "peak_gap_db",
    "clone_noise_source_seconds",
    "bonafide_noise_db",
    "clone_noise_db",
    "noise_gap_db",
    "nfe_step",
    "seed",
]


@dataclass
class BonafideUtterance:
    split: str
    speaker_id: str
    utterance_id: str
    audio_path: Path
    duration: float


@dataclass
class SpeechBounds:
    start_sample: int
    end_sample: int

    @property
    def duration_seconds(self) -> float:
        return (self.end_sample - self.start_sample) / OUTPUT_SAMPLE_RATE


def load_bonafide_utterances(split: str) -> list[BonafideUtterance]:
    protocol_path = ASVSPOOF_ROOT / "ASVspoof2019_LA_cm_protocols" / PROTOCOL_FILE_BY_SPLIT[split]
    audio_directory = ASVSPOOF_ROOT / f"ASVspoof2019_LA_{split}" / "flac"
    
    bonafide_utterances = []
    for protocol_line in protocol_path.read_text().splitlines():
        speaker_id, utterance_id, _, _, label = protocol_line.split()
        if label != "bonafide":
            continue
        
        audio_path = audio_directory / f"{utterance_id}.flac"
        bonafide_utterances.append(
            BonafideUtterance(
                split=split,
                speaker_id=speaker_id,
                utterance_id=utterance_id,
                audio_path=audio_path,
                duration=sf.info(audio_path).duration,
            )
        )
    return bonafide_utterances


# Longest pause between two speech segments, same VAD settings as the speech bounds.
def longest_internal_pause_seconds(audio_path: Path, vad_model) -> float:
    audio, _ = sf.read(audio_path, dtype="float32")
    speech_segments = get_speech_timestamps(
        torch.from_numpy(audio), vad_model, sampling_rate=OUTPUT_SAMPLE_RATE, speech_pad_ms=0
    )
    pauses = [
        (next_segment["start"] - segment["end"]) / OUTPUT_SAMPLE_RATE
        for segment, next_segment in zip(speech_segments, speech_segments[1:])
    ]
    return max(pauses, default=0.0)


# Other utterance of the speaker that F5-TTS can use as a voice sample, drawn at random
# (seeded by the target, so the draw does not depend on the order of the run) or the longest;
# None when the speaker has no usable one.
def choose_reference(
    target: BonafideUtterance,
    utterances_by_speaker: dict[str, list[BonafideUtterance]],
    vad_model,
    longest_pause_cache: dict[str, float],
    reference_rule: str,
    seed: int,
) -> BonafideUtterance | None:
    candidates = sorted(
        (
            utterance
            for utterance in utterances_by_speaker[target.speaker_id]
            if utterance.utterance_id != target.utterance_id
            and MINIMUM_REFERENCE_SECONDS <= utterance.duration <= MAXIMUM_REFERENCE_SECONDS
        ),
        key=lambda utterance: utterance.utterance_id,
    )
    if reference_rule == "longest":
        candidates.sort(key=lambda utterance: utterance.duration, reverse=True)
    else:
        # The first usable candidate of a random order is a uniform draw among the usable ones
        random.Random(f"{seed}:{target.utterance_id}").shuffle(candidates)
    for candidate in candidates:
        if candidate.utterance_id not in longest_pause_cache:
            longest_pause_cache[candidate.utterance_id] = longest_internal_pause_seconds(
                candidate.audio_path, vad_model
            )
        if longest_pause_cache[candidate.utterance_id] <= MAXIMUM_REFERENCE_PAUSE_SECONDS:
            return candidate
    return None


# Same Whisper model on both backends: mlx on Apple Silicon, transformers on CUDA or CPU.
class Transcriber:
    def __init__(self, compute_device: str):
        self.compute_device = compute_device
        if compute_device == "mps":
            import mlx_whisper

            self.backend = "mlx-whisper"
            self.model_name = MLX_WHISPER_MODEL
            self.mlx_whisper = mlx_whisper
        else:
            from transformers import pipeline

            self.backend = "transformers"
            self.model_name = TRANSFORMERS_WHISPER_MODEL
            self.speech_recognizer = pipeline(
                "automatic-speech-recognition",
                model=TRANSFORMERS_WHISPER_MODEL,
                device=compute_device,
                dtype=torch.float16 if compute_device == "cuda" else torch.float32,
            )

    def transcribe(self, audio_path: Path) -> str:
        if self.backend == "mlx-whisper":
            transcription_result = self.mlx_whisper.transcribe(
                str(audio_path), path_or_hf_repo=self.model_name, language=WHISPER_LANGUAGE
            )
        else:
            audio, sample_rate = sf.read(audio_path, dtype="float32")
            transcription_result = self.speech_recognizer(
                {"raw": audio, "sampling_rate": sample_rate},
                generate_kwargs={"language": WHISPER_LANGUAGE, "task": "transcribe"},
            )
        transcribed_text = transcription_result["text"]
        assert isinstance(transcribed_text, str)
        return transcribed_text.strip()


# Utterances of a split to generate, drawn from the full protocol so the sample
# does not depend on which pairs are already done.
def select_utterances(
    split: str, bonafide_utterances: list[BonafideUtterance], arguments: argparse.Namespace
) -> list[BonafideUtterance]:
    random_generator = random.Random(arguments.seed)
    samples_per_speaker = SAMPLES_PER_SPEAKER_BY_SPLIT[split]
    if samples_per_speaker is None:
        selected_utterances = list(bonafide_utterances)
    else:
        utterances_by_speaker: dict[str, list[BonafideUtterance]] = {}
        for utterance in bonafide_utterances:
            utterances_by_speaker.setdefault(utterance.speaker_id, []).append(utterance)
        selected_utterances = []
        for speaker_id in sorted(utterances_by_speaker):
            selected_utterances += random_generator.sample(
                utterances_by_speaker[speaker_id], samples_per_speaker
            )
        selected_utterances.sort(key=lambda utterance: bonafide_utterances.index(utterance))
    if arguments.shuffle:
        random_generator.shuffle(selected_utterances)
    if arguments.limit is not None:
        selected_utterances = selected_utterances[: arguments.limit]
    return selected_utterances


def normalize_words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]", " ", text.lower()).split()


# Word-level edit distance divided by the number of reference words.
def word_error_rate(reference_text: str, hypothesis_text: str) -> float:
    reference_words = normalize_words(reference_text)
    hypothesis_words = normalize_words(hypothesis_text)
    previous_row = list(range(len(hypothesis_words) + 1))
    for reference_index, reference_word in enumerate(reference_words, start=1):
        current_row = [reference_index]
        for hypothesis_index, hypothesis_word in enumerate(hypothesis_words, start=1):
            current_row.append(
                min(
                    previous_row[hypothesis_index] + 1,
                    current_row[hypothesis_index - 1] + 1,
                    previous_row[hypothesis_index - 1] + (reference_word != hypothesis_word),
                )
            )
        previous_row = current_row
    return previous_row[-1] / max(len(reference_words), 1)


# First speech start and last speech end, same VAD settings for every file.
def detect_speech_bounds(audio: np.ndarray, vad_model) -> SpeechBounds | None:
    speech_segments = get_speech_timestamps(
        torch.from_numpy(audio), vad_model, sampling_rate=OUTPUT_SAMPLE_RATE, speech_pad_ms=0
    )
    if not speech_segments:
        return None
    return SpeechBounds(speech_segments[0]["start"], speech_segments[-1]["end"])


def root_mean_square(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))


def to_decibels(amplitude: float) -> float:
    return float(20 * np.log10(amplitude + 1e-12))


# Samples of the leading and trailing silences, away from the speech.
def extract_background_noise(audio: np.ndarray, speech_bounds: SpeechBounds) -> np.ndarray:
    safety_margin = int(NOISE_SAFETY_MARGIN_SECONDS * OUTPUT_SAMPLE_RATE)
    leading_noise = audio[: max(speech_bounds.start_sample - safety_margin, 0)]
    trailing_noise = audio[speech_bounds.end_sample + safety_margin :]
    return np.concatenate([leading_noise, trailing_noise])


# Leading and trailing silences long enough to be crossfaded at both ends when looped.
def background_noise_segments(audio: np.ndarray, speech_bounds: SpeechBounds) -> list[np.ndarray]:
    safety_margin = int(NOISE_SAFETY_MARGIN_SECONDS * OUTPUT_SAMPLE_RATE)
    crossfade_length = int(NOISE_CROSSFADE_SECONDS * OUTPUT_SAMPLE_RATE)
    leading_noise = audio[: max(speech_bounds.start_sample - safety_margin, 0)]
    trailing_noise = audio[speech_bounds.end_sample + safety_margin :]
    return [segment for segment in (leading_noise, trailing_noise) if len(segment) >= 2 * crossfade_length]


# Joins segments with an equal-power crossfade, which keeps the level of uncorrelated noise constant.
def crossfade_concatenate(segments: list[np.ndarray], crossfade_length: int) -> np.ndarray:
    fade_position = np.linspace(0.0, 1.0, crossfade_length, dtype=np.float32)
    fade_in = np.sin(fade_position * np.pi / 2)
    fade_out = np.cos(fade_position * np.pi / 2)
    joined = segments[0]
    for segment in segments[1:]:
        overlap = joined[-crossfade_length:] * fade_out + segment[:crossfade_length] * fade_in
        joined = np.concatenate([joined[:-crossfade_length], overlap, segment[crossfade_length:]])
    return joined


# Noise segments joined, then repeated with crossfades until they cover the requested length.
def loop_background_noise(segments: list[np.ndarray], length: int) -> np.ndarray:
    crossfade_length = int(NOISE_CROSSFADE_SECONDS * OUTPUT_SAMPLE_RATE)
    noise = crossfade_concatenate(segments, crossfade_length)
    copies = max(1, math.ceil((length - crossfade_length) / (len(noise) - crossfade_length)))
    return crossfade_concatenate([noise] * copies, crossfade_length)[:length]


# Same padding and same fades for the bonafide and the clone.
def trim_to_speech(audio: np.ndarray, speech_bounds: SpeechBounds) -> np.ndarray:
    padding = int(SPEECH_PADDING_SECONDS * OUTPUT_SAMPLE_RATE)
    trimmed_audio = audio[
        max(speech_bounds.start_sample - padding, 0) : speech_bounds.end_sample + padding
    ].copy()
    fade_length = int(FADE_SECONDS * OUTPUT_SAMPLE_RATE)
    fade_curve = np.linspace(0.0, 1.0, fade_length, dtype=np.float32)
    trimmed_audio[:fade_length] *= fade_curve
    trimmed_audio[-fade_length:] *= fade_curve[::-1]
    return trimmed_audio


def speaker_embedding(speaker_model: EncoderClassifier, audio: np.ndarray) -> torch.Tensor:
    with torch.no_grad():
        return speaker_model.encode_batch(torch.from_numpy(audio).unsqueeze(0)).squeeze()


def cosine_similarity(first_embedding: torch.Tensor, second_embedding: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(first_embedding, second_embedding, dim=0))


# F5-TTS clone at its natural rate, resampled to 16 kHz.
def generate_clone(
    tts_model: F5TTS,
    reference: BonafideUtterance,
    reference_transcription: str,
    target_transcription: str,
    arguments: argparse.Namespace,
) -> np.ndarray:
    clone_audio_24k, clone_sample_rate, _ = tts_model.infer(
        ref_file=str(reference.audio_path),
        ref_text=reference_transcription,
        gen_text=target_transcription,
        nfe_step=arguments.nfe_step,
        seed=arguments.seed,
        show_info=lambda *_: None,
    )
    return soxr.resample(
        np.asarray(clone_audio_24k, dtype=np.float32),
        clone_sample_rate,
        OUTPUT_SAMPLE_RATE,
        quality="VHQ",
    ).astype(np.float32)


# Records why an utterance gets no pair, so the run log explains every missing pair.
def skip_utterance(skipped_utterances: list[dict], split: str, target: BonafideUtterance, reason: str) -> None:
    print(f"[{split}] {target.utterance_id}: {reason}, skipped")
    skipped_utterances.append({"split": split, "utterance_id": target.utterance_id, "reason": reason})


def load_completed_utterance_ids(manifest_path: Path) -> set[str]:
    if not manifest_path.exists():
        return set()
    with manifest_path.open(newline="") as manifest_file:
        return {row["utterance_id"] for row in csv.DictReader(manifest_file)}


def mean_of(pairs: list[dict], column: str, absolute: bool = False) -> float | None:
    values = [float(pair[column]) for pair in pairs if pair[column] != ""]
    if not values:
        return None
    return round(float(np.mean(np.abs(values) if absolute else values)), 4)


# Everything needed to trace and reproduce a run, plus its results.
def build_run_record(
    run_id: str,
    run_status: str,
    arguments: argparse.Namespace,
    code: dict,
    compute_device: str,
    transcriber: "Transcriber",
    generated_pairs: list[dict],
    skipped_utterances: list[dict],
    elapsed_seconds: float,
) -> dict:
    tts_parameters = run_log.function_defaults(F5TTS.infer)
    tts_parameters.update(nfe_step=arguments.nfe_step, seed=arguments.seed, fix_duration=None)
    vad_parameters = run_log.function_defaults(get_speech_timestamps)
    vad_parameters.update(sampling_rate=OUTPUT_SAMPLE_RATE, speech_pad_ms=0)
    pairs_by_split: dict[str, int] = {}
    for pair in generated_pairs:
        pairs_by_split[pair["split"]] = pairs_by_split.get(pair["split"], 0) + 1
    return {
        "kind": "build",
        "run_id": run_id,
        "dataset_version": DATASET_VERSION,
        "status": run_status,
        "note": arguments.note,
        "command": " ".join(sys.argv),
        "arguments": {name: str(value) if isinstance(value, Path) else value for name, value in vars(arguments).items()},
        "code": code,
        "environment": {**run_log.environment(), "compute_device": compute_device},
        "data": {
            "corpus": "ASVspoof 2019 LA",
            "protocol_files": {
                split: str(ASVSPOOF_ROOT / "ASVspoof2019_LA_cm_protocols" / PROTOCOL_FILE_BY_SPLIT[split])
                for split in arguments.splits
            },
            "samples_per_speaker_by_split": {split: SAMPLES_PER_SPEAKER_BY_SPLIT[split] for split in arguments.splits},
            "sampling": (
                "per-speaker sample drawn with --seed from the full protocol, "
                + ("shuffled with --seed, " if arguments.shuffle else "protocol order, ")
                + "then --limit, then already generated pairs removed"
            ),
            "generated_utterance_ids": "manifest.csv rows with this run_id",
        },
        "generation": {
            "whisper_backend": transcriber.backend,
            "whisper_model": transcriber.model_name,
            "whisper_language": WHISPER_LANGUAGE,
            "reference_rule": arguments.reference_rule,
            "reference_rule_description": (
                (
                    "uniform draw, seeded by --seed and the target utterance id, among the "
                    if arguments.reference_rule == "random"
                    else "longest of the "
                )
                + "other bonafide utterances of the same speaker in the same split, "
                f"from {MINIMUM_REFERENCE_SECONDS} s to {MAXIMUM_REFERENCE_SECONDS} s, no pause longer than "
                f"{MAXIMUM_REFERENCE_PAUSE_SECONDS} s between speech segments"
            ),
            "tts_model": TTS_MODEL,
            "tts_parameters": tts_parameters,
            "tts_text_chunking": "disabled, whole sentence generated in one pass",
        },
        "post_processing": {
            "resampling": f"soxr VHQ, 24 kHz -> {OUTPUT_SAMPLE_RATE} Hz",
            "vad": {"model": "silero-vad", "bounds": "first speech start, last speech end", **vad_parameters},
            "speech_padding_seconds": SPEECH_PADDING_SECONDS,
            "fade_seconds": FADE_SECONDS,
            "loudness": (
                "clone speech RMS matched to bonafide speech RMS before adding the noise; "
                "undone by the peak normalization, so only the noise-to-speech level is kept"
            ),
            "peak": "clone peak normalized to full scale (1.0) after trimming, as every ASVspoof 2019 file",
            "background_noise": {
                "enabled": True,
                "source": (
                    "bonafide leading + trailing silences (each at least 2 crossfades long), joined and "
                    "looped under the whole clone with an equal-power crossfade at every junction"
                ),
                "crossfade_seconds": NOISE_CROSSFADE_SECONDS,
                "too_little_silence": "pair skipped",
                "safety_margin_seconds": NOISE_SAFETY_MARGIN_SECONDS,
                "minimum_seconds": MINIMUM_NOISE_SECONDS,
            },
            "output_format": "FLAC, mono, PCM 16-bit",
        },
        "measurements": {
            "speaker_model": SPEAKER_MODEL,
            "word_error_rate": "Whisper clone transcription vs bonafide transcription, lowercased, no punctuation",
            "quality_filter": "applied by summarize_mirror_pairs.py (thresholds logged there with --log)",
        },
        "results": {
            "pairs_generated": len(generated_pairs),
            "pairs_by_split": pairs_by_split,
            "skipped_utterances": skipped_utterances,
            "elapsed_seconds": round(elapsed_seconds, 1),
            "mean_word_error_rate": mean_of(generated_pairs, "word_error_rate"),
            "mean_clone_similarity": mean_of(generated_pairs, "clone_similarity"),
            "mean_bonafide_reference_similarity": mean_of(generated_pairs, "bonafide_reference_similarity"),
            "mean_speech_duration_gap_ms": mean_of(generated_pairs, "speech_duration_gap_ms"),
            "mean_absolute_speech_duration_gap_ms": mean_of(generated_pairs, "speech_duration_gap_ms", absolute=True),
            "mean_speech_rms_gap_db": mean_of(generated_pairs, "speech_rms_gap_db"),
            "mean_noise_gap_db": mean_of(generated_pairs, "noise_gap_db"),
            "mean_absolute_noise_gap_db": mean_of(generated_pairs, "noise_gap_db", absolute=True),
        },
    }


def main() -> None:
    argument_parser = argparse.ArgumentParser(description="Build ASVspoof mirror pairs with F5-TTS.")
    argument_parser.add_argument(
        "--splits", nargs="+", choices=list(PROTOCOL_FILE_BY_SPLIT), default=list(PROTOCOL_FILE_BY_SPLIT)
    )
    argument_parser.add_argument(
        "--limit", type=int, help="keep only the first N selected utterances per split (for testing)"
    )
    argument_parser.add_argument(
        "--shuffle", action="store_true", help="random order (fixed by --seed), to sample all speakers"
    )
    argument_parser.add_argument("--out-dir", type=Path, default=Path("outputs/mirror_pairs_v2"))
    argument_parser.add_argument("--nfe-step", type=int, default=32)
    argument_parser.add_argument("--seed", type=int, default=7030)
    argument_parser.add_argument(
        "--reference-rule",
        choices=["random", "longest"],
        default="random",
        help="random: uniform draw among the usable references (seeded by the target); longest: as in v1",
    )
    argument_parser.add_argument("--note", default="", help="why this run was made, saved in runs.jsonl")
    arguments = argument_parser.parse_args()
    run_id = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    run_start = time.perf_counter()
    # Taken at launch, so editing the scripts during a run does not change what is logged
    code = run_log.code_state([Path(__file__), Path(run_log.__file__)])

    # cuda for cloud GPUs, mps for Apple Silicon
    if torch.cuda.is_available():
        compute_device = "cuda"
    elif torch.backends.mps.is_available():
        compute_device = "mps"
    else:
        compute_device = "cpu"
    
    #the manifest is a metadata catalog
    manifest_path = arguments.out_dir / "manifest.csv"
    arguments.out_dir.mkdir(parents=True, exist_ok=True)
    completed_utterance_ids = load_completed_utterance_ids(manifest_path)
    write_header = not manifest_path.exists()

    tts_model = F5TTS(model=TTS_MODEL, device=compute_device)
    transcriber = Transcriber(compute_device)
    vad_model = load_silero_vad()
    speaker_model = EncoderClassifier.from_hparams(
        source=SPEAKER_MODEL, savedir=Path.home() / ".cache" / "speechbrain" / "spkrec-ecapa-voxceleb"
    )
    assert speaker_model is not None
    reference_transcription_cache: dict[str, str] = {}
    reference_embedding_cache: dict[str, torch.Tensor] = {}
    longest_pause_cache: dict[str, float] = {}
    generated_pairs: list[dict] = []
    skipped_utterances: list[dict] = []
    run_status = "interrupted"

    # Logged before generating, so a run killed without reaching the finally block still leaves a trace
    run_log.append_record(
        arguments.out_dir / "runs.jsonl",
        build_run_record(
            run_id, "started", arguments, code, compute_device, transcriber, generated_pairs, skipped_utterances, 0.0
        ),
    )

    try:
        with manifest_path.open("a", newline="") as manifest_file:
            manifest_writer = csv.DictWriter(manifest_file, fieldnames=MANIFEST_COLUMNS)
            if write_header:
                manifest_writer.writeheader()

            for split in arguments.splits:
                bonafide_utterances = load_bonafide_utterances(split)
                utterances_by_speaker: dict[str, list[BonafideUtterance]] = {}
                for utterance in bonafide_utterances:
                    utterances_by_speaker.setdefault(utterance.speaker_id, []).append(utterance)
                print(
                    f"[{split}] {len(bonafide_utterances)} bonafide utterances, "
                    f"{len(utterances_by_speaker)} speakers"
                )

                selected_utterances = select_utterances(split, bonafide_utterances, arguments)
                pending_utterances = [
                    utterance
                    for utterance in selected_utterances
                    if utterance.utterance_id not in completed_utterance_ids
                ]
                print(f"[{split}] {len(selected_utterances)} selected, {len(pending_utterances)} left to generate")

                split_output_directory = arguments.out_dir / split
                split_output_directory.mkdir(parents=True, exist_ok=True)

                for pair_index, target in enumerate(pending_utterances, start=1):
                    bonafide_audio, _ = sf.read(target.audio_path, dtype="float32")
                    bonafide_speech_bounds = detect_speech_bounds(bonafide_audio, vad_model)
                    if bonafide_speech_bounds is None:
                        skip_utterance(skipped_utterances, split, target, "no speech detected in the bonafide")
                        continue

                    reference = choose_reference(
                        target, utterances_by_speaker, vad_model, longest_pause_cache,
                        arguments.reference_rule, arguments.seed,
                    )
                    if reference is None:
                        skip_utterance(
                            skipped_utterances, split, target,
                            f"no usable reference for speaker {target.speaker_id} ({arguments.reference_rule} rule)",
                        )
                        continue
                    if reference.utterance_id not in reference_transcription_cache:
                        reference_transcription_cache[reference.utterance_id] = transcriber.transcribe(reference.audio_path)
                        reference_audio, _ = sf.read(reference.audio_path, dtype="float32")
                        reference_speech_bounds = detect_speech_bounds(reference_audio, vad_model)
                        assert reference_speech_bounds is not None
                        reference_embedding_cache[reference.utterance_id] = speaker_embedding(
                            speaker_model, trim_to_speech(reference_audio, reference_speech_bounds)
                        )
                    reference_transcription = reference_transcription_cache[reference.utterance_id]
                    target_transcription = transcriber.transcribe(target.audio_path)

                    # 1. Clone at F5-TTS's natural rate
                    generation_start = time.perf_counter()
                    clone_audio = generate_clone(
                        tts_model, reference, reference_transcription, target_transcription, arguments
                    )
                    generation_duration = time.perf_counter() - generation_start
                    clone_speech_bounds = detect_speech_bounds(clone_audio, vad_model)
                    if clone_speech_bounds is None:
                        skip_utterance(skipped_utterances, split, target, "no speech detected in the clone")
                        continue

                    # 2. Same speech loudness as the bonafide
                    bonafide_speech = bonafide_audio[
                        bonafide_speech_bounds.start_sample : bonafide_speech_bounds.end_sample
                    ]
                    clone_speech = clone_audio[clone_speech_bounds.start_sample : clone_speech_bounds.end_sample]
                    clone_audio = clone_audio * (root_mean_square(bonafide_speech) / root_mean_square(clone_speech))

                    # 3. Bonafide background noise, looped with crossfades, under the whole clone
                    noise_segments = background_noise_segments(bonafide_audio, bonafide_speech_bounds)
                    noise_source_seconds = sum(len(segment) for segment in noise_segments) / OUTPUT_SAMPLE_RATE
                    if noise_source_seconds < MINIMUM_NOISE_SECONDS:
                        skip_utterance(skipped_utterances, split, target, "too little silence to sample its noise")
                        continue
                    background_noise = np.concatenate(noise_segments)
                    clone_audio = clone_audio + loop_background_noise(noise_segments, len(clone_audio))

                    # Noise in the clone's own pauses, now that the bonafide noise is under it
                    clone_silence = extract_background_noise(clone_audio, clone_speech_bounds)
                    clone_noise_source_seconds = len(clone_silence) / OUTPUT_SAMPLE_RATE
                    noise_measurable = min(noise_source_seconds, clone_noise_source_seconds) >= MINIMUM_NOISE_SECONDS
                    bonafide_noise_db = to_decibels(root_mean_square(background_noise)) if noise_measurable else None
                    clone_noise_db = to_decibels(root_mean_square(clone_silence)) if noise_measurable else None

                    # 4. Both trimmed to their speech the same way, clone peak at full scale like the corpus
                    trimmed_bonafide = trim_to_speech(bonafide_audio, bonafide_speech_bounds)
                    trimmed_clone = trim_to_speech(clone_audio, clone_speech_bounds)
                    trimmed_clone = trimmed_clone / float(np.abs(trimmed_clone).max())

                    bonafide_path = split_output_directory / f"{target.utterance_id}_bonafide.flac"
                    clone_path = split_output_directory / f"{target.utterance_id}_clone.flac"
                    for output_path, output_audio in ((bonafide_path, trimmed_bonafide), (clone_path, trimmed_clone)):
                        sf.write(output_path, output_audio, OUTPUT_SAMPLE_RATE, subtype="PCM_16", format="FLAC")

                    # 5. Quality and gaps measured on the written files, as a detector would see them
                    written_bonafide, _ = sf.read(bonafide_path, dtype="float32")
                    written_clone, _ = sf.read(clone_path, dtype="float32")
                    clone_transcription = transcriber.transcribe(clone_path)
                    bonafide_embedding = speaker_embedding(speaker_model, written_bonafide)
                    clone_similarity = cosine_similarity(speaker_embedding(speaker_model, written_clone), bonafide_embedding)
                    bonafide_reference_similarity = cosine_similarity(
                        reference_embedding_cache[reference.utterance_id], bonafide_embedding
                    )
                    padding = int(SPEECH_PADDING_SECONDS * OUTPUT_SAMPLE_RATE)
                    bonafide_speech_rms_db = to_decibels(root_mean_square(written_bonafide[padding:-padding]))
                    clone_speech_rms_db = to_decibels(root_mean_square(written_clone[padding:-padding]))
                    bonafide_peak_db = to_decibels(float(np.abs(written_bonafide).max()))
                    clone_peak_db = to_decibels(float(np.abs(written_clone).max()))
                    bonafide_length = len(written_bonafide) / OUTPUT_SAMPLE_RATE
                    clone_length = len(written_clone) / OUTPUT_SAMPLE_RATE
                    speech_duration_gap = clone_speech_bounds.duration_seconds - bonafide_speech_bounds.duration_seconds
                    clone_word_error_rate = word_error_rate(target_transcription, clone_transcription)

                    manifest_row = {
                        "run_id": run_id,
                        "split": split,
                        "speaker_id": target.speaker_id,
                        "utterance_id": target.utterance_id,
                        "source_path": str(target.audio_path),
                        "bonafide_path": str(bonafide_path),
                        "clone_path": str(clone_path),
                        "transcription": target_transcription,
                        "clone_transcription": clone_transcription,
                        "word_error_rate": f"{clone_word_error_rate:.3f}",
                        "reference_utterance_id": reference.utterance_id,
                        "reference_rule": arguments.reference_rule,
                        "reference_seconds": f"{reference.duration:.3f}",
                        "reference_transcription": reference_transcription,
                        "clone_similarity": f"{clone_similarity:.4f}",
                        "bonafide_reference_similarity": f"{bonafide_reference_similarity:.4f}",
                        "noise_source_seconds": f"{noise_source_seconds:.3f}",
                        "bonafide_speech_seconds": f"{bonafide_speech_bounds.duration_seconds:.3f}",
                        "clone_speech_seconds": f"{clone_speech_bounds.duration_seconds:.3f}",
                        "speech_duration_gap_ms": f"{speech_duration_gap * 1000:.0f}",
                        "bonafide_length_seconds": f"{bonafide_length:.3f}",
                        "clone_length_seconds": f"{clone_length:.3f}",
                        "length_gap_ms": f"{(clone_length - bonafide_length) * 1000:.0f}",
                        "bonafide_speech_rms_db": f"{bonafide_speech_rms_db:.2f}",
                        "clone_speech_rms_db": f"{clone_speech_rms_db:.2f}",
                        "speech_rms_gap_db": f"{clone_speech_rms_db - bonafide_speech_rms_db:.2f}",
                        "bonafide_peak_db": f"{bonafide_peak_db:.2f}",
                        "clone_peak_db": f"{clone_peak_db:.2f}",
                        "peak_gap_db": f"{clone_peak_db - bonafide_peak_db:.2f}",
                        "clone_noise_source_seconds": f"{clone_noise_source_seconds:.3f}",
                        "bonafide_noise_db": f"{bonafide_noise_db:.2f}" if bonafide_noise_db is not None else "",
                        "clone_noise_db": f"{clone_noise_db:.2f}" if clone_noise_db is not None else "",
                        "noise_gap_db": (
                            f"{clone_noise_db - bonafide_noise_db:.2f}"
                            if clone_noise_db is not None and bonafide_noise_db is not None
                            else ""
                        ),
                        "nfe_step": arguments.nfe_step,
                        "seed": arguments.seed,
                    }
                    manifest_writer.writerow(manifest_row)
                    manifest_file.flush()
                    generated_pairs.append(manifest_row)

                    print(
                        f"[{split} {pair_index}/{len(pending_utterances)}] {target.utterance_id} "
                        f"(ref {reference.utterance_id}) generated in {generation_duration:.1f} s\n"
                        f"    speech {bonafide_speech_bounds.duration_seconds:.2f} s vs "
                        f"{clone_speech_bounds.duration_seconds:.2f} s ({speech_duration_gap * 1000:+.0f} ms), "
                        f"speech RMS {clone_speech_rms_db - bonafide_speech_rms_db:+.2f} dB, "
                        + (
                            f"noise {bonafide_noise_db:.1f} vs {clone_noise_db:.1f} dBFS\n"
                            if bonafide_noise_db is not None and clone_noise_db is not None
                            else "noise not measurable (silences too short)\n"
                        )
                        + f"    WER {clone_word_error_rate:.2f}, similarity clone {clone_similarity:.3f} "
                        f"vs real {bonafide_reference_similarity:.3f}\n"
                        f"    bonafide: {target_transcription!r}\n"
                        f"    clone   : {clone_transcription!r}"
                    )

        run_status = "completed"
    finally:
        run_log.append_record(
            arguments.out_dir / "runs.jsonl",
            build_run_record(
                run_id, run_status, arguments, code, compute_device, transcriber, generated_pairs, skipped_utterances,
                time.perf_counter() - run_start,
            ),
        )
        print(f"Run {run_id} ({run_status}) logged in {arguments.out_dir / 'runs.jsonl'}")


if __name__ == "__main__":
    main()
