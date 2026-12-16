# Mirror pairs ASVspoof 2019 LA: state and open problems (2026-10-25)

## Goal
For each bonafide utterance (train/dev/eval), an F5-TTS clone saying the same text
in the same speaker's voice. Bonafide and clone must differ only by the synthesis:
no cue from silences, junctions, loudness or background noise.

## Current pipeline (`scripts/build_mirror_pairs.py`)
1. Text: Whisper (mlx, large-v3-turbo) transcription of the bonafide.
2. Reference voice: longest *other* bonafide utterance of the same speaker, same split.
3. Bonafide speech bounds with silero-vad (first speech start, last speech end, speech_pad_ms=0).
4. F5TTS_v1_Base clone, `fix_duration` = processed reference duration + bonafide speech duration
   (fix_duration is the TOTAL ref + generated length). Resampled 24 -> 16 kHz (soxr VHQ).
   If clone speech is off by > 100 ms, one retry with corrected fix_duration.
5. Clone speech RMS matched to bonafide speech RMS.
6. Bonafide background noise (leading + trailing silences, 100 ms away from speech), looped,
   added under the whole clone.
7. Both files trimmed to speech with the same padding (30 ms) and fades (10 ms), no grafting
   (avoids junctions). Written as 16 kHz mono PCM16 FLAC.
8. Gaps (clone - bonafide) measured on written files and stored in `outputs/mirror_pairs/manifest.csv`.
   `scripts/summarize_mirror_pairs.py [--per-pair] [--split X]` prints per-pair gaps and mean/mean|gap|/std/max.

## Measurements
- Bonafide noise in silences (300 train files): median -55 dBFS (p10 -61, p90 -47), speech -16.5 dBFS, SNR ~38 dB.
- Raw F5-TTS silences: -80 dBFS to digital zero -> strongest non-voice cue, hence step 6.
- Test on 2 pairs (gap = clone - bonafide):

| pair | speech duration | speech RMS | noise floor (p10 of 20 ms frames) | text match |
|---|---|---|---|---|
| LA_T_1138215 | -224 ms | -1.66 dB | +1.7 dB | yes |
| LA_T_1271820 | -832 ms | +0.06 dB | +12.0 dB | yes |

## Open problem 1: F5-TTS does not slow its speech down
Probe on LA_T_1271820 (bonafide speech 3.30 s):

| clone duration asked | clone speech obtained | leading silence added |
|---|---|---|
| 2.50 s | 1.99 s | 0.50 s |
| 3.33 s | 2.30 s | 1.00 s |
| 4.00 s | 2.79 s | 1.20 s |
| 4.50 s | 2.59 s | 1.90 s |

Extra time mostly becomes a pause before the speech; speech plateaus around 2.3-2.8 s.
Tried without effect: VAD-trimming the reference (it had 2.27 s leading silence; F5's own
preprocessing only cut 5.80 -> 5.03 s), removing the final period from ref_text.
So the 100 ms retry cannot work.

Options considered:
1. (Recommended) Drop fix_duration, accept F5's natural rate, trim silences; measure the rate gap
   over ~100 pairs to see if it is systematic.
2. Several seeds per utterance, keep the closest duration (symmetric, 3-5x slower).
3. Time-stretch the clone: rejected, adds clone-only artifacts.

## Open problem 2: noise floor gap (+12 dB on LA_T_1271820)
Unverified hypotheses: (a) clone speech compressed -> fewer inter-word gaps -> the p10-frame
floor metric is higher; (b) the sampled bonafide "noise" contains a breath or word tail.
Should be re-checked once the duration issue is settled.

## Files
- `scripts/build_mirror_pairs.py`, `scripts/summarize_mirror_pairs.py`
- `outputs/mirror_pairs/<split>/<id>_bonafide.flac`, `<id>_clone.flac`, `manifest.csv`
- Command: `uv run python scripts/build_mirror_pairs.py --splits train --limit 2`
  (delete `outputs/mirror_pairs` to regenerate the same pairs; done pairs are skipped)
