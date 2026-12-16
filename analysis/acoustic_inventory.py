"""A4. Acoustic inventory, without the model.

Per clip (audio at 16 kHz, the model's rate; ML-ITW is distributed at 16 kHz):
  duree_s          duration of the original clip
  part_silence     share of 25 ms frames (10 ms hop) more than 35 dB below the loudest frame
  silence_debut_s, silence_fin_s   leading and trailing silence with the same rule
  rms_dbfs         RMS level of the whole clip
  bp99_hz          effective bandwidth: frequency below which 99 % of the spectral energy lies
  rsb_db           estimated SNR: 95th minus 10th percentile of the frame energy (dB);
                   no reference noise is available, so this is a dynamic-range proxy
Long-term average spectrum (STFT 512 points, power normalised to 1 per clip) per corpus and class.

Version 2 (measure_clip_v2, cache "acoustique_v2", used by corpus_acoustics.py) adds:
  crete_dbfs        peak level
  facteur_crete_db  peak minus RMS level
  duree_parole_s    from the first to the last voiced frame (same silence rule)
  part_energie_4k   share of the long-term spectral power above 4 kHz
  coupure_haute_hz  highest frequency whose long-term power is within 60 dB of the spectrum maximum
  trous_spectraux   share of the time-frequency cells of voiced frames more than 60 dB below the
                    loudest cell of their frame
A4 itself is unchanged and keeps its own cache.

Clips: every diagnostic ML-ITW clip, and for the other corpora at most --max-per-class clips per
class (ASVspoof stratified by attack). Results are cached per clip and the run resumes.
For ML-ITW, each measure alone is used as a bona fide / spoof score: an AUC far from 50 %
means real and fake clips differ on that measure (possible source bias).

Example:
  python analysis/acoustic_inventory.py --limit 50 --n-boot 50
  python analysis/acoustic_inventory.py --jobs 8
"""
from __future__ import annotations

import argparse
from multiprocessing import get_context
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

import common


ACOUSTIC_FEATURES = ["duree_s", "part_silence", "silence_debut_s", "silence_fin_s", "rms_dbfs", "bp99_hz", "rsb_db"]

FFT_SIZE = 512
WINDOW_LENGTH = 400  # 25 ms at 16 kHz
HOP_LENGTH = 160  # 10 ms at 16 kHz
SILENCE_THRESHOLD_DB = 35.0
FREQUENCY_BIN_COUNT = FFT_SIZE // 2 + 1
SPECTRUM_COLUMNS = [f"ltas_{frequency_bin}" for frequency_bin in range(FREQUENCY_BIN_COUNT)]

ACOUSTIC_FEATURES_V2 = ACOUSTIC_FEATURES + ["crete_dbfs", "facteur_crete_db", "duree_parole_s", "part_energie_4k",
                                            "coupure_haute_hz", "trous_spectraux"]
CUTOFF_RANGE_DB = 60.0
SPECTRAL_HOLE_DEPTH_DB = 60.0
HIGH_BAND_START_HZ = 4000.0



# ================================================================ measures per clip


# Measures one clip; item = (uid, path). Returns the scalar measures and the normalised long-term spectrum.
# Top-level function so that the multiprocessing pool can pickle it.
def measure_clip(item: tuple[str, str]) -> tuple[dict[str, Any], np.ndarray]:
    import librosa

    uid, path = item
    waveform, sample_rate, _ = common.read_waveform(path, common.SAMPLE_RATE)
    if len(waveform) < WINDOW_LENGTH:
        waveform = np.pad(waveform, (0, WINDOW_LENGTH - len(waveform)))

    # ---- frame energy and silence
    frames = librosa.util.frame(np.pad(waveform, (0, HOP_LENGTH)), frame_length=WINDOW_LENGTH, hop_length=HOP_LENGTH)
    frame_energy_db = 10 * np.log10(np.mean(frames ** 2, axis=0) + 1e-12)
    is_voiced = frame_energy_db >= frame_energy_db.max() - SILENCE_THRESHOLD_DB
    first_voiced_frame = np.argmax(is_voiced)
    last_voiced_frame = len(is_voiced) - 1 - np.argmax(is_voiced[::-1])

    # ---- long-term spectrum and bandwidth
    power_spectrogram = np.abs(librosa.stft(waveform, n_fft=FFT_SIZE, hop_length=HOP_LENGTH,
                                            win_length=WINDOW_LENGTH)) ** 2
    long_term_spectrum = power_spectrogram.mean(axis=1)
    total_power = long_term_spectrum.sum() + 1e-20
    cumulative_power_share = np.cumsum(long_term_spectrum) / total_power
    frequencies = np.linspace(0, sample_rate / 2, FREQUENCY_BIN_COUNT)

    measures = {
        "uid": uid,
        "duree_s": len(waveform) / sample_rate,
        "part_silence": float(1 - is_voiced.mean()),
        "silence_debut_s": first_voiced_frame * HOP_LENGTH / sample_rate,
        "silence_fin_s": (len(is_voiced) - 1 - last_voiced_frame) * HOP_LENGTH / sample_rate,
        "rms_dbfs": float(20 * np.log10(np.sqrt(np.mean(waveform ** 2)) + 1e-12)),
        "bp99_hz": float(frequencies[np.searchsorted(cumulative_power_share, 0.99)]),
        "rsb_db": float(np.percentile(frame_energy_db, 95) - np.percentile(frame_energy_db, 10)),
    }
    return measures, (long_term_spectrum / total_power).astype(np.float32)


# Version 2: the A4 measures plus peak, crest factor, speech span, high-band share, high cutoff and
# spectral holes (see the module docstring). Same item and return value as measure_clip.
def measure_clip_v2(item: tuple[str, str]) -> tuple[dict[str, Any], np.ndarray]:
    import librosa

    measures, normalised_spectrum = measure_clip(item)
    uid, path = item
    waveform, sample_rate, _ = common.read_waveform(path, common.SAMPLE_RATE)
    if len(waveform) < WINDOW_LENGTH:
        waveform = np.pad(waveform, (0, WINDOW_LENGTH - len(waveform)))

    frames = librosa.util.frame(np.pad(waveform, (0, HOP_LENGTH)), frame_length=WINDOW_LENGTH, hop_length=HOP_LENGTH)
    frame_energy_db = 10 * np.log10(np.mean(frames ** 2, axis=0) + 1e-12)
    is_voiced = frame_energy_db >= frame_energy_db.max() - SILENCE_THRESHOLD_DB
    first_voiced_frame = np.argmax(is_voiced)
    last_voiced_frame = len(is_voiced) - 1 - np.argmax(is_voiced[::-1])

    frequencies = np.linspace(0, sample_rate / 2, FREQUENCY_BIN_COUNT)
    spectrum_db = 10 * np.log10(normalised_spectrum.astype(np.float64) + 1e-20)
    within_range = np.flatnonzero(spectrum_db >= spectrum_db.max() - CUTOFF_RANGE_DB)

    power_spectrogram = np.abs(librosa.stft(waveform, n_fft=FFT_SIZE, hop_length=HOP_LENGTH,
                                            win_length=WINDOW_LENGTH)) ** 2
    voiced_columns = power_spectrogram[:, :len(is_voiced)][:, is_voiced[:power_spectrogram.shape[1]]]
    cell_db = 10 * np.log10(voiced_columns + 1e-20)
    is_hole = cell_db < cell_db.max(axis=0, keepdims=True) - SPECTRAL_HOLE_DEPTH_DB

    peak_dbfs = float(20 * np.log10(np.abs(waveform).max() + 1e-12))
    measures.update({
        "crete_dbfs": peak_dbfs,
        "facteur_crete_db": peak_dbfs - measures["rms_dbfs"],
        "duree_parole_s": (last_voiced_frame - first_voiced_frame + 1) * HOP_LENGTH / sample_rate,
        "part_energie_4k": float(normalised_spectrum[frequencies > HIGH_BAND_START_HZ].sum()),
        "coupure_haute_hz": float(frequencies[within_range.max()]),
        "trous_spectraux": float(is_hole.mean()) if is_hole.size else np.nan,
    })
    return measures, normalised_spectrum


# Every diagnostic ML-ITW clip; for the other corpora, at most max_per_class clips per class.
def select_clips(manifest: pd.DataFrame, max_per_class: int, seed: int) -> pd.DataFrame:
    selected = []
    for corpus, corpus_rows in manifest.groupby("corpus"):
        if corpus == "mlitw":
            selected.append(corpus_rows[corpus_rows.partie == "diagnostic"])
        elif corpus in ("asv19_train", "asv19_eval"):
            selected.append(common.stratified_subsample(corpus_rows, max_per_class, seed, "attack"))
        elif corpus == "itw":
            selected.append(common.stratified_subsample(corpus_rows, max_per_class, seed, "speaker"))
    return pd.concat(selected)


def save_measures_part(buffer: list[tuple[dict[str, Any], np.ndarray]], cache_folder: Path) -> None:
    scalar_measures = pd.DataFrame([measures for measures, _ in buffer])
    spectra = np.stack([spectrum for _, spectrum in buffer])
    part = pd.concat([scalar_measures, pd.DataFrame(spectra, columns=SPECTRUM_COLUMNS)], axis=1)
    common.write_parquet(part, common.next_part_path(cache_folder))


# Measures the clips not cached yet (process pool), then returns every cached measure.
def run_measures(clips: pd.DataFrame, cache_folder: Path, job_count: int, save_every: int,
                 measure_function: Any = measure_clip) -> pd.DataFrame:
    cached_measures = common.read_cached_parts(cache_folder)
    cached_uids = set() if cached_measures is None else set(cached_measures.uid)
    clips_to_measure = clips[~clips.uid.isin(cached_uids)]
    print(f"Mesures : {len(clips)} extraits, {len(clips_to_measure)} à calculer")

    if len(clips_to_measure):
        items = list(zip(clips_to_measure.uid, clips_to_measure.chemin))
        buffer: list[tuple[dict[str, Any], np.ndarray]] = []

        with get_context("spawn").Pool(job_count) as pool:
            for result in tqdm(pool.imap(measure_function, items, chunksize=16), total=len(items), desc="Acoustique"):
                buffer.append(result)
                if len(buffer) >= save_every:
                    save_measures_part(buffer, cache_folder)
                    buffer = []

        if buffer:
            save_measures_part(buffer, cache_folder)
        cached_measures = common.read_cached_parts(cache_folder)

    assert cached_measures is not None, "aucune mesure en cache"
    return cached_measures.drop_duplicates("uid")



# ================================================================ tables


# Median [Q1 ; Q3] of each measure, per corpus and class.
def quartiles_per_corpus_and_class(clip_measures: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (corpus, label), group_rows in clip_measures.groupby(["corpus", "label"]):
        row = {"corpus": corpus, "classe": common.CLASS_NAME[label], "n": len(group_rows)}
        for feature in ACOUSTIC_FEATURES:
            first_quartile, median, third_quartile = group_rows[feature].quantile([0.25, 0.5, 0.75])
            row[f"{feature}_mediane"] = median
            row[f"{feature}_q1"] = first_quartile
            row[f"{feature}_q3"] = third_quartile
        rows.append(row)
    return pd.DataFrame(rows)


# AUC of each measure alone as a "bona fide" score, over all of ML-ITW or per value of group_column.
def feature_auc_table(
    mlitw_measures: pd.DataFrame, bootstrap_draws: int, seed: int, group_column: str | None = None
) -> pd.DataFrame:
    if group_column is None:
        groups = [("tout", mlitw_measures)]
    else:
        groups = list(mlitw_measures.groupby(group_column))

    rows = []
    for group_name, group_rows in groups:
        bona_fide_count = (group_rows.label == 1).sum()
        spoof_count = (group_rows.label == 0).sum()

        for feature in ACOUSTIC_FEATURES:
            row = {
                "groupe": group_name, "mesure": feature,
                "n_vrais": int(bona_fide_count), "n_faux": int(spoof_count),
                "mediane_vrais": group_rows[group_rows.label == 1][feature].median(),
                "mediane_faux": group_rows[group_rows.label == 0][feature].median(),
                "non_fiable": bool(bona_fide_count < common.MIN_CLIPS_PER_CLASS
                                   or spoof_count < common.MIN_CLIPS_PER_CLASS),
            }

            if bona_fide_count and spoof_count and group_rows[feature].nunique() > 1:
                row["auc"] = common.compute_auc(group_rows.label, group_rows[feature])
                if bootstrap_draws:
                    def feature_auc(frame: pd.DataFrame, feature: str = feature) -> float:
                        if frame[feature].nunique() <= 1:
                            return 0.5
                        return common.compute_auc(frame.label, frame[feature])

                    row["auc_ic_bas"], row["auc_ic_haut"], _ = common.speaker_bootstrap(
                        group_rows, feature_auc, bootstrap_draws, seed)

            rows.append(row)

    return pd.DataFrame(rows)



# ================================================================ figures


def plot_long_term_spectrum(clip_spectra: pd.DataFrame, corpora: list[str], path: Path, pyplot: ModuleType) -> None:
    frequencies = np.linspace(0, common.SAMPLE_RATE / 2, FREQUENCY_BIN_COUNT)
    figure, axes = pyplot.subplots(1, len(corpora), figsize=(4 * len(corpora), 3.2), sharey=True, squeeze=False)

    for axis, corpus in zip(axes[0], corpora):
        for label in [1, 0]:
            class_rows = clip_spectra[(clip_spectra.corpus == corpus) & (clip_spectra.label == label)]
            if len(class_rows):
                mean_spectrum_db = 10 * np.log10(class_rows[SPECTRUM_COLUMNS].mean().to_numpy() + 1e-20)
                axis.plot(frequencies, mean_spectrum_db, color=common.CLASS_COLOR[label],
                          label=f"{common.CLASS_NAME[label]} (n = {len(class_rows)})")
        axis.set_title(corpus)
        axis.set_xlabel("fréquence (Hz)")
        axis.legend()

    axes[0][0].set_ylabel("puissance relative (dB)")
    figure.savefig(path)
    pyplot.close(figure)


def plot_feature_distributions(clip_measures: pd.DataFrame, corpora: list[str], path: Path, pyplot: ModuleType) -> None:
    figure, axes = pyplot.subplots(2, 4, figsize=(14, 6))
    corpus_class_pairs = [(corpus, label) for corpus in corpora for label in [1, 0]]

    for axis, feature in zip(axes.ravel(), ACOUSTIC_FEATURES):
        values_per_box = [
            clip_measures[(clip_measures.corpus == corpus) & (clip_measures.label == label)][feature].dropna()
            for corpus, label in corpus_class_pairs
        ]
        boxplot = axis.boxplot(values_per_box, showfliers=False, patch_artist=True, widths=0.6,
                               medianprops={"color": "#0b0b0b", "linewidth": 1.5})
        for box, (_, label) in zip(boxplot["boxes"], corpus_class_pairs):
            box.set_facecolor(common.CLASS_COLOR[label])
            box.set_alpha(0.5)

        tick_labels = [f"{corpus}\n{common.CLASS_NAME[label]}" for corpus, label in corpus_class_pairs]
        axis.set_xticks(range(1, len(corpus_class_pairs) + 1), tick_labels, rotation=60, fontsize=7)
        axis.set_title(feature)

    axes.ravel()[-1].axis("off")
    figure.tight_layout()
    figure.savefig(path)
    pyplot.close(figure)



# ================================================================ summary


def write_summary(
    arguments: argparse.Namespace, mlitw_measures: pd.DataFrame, overall_auc_table: pd.DataFrame
) -> None:
    table_lines = []
    for _, row in overall_auc_table.iterrows():
        auc_with_interval = common.format_with_interval(row, "auc")
        table_lines.append(f"| {row.mesure} | {row.mediane_vrais:.3g} | {row.mediane_faux:.3g} | {auc_with_interval} |")

    bona_fide_count = (mlitw_measures.label == 1).sum()
    spoof_count = (mlitw_measures.label == 0).sum()

    common.write_summary_fragment(arguments, "04_acoustique", f"""
## A4, inventaire acoustique (sans modèle)

- Hypothèses visées : H1 (canal, bande passante, niveau), H5 (silences), biais de source entre vrais et faux d'ML-ITW.
- ML-ITW diagnostic : {bona_fide_count} vrais, {spoof_count} faux. Autres corpus : au plus {arguments.max_per_class} extraits par classe.
- Silence = trame de 25 ms plus de {SILENCE_THRESHOLD_DB:.0f} dB sous la trame la plus forte. RSB estimé = P95 − P10 de
  l'énergie par trame (pas de bruit de référence, c'est une mesure de dynamique).
- ML-ITW est fourni à 16 kHz : bp99_hz ne peut pas dépasser 8 000 Hz.
- AUC d'une mesure seule comme score « vrai » (50 % = aucune différence ; IC 95 % bootstrap locuteurs, {arguments.n_boot} tirages).

| Mesure | Médiane vrais | Médiane faux | AUC % [IC 95 %] |
|---|---|---|---|
{chr(10).join(table_lines)}

- Détail par plateforme (sans IC) : `A4_acoustique/mlitw_auc_par_mesure_et_plateforme.csv` ; cases de moins de
  {common.MIN_CLIPS_PER_CLASS} extraits par classe marquées `non_fiable`.
- Figures : `A4_acoustique/spectre_moyen_long_terme.png`, `A4_acoustique/mesures_par_corpus_classe.png`.
""")



# ================================================================ main


def main() -> None:
    parser = common.add_common_arguments(argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--max-per-class", type=int, default=3000, help="hors ML-ITW, par corpus et par classe")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--save-every", type=int, default=500)
    arguments = parser.parse_args()

    common.seed_everything(arguments.seed)
    pyplot = common.setup_matplotlib()
    timer = common.Timer()
    output_directory = common.output_subdirectory(arguments, "A4_acoustique")

    # ---- measures per clip; the duration comes from the manifest (original clip)
    manifest = common.load_manifest(arguments)
    clips = select_clips(manifest, arguments.max_per_class, arguments.seed)
    measures = run_measures(clips, common.cache_directory(arguments, "acoustique"), arguments.jobs, arguments.save_every)

    clip_metadata = clips[["uid", "corpus", "label", "speaker", "language", "platform", "partie"]]
    measures_with_duration = measures.drop(columns="duree_s").merge(clips[["uid", "duree_s"]], on="uid")
    clip_measures = clip_metadata.merge(measures_with_duration, on="uid")
    common.write_parquet(clip_measures.drop(columns=SPECTRUM_COLUMNS), output_directory / "acoustique_par_extrait.parquet")

    # ---- table per corpus and class: median [Q1 ; Q3]
    common.write_csv(quartiles_per_corpus_and_class(clip_measures),
                     output_directory / "acoustique_par_corpus_classe.csv", index=False)

    # ---- ML-ITW: does each measure alone separate real from fake?
    mlitw_measures = clip_measures[clip_measures.corpus == "mlitw"]
    overall_auc_table = feature_auc_table(mlitw_measures, arguments.n_boot, arguments.seed)
    common.write_csv(overall_auc_table, output_directory / "mlitw_auc_par_mesure.csv", index=False)
    platform_auc_table = feature_auc_table(mlitw_measures, 0, arguments.seed, group_column="platform")
    common.write_csv(platform_auc_table, output_directory / "mlitw_auc_par_mesure_et_plateforme.csv", index=False)

    # ---- figures: long-term spectrum, then distributions
    corpora = sorted(clip_measures.corpus.unique())
    plot_long_term_spectrum(clip_measures, corpora, output_directory / "spectre_moyen_long_terme.png", pyplot)
    plot_feature_distributions(clip_measures, corpora, output_directory / "mesures_par_corpus_classe.png", pyplot)

    write_summary(arguments, mlitw_measures, overall_auc_table)
    print(overall_auc_table[["mesure", "mediane_vrais", "mediane_faux", "auc"]].to_string())
    print("Écrit :", output_directory, "|", timer)


if __name__ == "__main__":
    main()
