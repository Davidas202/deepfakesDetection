"""Étape 4, 4g and 4h. Speakers, videos and dose of SpoofCeleb, with linear probes (fine-tuned model).

Embeddings: extract_embeddings.py --uids-file E2_echantillons/extraction_finetune.parquet
--name E4_plongements/finetune_complet --model finetune (analysis sample, complete speakers, buckets).

4g
  Speaker probe: which of 20 speakers, from 100 bona fide clips each: ASVspoof train against the 20
    complete SpoofCeleb speakers with the most bona fide clips; 5 stratified folds, and for SpoofCeleb also
    5 folds grouped by video (the speaker must be recognised in videos the probe has not seen).
  Video probe: inside each complete speaker with at least 4 videos of at least 8 bona fide clips, which
    video (8 clips per video); 5 stratified folds; balanced accuracy against chance, averaged over speakers.
  Number of speakers: S1 probe (ASVspoof train of C1) plus the same number of SpoofCeleb bona fide clips,
    each with one mirror, spread over 20 speakers with few videos (their 2 largest), the same 20 speakers
    with as many videos as possible, 100 speakers, or one clip per speaker; tested on ML-ITW diagnostic and
    In-the-Wild (C1 subset). 5 draws per condition.
4h
  Dose: S1 plus 0.1, 0.25, 0.5, 1 or 2 % of the SpoofCeleb train (all mirrors of each segment), nested
    fractions (1 % = bucket 0, 2 % = buckets 0 and 1, smaller fractions = segments of bucket 0), 5 draws
    below 1 %.
For each condition: EER of the score averaged over the draws, with its 95 % interval (bootstrap over the
test speakers), and the lowest and highest EER of the single draws.

Example:
  python analysis/speaker_dose_probes.py --jobs 8
"""
from __future__ import annotations

import argparse
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common
from probes import bona_fide_probability, make_probe, scored_statistics


TEST_CORPORA = ["mlitw", "itw"]
SPEAKER_PROBE_SPEAKERS = 20
SPEAKER_PROBE_CLIPS = 100
VIDEO_PROBE_MIN_VIDEOS = 4
VIDEO_PROBE_CLIPS = 8
DRAW_COUNT = 5
DOSE_FRACTIONS = [0.1, 0.25, 0.5, 1.0, 2.0]
BUCKET_PERCENT = 1.0



# ================================================================ data


def load_index(arguments: argparse.Namespace) -> tuple[pd.DataFrame, Path]:
    directory = common.output_root(arguments) / "E4_plongements" / "finetune_complet" / "finetune"
    index = pd.read_parquet(directory / "index.parquet")
    return index.assign(speaker_name=index.speaker, speaker=common.corpus_speaker(index)), directory


def load_features(directory: Path, representation: str, rows: np.ndarray) -> np.ndarray:
    return np.asarray(np.load(directory / f"{representation}.npy", mmap_mode="r")[rows], dtype=np.float64)


def balanced_accuracy_probe(features: np.ndarray, targets: np.ndarray, folds: list) -> float:
    predicted = np.empty(len(targets), dtype=object)
    for train_rows, test_rows in folds:
        probe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000))
        probe.fit(features[train_rows], targets[train_rows])
        predicted[test_rows] = probe.predict(features[test_rows])
    return balanced_accuracy_score(targets, predicted)



# ================================================================ 4g, speaker and video information


# Positions of SPEAKER_PROBE_CLIPS bona fide clips for each of the speakers with the most clips.
def speaker_probe_rows(frame: pd.DataFrame, seed: int) -> np.ndarray:
    random_generator = np.random.default_rng(seed)
    counts = frame.groupby("speaker").size()
    speakers = counts[counts >= SPEAKER_PROBE_CLIPS].sort_values(ascending=False).index[:SPEAKER_PROBE_SPEAKERS]
    chosen = [random_generator.choice(frame.index[frame.speaker == speaker].to_numpy(), SPEAKER_PROBE_CLIPS, replace=False)
              for speaker in sorted(speakers)]
    return np.sort(np.concatenate(chosen)) if chosen else np.array([], dtype=int)


def speaker_information_task(task: tuple) -> list[dict[str, Any]]:
    directory, index, representation, seed = task
    bona_fide = index[index.label == 1]
    complete = bona_fide[(bona_fide.corpus == "scl_train") & bona_fide.locuteur_complet.fillna(False).astype(bool)]
    results = []
    for corpus_name, frame in (("asv19_train", bona_fide[bona_fide.corpus == "asv19_train"]), ("scl_train", complete)):
        rows = speaker_probe_rows(frame, seed)
        if not len(rows):
            continue
        chosen = index.loc[rows]
        features, targets = load_features(directory, representation, rows), chosen.speaker.to_numpy()
        stratified = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(features, targets))
        settings = [("plis aléatoires", stratified)]
        if corpus_name == "scl_train":
            by_video = StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(features, targets, chosen.video)
            settings.append(("plis groupés par vidéo", list(by_video)))
        for setting, folds in settings:
            results.append({"representation": representation, "corpus": corpus_name, "plis": setting,
                            "locuteurs": chosen.speaker.nunique(), "extraits": len(rows),
                            "exactitude_equilibree": balanced_accuracy_probe(features, targets, folds),
                            "hasard": 1 / chosen.speaker.nunique()})
    return results


def video_information_task(task: tuple) -> dict[str, Any]:
    directory, index, representation, seed = task
    random_generator = np.random.default_rng(seed)
    complete = index[(index.corpus == "scl_train") & (index.label == 1) & index.locuteur_complet.fillna(False).astype(bool)]
    accuracies, chances = [], []
    for speaker, speaker_rows in complete.groupby("speaker"):
        video_counts = speaker_rows.groupby("video").size()
        videos = video_counts[video_counts >= VIDEO_PROBE_CLIPS].index
        if len(videos) < VIDEO_PROBE_MIN_VIDEOS:
            continue
        rows = np.sort(np.concatenate([
            random_generator.choice(speaker_rows.index[speaker_rows.video == video].to_numpy(), VIDEO_PROBE_CLIPS, replace=False)
            for video in sorted(videos)]))
        targets = index.loc[rows].video.to_numpy()
        folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(rows, targets))
        accuracies.append(balanced_accuracy_probe(load_features(directory, representation, rows), targets, folds))
        chances.append(1 / len(videos))
    return {"representation": representation, "locuteurs": len(accuracies),
            "exactitude_equilibree_moyenne": float(np.mean(accuracies)) if accuracies else np.nan,
            "hasard_moyen": float(np.mean(chances)) if chances else np.nan}



# ================================================================ training sets of the transfer probes


# The bona fide segments of a training set, then each with one mirror (complete speakers: the mirror of
# the sample; buckets: one attack drawn at random).
def with_one_mirror(bona_fide: pd.DataFrame, spoof_pool: pd.DataFrame, random_generator: np.random.Generator) -> pd.DataFrame:
    candidates = spoof_pool[spoof_pool.cle_segment.isin(bona_fide.cle_segment)]
    mirrors = candidates.sample(frac=1.0, random_state=int(random_generator.integers(2**31))).drop_duplicates("cle_segment")
    return pd.concat([bona_fide, mirrors])


def complete_speakers_for_videos(complete_bona_fide: pd.DataFrame, clips_per_speaker: int) -> list[str]:
    rows = []
    for speaker, speaker_rows in complete_bona_fide.groupby("speaker"):
        video_counts = speaker_rows.groupby("video").size().sort_values(ascending=False)
        rows.append({"speaker": speaker, "videos": len(video_counts), "deux_videos": int(video_counts.head(2).sum())})
    table = pd.DataFrame(rows)
    eligible = table[table.deux_videos >= clips_per_speaker].sort_values(["videos", "speaker"], ascending=[False, True])
    return eligible.speaker.head(SPEAKER_PROBE_SPEAKERS).tolist()


# Bona fide clips of one speaker: from its two largest videos (few) or round-robin over its videos (many).
def speaker_clips(speaker_rows: pd.DataFrame, count: int, many_videos: bool, random_generator: np.random.Generator) -> pd.DataFrame:
    shuffled = speaker_rows.sample(frac=1.0, random_state=int(random_generator.integers(2**31)))
    if not many_videos:
        largest = shuffled.groupby("video").size().sort_values(ascending=False).index[:2]
        return shuffled[shuffled.video.isin(largest)].head(count)
    shuffled = shuffled.assign(rang=shuffled.groupby("video").cumcount())
    return shuffled.sort_values("rang", kind="stable").head(count).drop(columns="rang")


# Clips of the extracted buckets (0 .. bucket_count - 1); a complete speaker's clip may sit in another bucket.
def bucket_pool(index: pd.DataFrame, bucket_count: int) -> pd.DataFrame:
    return index[(index.corpus == "scl_train") & (index.seau.astype("float").fillna(np.inf) < bucket_count).to_numpy()]


def speaker_condition_sets(index: pd.DataFrame, dose: int, seed: int,
                           bucket_count: int) -> tuple[dict[str, list[pd.DataFrame]], dict[str, Any]]:
    spoofceleb = index[index.corpus == "scl_train"]
    complete = spoofceleb[spoofceleb.locuteur_complet.fillna(False).astype(bool)]
    complete_bona_fide = complete[complete.label == 1]
    pool = bucket_pool(index, bucket_count)
    pool_bona_fide = pool[pool.label == 1]

    per_speaker_20 = dose // SPEAKER_PROBE_SPEAKERS
    speakers_20 = complete_speakers_for_videos(complete_bona_fide, per_speaker_20)
    per_speaker_100 = max(1, dose // 100)
    pool_counts = pool_bona_fide.groupby("speaker").size()
    speakers_with_enough = sorted(pool_counts[pool_counts >= per_speaker_100].index)

    sets: dict[str, list[pd.DataFrame]] = {name: [] for name in ("L20 peu de vidéos", "L20 beaucoup de vidéos", "L100", "Lmax")}
    for draw in range(DRAW_COUNT):
        random_generator = np.random.default_rng(seed + draw)
        if speakers_20:
            for name, many_videos in (("L20 peu de vidéos", False), ("L20 beaucoup de vidéos", True)):
                bona_fide = pd.concat([speaker_clips(complete_bona_fide[complete_bona_fide.speaker == speaker], per_speaker_20,
                                                     many_videos, random_generator) for speaker in speakers_20])
                sets[name].append(with_one_mirror(bona_fide, complete[complete.label == 0], random_generator))
        if speakers_with_enough:
            speakers_100 = random_generator.choice(speakers_with_enough, min(100, len(speakers_with_enough)), replace=False)
            bona_fide = pd.concat([pool_bona_fide[pool_bona_fide.speaker == speaker].sample(
                per_speaker_100, random_state=int(random_generator.integers(2**31))) for speaker in sorted(speakers_100)])
            sets["L100"].append(with_one_mirror(bona_fide, pool[pool.label == 0], random_generator))
        if len(pool_bona_fide):
            one_per_speaker = (pool_bona_fide.sample(frac=1.0, random_state=int(random_generator.integers(2**31)))
                               .drop_duplicates("speaker"))
            sets["Lmax"].append(with_one_mirror(one_per_speaker.head(dose), pool[pool.label == 0], random_generator))
    sets = {name: draws for name, draws in sets.items() if draws}

    description = {"dose_vrais": dose, "vrais_par_locuteur_L20": per_speaker_20, "locuteurs_L20": len(speakers_20),
                   "vrais_par_locuteur_L100": per_speaker_100, "locuteurs_eligibles_L100": len(speakers_with_enough),
                   "locuteurs_L100": min(100, len(speakers_with_enough)),
                   "locuteurs_Lmax": int(min(dose, pool_bona_fide.speaker.nunique()))}
    return sets, description


def dose_sets(index: pd.DataFrame, seed: int, bucket_count: int) -> dict[float, list[pd.DataFrame]]:
    pool = bucket_pool(index, bucket_count)
    bucket_zero = pool[(pool.seau.astype("float") == 0).to_numpy()]
    segment_keys = np.sort(bucket_zero.cle_segment.unique())
    sets: dict[float, list[pd.DataFrame]] = {}
    for fraction in [fraction for fraction in DOSE_FRACTIONS if fraction <= bucket_count * BUCKET_PERCENT]:
        if fraction >= 2 * BUCKET_PERCENT:
            sets[fraction] = [pool[(pool.seau.astype("float") < round(fraction / BUCKET_PERCENT)).to_numpy()]]
        elif fraction >= BUCKET_PERCENT:
            sets[fraction] = [bucket_zero]
        else:
            kept_count = int(round(len(segment_keys) * fraction / BUCKET_PERCENT))
            sets[fraction] = [bucket_zero[bucket_zero.cle_segment.isin(
                np.random.default_rng(seed + draw).permutation(segment_keys)[:kept_count])] for draw in range(DRAW_COUNT)]
    return sets



# ================================================================ transfer probes


# S1 training rows plus the extra rows; returns the bona fide probability of every test clip.
# positions: {"S1": rows of ASVspoof train, <test corpus>: its rows}; labels of every row of the index.
def transfer_task(task: tuple) -> dict[str, Any]:
    directory, positions, labels, representation, condition, draw, extra_positions = task
    train_positions = np.concatenate([positions["S1"], extra_positions])
    probe = make_probe().fit(load_features(directory, representation, train_positions), labels[train_positions])
    scores = {corpus: bona_fide_probability(probe, load_features(directory, representation, positions[corpus]))
              for corpus in TEST_CORPORA}
    return {"representation": representation, "condition": condition, "tirage": draw,
            "extraits_spoofceleb": len(extra_positions), "scores": scores}


# Per representation, condition and test corpus: EER of the averaged score (with interval) and the
# lowest and highest single-draw EER.
def summarise_transfer(results: list[dict[str, Any]], index: pd.DataFrame, bootstrap_draws: int, seed: int) -> pd.DataFrame:
    rows = []
    keys = list(dict.fromkeys((result["representation"], result["condition"]) for result in results))
    for representation, condition in keys:
        draws = [result for result in results if result["representation"] == representation and result["condition"] == condition]
        for corpus in TEST_CORPORA:
            test_frame = index[index.corpus == corpus]
            single_eers = [common.compute_eer(test_frame.label, draw["scores"][corpus]) for draw in draws]
            averaged = np.mean([draw["scores"][corpus] for draw in draws], axis=0)
            statistics = scored_statistics(test_frame, averaged, bootstrap_draws, seed)
            rows.append({"representation": representation, "condition": condition, "test": corpus,
                         "tirages": len(draws), "extraits_spoofceleb": draws[0]["extraits_spoofceleb"],
                         "eer_tirage_min": min(single_eers), "eer_tirage_max": max(single_eers), **statistics})
    return pd.DataFrame(rows)



# ================================================================ figure and summary


def plot_dose_curve(dose_table: pd.DataFrame, path: Path, pyplot: ModuleType) -> None:
    representations = list(dict.fromkeys(dose_table.representation))
    figure, axes = pyplot.subplots(1, len(TEST_CORPORA), figsize=(5 * len(TEST_CORPORA), 3.4), squeeze=False)
    for axis, corpus in zip(axes[0], TEST_CORPORA):
        for position, representation in enumerate(representations):
            rows = dose_table[(dose_table.representation == representation) & (dose_table.test == corpus)]
            curve = rows[rows.fraction > 0].sort_values("fraction")
            color = common.CATEGORICAL_COLORS[position]
            axis.plot(curve.fraction, 100 * curve.eer, marker="o", markersize=4, color=color, label=representation)
            axis.fill_between(curve.fraction, 100 * curve.eer_ic_bas, 100 * curve.eer_ic_haut, color=color, alpha=0.15, linewidth=0)
            reference = rows[rows.fraction == 0]
            if len(reference):
                axis.axhline(100 * reference.eer.iloc[0], color=color, linestyle=":", linewidth=1)
        axis.set_xscale("log")
        axis.set_xticks(DOSE_FRACTIONS, [f"{fraction:g}" for fraction in DOSE_FRACTIONS])
        axis.set_xlabel("% du train de SpoofCeleb ajouté à S1")
        axis.set_ylabel("EER % (IC 95 %)")
        axis.set_title(f"4h, {common.CORPUS_NAME[corpus]} (pointillé : S1 seule)")
        axis.legend(fontsize=7)
    figure.savefig(path)
    pyplot.close(figure)


def transfer_lines(table: pd.DataFrame, condition_column: str, conditions: list) -> list[str]:
    lines = ["| Repr. | Condition | Extraits SpoofCeleb | " + " | ".join(
        f"EER {common.CORPUS_NAME[corpus]} % [IC] (tirages min–max)" for corpus in TEST_CORPORA) + " |",
             "|---|---|---|" + "---|" * len(TEST_CORPORA)]
    for representation in dict.fromkeys(table.representation):
        for condition in conditions:
            rows = table[(table.representation == representation) & (table[condition_column] == condition)].set_index("test")
            if rows.empty:
                continue
            cells = [f"{common.format_with_interval(rows.loc[corpus], 'eer')} ({100 * rows.loc[corpus].eer_tirage_min:.1f}–"
                     f"{100 * rows.loc[corpus].eer_tirage_max:.1f})" for corpus in TEST_CORPORA]
            lines.append(f"| {representation} | {condition} | {rows.extraits_spoofceleb.iloc[0]} | " + " | ".join(cells) + " |")
    return lines


def write_summary(arguments: argparse.Namespace, speaker_table: pd.DataFrame, video_table: pd.DataFrame,
                  speaker_transfer: pd.DataFrame, description: dict[str, Any], dose_table: pd.DataFrame) -> None:
    speaker_lines = ["| Repr. | Corpus | Plis | Locuteurs | Exactitude équilibrée % | Hasard % |", "|---|---|---|---|---|---|"]
    speaker_lines += [f"| {row.representation} | {common.CORPUS_NAME[row.corpus]} | {row.plis} | {row.locuteurs} | "
                      f"{100 * row.exactitude_equilibree:.1f} | {100 * row.hasard:.1f} |" for row in speaker_table.itertuples()]
    video_lines = ["| Repr. | Locuteurs | Exactitude équilibrée moyenne % | Hasard moyen % |", "|---|---|---|---|"]
    video_lines += [f"| {row.representation} | {row.locuteurs} | {common.format_percent(row.exactitude_equilibree_moyenne, 1)} | "
                    f"{common.format_percent(row.hasard_moyen, 1)} |" for row in video_table.itertuples()]

    share_lines = ["| Repr. | Test | " + " | ".join(f"{fraction:g} %" for fraction in DOSE_FRACTIONS) + " |",
                   "|---|---|" + "---|" * len(DOSE_FRACTIONS)]
    for representation in dict.fromkeys(dose_table.representation):
        for corpus in TEST_CORPORA:
            rows = dose_table[(dose_table.representation == representation) & (dose_table.test == corpus)].set_index("fraction")
            largest_gain = rows.loc[0, "eer"] - rows.loc[rows.index.max(), "eer"]
            cells = [f"{100 * (rows.loc[0, 'eer'] - rows.loc[fraction, 'eer']) / largest_gain:.0f}"
                     if largest_gain and fraction in rows.index else "—" for fraction in DOSE_FRACTIONS]
            share_lines.append(f"| {representation} | {common.CORPUS_NAME[corpus]} | " + " | ".join(cells) + " |")

    common.write_summary_fragment(arguments, "45_locuteurs_dose", f"""
## Étape 4, 4g et 4h : locuteurs, vidéos et dose de SpoofCeleb (sondes, modèle finetune)

### 4g, information de locuteur et de vidéo

Sonde de locuteur : {SPEAKER_PROBE_SPEAKERS} locuteurs, {SPEAKER_PROBE_CLIPS} vrais chacun (ASVspoof train ; locuteurs complets de SpoofCeleb
ayant le plus de vrais), régression logistique, 5 plis.

{chr(10).join(speaker_lines)}

Sonde de vidéo, à l'intérieur de chaque locuteur complet ayant au moins {VIDEO_PROBE_MIN_VIDEOS} vidéos de {VIDEO_PROBE_CLIPS} vrais ou plus
({VIDEO_PROBE_CLIPS} vrais par vidéo, 5 plis), moyenne sur les locuteurs :

{chr(10).join(video_lines)}

### 4g, nombre de locuteurs et de vidéos

S1 (ASVspoof train de C1) plus {description['dose_vrais']} vrais de SpoofCeleb, chacun avec un miroir tiré au hasard. L20 :
{description['locuteurs_L20']} locuteurs complets (ceux qui ont le plus de vidéos parmi ceux qui ont au moins {description['vrais_par_locuteur_L20']} vrais dans leurs
2 plus grandes vidéos), {description['vrais_par_locuteur_L20']} vrais chacun, pris dans ces 2 vidéos (« peu ») ou à tour de rôle dans toutes (« beaucoup »).
L100 : {description['locuteurs_L100']} locuteurs des seaux ({description['vrais_par_locuteur_L100']} vrais chacun, tirés parmi {description['locuteurs_eligibles_L100']} locuteurs éligibles).
Lmax : un vrai par locuteur ({description['locuteurs_Lmax']} locuteurs).
{DRAW_COUNT} tirages ; EER du score moyen des tirages [IC 95 %, bootstrap locuteurs] et EER min–max des tirages seuls.

{chr(10).join(transfer_lines(speaker_transfer, "condition", ["S1 seule", "L20 peu de vidéos", "L20 beaucoup de vidéos", "L100", "Lmax"]))}

### 4h, courbe de dose

S1 plus une fraction du train de SpoofCeleb (chaque segment avec ses 10 miroirs), fractions emboîtées ; {DRAW_COUNT} tirages
sous 1 %. Figure : `E4_locuteurs_dose/4h_courbe_dose.png`.

{chr(10).join(transfer_lines(dose_table.assign(fraction_nom=dose_table.fraction.map(lambda fraction: "S1 seule" if fraction == 0 else f"{fraction:g} %")), "fraction_nom", ["S1 seule"] + [f"{fraction:g} %" for fraction in DOSE_FRACTIONS]))}

Part du gain de {max(DOSE_FRACTIONS):g} % atteinte (gain = EER de S1 seule − EER de la fraction ; score moyen des tirages), en % :

{chr(10).join(share_lines)}
""")



# ================================================================ main


def main() -> None:
    parser = common.add_common_arguments(argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--reps", default=",".join(common.REPRESENTATIONS), help="sondes de locuteur et de vidéo")
    parser.add_argument("--key-reps", default=",".join(common.KEY_REPRESENTATIONS), help="sondes de transfert")
    parser.add_argument("--dose", type=int, default=400, help="vrais de SpoofCeleb ajoutés (nombre de locuteurs)")
    parser.add_argument("--buckets", type=int, default=2, help="seaux extraits de SpoofCeleb (0 .. N-1)")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--jobs", type=int, default=8)
    arguments = parser.parse_args()

    common.seed_everything(arguments.seed)
    timer = common.Timer()
    output_directory = common.output_subdirectory(arguments, "E4_locuteurs_dose")
    index, directory = load_index(arguments)
    available = [rep for rep in arguments.reps.split(",") if (directory / f"{rep}.npy").exists()]
    key_reps = [rep for rep in arguments.key_reps.split(",") if rep in available]

    # ---- speaker and video information
    information_tasks = [(directory, index, rep, arguments.seed) for rep in available]
    speaker_table = pd.DataFrame([row for rows in common.parallel_map(speaker_information_task, information_tasks, arguments.jobs)
                                  for row in rows])
    video_table = pd.DataFrame(common.parallel_map(video_information_task, information_tasks, arguments.jobs))
    common.write_csv(speaker_table, output_directory / "4g_sonde_locuteur.csv", index=False)
    common.write_csv(video_table, output_directory / "4g_sonde_video.csv", index=False)
    print(f"4g, sondes de locuteur et de vidéo faites | {timer}")

    # ---- transfer probes: speakers (4g) and dose (4h)
    position_of_uid = pd.Series(np.arange(len(index)), index=index.uid)
    speaker_sets, description = speaker_condition_sets(index, arguments.dose, arguments.seed, arguments.buckets)
    positions = {"S1": np.flatnonzero((index.corpus == "asv19_train").to_numpy())}
    positions.update({corpus: np.flatnonzero((index.corpus == corpus).to_numpy()) for corpus in TEST_CORPORA})
    labels = index.label.to_numpy()
    tasks = []
    for rep in key_reps:
        tasks.append((directory, positions, labels, rep, "S1 seule", 0, np.array([], dtype=int)))
        for condition, draws in speaker_sets.items():
            tasks += [(directory, positions, labels, rep, condition, draw, position_of_uid[rows.uid].to_numpy())
                      for draw, rows in enumerate(draws)]
        for fraction, draws in dose_sets(index, arguments.seed, arguments.buckets).items():
            tasks += [(directory, positions, labels, rep, f"dose {fraction:g}", draw, position_of_uid[rows.uid].to_numpy())
                      for draw, rows in enumerate(draws)]
    results = common.parallel_map(transfer_task, tasks, arguments.jobs)
    print(f"Sondes de transfert faites ({len(tasks)}) | {timer}")

    summary = summarise_transfer(results, index, arguments.n_boot, arguments.seed)
    speaker_transfer = summary[~summary.condition.str.startswith("dose")]
    dose_table = summary[summary.condition.str.startswith("dose") | (summary.condition == "S1 seule")].copy()
    dose_table["fraction"] = dose_table.condition.map(lambda condition: 0.0 if condition == "S1 seule" else float(condition.split()[1]))
    common.write_csv(speaker_transfer, output_directory / "4g_transfert_locuteurs.csv", index=False)
    common.write_csv(dose_table, output_directory / "4h_dose.csv", index=False)
    common.save_json(description, output_directory / "4g_description.json")

    plot_dose_curve(dose_table, output_directory / "4h_courbe_dose.png", common.setup_matplotlib())
    write_summary(arguments, speaker_table, video_table, speaker_transfer, description, dose_table)
    print("Écrit :", output_directory, "|", timer)


if __name__ == "__main__":
    main()
