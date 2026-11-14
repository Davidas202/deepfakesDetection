"""A2. Model score per clip, written into the manifest (column score).

Scored: ASVspoof 2019 LA eval, ITW (if in the manifest) and the diagnostic part of ML-ITW.
The final part of ML-ITW is never scored here.
Preprocessing and score convention of scripts/eval_eer.py (out[:, 1], higher = bona fide).

Scores are cached per clip in <out>/cache/scores_<weights>/part_*.parquet; an interrupted run
resumes where it stopped. --asv-max-per-class scores a stratified subset (by attack) of
ASVspoof eval instead of all 71 237 clips.

Example:
  python analysis/score.py --limit 50
  python analysis/score.py --asv-max-per-class 7355
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

import common



# Clips the analyses use: the requested corpora, ML-ITW restricted to its diagnostic part,
# ASVspoof eval optionally subsampled per class (stratified by attack).
def select_clips_to_score(manifest: pd.DataFrame, arguments: argparse.Namespace) -> pd.DataFrame:
    wanted_clips = manifest[manifest.corpus.isin(arguments.corpora.split(","))]
    wanted_clips = wanted_clips[(wanted_clips.corpus != "mlitw") | (wanted_clips.partie == "diagnostic")]

    if arguments.asv_max_per_class:
        asvspoof_clips = wanted_clips[wanted_clips.corpus == "asv19_eval"]
        asvspoof_clips = common.stratified_subsample(asvspoof_clips, arguments.asv_max_per_class,
                                                     arguments.seed, "attack")
        wanted_clips = pd.concat([wanted_clips[wanted_clips.corpus != "asv19_eval"], asvspoof_clips])

    return wanted_clips


# Scores the clips with the model and appends them to the cache folder, one part every save_every clips.
def score_into_cache(clips_to_score: pd.DataFrame, cache_folder: Path, arguments: argparse.Namespace) -> None:
    model, device = common.load_model(arguments)
    print("Appareil :", device)
    loader = common.make_audio_loader(clips_to_score.chemin.tolist(), arguments.batch, arguments.workers)

    buffered_scores: list[pd.DataFrame] = []
    with torch.no_grad():
        for waveforms, row_positions in tqdm(loader, desc="Scores"):
            batch_scores = model(waveforms.to(device))[:, 1].float().cpu().numpy().ravel()
            batch_uids = clips_to_score.uid.iloc[row_positions.numpy()].to_numpy()
            buffered_scores.append(pd.DataFrame({"uid": batch_uids, "score": batch_scores}))

            if sum(len(scores) for scores in buffered_scores) >= arguments.save_every:
                common.write_parquet(pd.concat(buffered_scores), common.next_part_path(cache_folder))
                buffered_scores = []

    if buffered_scores:
        common.write_parquet(pd.concat(buffered_scores), common.next_part_path(cache_folder))


def main() -> None:
    parser = common.add_common_arguments(argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter), with_model_options=True)
    parser.add_argument("--corpora", default="asv19_eval,itw,mlitw")
    parser.add_argument("--asv-max-per-class", type=int, default=None,
                        help="sous-échantillon d'ASVspoof eval par classe, stratifié par attaque")
    parser.add_argument("--save-every", type=int, default=400, help="extraits entre deux sauvegardes")
    arguments = parser.parse_args()

    common.seed_everything(arguments.seed)
    timer = common.Timer()

    manifest = common.load_manifest(arguments)
    wanted_clips = select_clips_to_score(manifest, arguments)

    cache_folder = common.cache_directory(arguments, f"scores_{Path(arguments.weights).stem}")
    cached_scores = common.read_cached_parts(cache_folder)
    cached_uids = set() if cached_scores is None else set(cached_scores.uid)
    clips_to_score = wanted_clips[~wanted_clips.uid.isin(cached_uids)]
    print(f"À scorer : {len(wanted_clips)} | déjà en cache : {len(wanted_clips) - len(clips_to_score)} "
          f"| restants : {len(clips_to_score)}")

    if len(clips_to_score):
        score_into_cache(clips_to_score, cache_folder, arguments)
        cached_scores = common.read_cached_parts(cache_folder)

    # ---- write the scores into the manifest
    assert cached_scores is not None, "aucun score en cache"
    score_per_uid = cached_scores.drop_duplicates("uid").set_index("uid").score
    manifest["score"] = manifest.uid.map(score_per_uid)
    manifest["score_utilise"] = manifest.uid.isin(wanted_clips.uid)  # what the analyses below use
    common.write_parquet(manifest, common.manifest_path(arguments))

    used_clip_counts = (manifest[manifest.score_utilise]
                        .groupby(["corpus", "label"]).size().unstack(fill_value=0))
    print(used_clip_counts.to_string())
    print("Manifeste mis à jour :", common.manifest_path(arguments), "|", timer)


if __name__ == "__main__":
    main()
