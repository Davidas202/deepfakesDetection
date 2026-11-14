"""A1. One manifest (parquet) for every corpus, plus the speaker split of ML-ITW.

Columns: uid, chemin, corpus, label (1 = bona fide, 0 = spoof), label_txt, speaker, language,
platform, attack, duree_s, partie.
  corpus  asv19_train, asv19_dev, asv19_eval, itw, mlitw
  partie  ML-ITW only: diagnostic (60 % of speakers) or finale (40 %); empty elsewhere.

ML-ITW audio stays in the Hugging Face cache: chemin = "hf:nccm2p2/ML-ITW:eval:<index>".

The split is stratified by each speaker's majority language (fixed seed) and saved in
<out>/decoupage_mlitw_locuteurs.csv. Once written it is reused as is; --resplit rebuilds it.

Example:
  python analysis/build_manifest.py
  python analysis/build_manifest.py --itw-root data/release_in_the_wild
  python analysis/build_manifest.py --limit 50
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile
from tqdm import tqdm

import common


ASVSPOOF_PROTOCOL_FILES = {
    "train": "ASVspoof2019.LA.cm.train.trn.txt",
    "dev": "ASVspoof2019.LA.cm.dev.trl.txt",
    "eval": "ASVspoof2019.LA.cm.eval.trl.txt",
}

MANIFEST_COLUMNS = ["uid", "chemin", "corpus", "label", "label_txt", "speaker", "language", "platform",
                    "attack", "duree_s", "sr_natif", "fichier", "partie"]



# ================================================================ rows of each corpus


# Assigns each ML-ITW speaker to "diagnostic" (diagnostic_fraction of speakers) or "finale",
# stratified by the speaker's majority language.
def make_speaker_split(mlitw_rows: pd.DataFrame, seed: int, diagnostic_fraction: float) -> pd.DataFrame:
    speakers = mlitw_rows.groupby("speaker").agg(
        langue_majoritaire=("language", lambda languages: languages.value_counts().index[0]),
        n_extraits=("label", "size"),
        n_vrais=("label", "sum"),
    )
    speakers["n_faux"] = speakers.n_extraits - speakers.n_vrais

    random_generator = np.random.default_rng(seed)
    speakers["partie"] = "finale"
    for _, language_speakers in speakers.groupby("langue_majoritaire"):
        shuffled_names = random_generator.permutation(np.sort(language_speakers.index.to_numpy()))
        diagnostic_count = int(round(diagnostic_fraction * len(shuffled_names)))
        speakers.loc[shuffled_names[:diagnostic_count], "partie"] = "diagnostic"

    return speakers.reset_index()


def mlitw_manifest_rows(cache_directory: Path) -> pd.DataFrame:
    dataset = common.mlitw_dataset()
    metadata = dataset.select_columns(["speaker", "language", "platform", "label"]).to_pandas()
    metadata["label_txt"] = metadata.label
    metadata["label"] = (metadata.label == "bona-fide").astype(int)
    metadata["index"] = np.arange(len(metadata))

    durations_cache = cache_directory / "durees_mlitw.parquet"
    if durations_cache.exists():
        durations = pd.read_parquet(durations_cache)
    else:
        duration_rows = []
        for clip_index in tqdm(range(len(dataset)), desc="Durées ML-ITW"):
            audio_entry = dataset[clip_index]["file"]
            if audio_entry.get("bytes"):
                audio_info = soundfile.info(io.BytesIO(audio_entry["bytes"]))
            else:
                audio_info = soundfile.info(audio_entry["path"])
            duration_rows.append((clip_index, audio_info.frames / audio_info.samplerate,
                                  audio_info.samplerate, audio_entry.get("path")))
        durations = pd.DataFrame(duration_rows, columns=["index", "duree_s", "sr_natif", "fichier"])
        common.write_parquet(durations, durations_cache)

    metadata = metadata.merge(durations, on="index")
    metadata["uid"] = "mlitw/" + metadata["index"].astype(str)
    metadata["chemin"] = common.MLITW_PATH_PREFIX + metadata["index"].astype(str)
    metadata["corpus"] = "mlitw"
    metadata["attack"] = None
    return metadata.drop(columns="index")


def asvspoof_manifest_rows(asvspoof_root: str | Path, subset: str, cache_directory: Path) -> pd.DataFrame:
    protocol_path = Path(asvspoof_root) / "ASVspoof2019_LA_cm_protocols" / ASVSPOOF_PROTOCOL_FILES[subset]
    protocol_rows = []
    with open(protocol_path) as protocol_file:
        for line in protocol_file:
            speaker, utterance, _, attack, key = line.split()
            protocol_rows.append((speaker, utterance, attack, key))

    clips = pd.DataFrame(protocol_rows, columns=["speaker", "utt", "attack", "label_txt"])
    clips["attack"] = clips.attack.replace("-", "bonafide")
    clips["label"] = (clips.label_txt == "bonafide").astype(int)
    clips["chemin"] = [str(Path(asvspoof_root) / f"ASVspoof2019_LA_{subset}" / "flac" / f"{utterance}.flac")
                       for utterance in clips.utt]

    durations_cache = cache_directory / f"durees_asv19_{subset}.parquet"
    if durations_cache.exists():
        durations = pd.read_parquet(durations_cache)
    else:
        audio_infos = [soundfile.info(path) for path in tqdm(clips.chemin, desc=f"Durées ASVspoof {subset}")]
        durations = pd.DataFrame({
            "utt": clips.utt,
            "duree_s": [info.frames / info.samplerate for info in audio_infos],
            "sr_natif": [info.samplerate for info in audio_infos],
        })
        common.write_parquet(durations, durations_cache)

    clips = clips.merge(durations, on="utt")
    clips["uid"] = f"asv19_{subset}/" + clips.utt
    clips["corpus"] = f"asv19_{subset}"
    clips["language"] = "english"
    clips["platform"] = None
    clips["fichier"] = clips.utt + ".flac"
    return clips.drop(columns="utt")


def in_the_wild_manifest_rows(in_the_wild_root: str | Path, cache_directory: Path) -> pd.DataFrame:
    metadata = pd.read_csv(Path(in_the_wild_root) / "meta.csv")
    metadata["chemin"] = [str(Path(in_the_wild_root) / file_name) for file_name in metadata.file]
    metadata["label_txt"] = metadata.label
    metadata["label"] = (metadata.label == "bona-fide").astype(int)

    durations_cache = cache_directory / "durees_itw.parquet"
    if durations_cache.exists():
        durations = pd.read_parquet(durations_cache)
    else:
        audio_infos = [soundfile.info(path) for path in tqdm(metadata.chemin, desc="Durées ITW")]
        durations = pd.DataFrame({
            "file": metadata.file,
            "duree_s": [info.frames / info.samplerate for info in audio_infos],
            "sr_natif": [info.samplerate for info in audio_infos],
        })
        common.write_parquet(durations, durations_cache)

    metadata = metadata.merge(durations, on="file")
    metadata["uid"] = "itw/" + metadata.file
    metadata["corpus"] = "itw"
    metadata["language"] = "english"
    metadata["platform"] = None
    metadata["attack"] = None
    return metadata.rename(columns={"file": "fichier"})



# ================================================================ speaker split


# Speaker split of ML-ITW, computed on the full corpus, then frozen: reused unless --resplit.
def load_or_make_speaker_split(arguments: argparse.Namespace, mlitw_rows: pd.DataFrame) -> pd.DataFrame:
    split_path = common.speaker_split_path(arguments)

    if split_path.exists() and not arguments.resplit:
        speaker_split = pd.read_csv(split_path)
        missing_speakers = set(mlitw_rows.speaker) - set(speaker_split.speaker)
        if missing_speakers:
            raise SystemExit(f"Découpage existant incomplet ({len(missing_speakers)} locuteurs absents). --resplit ?")
        print("Découpage existant réutilisé :", split_path)
        return speaker_split

    speaker_split = make_speaker_split(mlitw_rows, arguments.seed, arguments.diag_frac)
    common.write_csv(speaker_split, split_path, index=False)
    common.save_json({"graine": arguments.seed, "part_diagnostic": arguments.diag_frac,
                      "strate": "langue majoritaire du locuteur"}, split_path.with_suffix(".json"))
    print("Découpage écrit :", split_path)
    return speaker_split



# ================================================================ report


def write_report(
    arguments: argparse.Namespace,
    manifest: pd.DataFrame,
    mlitw_rows: pd.DataFrame,
    speaker_split: pd.DataFrame,
    timer: common.Timer,
) -> None:
    clip_counts = manifest.groupby(["corpus", "partie", "label"], dropna=False).size().unstack(fill_value=0)
    clip_counts.columns = ["faux" if label == 0 else "vrais" for label in clip_counts.columns]
    common.write_csv(clip_counts, common.output_root(arguments) / "manifeste_effectifs.csv")

    mlitw_with_split = mlitw_rows.merge(speaker_split[["speaker", "partie"]], on="speaker")
    speakers_per_part = speaker_split.groupby("partie").size()
    clips_per_part = mlitw_with_split.groupby(["partie", "label"]).size().unstack()
    print(clip_counts.to_string())
    print(f"Locuteurs ML-ITW : {speakers_per_part.to_dict()} | {timer}")

    table_lines = [
        f"| {part} | {speakers_per_part[part]} | {clips_per_part.loc[part, 1]} | {clips_per_part.loc[part, 0]} |"
        for part in ["diagnostic", "finale"]
    ]
    in_the_wild_note = "" if arguments.itw_root else " ITW absent."
    common.write_summary_fragment(arguments, "01_manifeste", f"""
## A1, manifeste et découpage d'ML-ITW

- Hypothèse visée : aucune (préparation).
- Découpage par locuteur, graine {arguments.seed}, strate = langue majoritaire du locuteur, {int(100 * arguments.diag_frac)} % diagnostic.
  Fichier `decoupage_mlitw_locuteurs.csv`. Toutes les analyses suivantes n'utilisent que la partie diagnostic.

| Partie | Locuteurs | Vrais | Faux |
|---|---|---|---|
{chr(10).join(table_lines)}

- Corpus du manifeste : {", ".join(sorted(manifest.corpus.unique()))}.{in_the_wild_note}
- ML-ITW est fourni à 16 kHz (WAV) : la bande passante d'origine des plateformes n'est pas observable.
""")



# ================================================================ main


def main() -> None:
    parser = common.add_common_arguments(argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--asv-root", default=str(common.DEFAULT_ASVSPOOF_ROOT))
    parser.add_argument("--asv-subsets", default="train,dev,eval")
    parser.add_argument("--itw-root", default=None, help="In-the-Wild (dossier avec meta.csv), optionnel")
    parser.add_argument("--diag-frac", type=float, default=0.6)
    parser.add_argument("--resplit", action="store_true", help="refaire le découpage (écrase l'ancien)")
    arguments = parser.parse_args()

    common.seed_everything(arguments.seed)
    cache_directory = common.cache_directory(arguments)
    timer = common.Timer()

    # ---- rows of each corpus
    mlitw_rows = mlitw_manifest_rows(cache_directory)
    other_corpora_rows = [asvspoof_manifest_rows(arguments.asv_root, subset, cache_directory)
                          for subset in arguments.asv_subsets.split(",")]
    if arguments.itw_root:
        other_corpora_rows.append(in_the_wild_manifest_rows(arguments.itw_root, cache_directory))
    else:
        print("ITW absent (--itw-root non fourni) : corpus ignoré.")

    # ---- speaker split of ML-ITW
    speaker_split = load_or_make_speaker_split(arguments, mlitw_rows)
    mlitw_rows_with_part = mlitw_rows.merge(speaker_split[["speaker", "partie"]], on="speaker", how="left")

    # ---- manifest
    manifest = pd.concat([mlitw_rows_with_part] + other_corpora_rows, ignore_index=True)
    manifest = manifest[MANIFEST_COLUMNS]
    assert manifest.uid.is_unique

    if arguments.limit:
        # in a trial, keep only diagnostic ML-ITW clips, as every analysis does
        manifest = manifest[(manifest.corpus != "mlitw") | (manifest.partie == "diagnostic")]
        manifest = pd.concat([
            group_rows.sample(min(arguments.limit, len(group_rows)), random_state=arguments.seed)
            for _, group_rows in manifest.groupby(["corpus", "label"])
        ])

    manifest = manifest.sort_values("uid").reset_index(drop=True)
    common.write_parquet(manifest, common.manifest_path(arguments))

    write_report(arguments, manifest, mlitw_rows, speaker_split, timer)


if __name__ == "__main__":
    main()
