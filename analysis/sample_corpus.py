"""Étape 2. Samples of the corpus comparison (fixed seed), written to <out>/E2_echantillons/.

  analyse.parquet       the four corpora, about 3 000 bona fide and 3 000 spoofed clips each:
                        ASVspoof train, In-the-Wild and ML-ITW diagnostic = the C1 subset, unchanged
                        (its embeddings are cached); SpoofCeleb train = 3 000 bona fide clips drawn
                        from the extracted buckets so as to cover as many speakers as possible, and
                        3 000 of their mirrors (300 per attack), so both classes share speakers and texts.
  intervention.parquet  1 000 + 1 000 clips per corpus for the interventions of step 5: ASVspoof eval
                        (C1 subset, by attack), In-the-Wild (by speaker), ML-ITW (by language),
                        SpoofCeleb (the sample above, by attack).
  complets.parquet      every bona fide clip of the complete SpoofCeleb speakers, each with one mirror
                        drawn at random (4g: speakers and videos).
  dose.parquet          every SpoofCeleb clip of the extracted buckets (4h: dose curve).
Without SpoofCeleb rows in the manifest (on the Mac, before add_spoofceleb.py), only the other corpora
are sampled: the same clips as on Colab, since the draw depends only on the C1 subset and the seed.

Example:
  python analysis/sample_corpus.py --out outputs/analyse_corpus --c1-index outputs/analyse_corpus/C1_index.parquet
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import common


SAMPLE_COLUMNS = ["uid", "corpus", "label", "speaker", "language", "platform", "attack", "duree_s", "partie",
                  "video", "cle_segment", "seau", "locuteur_complet", "famille"]
TRAIN_ATTACKS = [f"A{number:02d}" for number in range(1, 11)]
INTERVENTION_STRATA = {"asv19_eval": "attack", "itw": "speaker", "mlitw": "language", "scl_train": "attack"}



# ================================================================ SpoofCeleb draws


# Bona fide clips spread over as many speakers as possible: round-robin over the speakers (random
# order), one random segment per speaker and round, until count clips.
def spread_over_speakers(bona_fide_rows: pd.DataFrame, count: int, seed: int) -> pd.DataFrame:
    random_generator = np.random.default_rng(seed)
    rows = bona_fide_rows.sort_values("uid").reset_index(drop=True)
    rows["tirage"] = random_generator.random(len(rows))
    rows["rang"] = rows.sort_values("tirage").groupby("speaker").cumcount()
    speaker_priority = dict(zip(sorted(rows.speaker.unique()), random_generator.permutation(rows.speaker.nunique())))
    rows["priorite"] = rows.speaker.map(speaker_priority)
    chosen = rows.sort_values(["rang", "priorite"]).head(count)
    return chosen.drop(columns=["tirage", "rang", "priorite"])


# One mirror per bona fide segment. attacks_in_turn: attack i goes to the i-th segment (cycling);
# otherwise a random attack. A missing mirror falls back to the next attack that exists.
def mirrors_of(bona_fide_rows: pd.DataFrame, spoof_rows: pd.DataFrame, seed: int,
               attacks_in_turn: bool) -> pd.DataFrame:
    random_generator = np.random.default_rng(seed)
    spoof_by_key = spoof_rows.set_index(["cle_segment", "attack"])
    segment_keys = random_generator.permutation(bona_fide_rows.cle_segment.sort_values().to_numpy())

    chosen_uids = []
    for position, segment_key in enumerate(segment_keys):
        first_attack = position % len(TRAIN_ATTACKS) if attacks_in_turn else random_generator.integers(len(TRAIN_ATTACKS))
        for shift in range(len(TRAIN_ATTACKS)):
            attack = TRAIN_ATTACKS[(first_attack + shift) % len(TRAIN_ATTACKS)]
            if (segment_key, attack) in spoof_by_key.index:
                chosen_uids.append(spoof_by_key.loc[(segment_key, attack), "uid"])
                break
    return spoof_rows[spoof_rows.uid.isin(chosen_uids)]


def spoofceleb_samples(manifest: pd.DataFrame, arguments: argparse.Namespace) -> dict[str, pd.DataFrame]:
    spoofceleb = manifest[manifest.corpus == "scl_train"]
    in_buckets = spoofceleb[spoofceleb.seau.notna() & (spoofceleb.seau < arguments.buckets)]
    bona_fide, spoof = in_buckets[in_buckets.label == 1], in_buckets[in_buckets.label == 0]

    analysis_bona_fide = spread_over_speakers(bona_fide, arguments.per_class, arguments.seed)
    analysis_spoof = mirrors_of(analysis_bona_fide, spoof, arguments.seed, attacks_in_turn=True)

    complete = spoofceleb[spoofceleb.locuteur_complet.fillna(False).astype(bool)]
    complete_bona_fide = complete[complete.label == 1]
    complete_spoof = mirrors_of(complete_bona_fide, complete[complete.label == 0], arguments.seed + 1,
                                attacks_in_turn=False)
    return {
        "analyse": pd.concat([analysis_bona_fide, analysis_spoof]),
        "complets": pd.concat([complete_bona_fide, complete_spoof]),
        "dose": in_buckets,
    }



# ================================================================ tables


# Clips, speakers, videos, languages, platforms and attacks per corpus and class.
def count_table(sample: pd.DataFrame) -> pd.DataFrame:
    rows = []
    corpus_order = ["asv19_eval"] + common.ANALYSIS_CORPORA
    groups = sorted(sample.groupby(["corpus", "label"]),
                    key=lambda group: (corpus_order.index(group[0][0]) if group[0][0] in corpus_order else 99, -group[0][1]))
    for (corpus, label), group_rows in groups:
        rows.append({
            "corpus": corpus, "classe": common.CLASS_NAME[label], "extraits": len(group_rows),
            "locuteurs": group_rows.speaker.nunique(),
            "videos": group_rows.video.nunique() if group_rows.video.notna().any() else None,
            "langues": group_rows.language.nunique(),
            "plateformes": group_rows.platform.nunique() if group_rows.platform.notna().any() else None,
            "attaques": group_rows.attack.nunique() if label == 0 and group_rows.attack.notna().any() else None,
        })
    return pd.DataFrame(rows)


def markdown_table(frame: pd.DataFrame) -> str:
    def cell(value: object) -> str:
        return "—" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)

    lines = ["| " + " | ".join(frame.columns) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(cell(value) for value in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)



# ================================================================ main


def main() -> None:
    parser = common.add_common_arguments(argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--c1-index", required=True, help="index.parquet de C1 (C1_embeddings/finetune)")
    parser.add_argument("--per-class", type=int, default=3000, help="SpoofCeleb, extraits par classe")
    parser.add_argument("--per-class-intervention", type=int, default=1000)
    parser.add_argument("--buckets", type=int, default=2, help="seaux de SpoofCeleb où tirer (0 .. N-1)")
    parser.add_argument("--allow-without-spoofceleb", action="store_true", help="essais sans SpoofCeleb seulement")
    arguments = parser.parse_args()

    common.seed_everything(arguments.seed)
    output_directory = common.output_subdirectory(arguments, "E2_echantillons")
    manifest = common.load_manifest(arguments)
    for column in SAMPLE_COLUMNS:
        if column not in manifest:
            manifest[column] = None
    manifest_by_uid = manifest.set_index("uid")

    # ---- the other corpora: the C1 subset, with the metadata of the manifest
    c1_uids = pd.read_parquet(arguments.c1_index).uid
    c1_rows = manifest[manifest.uid.isin(c1_uids)]
    if len(c1_rows) != len(c1_uids):
        raise SystemExit("des extraits de C1 manquent au manifeste")
    samples = {"analyse": [c1_rows[c1_rows.corpus.isin(["asv19_train", "itw", "mlitw"])]],
               "complets": [], "dose": []}

    has_spoofceleb = (manifest.corpus == "scl_train").any()
    # Without SpoofCeleb every later step would run on three corpora without saying so: stop instead
    if not has_spoofceleb and not arguments.allow_without_spoofceleb:
        raise SystemExit("Le manifeste ne contient pas SpoofCeleb : lancer d'abord analysis/add_spoofceleb.py "
                         "(section 4 du notebook), puis ce script")
    if has_spoofceleb:
        for name, rows in spoofceleb_samples(manifest, arguments).items():
            samples[name].append(rows)
    else:
        print("Pas de SpoofCeleb dans le manifeste : seuls les autres corpus sont tirés.")

    # ---- interventions: per corpus and class, stratified
    intervention_sources = {"asv19_eval": c1_rows[c1_rows.corpus == "asv19_eval"],
                            "itw": c1_rows[c1_rows.corpus == "itw"], "mlitw": c1_rows[c1_rows.corpus == "mlitw"]}
    if has_spoofceleb:
        analysis_spoofceleb = samples["analyse"][-1]
        intervention_sources["scl_train"] = analysis_spoofceleb[analysis_spoofceleb.corpus == "scl_train"]
    samples["intervention"] = [
        common.stratified_subsample(rows, arguments.per_class_intervention, arguments.seed, INTERVENTION_STRATA[corpus])
        for corpus, rows in intervention_sources.items()
    ]

    written = {}
    for name, parts in samples.items():
        if not parts:
            continue
        sample = pd.concat(parts)
        sample = manifest_by_uid.loc[sample.uid.sort_values()].reset_index()[SAMPLE_COLUMNS]
        common.write_parquet(sample, output_directory / f"{name}.parquet")
        written[name] = sample

    # ---- lists for the embedding extraction
    common.write_parquet(written["analyse"][["uid"]], output_directory / "extraction_deux_modeles.parquet")
    finetune_only = pd.concat([written[name][["uid"]] for name in ("analyse", "complets", "dose") if name in written])
    common.write_parquet(finetune_only.drop_duplicates().sort_values("uid"), output_directory / "extraction_finetune.parquet")

    # ---- counts and summary
    tables = {name: count_table(written[name]) for name in ("analyse", "intervention") if name in written}
    for name, table in tables.items():
        common.write_csv(table, output_directory / f"effectifs_{name}.csv", index=False)
        print(f"== {name}\n{table.to_string(index=False)}")

    other_lines = []
    for name in ("complets", "dose"):
        if name in written:
            sample = written[name]
            other_lines.append(f"- {name} : {len(sample)} extraits ({int((sample.label == 1).sum())} vrais), "
                               f"{sample.speaker.nunique()} locuteurs, {sample.video.nunique()} vidéos.")
    common.write_summary_fragment(arguments, "20_echantillons", f"""
## Étape 2, échantillons

- Graine {arguments.seed}. ASVspoof train, In-the-Wild et ML-ITW diagnostic : sous-ensemble de C1, inchangé.
- SpoofCeleb train : seaux 0 à {arguments.buckets - 1}. {arguments.per_class} vrais répartis sur le plus de locuteurs possible
  (tour de rôle entre locuteurs), puis un miroir par vrai, les attaques A01 à A10 à tour de rôle.
- Interventions (étape 5) : {arguments.per_class_intervention} extraits par classe et par corpus ; ASVspoof eval à la place
  d'ASVspoof train.

### Analyse

{markdown_table(tables["analyse"])}

### Interventions

{markdown_table(tables["intervention"])}

### Locuteurs complets (4g) et courbe de dose (4h)

{chr(10).join(other_lines) if other_lines else "- SpoofCeleb absent."}
""")
    print("Écrit :", output_directory)


if __name__ == "__main__":
    main()
