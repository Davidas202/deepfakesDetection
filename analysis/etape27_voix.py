"""Étape 27. L'avantage d'ElevenLabs vient-il du générateur ou du changement de voix ? (<out>/E27_voix/)

À l'étape 25, ElevenLabs en AAC donne 19,9 % sur ML-ITW contre 22,1 % pour F5 en AAC (−2,2 [−6,5 ; 1,4], exploratoire). Mais
trois choses changent à la fois : le générateur, la voix (celle de la cible pour F5, 21 voix de plateforme pour ElevenLabs) et
le niveau (ramené à celui de la vraie voix pour ElevenLabs, pas pour F5). On ajoute ici deux sources :
  f5n   les clones F5 de l'étape 10 (voix de la cible), au niveau de la vraie voix
  f5x   F5 sur les mêmes textes, dits par 21 autres voix, au niveau de la vraie voix (scripts/build_f5_other_voice.py)
Même réseau figé, même base de labo, mêmes cibles, même sonde et même évaluation qu'à l'étape 25 (ML-ITW diagnostic seulement).
Bras par source : _p (vrais et faux propres) et _rv (vrais et faux en AAC 32 kb/s). Les 420 cibles sont celles d'ElevenLabs.

Règles fixées avant les résultats, dose maximale, bras _rv, seuil 1,4 point, IC 95 % par bootstrap sur les locuteurs :
  V1, la voix          f5x_rv − f5n_rv      aide si ≤ −1,4 et IC sous 0 ; nuit si ≥ +1,4 et IC au-dessus de 0
  V2, le générateur    eleven_rv − f5x_rv   mêmes seuils
Sinon indéterminée, ce qui ne veut pas dire « aucun effet ». Le reste est rapporté sans verdict.

Commandes : plan (CPU), niveau (CPU), recompress (CPU), extract (GPU), probes (CPU).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import common
import etape25_commerciaux as e25
import finetune_eval
from etape20_adaptation import (CLIPS_NAME, DURATION_KEY, LEVEL_KEY, REPRESENTATION_KEY, aligned, balanced_source,
                                language_table, parse_named, percent, read_cache, representation_features, threshold_rates,
                                with_interval)

OUTPUT_DIRECTORY, SUMMARY_NAME = "E27_voix", "270_voix_ou_generateur"
SOURCES = ["f5", "f5n", "f5x", "eleven"]
RULES = [("V1, la voix", "f5x_rv", "f5n_rv"), ("V2, le générateur", "eleven_rv", "f5x_rv")]
OTHERS = [("f5n_rv", "f5_rv"), ("eleven_rv", "f5n_rv"), ("f5x_rv", "labo"), ("eleven_rv", "labo"), ("f5x_p", "f5n_p"),
          ("eleven_p", "f5x_p"), ("f5n_p", "f5_p"), ("f5x_rv", "f5x_p"), ("f5n_rv", "f5n_p"), ("eleven_rv", "eleven_p")]


# ================================================================ plan, niveau, recompress (CPU)


def plan(arguments: argparse.Namespace) -> None:
    from etape21_generateurs import SpoofCelebArchives, bona_fide_segments

    out = common.output_root(arguments)
    made = pd.read_csv(Path(arguments.eleven_dir) / "clones.csv", dtype=str, keep_default_na=False)
    rows = e25.plan_group(arguments.plan)
    rows = rows[rows.cle_source.isin(set(made.cle_source))].reset_index(drop=True)
    segments = bona_fide_segments(Path(arguments.spoofceleb_drive))
    clones = pd.read_csv(Path(arguments.f5_dir) / "clones.csv", dtype=str, keep_default_na=False)
    pool = clones[~clones.locuteur.isin(set(rows.locuteur)) & clones.reference_cle.isin(segments.index)
                  & (clones.texte_reference.str.strip() != "")]
    # One reference per speaker, then --voices speakers: references already checked at step 10 (3 to 12 s, English, no long pause)
    pool = pool.sort_values("cle_source").drop_duplicates("locuteur").sort_values("locuteur").reset_index(drop=True)
    if len(pool) < arguments.voices:
        raise SystemExit(f"{len(pool)} voix possibles, {arguments.voices} demandées")
    order = np.random.default_rng([arguments.seed, 26]).permutation(len(pool))[:arguments.voices]
    references = pool.iloc[order][["locuteur", "reference_cle", "reference_s", "texte_reference"]].reset_index(drop=True)
    references["chemin_reference"] = [segments.loc[key].chemin for key in references.reference_cle]
    if arguments.limit:
        rows = rows.head(arguments.limit)
    archives = SpoofCelebArchives(Path(arguments.spoofceleb_drive), Path(arguments.audio_root))
    for key in [*rows.cle_source, *references.reference_cle]:
        archives.copy(segments.loc[key])
    common.write_csv(rows, out / "plan.csv", index=False)
    common.write_csv(references, out / "references.csv", index=False)
    print(f"{len(rows)} cibles ({rows.locuteur.nunique()} locuteurs), {len(references)} voix de référence "
          f"parmi {len(pool)} locuteurs possibles. Écrit : {out}")


def niveau(arguments: argparse.Namespace) -> None:
    from joblib import Parallel, delayed
    from etape24_generateurs_ft import normalize_one

    folder = common.output_subdirectory(arguments, "clones_f5n")
    rows = e25.plan_group(arguments.plan)
    tasks = [("f5n", row.cle_source, str(Path(arguments.audio_root) / row.chemin_vrai), str(Path(arguments.f5_dir) / row.chemin_f5),
              str(folder / "audio" / f"{row.cle_source}.flac")) for row in rows.itertuples()]
    results = pd.DataFrame(Parallel(n_jobs=arguments.jobs)(delayed(normalize_one)(task) for task in tasks))
    failed = results[results.erreur != ""]
    if len(failed):
        raise SystemExit(f"{len(failed)} clones en erreur, par exemple {failed.iloc[0].to_dict()}")
    table = pd.DataFrame({"cle_source": rows.cle_source, "locuteur": rows.locuteur, "label": 0,
                          "chemin": [f"audio/{key}.flac" for key in rows.cle_source], "gain_db": results.gain_db})
    common.write_csv(table, folder / "clones.csv", index=False)
    print(f"f5n : {len(table)} clones, gain médian {results.gain_db.median():.2f} dB, crête limitée {int(results.crete_limitee.sum())}")


def recompress(arguments: argparse.Namespace) -> None:
    from joblib import Parallel, delayed

    timer, out = common.Timer(), common.output_root(arguments)
    for name, directory in parse_named(arguments.clone_dir, "--clone-dir").items():
        made = pd.read_csv(Path(directory) / "clones.csv", dtype=str, keep_default_na=False).drop_duplicates("cle_source")
        folder = out / "aac32" / e25.coded(name)
        targets = [folder / "audio" / f"{key}.flac" for key in made.cle_source]
        todo = [(str(Path(directory) / path), str(target)) for path, target in zip(made.chemin, targets) if not target.exists()]
        Parallel(n_jobs=arguments.jobs)(delayed(e25.recompress_one)(task) for task in todo)
        folder.mkdir(parents=True, exist_ok=True)
        common.write_csv(pd.DataFrame({"uid": [f"{e25.coded(name)}/{key}" for key in made.cle_source], "cle_source": made.cle_source,
                                       "locuteur": made.locuteur, "label": 0,
                                       "chemin": [f"audio/{key}.flac" for key in made.cle_source]}), folder / "clones.csv", index=False)
        print(f"{e25.coded(name)} : {len(made)} extraits, {len(todo)} codés | {timer}", flush=True)


# ================================================================ probes (CPU)


def load_training(arguments: argparse.Namespace) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    source = pd.read_parquet(Path(arguments.source_cache) / CLIPS_NAME)
    source["uid"] = source.uid.astype(str)
    base = balanced_source(source, common.SEED)
    base = base.assign(source="labo", cle_source="")[["uid", "source", "cle_source", "label"]]
    parts, features, extras = [base], [representation_features(arguments.source_cache, base.uid.tolist())], []
    keys = set(e25.plan_group(arguments.plan).cle_source)
    wanted = ((arguments.step21_cache, {"vrai", "f5"}), (arguments.step25_cache, {"vrai_aac", "f5_aac", "eleven", "eleven_aac"}),
              (arguments.train_cache, {"f5n", "f5n_aac", "f5x", "f5x_aac"}))
    for folder, sources in wanted:
        clips = pd.read_parquet(Path(folder) / CLIPS_NAME)
        clips["uid"] = clips.uid.astype(str)
        clips = clips[clips.cle_source.isin(keys) & clips.source.isin(sources)][["uid", "source", "cle_source", "label"]]
        absent = sources - set(clips.source)
        if absent:
            raise SystemExit(f"{folder} : sources absentes {sorted(absent)}")
        uids, arrays = read_cache(folder, [REPRESENTATION_KEY, LEVEL_KEY, DURATION_KEY])
        rows = aligned(uids, arrays, clips.uid.tolist(), folder)
        parts.append(clips)
        features.append(rows[REPRESENTATION_KEY].astype(np.float32))
        extras.append(pd.DataFrame({"source": clips.source.to_numpy(), "duree": rows[DURATION_KEY], "niveau": rows[LEVEL_KEY]}))
    train = pd.concat(parts, ignore_index=True)
    train["label"] = train.label.astype(int)
    matrix = np.concatenate(features)
    if not np.isfinite(matrix).all() or train.uid.duplicated().any():
        raise SystemExit("Représentations non finies ou uid en double à l'entraînement")
    return train, matrix, pd.concat(extras, ignore_index=True)


def verdict(value: float, bounds: tuple[float, float], gap: float) -> str:
    if value <= -gap and bounds[1] < 0:
        return "aide"
    if value >= gap and bounds[0] > 0:
        return "nuit"
    return "indéterminée"


def probes(arguments: argparse.Namespace) -> None:
    from joblib import Parallel, delayed
    from etape19_langue import probe_frame
    from etape20_adaptation import model_scores_frame

    timer, output = common.Timer(), common.output_subdirectory(arguments, OUTPUT_DIRECTORY)
    frame = probe_frame(arguments)
    test = representation_features(arguments.target_cache, frame.uid.tolist())
    train, features, extras = load_training(arguments)
    arms = {"labo": None}
    for source in SOURCES:
        arms[f"{source}_p"] = ("vrai", source)
        arms[f"{source}_rv"] = ("vrai_aac", f"{source}_aac")
    needed = {name for pair in arms.values() if pair for name in pair}
    present = train[train.cle_source != ""].groupby("cle_source").source.agg(set)
    complete = np.array(sorted(key for key, found in present.items() if needed <= found))
    doses = sorted({min(dose, len(complete)) for dose in arguments.doses} | {len(complete)})
    main = doses[-1]
    source_of, key_of, labels_of = train.source.to_numpy(), train.cle_source.to_numpy(), train.label.to_numpy()
    base = np.flatnonzero(key_of == "")
    print(f"{len(complete)} cibles complètes, doses {doses}, ML-ITW {len(frame)} extraits | {timer}", flush=True)
    tasks, names = [], []
    for dose in doses:
        # At the full dose every draw holds the same targets: one draw is enough
        for draw in range(1 if dose == len(complete) else arguments.draws):
            drawn = np.isin(key_of, np.random.default_rng([arguments.seed, 26, dose, draw]).choice(complete, dose, replace=False))
            for arm, pair in arms.items():
                rows = base if pair is None else np.sort(np.concatenate([base, np.flatnonzero(drawn & np.isin(source_of, pair))]))
                tasks.append((features[rows], labels_of[rows], test))
                names.append((arm, dose, draw))
    results = dict(zip(names, Parallel(n_jobs=arguments.jobs)(delayed(e25.fit_and_score)(task) for task in tasks)))
    print(f"{len(tasks)} sondes faites | {timer}", flush=True)

    labels, wide, columns = frame.label.to_numpy().astype(int), frame.copy(), []
    for dose in doses:
        for arm in arms:
            column = f"{arm}@{dose}"
            wide[column] = np.mean([score for (a, d, _), score in results.items() if (a, d) == (arm, dose)], axis=0)
            columns.append(column)
    models = parse_named(arguments.model_scores, "--model-scores")
    if models:
        wide = pd.concat([wide, model_scores_frame(wide, models)], axis=1)
    point, draws = finetune_eval.eer_draws(wide, columns + list(models), arguments.n_boot, arguments.seed)
    draw_eers = pd.DataFrame([{"bras": a, "dose": d, "tirage": t, "eer": common.compute_eer(labels, s)} for (a, d, t), s in results.items()])
    table = []
    for column in columns + list(models):
        bounds = finetune_eval.interval(draws[column])
        rates = threshold_rates(labels, wide[column].to_numpy(), 0.5) if "@" in column else {"vrais_rejetes": np.nan, "faux_acceptes": np.nan}
        table.append({"bras": column, "eer": point[column], "ic_bas": bounds[0], "ic_haut": bounds[1], **rates})
    table = pd.DataFrame(table)
    differences = []
    for rule, first, second in RULES + [("", a, b) for a, b in OTHERS]:
        for dose in doses:
            a, b = f"{first}@{dose}", f"{second}@{dose}"
            value, bounds = point[a] - point[b], finetune_eval.interval(draws[a] - draws[b])
            differences.append({"regle": rule, "a": first, "b": second, "dose": dose, "difference": value, "ic_bas": bounds[0],
                                "ic_haut": bounds[1], "verdict": verdict(value, bounds, arguments.seed_gap) if rule and dose == main else ""})
    differences = pd.DataFrame(differences)
    levels = extras.groupby("source").agg(extraits=("duree", "size"), duree_mediane=("duree", "median"),
                                          niveau_median=("niveau", "median")).reset_index()
    for name, data in (("eer_bras", table), ("differences", differences), ("eer_tirages", draw_eers), ("durees_niveaux", levels)):
        common.write_csv(data, output / f"{name}.csv", index=False)
    common.write_parquet(wide[["uid"] + columns], output / "scores_bras.parquet")

    number = lambda row: with_interval(row.difference, (row.ic_bas, row.ic_haut), sign=True)  # noqa: E731
    lines = ["## Étape 27 : la voix ou le générateur ?", "",
             f"- {len(complete)} cibles, ML-ITW diagnostic ({len(frame)} extraits, {frame.speaker.nunique()} locuteurs). Partie finale non lue.",
             "- f5 = clone F5 de la cible, f5n = le même au niveau de la vraie voix, f5x = F5 avec 21 autres voix au niveau de la vraie "
             "voix, eleven = ElevenLabs. _p = propres, _rv = vrais et faux en AAC 32 kb/s.",
             f"- Dose principale {main} (toutes les cibles, un seul tirage) ; doses plus petites, {arguments.draws} tirages.",
             "- Indéterminée ne veut pas dire « aucun effet ». Les références de f5x gardent l'ambiance de SpoofCeleb, les voix "
             "d'ElevenLabs sont propres : V2 compare donc le générateur et cette ambiance ensemble.", "",
             "### Verdicts (règles fixées avant les résultats)", ""]
    for row in differences[differences.verdict != ""].itertuples():
        lines.append(f"- **{row.regle}**, {row.a} − {row.b} : {number(row)} point → **{row.verdict}**.")
    lines += ["", "### EER (%)", "", "| Bras@dose | EER % [IC 95 %] | Vrais rejetés % | Faux acceptés % |", "|---|---|---|---|"]
    lines += [f"| {row.bras} | {with_interval(row.eer, (row.ic_bas, row.ic_haut))} | {percent(row.vrais_rejetes)} | "
              f"{percent(row.faux_acceptes)} |" for row in table.itertuples()]
    lines += ["", "### Différences appariées (points d'EER, négatif = le premier bras fait mieux)", "",
              "| Comparaison | Dose | Différence [IC 95 %] |", "|---|---|---|"]
    lines += [f"| {row.a} − {row.b} | {row.dose} | {number(row)} |" for row in differences.itertuples()]
    by_language = language_table(wide, [f"{arm}@{main}" for arm in arms])
    lines += ["", f"### EER (%) par langue, dose {main}", "", "| Groupe | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
    lines += [f"| {row['groupe']} | " + " | ".join(percent(row[f"{arm}@{main}"]) for arm in arms) + " |" for _, row in by_language.iterrows()]
    lines += ["", "### Durée et niveau", "", "| Source | Extraits | Durée médiane (s) | Niveau médian (dBFS) |", "|---|---|---|---|"]
    lines += [f"| {r.source} | {r.extraits} | {r.duree_mediane:.2f} | {r.niveau_median:.1f} |" for r in levels.itertuples()]
    common.write_summary_fragment(arguments, SUMMARY_NAME, "\n".join(lines))
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, required: list[str], **options) -> argparse.ArgumentParser:
        sub = common.add_common_arguments(commands.add_parser(name), **options)
        for option in required:
            sub.add_argument(option, required=True)
        return sub

    command("plan", ["--plan", "--eleven-dir", "--f5-dir", "--spoofceleb-drive", "--audio-root"]).add_argument("--voices", type=int, default=21)
    command("niveau", ["--plan", "--f5-dir", "--audio-root"]).add_argument("--jobs", type=int, default=1)
    sub = command("recompress", [])
    sub.add_argument("--clone-dir", action="append", required=True)
    sub.add_argument("--jobs", type=int, default=1)
    sub = command("extract", [], with_model_options=True)
    sub.add_argument("--clone-dir", action="append", required=True)
    sub.add_argument("--truncated-model", action="append", required=True)
    sub.add_argument("--truncated-layers", type=int, default=8)
    sub.add_argument("--save-every", type=int, default=1000)
    sub = command("probes", ["--plan", "--step21-cache", "--step25-cache", "--train-cache", "--source-cache", "--clips", "--platforms", "--target-cache"])
    sub.add_argument("--model-scores", action="append")
    sub.add_argument("--doses", type=int, nargs="+", default=[300])
    sub.add_argument("--draws", type=int, default=5)
    sub.add_argument("--n-boot", type=int, default=1000)
    sub.add_argument("--seed-gap", type=float, default=0.014)
    sub.add_argument("--jobs", type=int, default=1)
    arguments = parser.parse_args()
    common.seed_everything(arguments.seed)
    {"plan": plan, "niveau": niveau, "recompress": recompress, "extract": e25.extract, "probes": probes}[arguments.command](arguments)


if __name__ == "__main__":
    main()