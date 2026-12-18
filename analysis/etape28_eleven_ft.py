"""Étape 28. Les paires ElevenLabs en AAC aident-elles le vrai modèle, et pas seulement une sonde ? (<out>/E28_eleven_ft/)

Deux bras, recette de c8_mlp_temoin (départ c8_mlp_comite, 6 376 mises à jour, RawBoost algo 3), mêmes graines :
  temoin   C2
  eleven   C2 + faux ElevenLabs en AAC + leurs vraies voix en AAC (aac32 de l'étape 25)
La graine fixe le tirage des fichiers et RawBoost. temoin à la graine 1234 est le c8_mlp_temoin de l'étape 14.
Les faux sont répétés --repeat-fake fois et les vrais --repeat-real fois, pour que l'AAC fasse la même part des deux classes
de SpoofCeleb (environ 15 %) : sinon le modèle apprendrait « AAC = faux ».

Règle fixée avant les résultats, ML-ITW diagnostic. D = moyenne, sur les graines, de EER(eleven) − EER(temoin), apparié ; IC 95 %
par bootstrap sur les locuteurs. Aide si D ≤ −1,4 point, IC sous 0 et D négatif à chaque graine ; nuit si l'inverse ; sinon
indéterminé. Verdict seulement avec --required-seeds graines complètes. La partie finale d'ML-ITW n'est jamais lue.

Commandes : liste (CPU), report (CPU).
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import common
import finetune_eval

OUTPUT_DIRECTORY, SUMMARY_NAME = "E28_eleven_ft", "280_eleven_finetuning"


def liste(arguments: argparse.Namespace) -> None:
    out = common.output_subdirectory(arguments, "listes")
    c2 = pd.read_csv(arguments.c2_list, dtype=str, keep_default_na=False)
    aac, local = Path(arguments.aac_dir), Path(arguments.extra_root) / "etape28"
    tables = {name: pd.read_csv(aac / f"{name}_aac" / "clones.csv", dtype=str, keep_default_na=False).drop_duplicates("cle_source")
              for name in ("vrai", "eleven")}
    keys = sorted(set(tables["vrai"].cle_source) & set(tables["eleven"].cle_source) & set(c2[c2.label == "1"].cle))
    if arguments.limit:
        keys = keys[:arguments.limit]
    if not keys:
        raise SystemExit("Aucune paire complète")
    parts = [c2]
    for name, label, attack, repeat in (("eleven", "0", "ELEVEN_AAC", arguments.repeat_fake), ("vrai", "1", "bonafide", arguments.repeat_real)):
        table = tables[name].set_index("cle_source").loc[keys]
        for key, path in zip(keys, table.chemin):
            target = local / name / f"{key}.flac"
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_suffix(".tmp")
                shutil.copyfile(aac / f"{name}_aac" / path, temporary)
                temporary.replace(target)
        rows = pd.DataFrame({"racine": "spoofceleb", "chemin": [f"etape28/{name}/{key}.flac" for key in keys], "label": label,
                             "locuteur": table.locuteur.to_numpy(), "attaque": attack, "cle": keys})
        parts += [rows] * repeat
    training = pd.concat(parts, ignore_index=True)
    path = out / "C2_eleven_aac.csv"
    common.write_csv(training, path, index=False)
    added = training.chemin.str.startswith("etape28/")
    shares = {label: float(added[training.label == label].mean()) for label in ("0", "1")}
    print(f"{len(keys)} paires. Part de l'AAC : {shares['0']:.1%} des faux et {shares['1']:.1%} des vrais SpoofCeleb. "
          f"{len(training)} lignes. Écrit : {path}")
    if abs(shares["0"] - shares["1"]) > 0.02 and not arguments.limit:
        raise SystemExit("L'AAC ne fait pas la même part des deux classes : ajuster --repeat-fake ou --repeat-real")


def report(arguments: argparse.Namespace) -> None:
    from augmentation_finetune import run_lines, wide_scores
    from etape12_synthese import parse_models

    models = parse_models(arguments.score)
    clips = wide_scores(Path(arguments.clips), models)
    seeds = sorted({name.rsplit("_s", 1)[1] for name in models if name.startswith("eleven_s")}
                   & {name.rsplit("_s", 1)[1] for name in models if name.startswith("temoin_s")}, key=int)
    if not seeds:
        raise SystemExit("Aucune graine n'a ses deux bras notés (temoin_s<graine> et eleven_s<graine>)")
    output = common.output_subdirectory(arguments, OUTPUT_DIRECTORY)
    eers, rows = [], []
    for group, title in finetune_eval.GROUPS:
        frame = finetune_eval.group_rows(clips, group)
        if frame.empty or frame.label.nunique() < 2:
            continue
        point, draws = finetune_eval.eer_draws(frame, list(models), arguments.n_boot, arguments.seed)
        for name in models:
            bounds = finetune_eval.interval(draws[name])
            eers.append({"groupe": title, "modele": name, "eer": point[name], "ic_bas": bounds[0], "ic_haut": bounds[1]})
        boot = {seed: draws[f"eleven_s{seed}"] - draws[f"temoin_s{seed}"] for seed in seeds}
        value = {seed: point[f"eleven_s{seed}"] - point[f"temoin_s{seed}"] for seed in seeds}
        boot["moyenne"], value["moyenne"] = sum(boot.values()) / len(seeds), float(np.mean(list(value.values())))
        for seed in value:
            bounds = finetune_eval.interval(boot[seed])
            rows.append({"groupe": title, "graine": seed, "difference": value[seed], "ic_bas": bounds[0], "ic_haut": bounds[1]})
    eers, rows = pd.DataFrame(eers), pd.DataFrame(rows)
    common.write_csv(eers, output / "eer.csv", index=False)
    common.write_csv(rows, output / "differences.csv", index=False)
    main_rows = rows[rows.groupe == "ML-ITW"].set_index("graine")
    if main_rows.empty:
        raise SystemExit("ML-ITW absent de la liste")
    mean, each = main_rows.loc["moyenne"], main_rows.drop(index="moyenne").difference
    if len(seeds) < arguments.required_seeds:
        decision = f"pas de verdict, {len(seeds)} graine(s) sur {arguments.required_seeds}"
    elif mean.difference <= -arguments.seed_gap and mean.ic_haut < 0 and (each < 0).all():
        decision = "aide"
    elif mean.difference >= arguments.seed_gap and mean.ic_bas > 0 and (each > 0).all():
        decision = "nuit"
    else:
        decision = "indéterminé"
    show = lambda row, key, sign=False: finetune_eval.with_interval(row[key], (row["ic_bas"], row["ic_haut"]), sign=sign)  # noqa: E731
    lines = ["## Étape 28 : paires ElevenLabs en AAC dans le fine-tuning", "",
             f"- Graines avec les deux bras : {', '.join(seeds)}. ML-ITW, partie diagnostic seulement.",
             "- temoin = C2 ; eleven = C2 + faux ElevenLabs en AAC et leurs vraies voix en AAC, même part d'AAC dans les deux classes.",
             "- L'IC couvre le hasard des locuteurs, pas celui des graines : regarder aussi l'accord entre les graines.",
             f"- **Verdict** (règle fixée avant les résultats), moyenne de eleven − temoin : {show(mean, 'difference', True)} point → **{decision}**.",
             "", "### Différences eleven − temoin (points d'EER, négatif = ElevenLabs aide)", "", "| Groupe | Graine | Différence [IC 95 %] |", "|---|---|---|"]
    lines += [f"| {row['groupe']} | {row['graine']} | {show(row, 'difference', True)} |" for _, row in rows.iterrows()]
    lines += ["", "### EER (%)", "", "| Groupe | Modèle | EER % [IC 95 %] |", "|---|---|---|"]
    lines += [f"| {row['groupe']} | {row['modele']} | {show(row, 'eer')} |" for _, row in eers.iterrows()]
    runs = parse_models(arguments.run or [])
    if runs:
        lines += ["", "### Runs", ""] + run_lines(runs)
    common.write_summary_fragment(arguments, SUMMARY_NAME, "\n".join(lines))
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sub = common.add_common_arguments(commands.add_parser("liste"))
    for option in ("--c2-list", "--aac-dir", "--extra-root"):
        sub.add_argument(option, required=True)
    sub.add_argument("--repeat-fake", type=int, default=20)
    sub.add_argument("--repeat-real", type=int, default=2)
    sub = common.add_common_arguments(commands.add_parser("report"))
    sub.add_argument("--clips", required=True)
    sub.add_argument("--score", action="append", required=True)
    sub.add_argument("--run", action="append")
    sub.add_argument("--n-boot", type=int, default=1000)
    sub.add_argument("--seed-gap", type=float, default=0.014)
    sub.add_argument("--required-seeds", type=int, default=3)
    arguments = parser.parse_args()
    {"liste": liste, "report": report}[arguments.command](arguments)


if __name__ == "__main__":
    main()