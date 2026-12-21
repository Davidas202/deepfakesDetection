"""Étape 29. F5 ×10 tient-il avec d'autres graines, et ElevenLabs ajoute-t-il quelque chose ? (<out>/E29_f5_eleven/)

À l'étape 26, c8_mlp_f5c2x10 bat c8_mlp_temoin de 6,2 points sur la partie finale d'ML-ITW [0,6 ; 12,2], mais de 0,4 point
seulement sur la partie diagnostic, avec une seule graine par modèle et deux GPU différents. Trois bras, recette de
c8_mlp_temoin, même GPU, graines neuves :
  temoin     C2
  f5         C2 + clones F5 de C2 ×10 (liste de c8_mlp_f5c2x10)
  f5eleven   f5 + 420 faux ElevenLabs en AAC ×40 + leurs vraies voix en AAC ×2 (environ 15 % d'AAC dans les deux classes)

Vérification FAITE APRÈS avoir vu la partie finale  : à présenter comme telle. Les locuteurs sont
les mêmes qu'à l'étape 26, seules les graines sont neuves.

Règles fixées avant les résultats, sur ML-ITW complet (diagnostic + finale, 180 locuteurs), moyenne sur les graines neuves :
  F1, f5 − temoin      F2, f5eleven − f5
Aide si ≤ −1,4 point, IC 95 % (bootstrap sur les locuteurs) sous 0 et même signe à chaque graine ; nuit si l'inverse ; sinon
indéterminé. Verdict seulement avec --required-seeds graines. La graine 1234 est montrée à part, sans compter dans les verdicts.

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

OUTPUT_DIRECTORY, SUMMARY_NAME = "E29_f5_eleven", "290_f5_eleven"
ARMS = ["temoin", "f5", "f5eleven"]
CONTRASTS = [("F1", "f5", "temoin"), ("F2", "f5eleven", "f5"), ("", "f5eleven", "temoin")]
OLD_SEED = "1234"


def copy_once(source: Path, target: Path) -> None:
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp")
        shutil.copyfile(source, temporary)
        temporary.replace(target)


def liste(arguments: argparse.Namespace) -> None:
    out = common.output_subdirectory(arguments, "listes")
    f5 = pd.read_csv(arguments.f5_list, dtype=str, keep_default_na=False)
    if "F5" not in set(f5.attaque):
        raise SystemExit("La liste F5 ne contient pas de clones F5")
    aac = Path(arguments.aac_dir)
    tables = {name: pd.read_csv(aac / f"{name}_aac" / "clones.csv", dtype=str, keep_default_na=False).drop_duplicates("cle_source")
              .set_index("cle_source") for name in ("vrai", "eleven")}
    keys = sorted(set(tables["vrai"].index) & set(tables["eleven"].index) & set(f5[f5.label == "1"].cle))
    if arguments.limit:
        keys = keys[:arguments.limit]
    if not keys:
        raise SystemExit("Aucune paire complète")
    parts = [f5]
    for name, label, attack, repeat in (("eleven", "0", "ELEVEN_AAC", arguments.repeat_fake), ("vrai", "1", "bonafide", arguments.repeat_real)):
        table = tables[name].loc[keys]
        for key, path in zip(keys, table.chemin):
            copy_once(aac / f"{name}_aac" / path, Path(arguments.extra_root) / "etape29" / name / f"{key}.flac")
        parts += [pd.DataFrame({"racine": "spoofceleb", "chemin": [f"etape29/{name}/{key}.flac" for key in keys], "label": label,
                                "locuteur": table.locuteur.to_numpy(), "attaque": attack, "cle": keys})] * repeat
    training = pd.concat(parts, ignore_index=True)
    common.write_csv(training, out / "C2_f5c2x10_eleven_aac.csv", index=False)
    fake = training[training.label == "0"]
    shares = {label: float(training[training.label == label].chemin.str.startswith("etape29/").mean()) for label in ("0", "1")}
    print(f"{len(keys)} paires ElevenLabs. Faux SpoofCeleb : {(fake.attaque == 'F5').mean():.1%} F5, {shares['0']:.1%} ElevenLabs. "
          f"AAC : {shares['0']:.1%} des faux, {shares['1']:.1%} des vrais.")
    if abs(shares["0"] - shares["1"]) > 0.02 and not arguments.limit:
        raise SystemExit("L'AAC ne fait pas la même part des deux classes")


def decide(values: list[float], mean: float, bounds: tuple[float, float], arguments: argparse.Namespace) -> str:
    if len(values) < arguments.required_seeds:
        return f"pas de verdict, {len(values)} graine(s) sur {arguments.required_seeds}"
    if mean <= -arguments.seed_gap and bounds[1] < 0 and max(values) < 0:
        return "aide"
    if mean >= arguments.seed_gap and bounds[0] > 0 and min(values) > 0:
        return "nuit"
    return "indéterminé"


def report(arguments: argparse.Namespace) -> None:
    from augmentation_finetune import run_lines, wide_scores
    def parse_models(specifications):  # sans le garde de l'étape 12 : la partie finale est voulue ici
        return dict(specification.split("=", 1) for specification in specifications)

    diagnostic, final = parse_models(arguments.diagnostic), parse_models(arguments.final)
    if set(diagnostic) != set(final):
        raise SystemExit(f"Modèles différents entre les deux parties : {sorted(set(diagnostic) ^ set(final))}")
    names = list(diagnostic)
    parts = {"diagnostic": finetune_eval.group_rows(wide_scores(Path(arguments.diagnostic_clips), diagnostic), "mlitw"),
             "finale": finetune_eval.group_rows(wide_scores(Path(arguments.final_clips), final), "mlitw")}
    if set(parts["diagnostic"].speaker) & set(parts["finale"].speaker):
        raise SystemExit("Locuteurs communs aux deux parties")
    parts = {"complet": pd.concat([parts["diagnostic"], parts["finale"]], ignore_index=True), **parts}
    seeds_of = lambda first, second: sorted({name.rsplit("_s", 1)[1] for name in names if name.startswith(f"{first}_s")}  # noqa: E731
                                            & {name.rsplit("_s", 1)[1] for name in names if name.startswith(f"{second}_s")}, key=int)
    eers, rows = [], []
    for part, frame in parts.items():
        point, draws = finetune_eval.eer_draws(frame, names, arguments.n_boot, arguments.seed)
        for name in names:
            low, high = finetune_eval.interval(draws[name])
            eers.append({"partie": part, "modele": name, "eer": point[name], "ic_bas": low, "ic_haut": high})
        for rule, first, second in CONTRASTS:
            seeds = seeds_of(first, second)
            value = {seed: point[f"{first}_s{seed}"] - point[f"{second}_s{seed}"] for seed in seeds}
            boot = {seed: draws[f"{first}_s{seed}"] - draws[f"{second}_s{seed}"] for seed in seeds}
            new = [seed for seed in seeds if seed != OLD_SEED]
            if new:
                value["moyenne"], boot["moyenne"] = float(np.mean([value[s] for s in new])), sum(boot[s] for s in new) / len(new)
            for seed in value:
                bounds = finetune_eval.interval(boot[seed])
                verdict = (decide([value[s] for s in new], value[seed], bounds, arguments)
                           if seed == "moyenne" and rule and part == "complet" else "")
                rows.append({"partie": part, "regle": rule, "a": first, "b": second, "graine": seed, "difference": value[seed],
                             "ic_bas": bounds[0], "ic_haut": bounds[1], "verdict": verdict})
    eers, rows = pd.DataFrame(eers), pd.DataFrame(rows)
    output = common.output_subdirectory(arguments, OUTPUT_DIRECTORY)
    common.write_csv(eers, output / "eer.csv", index=False)
    common.write_csv(rows, output / "differences.csv", index=False)
    show = lambda row, key, sign=False: finetune_eval.with_interval(row[key], (row["ic_bas"], row["ic_haut"]), sign=sign)  # noqa: E731
    label = lambda seed: "**moyenne des graines neuves**" if seed == "moyenne" else f"{seed} (étapes 14 et 26)" if seed == OLD_SEED else seed  # noqa: E731
    lines = ["## Étape 29 : F5 ×10 avec d'autres graines, et avec ElevenLabs", "",
             "- Vérification faite après avoir vu la partie finale (étape 26), sur les mêmes locuteurs. Seules les graines sont neuves.",
             "- temoin = C2 ; f5 = C2 + clones F5 ×10 ; f5eleven = f5 + ElevenLabs en AAC et ses vraies voix en AAC.",
             "- L'IC couvre le hasard des locuteurs, pas celui des graines : regarder aussi l'accord entre les graines.", "",
             "### Verdicts (règles fixées avant les résultats, ML-ITW complet, graines neuves)", ""]
    verdicts = rows[rows.verdict != ""]
    lines += [f"- **{row['regle']}**, {row['a']} − {row['b']} : {show(row, 'difference', True)} point → **{row['verdict']}**."
              for _, row in verdicts.iterrows()] or ["- Aucune paire de bras complète pour l'instant."]
    lines += ["", "### Différences (points d'EER, négatif = le premier bras fait mieux)", "",
              "| Comparaison | Graine | Complet | Finale | Diagnostic |", "|---|---|---|---|---|"]
    indexed = rows.set_index(["a", "b", "graine", "partie"])
    for a, b, seed in rows[["a", "b", "graine"]].drop_duplicates().itertuples(index=False):
        cells = [show(indexed.loc[(a, b, seed, part)], "difference", True) for part in ("complet", "finale", "diagnostic")]
        lines.append(f"| {a} − {b} | {label(seed)} | " + " | ".join(cells) + " |")
    lines += ["", "### EER (%)", "", "| Modèle | Complet | Finale | Diagnostic |", "|---|---|---|---|"]
    table = eers.set_index(["modele", "partie"])
    lines += [f"| {name} | " + " | ".join(show(table.loc[(name, part)], "eer") for part in ("complet", "finale", "diagnostic")) + " |" for name in names]
    runs = parse_models(arguments.run or [])
    if runs:
        lines += ["", "### Runs", ""] + run_lines(runs)
    common.write_summary_fragment(arguments, SUMMARY_NAME, "\n".join(lines))
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sub = common.add_common_arguments(commands.add_parser("liste"))
    for option in ("--f5-list", "--aac-dir", "--extra-root"):
        sub.add_argument(option, required=True)
    sub.add_argument("--repeat-fake", type=int, default=40)
    sub.add_argument("--repeat-real", type=int, default=2)
    sub = common.add_common_arguments(commands.add_parser("report"))
    for option in ("--diagnostic-clips", "--final-clips"):
        sub.add_argument(option, required=True)
    for option in ("--diagnostic", "--final"):
        sub.add_argument(option, action="append", required=True)
    sub.add_argument("--run", action="append")
    sub.add_argument("--n-boot", type=int, default=1000)
    sub.add_argument("--seed-gap", type=float, default=0.014)
    sub.add_argument("--required-seeds", type=int, default=2)
    arguments = parser.parse_args()
    {"liste": liste, "report": report}[arguments.command](arguments)


if __name__ == "__main__":
    main()