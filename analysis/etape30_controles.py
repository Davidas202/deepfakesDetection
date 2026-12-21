"""Étape 30. D'où vient le gain de f5eleven ? Deux bras de contrôle, et la moyenne des scores de deux graines (<out>/E30_controles/)

À l'étape 29, f5eleven bat f5 de 2,7 points sur ML-ITW complet. Mais f5eleven ajoute à la fois des faux ElevenLabs et des vraies
voix en AAC, et ElevenLabs n'a jamais été entraîné sans F5. Deux bras de plus, même recette, mêmes graines (1235 et 1236) :
  f5voix   f5 + 417 clones F5 avec d'autres voix (étape 27) en AAC ×40 + leurs vraies voix en AAC ×2
  eleven   C2 + 420 faux ElevenLabs en AAC + leurs vraies voix en AAC ×2, répétés pour garder la part d'ElevenLabs de f5eleven

Vérification FAITE APRÈS avoir vu la partie finale, sur les mêmes locuteurs : à présenter comme telle.

Règles fixées avant les résultats, ML-ITW complet (diagnostic + finale, 180 locuteurs), moyenne des graines 1235 et 1236 :
  G1, f5eleven − f5voix   G2, eleven − temoin   G3, f5eleven − eleven
Aide si ≤ −1,4 point, IC 95 % (bootstrap sur les locuteurs) sous 0 et même signe à chaque graine ; nuit si l'inverse ; sinon
indéterminé. La moyenne des scores de deux graines est rapportée sans verdict.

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

OUTPUT_DIRECTORY, SUMMARY_NAME = "E30_controles", "300_controles"
ARMS = ["temoin", "f5", "eleven", "f5voix", "f5eleven"]
CONTRASTS = [("G1", "f5eleven", "f5voix"), ("G2", "eleven", "temoin"), ("G3", "f5eleven", "eleven"),
             ("", "f5voix", "f5"), ("", "eleven", "f5"), ("", "f5eleven", "f5"), ("", "f5eleven", "temoin")]
PARTS = ("complet", "finale", "diagnostic")


def copy_once(source: Path, target: Path) -> None:
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp")
        shutil.copyfile(source, temporary)
        temporary.replace(target)


def read_table(directory: Path) -> pd.DataFrame:
    return (pd.read_csv(directory / "clones.csv", dtype=str, keep_default_na=False)
            .drop_duplicates("cle_source").set_index("cle_source"))


def liste(arguments: argparse.Namespace) -> None:
    out = common.output_subdirectory(arguments, "listes")
    f5 = pd.read_csv(arguments.f5_list, dtype=str, keep_default_na=False)
    if "F5" not in set(f5.attaque):
        raise SystemExit("La liste F5 ne contient pas de clones F5")
    c2 = f5[f5.attaque != "F5"]
    expected = len(pd.read_csv(arguments.c2_list, usecols=["label"]))
    if len(c2) != expected:
        raise SystemExit(f"Liste F5 sans ses clones : {len(c2)} lignes, C2 : {expected}")
    directories = {"vrai": Path(arguments.aac_dir) / "vrai_aac", "eleven": Path(arguments.aac_dir) / "eleven_aac",
                   "f5x": Path(arguments.f5x_dir)}
    tables = {name: read_table(directory) for name, directory in directories.items()}
    real_keys = set(tables["vrai"].index) & set(f5[f5.label == "1"].cle)
    f5_fakes, c2_fakes = int((f5.label == "0").sum()), int((c2.label == "0").sum())

    # eleven : même part d'ElevenLabs parmi les faux que dans f5eleven, pour ne changer que la présence de F5
    eleven_count = len(real_keys & set(tables["eleven"].index))
    share = eleven_count * arguments.repeat_fake / (f5_fakes + eleven_count * arguments.repeat_fake)
    repeat_eleven = max(1, round(share / (1 - share) * c2_fakes / max(eleven_count, 1)))

    for arm, base, name, attack, repeat in (("f5voix", f5, "f5x", "F5X_AAC", arguments.repeat_fake),
                                            ("eleven", c2, "eleven", "ELEVEN_AAC", repeat_eleven)):
        keys = sorted(real_keys & set(tables[name].index))
        if arguments.limit:
            keys = keys[:arguments.limit]
        if not keys:
            raise SystemExit(f"{arm} : aucune paire complète")
        parts = [base]
        for source, label, tag, times in ((name, "0", attack, repeat), ("vrai", "1", "bonafide", arguments.repeat_real)):
            table = tables[source].loc[keys]
            for key, path in zip(keys, table.chemin):
                copy_once(directories[source] / path, Path(arguments.extra_root) / "etape30" / source / f"{key}.flac")
            parts += [pd.DataFrame({"racine": "spoofceleb", "chemin": [f"etape30/{source}/{key}.flac" for key in keys], "label": label,
                                    "locuteur": table.locuteur.to_numpy(), "attaque": tag, "cle": keys})] * times
        training = pd.concat(parts, ignore_index=True)
        common.write_csv(training, out / f"{arm}.csv", index=False)
        added = training.chemin.str.startswith("etape30/")
        shares = {label: float(added[training.label == label].mean()) for label in ("0", "1")}
        f5_share = float((training[training.label == "0"].attaque == "F5").mean())
        print(f"{arm} : {len(keys)} paires, faux ×{repeat}. F5 : {f5_share:.1%} des faux. "
              f"AAC : {shares['0']:.1%} des faux, {shares['1']:.1%} des vrais.", flush=True)
        if abs(shares["0"] - shares["1"]) > 0.02 and not arguments.limit:
            raise SystemExit(f"{arm} : l'AAC ne fait pas la même part des deux classes")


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
    seeds = {arm: sorted((name.rsplit("_s", 1)[1] for name in names if name.rsplit("_s", 1)[0] == arm), key=int) for arm in ARMS}
    # Moyenne des scores (logits) des graines d'un bras, extrait par extrait
    averaged = [arm for arm in ARMS if len(seeds[arm]) >= arguments.required_seeds]
    for frame in parts.values():
        for arm in averaged:
            frame[f"{arm}_moy"] = frame[[f"{arm}_s{seed}" for seed in seeds[arm]]].mean(axis=1)
    columns = names + [f"{arm}_moy" for arm in averaged]

    eers, rows = [], []
    for part, frame in parts.items():
        point, draws = finetune_eval.eer_draws(frame, columns, arguments.n_boot, arguments.seed)
        for name in columns:
            low, high = finetune_eval.interval(draws[name])
            eers.append({"partie": part, "modele": name, "eer": point[name], "ic_bas": low, "ic_haut": high})

        def add(rule, first, second, kind, value, boot, verdict_values=None):
            bounds = finetune_eval.interval(boot)
            verdict = decide(verdict_values, value, bounds, arguments) if verdict_values is not None and rule and part == "complet" else ""
            rows.append({"partie": part, "regle": rule, "a": first, "b": second, "graine": kind, "difference": value,
                         "ic_bas": bounds[0], "ic_haut": bounds[1], "verdict": verdict})

        for rule, first, second in CONTRASTS:
            shared = [seed for seed in seeds[first] if seed in seeds[second]]
            if not shared:
                continue
            value = {seed: point[f"{first}_s{seed}"] - point[f"{second}_s{seed}"] for seed in shared}
            boot = {seed: draws[f"{first}_s{seed}"] - draws[f"{second}_s{seed}"] for seed in shared}
            for seed in shared:
                add(rule, first, second, seed, value[seed], boot[seed])
            add(rule, first, second, "moyenne", float(np.mean(list(value.values()))), sum(boot.values()) / len(shared), list(value.values()))
            if first in averaged and second in averaged:
                add(rule, first, second, "scores", point[f"{first}_moy"] - point[f"{second}_moy"], draws[f"{first}_moy"] - draws[f"{second}_moy"])
        for arm in averaged:  # ce que la moyenne des scores apporte par rapport à une graine seule
            single = [f"{arm}_s{seed}" for seed in seeds[arm]]
            add("", f"{arm}_moy", "graine seule", "scores", point[f"{arm}_moy"] - float(point[single].mean()),
                draws[f"{arm}_moy"] - draws[single].mean(axis=1))
    eers, rows = pd.DataFrame(eers), pd.DataFrame(rows)
    output = common.output_subdirectory(arguments, OUTPUT_DIRECTORY)
    common.write_csv(eers, output / "eer.csv", index=False)
    common.write_csv(rows, output / "differences.csv", index=False)

    show = lambda row, key, sign=False: finetune_eval.with_interval(row[key], (row["ic_bas"], row["ic_haut"]), sign=sign)  # noqa: E731
    label = {"moyenne": "**moyenne des graines**", "scores": "scores moyennés"}
    lines = ["## Étape 30 : contrôles de f5eleven, et moyenne des scores de deux graines", "",
             "- Vérification faite après avoir vu la partie finale, sur les mêmes locuteurs.",
             "- temoin = C2 ; f5 = C2 + clones F5 ×10 ; eleven = C2 + ElevenLabs en AAC et ses vraies voix en AAC ; "
             "f5voix = f5 + F5 avec d'autres voix en AAC et les vraies voix en AAC ; f5eleven = f5 + ElevenLabs en AAC et ses vraies voix en AAC.",
             "- temoin, f5 et f5eleven viennent de l'étape 29, pas réentraînés.",
             "- `_moy` = moyenne des scores des graines d'un bras, donc deux réseaux à faire tourner au lieu d'un.",
             "- L'IC couvre le hasard des locuteurs, pas celui des graines.", "",
             "### Verdicts (règles fixées avant les résultats, ML-ITW complet)", ""]
    verdicts = rows[rows.verdict != ""]
    lines += [f"- **{row['regle']}**, {row['a']} − {row['b']} : {show(row, 'difference', True)} point → **{row['verdict']}**."
              for _, row in verdicts.iterrows()] or ["- Aucun nouveau bras entraîné pour l'instant."]
    lines += ["", "### EER (%)", "", "| Modèle | Complet | Finale | Diagnostic |", "|---|---|---|---|"]
    table = eers.set_index(["modele", "partie"])
    for arm in ARMS:
        for name in [f"{arm}_s{seed}" for seed in seeds[arm]] + ([f"{arm}_moy"] if arm in averaged else []):
            title = f"**{name}**" if name.endswith("_moy") else name
            lines.append(f"| {title} | " + " | ".join(show(table.loc[(name, part)], "eer") for part in PARTS) + " |")
    lines += ["", "### Différences (points d'EER, négatif = le premier fait mieux)", "",
              "| Comparaison | Graine | Complet | Finale | Diagnostic |", "|---|---|---|---|---|"]
    indexed = rows.set_index(["a", "b", "graine", "partie"])
    for a, b, seed in rows[["a", "b", "graine"]].drop_duplicates().itertuples(index=False):
        cells = [show(indexed.loc[(a, b, seed, part)], "difference", True) for part in PARTS]
        lines.append(f"| {a} − {b} | {label.get(seed, seed)} | " + " | ".join(cells) + " |")
    runs = parse_models(arguments.run or [])
    if runs:
        lines += ["", "### Runs", ""] + run_lines(runs)
    common.write_summary_fragment(arguments, SUMMARY_NAME, "\n".join(lines))
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sub = common.add_common_arguments(commands.add_parser("liste"))
    for option in ("--f5-list", "--c2-list", "--aac-dir", "--f5x-dir", "--extra-root"):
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
