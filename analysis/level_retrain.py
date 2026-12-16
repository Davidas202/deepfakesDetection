"""Étape 13, partie B. Normaliser le niveau à l'entraînement aussi : coupe8_C2 réentraîné à -23 dBFS (<out>/E13_niveau_entrainement/).

Partie A : les modèles affinés notés à -23 dBFS perdent 2 à 4 points sur ML-ITW, alors qu'ils ont appris sur de l'audio
non normalisé. Partie B : même recette que coupe8_C2 (étape 9, même graine 1234, donc les mêmes fichiers dans le même
ordre), avec --level-dbfs -23 à l'entraînement et à la sélection du quart, puis noté à -23 dBFS. La comparaison
principale, fixée avant les résultats, est appariée et porte sur ML-ITW (partie diagnostic) :

  coupe8_C2_niveau (entraîné et noté à -23 dBFS) − coupe8_C2 (entraîné et noté tel quel)

Le bruit d'entraînement est l'écart entre les deux graines de coupe8_C2 de l'étape 12 (coupe8_C2_s2 − coupe8_C2, en
valeur absolue, sur ML-ITW). Verdict :
  - différence ≤ −écart et IC entièrement sous 0 : le niveau est un raccourci, le retirer aide ;
  - différence ≥ +écart et IC entièrement au-dessus de 0 : normaliser nuit, le niveau porte de l'information utile ;
  - sinon : pas d'effet net au-delà du bruit de graine.

Chaque --score nom=dossier est un dossier de scores écrit par parts (part_*.parquet, uid -> score). Seuls les extraits
notés par tous les modèles sont gardés. IC 95 % par bootstrap sur les locuteurs, les mêmes tirages pour tous les
modèles d'un groupe (finetune_eval.eer_draws), donc les différences sont appariées. Fragment resume/131_niveau_entrainement.md.

Exemple :
  python analysis/level_retrain.py report --out <drive>/etape13/evaluation --clips <...>/extraits.parquet \\
      --score coupe8_C2_niveau=<...> --score coupe8_C2=<...> --score coupe8_C2_s2=<...> \\
      --main coupe8_C2_niveau,coupe8_C2 --seed-gap coupe8_C2_s2,coupe8_C2 \\
      --difference coupe8_C2_niveau,coupe8_C2 --difference coupe8_C2_s2,coupe8_C2
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import common
import finetune_eval


VERDICT_GROUP = "mlitw"


# ================================================================ scores


# "nom=chemin" -> (nom, chemin); the name may not hold a comma (used by --difference).
def parse_score(text: str) -> tuple[str, Path]:
    name, separator, path = text.partition("=")
    if not separator or not name or not path or "," in name:
        raise SystemExit(f"--score mal écrit : {text} (attendu nom=dossier, sans virgule dans le nom)")
    return name, Path(path)


# "a,b" -> (a, b), the difference a − b.
def parse_pair(text: str, option: str) -> tuple[str, str]:
    first, separator, second = text.partition(",")
    if not separator or not first or not second:
        raise SystemExit(f"{option} mal écrit : {text} (attendu a,b pour a − b)")
    return first, second


# One row per clip of --clips, one column per --score; only clips every model has scored.
def wide_scores(clips_path: Path, scores: list[tuple[str, Path]]) -> pd.DataFrame:
    clips = pd.read_parquet(clips_path)
    for name, folder in scores:
        parts = common.read_cached_parts(folder)
        if parts is None:
            raise SystemExit(f"{name} : aucun score dans {folder}")
        clips[name] = clips.uid.map(parts.drop_duplicates("uid").set_index("uid").score)
        missing = int(clips[name].isna().sum())
        if missing:
            print(f"{name} : {missing} extraits de la liste sans score")
    names = [name for name, _ in scores]
    complete = clips[names].notna().all(axis=1)
    if not complete.all():
        print(f"{int((~complete).sum())} extraits écartés (au moins un score manquant)")
    print(f"{int(complete.sum())} extraits notés par les {len(names)} modèles")
    return clips[complete].reset_index(drop=True)


# ================================================================ report


def verdict(difference: float, bounds: tuple[float, float], seed_gap: float) -> str:
    if difference <= -seed_gap and bounds[1] < 0:
        return "le niveau est un raccourci, le retirer aide"
    if difference >= seed_gap and bounds[0] > 0:
        return "normaliser nuit, le niveau porte de l'information utile"
    return "pas d'effet net au-delà du bruit de graine"


def report(arguments: argparse.Namespace) -> None:
    scores = [parse_score(text) for text in arguments.score]
    names = [name for name, _ in scores]
    if len(set(names)) != len(names):
        raise SystemExit("Deux --score portent le même nom")
    main_pair = parse_pair(arguments.main, "--main")
    gap_pair = parse_pair(arguments.seed_gap, "--seed-gap")
    pairs = [parse_pair(text, "--difference") for text in arguments.difference or []]
    for pair in [main_pair, gap_pair]:
        if pair not in pairs:
            pairs.insert(0 if pair == main_pair else len(pairs), pair)
    for name in {name for pair in pairs for name in pair} - set(names):
        raise SystemExit(f"{name} est dans une différence mais n'a pas de --score")

    clips = wide_scores(Path(arguments.clips), scores)
    output_directory = common.output_subdirectory(arguments, "E13_niveau_entrainement")
    eer_rows, difference_rows = [], []
    for group, _ in finetune_eval.GROUPS:
        frame = finetune_eval.group_rows(clips, group)
        if frame.empty or frame.label.nunique() < 2:
            continue
        point, draws = finetune_eval.eer_draws(frame, names, arguments.n_boot, arguments.seed)
        for name in names:
            lower, upper = finetune_eval.interval(draws[name])
            eer_rows.append({"modele": name, "groupe": group, "extraits": len(frame),
                             "vrais": int((frame.label == 1).sum()), "faux": int((frame.label == 0).sum()),
                             "locuteurs": frame.speaker.nunique(), "eer": point[name],
                             "eer_ic_bas": lower, "eer_ic_haut": upper, "tirages": len(draws)})
        for first, second in pairs:
            lower, upper = finetune_eval.interval(draws[first] - draws[second])
            difference_rows.append({"difference": f"{first} − {second}", "a": first, "b": second, "groupe": group,
                                    "valeur": point[first] - point[second], "ic_bas": lower, "ic_haut": upper,
                                    "tirages": len(draws)})
    eers, differences = pd.DataFrame(eer_rows), pd.DataFrame(difference_rows)
    if VERDICT_GROUP not in set(eers.groupe):
        raise SystemExit("ML-ITW absent de la liste : pas de verdict")
    common.write_csv(eers, output_directory / "eer.csv", index=False)
    common.write_csv(differences, output_directory / "differences.csv", index=False)

    difference_of = differences.set_index(["a", "b", "groupe"])
    main_row = difference_of.loc[(*main_pair, VERDICT_GROUP)]
    seed_gap = abs(float(difference_of.loc[(*gap_pair, VERDICT_GROUP), "valeur"]))
    decision = verdict(float(main_row.valeur), (float(main_row.ic_bas), float(main_row.ic_haut)), seed_gap)
    write_summary(arguments, names, pairs, main_pair, gap_pair, eers, differences, seed_gap, decision)

    table = eers.assign(eer=100 * eers.eer).pivot(index="modele", columns="groupe", values="eer")
    print(table.reindex(index=names, columns=[group for group, _ in finetune_eval.GROUPS if group in set(eers.groupe)])
          .round(1).to_string())
    print(f"{main_pair[0]} − {main_pair[1]} sur ML-ITW, {100 * main_row.valeur:+.1f} "
          f"[{100 * main_row.ic_bas:.1f} ; {100 * main_row.ic_haut:.1f}], écart entre graines {100 * seed_gap:.1f}")
    print(f"Verdict, {decision}")
    print("Écrit dans", output_directory)


def write_summary(arguments: argparse.Namespace, names: list[str], pairs: list[tuple[str, str]],
                  main_pair: tuple[str, str], gap_pair: tuple[str, str], eers: pd.DataFrame,
                  differences: pd.DataFrame, seed_gap: float, decision: str) -> None:
    groups = [(group, title) for group, title in finetune_eval.GROUPS if group in set(eers.groupe)]
    eer_of = eers.set_index(["modele", "groupe"])
    difference_of = differences.set_index(["a", "b", "groupe"])
    first = eer_of.loc[names[0]]
    counts = ", ".join(f"{title} {int(first.loc[group, 'vrais'])} vrais et {int(first.loc[group, 'faux'])} faux / "
                       f"{int(first.loc[group, 'locuteurs'])} locuteurs" for group, title in groups)
    header = " | ".join(title for _, title in groups)
    separator = "|---" * len(groups) + "|"
    eer_lines = [f"| Modèle | {header} |", "|---" + separator]
    for name in names:
        cells = [finetune_eval.with_interval(eer_of.loc[(name, group), "eer"],
                                             (eer_of.loc[(name, group), "eer_ic_bas"], eer_of.loc[(name, group), "eer_ic_haut"]))
                 for group, _ in groups]
        eer_lines.append(f"| {name} | " + " | ".join(cells) + " |")
    difference_lines = [f"| Différence | {header} |", "|---" + separator]
    for pair in pairs:
        cells = [finetune_eval.with_interval(difference_of.loc[(*pair, group), "valeur"],
                                             (difference_of.loc[(*pair, group), "ic_bas"], difference_of.loc[(*pair, group), "ic_haut"]),
                                             sign=True) for group, _ in groups]
        difference_lines.append(f"| {pair[0]} − {pair[1]} | " + " | ".join(cells) + " |")
    main_row = difference_of.loc[(*main_pair, VERDICT_GROUP)]
    sources = "\n".join(f"  - `{name}`, {path}" for name, path in (parse_score(text) for text in arguments.score))
    text = f"""
## Étape 13, partie B, niveau ramené à -23 dBFS à l'entraînement et au scoring

- Extraits, {counts}. ML-ITW, partie diagnostic seulement.
- Dossiers de scores
{sources}
- IC 95 % par bootstrap sur les locuteurs ({arguments.n_boot} tirages demandés, graine {arguments.seed}), les mêmes tirages
  pour tous les modèles d'un groupe, donc les différences sont appariées.
- Règle fixée avant les résultats, sur ML-ITW, {main_pair[0]} − {main_pair[1]} comparé à l'écart entre graines
  |{gap_pair[0]} − {gap_pair[1]}| = {100 * seed_gap:.1f} point(s).

### EER (%)

{chr(10).join(eer_lines)}

### Différences appariées (points d'EER, négatif = le premier modèle fait mieux)

{chr(10).join(difference_lines)}

### Verdict

{main_pair[0]} − {main_pair[1]} sur ML-ITW, {100 * main_row.valeur:+.1f} [{100 * main_row.ic_bas:.1f} ; {100 * main_row.ic_haut:.1f}],
écart entre graines {100 * seed_gap:.1f}. **{decision[0].upper() + decision[1:]}.**
"""
    common.write_summary_fragment(arguments, "131_niveau_entrainement", text)


# ================================================================ main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    report_parser = common.add_common_arguments(commands.add_parser("report"))
    report_parser.add_argument("--clips", required=True, help="extraits.parquet de la liste notée (uid, label, corpus, speaker, language)")
    report_parser.add_argument("--score", action="append", required=True, help="nom=dossier de scores par parts, répétable")
    report_parser.add_argument("--main", required=True, help="comparaison principale a,b (a − b), sur laquelle porte le verdict")
    report_parser.add_argument("--seed-gap", required=True, help="a,b : deux graines de la même recette, mesure du bruit d'entraînement")
    report_parser.add_argument("--difference", action="append", help="autre différence a,b à rapporter, répétable")
    report_parser.add_argument("--n-boot", type=int, default=1000)
    arguments = parser.parse_args()
    common.seed_everything(arguments.seed)
    {"report": report}[arguments.command](arguments)


if __name__ == "__main__":
    main()
