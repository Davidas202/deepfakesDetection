"""Étape 15. Partie finale d'ML-ITW et ML-ITW complet pour les meilleurs modèles (<out>/E15_finale/).

Deux tableaux, avec les mêmes règles que les étapes 7 à 14 (finetune_eval.eer_draws : IC 95 % par bootstrap sur les
locuteurs, 1000 tirages, graine 7030, les mêmes tirages pour tous les modèles d'un groupe, donc les différences sont
appariées) :

  - finale   : la partie finale d'ML-ITW seule (7 479 extraits, 70 locuteurs), jamais lue avant cette étape
               sauf pour T et C1 à l'étape 7 ;
  - complet  : partie diagnostic + partie finale (24 529 extraits, 180 locuteurs), le chiffre comparable à la
               référence [8] de la proposition.

Chaque groupe est rapporté en entier, en anglais et en autres langues (finetune_eval.group_rows).

Entrées
  --final-clips       extraits.parquet de la partie finale (écrit par finetune_eval.py score)
  --diagnostic-clips  extraits.parquet de la partie diagnostic (étape 13, celui des rapports 140 et 141)
  --final nom=chemin  scores d'un modèle sur la partie finale (dossier part_*.parquet ou fichier uid, score), répétable
  --diagnostic nom=chemin  scores du même modèle sur la partie diagnostic, répétable
  --probability nom   les scores diagnostic de ce modèle sont des probabilités (c8_mlp_comite de l'étape 12) :
                      convertis en logits pour être sur la même échelle que ses scores de la partie finale
                      (le modèle de départ de l'étape 14 renvoie le logit de la moyenne des probabilités)
  --difference a,b    différence appariée a − b, répétable

Un modèle sans --diagnostic n'est que dans le tableau « finale ». Seuls les extraits notés par tous les modèles d'un
tableau sont gardés (le nombre écarté est affiché). Le script refuse un modèle dont les scores des deux parties ne sont
pas sur la même échelle (probabilités d'un côté, logits de l'autre), puisque l'EER du complet n'aurait alors pas de sens.

Sorties : <out>/E15_finale/eer.csv, differences.csv, et <out>/resume/150_finale.md.

Exemple :
  python analysis/etape15_finale.py --out <drive>/etape15/evaluation \\
      --final-clips <...>/evaluation_finale/extraits.parquet --diagnostic-clips <...>/evaluation/extraits.parquet \\
      --final c8_mlp_temoin=<...> --diagnostic c8_mlp_temoin=<...> --final c8_mlp_comite=<...> \\
      --diagnostic c8_mlp_comite=<...>/c8_mlp_comite.parquet --probability c8_mlp_comite \\
      --difference c8_mlp_temoin,c8_mlp_comite
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
import finetune_eval  # noqa: E402

OUTPUT_DIRECTORY = "E15_finale"
SUMMARY_NAME = "150_finale"
MLITW_GROUPS = [("mlitw", "ML-ITW"), ("mlitw_anglais", "ML-ITW anglais"), ("mlitw_autres", "ML-ITW autres langues")]
TABLES = [("finale", "partie finale"), ("complet", "complet (diagnostic + finale)")]
EXPECTED = {"finale": 7479, "complet": 17050 + 7479}



# ================================================================ reading


def parse_named(specifications: list[str] | None, option: str) -> dict[str, str]:
    named = {}
    for specification in specifications or []:
        name, separator, path = specification.partition("=")
        if not separator or not name or not path:
            raise SystemExit(f"{option} mal écrit : {specification} (attendu nom=chemin)")
        if name in named:
            raise SystemExit(f"{option} {name} donné deux fois")
        named[name] = path
    return named


def parse_pair(text: str) -> tuple[str, str]:
    first, separator, second = text.partition(",")
    if not separator or not first or not second:
        raise SystemExit(f"--difference mal écrit : {text} (attendu a,b)")
    return first, second


# uid -> score of a scores folder (part_*.parquet) or file (uid, score)
def read_scores(path: str | Path) -> pd.Series:
    path = Path(path)
    if path.is_dir():
        frame = common.read_cached_parts(path)
        if frame is None:
            raise SystemExit(f"Aucune part_*.parquet dans {path}")
    elif path.exists():
        frame = pd.read_parquet(path)
    else:
        raise SystemExit(f"Scores absents : {path}")
    frame = frame[["uid", "score"]].drop_duplicates("uid")
    return frame.assign(uid=frame.uid.astype(str)).set_index("uid").score.astype(float)


def probability_to_logit(scores: pd.Series) -> pd.Series:
    clipped = scores.clip(1e-7, 1 - 1e-7)
    return np.log(clipped / (1 - clipped))


def looks_like_probabilities(scores: pd.Series) -> bool:
    return bool(scores.min() >= 0 and scores.max() <= 1)


# One row per clip, one column per model; only the clips every model has scored
def wide(clips: pd.DataFrame, scores: dict[str, pd.Series], table: str) -> pd.DataFrame:
    clips = clips[clips.corpus == "mlitw"].copy()
    clips["uid"] = clips.uid.astype(str)
    for name, series in scores.items():
        clips[name] = clips.uid.map(series)
        missing = int(clips[name].isna().sum())
        if missing:
            print(f"[{table}] {name} : {missing} extraits sans score")
    complete = clips[list(scores)].notna().all(axis=1)
    if not complete.all():
        print(f"[{table}] {int((~complete).sum())} extraits écartés (au moins un score manquant)")
    kept = clips[complete].reset_index(drop=True)
    print(f"[{table}] {len(kept)} extraits / {kept.speaker.nunique()} locuteurs notés par les {len(scores)} modèles"
          f" (attendu {EXPECTED[table]})")
    return kept


def build_tables(arguments: argparse.Namespace) -> dict[str, tuple[pd.DataFrame, list[str]]]:
    final_paths = parse_named(arguments.final, "--final")
    diagnostic_paths = parse_named(arguments.diagnostic, "--diagnostic")
    unknown = (set(diagnostic_paths) | set(arguments.probability or [])) - set(final_paths)
    if unknown:
        raise SystemExit(f"{sorted(unknown)} sans --final")
    final_clips = pd.read_parquet(arguments.final_clips)
    diagnostic_clips = pd.read_parquet(arguments.diagnostic_clips)
    final_clips = final_clips[final_clips.corpus == "mlitw"]
    diagnostic_clips = diagnostic_clips[diagnostic_clips.corpus == "mlitw"]
    shared_speakers = set(final_clips.speaker) & set(diagnostic_clips.speaker)
    if shared_speakers:
        raise SystemExit(f"Locuteurs dans les deux parties : {sorted(shared_speakers)[:5]}")
    if set(final_clips.uid.astype(str)) & set(diagnostic_clips.uid.astype(str)):
        raise SystemExit("Des uid sont dans les deux parties")

    final_scores = {name: read_scores(path) for name, path in final_paths.items()}
    tables = {"finale": (wide(final_clips, final_scores, "finale"), list(final_scores))}

    complete_scores = {}
    for name, path in diagnostic_paths.items():
        diagnostic = read_scores(path)
        if name in (arguments.probability or []):
            if not looks_like_probabilities(diagnostic):
                raise SystemExit(f"{name} : --probability, mais ses scores diagnostic sortent de [0, 1]")
            diagnostic = probability_to_logit(diagnostic)
        final = final_scores[name]
        if looks_like_probabilities(final) != looks_like_probabilities(diagnostic):
            raise SystemExit(f"{name} : une partie en probabilités, l'autre en logits (voir --probability)")
        combined = pd.concat([diagnostic, final])
        complete_scores[name] = combined[~combined.index.duplicated()]
    if complete_scores:
        both_parts = pd.concat([diagnostic_clips, final_clips], ignore_index=True)
        tables["complet"] = (wide(both_parts, complete_scores, "complet"), list(complete_scores))
    return tables



# ================================================================ report


def report(arguments: argparse.Namespace) -> None:
    tables = build_tables(arguments)
    pairs = [parse_pair(text) for text in arguments.difference or []]
    output_directory = Path(arguments.out) / OUTPUT_DIRECTORY
    output_directory.mkdir(parents=True, exist_ok=True)
    eer_rows, difference_rows = [], []
    for table, (clips, names) in tables.items():
        for group, _ in MLITW_GROUPS:
            frame = finetune_eval.group_rows(clips, group)
            if frame.empty or frame.label.nunique() < 2:
                continue
            point, draws = finetune_eval.eer_draws(frame, names, arguments.n_boot, arguments.seed)
            for name in names:
                lower, upper = finetune_eval.interval(draws[name])
                eer_rows.append({"tableau": table, "modele": name, "groupe": group, "extraits": len(frame),
                                 "vrais": int((frame.label == 1).sum()), "faux": int((frame.label == 0).sum()),
                                 "locuteurs": frame.speaker.nunique(), "eer": point[name],
                                 "eer_ic_bas": lower, "eer_ic_haut": upper, "tirages": len(draws)})
            for first, second in pairs:
                if first not in names or second not in names:
                    continue
                lower, upper = finetune_eval.interval(draws[first] - draws[second])
                difference_rows.append({"tableau": table, "difference": f"{first} − {second}", "a": first, "b": second,
                                        "groupe": group, "valeur": point[first] - point[second],
                                        "ic_bas": lower, "ic_haut": upper, "tirages": len(draws)})
    eers, differences = pd.DataFrame(eer_rows), pd.DataFrame(difference_rows)
    common.write_csv(eers, output_directory / "eer.csv", index=False)
    common.write_csv(differences, output_directory / "differences.csv", index=False)
    text = summary(arguments, tables, eers, differences)
    summary_directory = Path(arguments.out) / "resume"
    summary_directory.mkdir(parents=True, exist_ok=True)
    (summary_directory / f"{SUMMARY_NAME}.md").write_text(text)
    print(text)


def cell(value: float, lower: float, upper: float, sign: bool = False) -> str:
    return finetune_eval.with_interval(value, (lower, upper), sign=sign)


def summary(arguments, tables, eers: pd.DataFrame, differences: pd.DataFrame) -> str:
    lines = ["## Étape 15, partie finale d'ML-ITW et ML-ITW complet", "",
             f"- IC 95 % par bootstrap sur les locuteurs ({arguments.n_boot} tirages demandés, graine {arguments.seed}), "
             "les mêmes tirages pour tous les modèles d'un tableau, donc les différences sont appariées.",
             "- Entrée identique à eval_eer.py (pas de RawBoost, répétition jusqu'à 64 600 échantillons).",
             ]
    for name in arguments.probability or []:
        lines.append(f"- {name} : scores diagnostic en probabilités, passés en logits pour le complet. Sur la partie finale, "
                     "noté par le modèle de départ de l'étape 14 (réseau de coupe8_C2 et tête comité), qui redonne ses "
                     "probabilités à l'écart du GPU près.")
    lines.append("")
    for table, title in TABLES:
        if table not in tables:
            continue
        part = eers[eers.tableau == table]
        if part.empty:
            continue
        names = tables[table][1]
        groups = [(group, label) for group, label in MLITW_GROUPS if group in set(part.groupe)]
        of = part.set_index(["modele", "groupe"])
        effectifs = ", ".join(f"{label} {int(of.loc[(names[0], group), 'extraits'])} extraits "
                              f"({int(of.loc[(names[0], group), 'vrais'])} vrais) / "
                              f"{int(of.loc[(names[0], group), 'locuteurs'])} locuteurs" for group, label in groups)
        lines += [f"### EER (%), ML-ITW {title}", "", f"- Extraits : {effectifs}.", "",
                  "| Modèle | " + " | ".join(label for _, label in groups) + " |",
                  "|---" * (len(groups) + 1) + "|"]
        for name in names:
            cells = [cell(of.loc[(name, group), "eer"], of.loc[(name, group), "eer_ic_bas"], of.loc[(name, group), "eer_ic_haut"])
                     for group, _ in groups]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")
        part_differences = differences[differences.tableau == table] if not differences.empty else differences
        if not part_differences.empty:
            dof = part_differences.set_index(["difference", "groupe"])
            lines += [f"### Différences appariées, ML-ITW {title} (points d'EER, négatif = le premier modèle fait mieux)", "",
                      "| Différence | " + " | ".join(label for _, label in groups) + " |",
                      "|---" * (len(groups) + 1) + "|"]
            for difference in dict.fromkeys(part_differences.difference):
                cells = [cell(dof.loc[(difference, group), "valeur"], dof.loc[(difference, group), "ic_bas"],
                              dof.loc[(difference, group), "ic_haut"], sign=True)
                         if (difference, group) in dof.index else "—" for group, _ in groups]
                lines.append(f"| {difference} | " + " | ".join(cells) + " |")
            lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--final-clips", required=True)
    parser.add_argument("--diagnostic-clips", required=True)
    parser.add_argument("--final", action="append", required=True, help="nom=scores sur la partie finale, répétable")
    parser.add_argument("--diagnostic", action="append", help="nom=scores sur la partie diagnostic, répétable")
    parser.add_argument("--probability", action="append", help="nom dont les scores diagnostic sont des probabilités")
    parser.add_argument("--difference", action="append", help="a,b : différence appariée a − b, répétable")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=common.SEED)
    arguments = parser.parse_args()
    common.seed_everything(arguments.seed)
    report(arguments)


if __name__ == "__main__":
    main()
