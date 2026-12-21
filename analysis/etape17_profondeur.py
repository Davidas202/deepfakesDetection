"""Étape 17. Profondeur ou AASIST : d'où vient le gain de la coupe à la couche 8 ? (<out>/E17_profondeur/)

Plan 2 x 2, même recette pour les quatre modèles (données C2, 6 376 mises à jour de 12 fichiers, graine 1234, RawBoost
algo 3, quart choisi sur selection.csv), une seule chose change par ligne ou par colonne :

                      tête linéaire                   AASIST de Tak
    couches 1 à 8     coupe8_C2 (étape 9)             coupe8_aasist_C2 (étape 17)
    couches 1 à 24    coupe24_C2 (étape 17)           C2 (étape 7)

  - coupe8_aasist_C2 : truncated_model.py --layers 8 --keep-aasist. Normalisation finale de l'encodeur, projection,
    AASIST et sortie de Tak gardés avec leurs poids ; tout le modèle à lr 1e-6, comme C2.
  - coupe24_C2 : truncated_model.py --layers 24, tête linéaire partie de la sonde l24_scl025 (même recette que la sonde
    l8_scl025 de coupe8_C2), réseau à 1e-6 et tête à 1e-5, comme coupe8_C2.

Comparaisons fixées avant les résultats, appariées, sur ML-ITW (partie diagnostic) :
  - effet d'AASIST à 8 couches       coupe8_aasist_C2 − coupe8_C2
  - effet de la profondeur, linéaire coupe24_C2 − coupe8_C2
  - effet d'AASIST à 24 couches      C2 − coupe24_C2
  - effet de la profondeur, AASIST   C2 − coupe8_aasist_C2
Chacune est jugée contre l'écart entre les deux graines de coupe8_C2 (|coupe8_C2_s2 − coupe8_C2|, 1,4 point) :
  - différence ≥ +écart et IC entièrement au-dessus de 0 : le changement nuit ;
  - différence ≤ −écart et IC entièrement sous 0 : le changement aide ;
  - sinon : pas d'effet net au-delà du bruit de graine.
Lecture d'ensemble, à partir des deux premières (les deux nouvelles cases contre coupe8_C2) :
  - AASIST nuit et la profondeur seule ne change rien : c'est AASIST qui nuit, couper n'aide pas en soi ;
  - AASIST ne change rien et la profondeur nuit : ce sont les couches 9 à 24 qui nuisent, pas AASIST ;
  - les deux nuisent : les deux contribuent ;
  - autre cas : pas de conclusion nette.

Chaque --score nom=chemin est un dossier de scores par parts (part_*.parquet) ou un fichier parquet (uid, score). Seuls
les extraits notés par tous les modèles sont gardés. IC 95 % par bootstrap sur les locuteurs, mêmes tirages pour tous les
modèles d'un groupe (finetune_eval.eer_draws). Fragment resume/170_profondeur.md.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import common
import finetune_eval
from augmentation_finetune import run_lines, wide_scores
from etape12_synthese import parse_models

VERDICT_GROUP = "mlitw"
OUTPUT_DIRECTORY = "E17_profondeur"
SUMMARY_NAME = "170_profondeur"
REQUIRED = ["coupe8_C2", "coupe8_aasist_C2", "coupe24_C2", "C2", "coupe8_C2_s2"]
# (a, b, what a − b measures)
COMPARISONS = [
    ("coupe8_aasist_C2", "coupe8_C2", "AASIST à la place de la tête linéaire, à 8 couches"),
    ("coupe24_C2", "coupe8_C2", "24 couches au lieu de 8, tête linéaire"),
    ("C2", "coupe24_C2", "AASIST à la place de la tête linéaire, à 24 couches"),
    ("C2", "coupe8_aasist_C2", "24 couches au lieu de 8, avec AASIST"),
]
SEED_PAIR = ("coupe8_C2_s2", "coupe8_C2")


def verdict(difference: float, bounds: tuple[float, float], seed_gap: float) -> str:
    if difference >= seed_gap and bounds[0] > 0:
        return "nuit"
    if difference <= -seed_gap and bounds[1] < 0:
        return "aide"
    return "pas d'effet net"


def overall(aasist_at_8: str, depth_linear: str) -> str:
    if aasist_at_8 == "nuit" and depth_linear == "pas d'effet net":
        return "c'est AASIST qui nuit ; couper les couches 9 à 24 n'aide pas en soi"
    if aasist_at_8 == "pas d'effet net" and depth_linear == "nuit":
        return "ce sont les couches 9 à 24 qui nuisent, pas AASIST"
    if aasist_at_8 == "nuit" and depth_linear == "nuit":
        return "AASIST et les couches 9 à 24 nuisent tous les deux"
    return "pas de conclusion nette"


def report(arguments: argparse.Namespace) -> None:
    models = parse_models(arguments.score)
    missing = [name for name in REQUIRED if name not in models]
    if missing:
        raise SystemExit(f"--score manquant pour {missing}")
    names = list(models)
    runs = parse_models(arguments.run or [])
    pairs = [(a, b) for a, b, _ in COMPARISONS] + [SEED_PAIR]

    clips = wide_scores(Path(arguments.clips), models)
    output_directory = common.output_subdirectory(arguments, OUTPUT_DIRECTORY)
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
    seed_gap = abs(float(difference_of.loc[(*SEED_PAIR, VERDICT_GROUP), "valeur"]))
    verdicts = {}
    for a, b, _ in COMPARISONS:
        row = difference_of.loc[(a, b, VERDICT_GROUP)]
        verdicts[(a, b)] = verdict(float(row.valeur), (float(row.ic_bas), float(row.ic_haut)), seed_gap)
    reading = overall(verdicts[COMPARISONS[0][:2]], verdicts[COMPARISONS[1][:2]])
    write_summary(arguments, models, runs, eers, differences, seed_gap, verdicts, reading)

    eer_of = eers[eers.groupe == VERDICT_GROUP].set_index("modele").eer
    print(f"ML-ITW diagnostic, EER (%)\n"
          f"                 linéaire      AASIST\n"
          f"  couches 1-8    {100 * eer_of['coupe8_C2']:6.1f}      {100 * eer_of['coupe8_aasist_C2']:6.1f}\n"
          f"  couches 1-24   {100 * eer_of['coupe24_C2']:6.1f}      {100 * eer_of['C2']:6.1f}")
    for (a, b, label) in COMPARISONS:
        row = difference_of.loc[(a, b, VERDICT_GROUP)]
        print(f"{a} − {b} ({label}) : {100 * row.valeur:+.1f} [{100 * row.ic_bas:.1f} ; {100 * row.ic_haut:.1f}], {verdicts[(a, b)]}")
    print(f"Écart entre graines {100 * seed_gap:.1f}. Lecture d'ensemble : {reading}")
    print("Écrit dans", output_directory)


def write_summary(arguments: argparse.Namespace, models: dict[str, str], runs: dict[str, str], eers: pd.DataFrame,
                  differences: pd.DataFrame, seed_gap: float, verdicts: dict, reading: str) -> None:
    groups = [(group, title) for group, title in finetune_eval.GROUPS if group in set(eers.groupe)]
    eer_of = eers.set_index(["modele", "groupe"])
    difference_of = differences.set_index(["a", "b", "groupe"])
    names = list(models)
    first = eer_of.loc[names[0]]
    counts = ", ".join(f"{title} {int(first.loc[group, 'vrais'])} vrais et {int(first.loc[group, 'faux'])} faux / "
                       f"{int(first.loc[group, 'locuteurs'])} locuteurs" for group, title in groups)

    def cell(name: str) -> str:
        return finetune_eval.with_interval(eer_of.loc[(name, VERDICT_GROUP), "eer"],
                                           (eer_of.loc[(name, VERDICT_GROUP), "eer_ic_bas"], eer_of.loc[(name, VERDICT_GROUP), "eer_ic_haut"]))

    header = " | ".join(title for _, title in groups)
    separator = "|---" * len(groups) + "|"
    eer_lines = [f"| Modèle | {header} |", "|---" + separator]
    for name in names:
        cells = [finetune_eval.with_interval(eer_of.loc[(name, group), "eer"],
                                             (eer_of.loc[(name, group), "eer_ic_bas"], eer_of.loc[(name, group), "eer_ic_haut"]))
                 for group, _ in groups]
        eer_lines.append(f"| {name} | " + " | ".join(cells) + " |")
    difference_lines = [f"| Différence | Ce qui change | {header} |", "|---|---" + separator]
    for a, b, label in COMPARISONS + [(*SEED_PAIR, "deux graines de coupe8_C2 (bruit)")]:
        cells = [finetune_eval.with_interval(difference_of.loc[(a, b, group), "valeur"],
                                             (difference_of.loc[(a, b, group), "ic_bas"], difference_of.loc[(a, b, group), "ic_haut"]),
                                             sign=True) for group, _ in groups]
        difference_lines.append(f"| {a} − {b} | {label} | " + " | ".join(cells) + " |")
    verdict_lines = []
    for a, b, label in COMPARISONS:
        row = difference_of.loc[(a, b, VERDICT_GROUP)]
        verdict_lines.append(f"- {label} ({a} − {b}) : {100 * row.valeur:+.1f} [{100 * row.ic_bas:.1f} ; "
                             f"{100 * row.ic_haut:.1f}], **{verdicts[(a, b)]}**.")
    sources = "\n".join(f"  - `{name}`, {path}" for name, path in models.items())
    run_text = ("\n- Runs\n" + "\n".join(run_lines(runs))) if runs else ""
    text = f"""
## Étape 17, profondeur ou AASIST, plan 2 x 2

- Extraits, {counts}. ML-ITW, partie diagnostic seulement.
- Même recette pour les quatre modèles (données C2, 6 376 mises à jour de 12 fichiers, graine 1234, RawBoost algo 3,
  quart choisi sur selection.csv). Tête linéaire partie de la sonde de sa couche (l8_scl025, l24_scl025), réseau à 1e-6
  et tête à 1e-5. Avec AASIST, les poids de Tak, tout le modèle à 1e-6.
- Dossiers de scores
{sources}{run_text}
- IC 95 % par bootstrap sur les locuteurs ({arguments.n_boot} tirages demandés, graine {arguments.seed}), mêmes tirages
  pour tous les modèles d'un groupe, donc les différences sont appariées. Seuil, l'écart entre les deux graines de
  coupe8_C2, {100 * seed_gap:.1f} point(s).

### ML-ITW diagnostic, EER (%)

| | Tête linéaire | AASIST de Tak |
|---|---|---|
| Couches 1 à 8 | {cell('coupe8_C2')} (coupe8_C2) | {cell('coupe8_aasist_C2')} (coupe8_aasist_C2) |
| Couches 1 à 24 | {cell('coupe24_C2')} (coupe24_C2) | {cell('C2')} (C2) |

### EER par groupe (%)

{chr(10).join(eer_lines)}

### Différences appariées (points d'EER, positif = le premier modèle fait moins bien)

{chr(10).join(difference_lines)}

### Verdicts (règle fixée avant les résultats, ML-ITW)

{chr(10).join(verdict_lines)}

**Lecture d'ensemble, {reading}.**
"""
    common.write_summary_fragment(arguments, SUMMARY_NAME, text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    report_parser = common.add_common_arguments(commands.add_parser("report"))
    report_parser.add_argument("--clips", required=True, help="extraits.parquet de la liste notée (uid, label, corpus, speaker, language)")
    report_parser.add_argument("--score", action="append", required=True,
                               help=f"nom=dossier ou fichier de scores, répétable ; requis : {', '.join(REQUIRED)}")
    report_parser.add_argument("--run", action="append", help="nom=run.json d'un run, rappelé dans le rapport, répétable")
    report_parser.add_argument("--n-boot", type=int, default=1000)
    arguments = parser.parse_args()
    common.seed_everything(arguments.seed)
    {"report": report}[arguments.command](arguments)


if __name__ == "__main__":
    main()
