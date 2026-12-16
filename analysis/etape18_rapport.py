"""Étape 18. Couper à 24 couches au lieu de 8 aide-t-il avec la recette du témoin ? (<out>/E18_coupe24_mlp/)

c24_mlp_temoin refait exactement la recette de c8_mlp_temoin (étape 14) avec 24 couches au lieu de 8 : départ du réseau de
coupe24_C2 (étape 17) avec, à la place de sa tête linéaire, un comité de 25 MLP (5 graines x 5 tirages, 256 unités,
alpha 0,1) entraînés sur sa couche 24 figée, puis fine-tuning de bout en bout sur C2 (6 376 mises à jour, graine 1234,
RawBoost algo 3, réseau 1e-6, tête 1e-5, quart choisi sur selection.csv sans ML-ITW).

Comparaison principale fixée avant les résultats, appariée, sur ML-ITW (partie diagnostic) :

  c24_mlp_temoin − c8_mlp_temoin

Bruit d'entraînement : |coupe8_C2_s2 − coupe8_C2| (1,4 point). Verdict :
  - différence ≤ −écart et IC entièrement sous 0 : 24 couches font mieux que 8 ;
  - différence ≥ +écart et IC entièrement au-dessus de 0 : 24 couches font moins bien que 8 ;
  - sinon : pas d'effet net au-delà du bruit de graine.

Même interface que augmentation_finetune.py report. Fragment resume/180_coupe24_mlp.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import common
import finetune_eval
from etape12_synthese import parse_models, read_scores
from level_retrain import parse_pair

VERDICT_GROUP = "mlitw"
OUTPUT_DIRECTORY = "E18_coupe24_mlp"
SUMMARY_NAME = "180_coupe24_mlp"


# One row per clip of --clips, one column per model; only clips every model has scored.
def wide_scores(clips_path: Path, models: dict[str, str]) -> pd.DataFrame:
    clips = pd.read_parquet(clips_path)
    for name, path in models.items():
        clips[name] = clips.uid.astype(str).map(read_scores(path).assign(uid=lambda frame: frame.uid.astype(str)).set_index("uid").score)
        missing = int(clips[name].isna().sum())
        if missing:
            print(f"{name} : {missing} extraits de la liste sans score")
    complete = clips[list(models)].notna().all(axis=1)
    if not complete.all():
        print(f"{int((~complete).sum())} extraits écartés (au moins un score manquant)")
    print(f"{int(complete.sum())} extraits notés par les {len(models)} modèles")
    return clips[complete].reset_index(drop=True)


# Verdict of the rule fixed before the results (see the module docstring)
def verdict(difference: float, bounds: tuple[float, float], seed_gap: float) -> str:
    if difference <= -seed_gap and bounds[1] < 0:
        return "24 couches font mieux que 8"
    if difference >= seed_gap and bounds[0] > 0:
        return "24 couches font moins bien que 8"
    return "pas d'effet net au-delà du bruit de graine"


# Quarter kept, selection EERs and files seen of each run.json given by --run
def run_lines(runs: dict[str, str]) -> list[str]:
    lines = []
    for name, path in runs.items():
        record = json.loads(Path(path).read_text())
        arguments = record.get("arguments", {})
        selection = ", ".join(f"q{entry['quarter']} {entry['eer_all']:.2f}" for entry in record.get("selection", []))
        best = record.get("best") or {}
        augmentation = "aucune" if arguments.get("noise_bank", "None") == "None" and arguments.get("rir_bank", "None") == "None" \
            else (f"bruits p {arguments.get('p_noise')} ({arguments.get('snr_min')}-{arguments.get('snr_max')} dB), "
                  f"réverbération p {arguments.get('p_rir')}, codec p {arguments.get('p_codec')}")
        lines.append(f"  - `{name}`, RawBoost algo {arguments.get('algo')}, augmentation {augmentation}, graine "
                     f"{arguments.get('seed')}, {record.get('gpu')}. EER de sélection (%) {selection}, quart retenu "
                     f"{best.get('quarter', '-')}. Fichiers vus {record.get('files_seen')}.")
    return lines


# EER of every model and paired differences per group, same bootstrap draws for all, then the verdict on ML-ITW
def report(arguments: argparse.Namespace) -> None:
    models = parse_models(arguments.score)
    names = list(models)
    runs = parse_models(arguments.run or [])
    main_pair = parse_pair(arguments.main, "--main")
    gap_pair = parse_pair(arguments.seed_gap, "--seed-gap")
    pairs = [parse_pair(text, "--difference") for text in arguments.difference or []]
    pairs = [main_pair] + [pair for pair in pairs if pair not in (main_pair, gap_pair)] + [gap_pair]
    for name in {name for pair in pairs for name in pair} - set(names):
        raise SystemExit(f"{name} est dans une différence mais n'a pas de --score")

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
    main_row = difference_of.loc[(*main_pair, VERDICT_GROUP)]
    seed_gap = abs(float(difference_of.loc[(*gap_pair, VERDICT_GROUP), "valeur"]))
    decision = verdict(float(main_row.valeur), (float(main_row.ic_bas), float(main_row.ic_haut)), seed_gap)
    write_summary(arguments, models, runs, pairs, main_pair, gap_pair, eers, differences, seed_gap, decision)

    table = eers.assign(eer=100 * eers.eer).pivot(index="modele", columns="groupe", values="eer")
    print(table.reindex(index=names, columns=[group for group, _ in finetune_eval.GROUPS if group in set(eers.groupe)])
          .round(1).to_string())
    print(f"{main_pair[0]} − {main_pair[1]} sur ML-ITW, {100 * main_row.valeur:+.1f} "
          f"[{100 * main_row.ic_bas:.1f} ; {100 * main_row.ic_haut:.1f}], écart entre graines {100 * seed_gap:.1f}")
    print(f"Verdict, {decision}")
    print("Écrit dans", output_directory)


# Fragment resume/140_augmentation.md, in the style of resume.md
def write_summary(arguments: argparse.Namespace, models: dict[str, str], runs: dict[str, str],
                  pairs: list[tuple[str, str]], main_pair: tuple[str, str], gap_pair: tuple[str, str],
                  eers: pd.DataFrame, differences: pd.DataFrame, seed_gap: float, decision: str) -> None:
    groups = [(group, title) for group, title in finetune_eval.GROUPS if group in set(eers.groupe)]
    eer_of = eers.set_index(["modele", "groupe"])
    difference_of = differences.set_index(["a", "b", "groupe"])
    names = list(models)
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
    sources = "\n".join(f"  - `{name}`, {path}" for name, path in models.items())
    run_text = ("\n- Runs\n" + "\n".join(run_lines(runs))) if runs else ""
    text = f"""
## Étape 18, recette du témoin à 24 couches (c24_mlp_temoin) contre 8 couches (c8_mlp_temoin)

- Extraits, {counts}. ML-ITW, partie diagnostic seulement.
- c24_mlp_temoin part du réseau de coupe24_C2 (étape 17) avec un comité de 25 MLP entraînés sur sa couche 24 figée,
  puis refait la recette de c8_mlp_temoin (C2, 6 376 mises à jour, graine 1234, RawBoost algo 3, réseau 1e-6, tête 1e-5).
  Seule différence avec c8_mlp_temoin, 24 couches au lieu de 8. Quart choisi sur selection.csv, sans ML-ITW.
- Dossiers de scores
{sources}{run_text}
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
    common.write_summary_fragment(arguments, SUMMARY_NAME, text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    report_parser = common.add_common_arguments(commands.add_parser("report"))
    report_parser.add_argument("--clips", required=True, help="extraits.parquet de la liste notée (uid, label, corpus, speaker, language)")
    report_parser.add_argument("--score", action="append", required=True, help="nom=dossier ou fichier de scores, répétable")
    report_parser.add_argument("--main", required=True, help="comparaison principale a,b (a − b), sur laquelle porte le verdict")
    report_parser.add_argument("--seed-gap", required=True, help="a,b : deux graines de la même recette, mesure du bruit d'entraînement")
    report_parser.add_argument("--difference", action="append", help="autre différence a,b à rapporter, répétable")
    report_parser.add_argument("--run", action="append", help="nom=run.json d'un run, rappelé dans le rapport, répétable")
    report_parser.add_argument("--n-boot", type=int, default=1000)
    arguments = parser.parse_args()
    common.seed_everything(arguments.seed)
    {"report": report}[arguments.command](arguments)


if __name__ == "__main__":
    main()
