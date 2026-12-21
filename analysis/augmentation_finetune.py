"""Étape 14. L'augmentation de David aide-t-elle notre meilleur modèle ? (<out>/E14_augmentation/)

Les deux runs partent du même modèle, c8_mlp_comite : le réseau de coupe8_C2 (étape 9) et, à la place de sa tête
linéaire, le comité des MLP de l'étape 11 posé dessus (truncated_model.py --committee-heads-file), qui note au départ
exactement comme c8_mlp_comite. Ils refont ensuite la recette de coupe8_C2 (données C2, 6 376 mises à jour, même graine,
donc les mêmes fichiers dans le même ordre, quart choisi sur selection.csv sans augmentation), réseau et tête entraînés
ensemble. Une seule différence :

  - le témoin garde RawBoost (algo 3), comme coupe8_C2 ;
  - le run augmenté prend les augmentations de David à la place (train_mirror.py --algo 0 --noise-bank --rir-bank,
    réglages de scripts/train_aug.py).

La comparaison principale, fixée avant les résultats, est appariée et porte sur ML-ITW (partie diagnostic) :

  augmenté − témoin

Le bruit d'entraînement est l'écart entre les deux graines de coupe8_C2 de l'étape 12 (|coupe8_C2_s2 − coupe8_C2|,
1,4 point sur ML-ITW). Verdict :
  - différence ≤ −écart et IC entièrement sous 0 : l'augmentation de David aide ;
  - différence ≥ +écart et IC entièrement au-dessus de 0 : l'augmentation de David nuit ;
  - sinon : pas d'effet net au-delà du bruit de graine.

Chaque --score nom=chemin est un dossier de scores par parts (part_*.parquet) ou un fichier parquet (uid, score).
Seuls les extraits notés par tous les modèles sont gardés. IC 95 % par bootstrap sur les locuteurs, les mêmes tirages
pour tous les modèles d'un groupe (finetune_eval.eer_draws), donc les différences sont appariées. Avec --run nom=run.json,
le rapport rappelle aussi, pour chaque run, le quart retenu, les EER de sélection et les fichiers vus.
Fragment resume/140_augmentation.md.

Exemple :
  python analysis/augmentation_finetune.py report --out <drive>/etape14/evaluation --clips <...>/extraits.parquet \\
      --score c8_mlp_aug=<...> --score c8_mlp_temoin=<...> --score c8_mlp_comite=<...> \\
      --score coupe8_C2=<...> --score coupe8_C2_s2=<...> \\
      --main c8_mlp_aug,c8_mlp_temoin --seed-gap coupe8_C2_s2,coupe8_C2 \\
      --difference c8_mlp_aug,c8_mlp_comite --difference c8_mlp_temoin,c8_mlp_comite \\
      --run c8_mlp_aug=<...>/run.json --run c8_mlp_temoin=<...>/run.json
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
OUTPUT_DIRECTORY = "E14_augmentation"
SUMMARY_NAME = "140_augmentation"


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
        return "l'augmentation de David aide"
    if difference >= seed_gap and bounds[0] > 0:
        return "l'augmentation de David nuit"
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
## Étape 14, augmentation de David pendant le fine-tuning de c8_mlp_comite

- Extraits, {counts}. ML-ITW, partie diagnostic seulement.
- Les deux runs partent de c8_mlp_comite (réseau de coupe8_C2, tête comité des MLP de l'étape 11, entraînés ensemble)
  et refont la recette de coupe8_C2 avec la même graine. Seule différence, RawBoost (témoin) ou les augmentations de
  David à sa place (augmenté). Quart choisi sur selection.csv, jamais augmenté.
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
