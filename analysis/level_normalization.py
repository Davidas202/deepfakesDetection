"""Étape 13, partie A. Does the RMS level normalization of step 5 help the fine-tuned models? (<out>/E13_niveau/)

Reads the scores of analysis/finetune_eval.py score on the same list, once without (scores/<list name>/) and once
with --level-dbfs (scores/<list name>_niveau/), for --models. Per model and group (ML-ITW diagnostic, English and
other languages, In-the-Wild, SpoofCeleb eval, ASVspoof eval): EER with its 95 % interval (bootstrap over speakers,
--n-boot draws), and the paired difference "with normalization - without". The draws are drawn once per group and
shared by every model and both inputs, so all the differences are paired. Only clips scored by every model in both
folders are kept. Numbers only. Fragment resume/130_niveau.md.

--seed-means name=prefix: a committee of MLP heads, one model per network seed (<prefix>_s<seed>, scored by
linear_head.py score), as etape12_synthese.py committee: its score is the mean of the bona fide probabilities of its
seeds. c8_mlp_comite of step 12 is the committee of the 5 heads l8_scl025_mlp_s* of head_ablation.py capacity on the
frozen network of coupe8_C2. The committee is the main line of the tables, the seeds are reported apart.

Example:
  python analysis/level_normalization.py report --out <drive>/etape13/evaluation --models depart,C1,coupe8_C2 \
      --seed-means c8_mlp_comite=c8_l8_scl025_mlp
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import common
import finetune_eval


NORMALIZED_SUFFIX = "_niveau"



# ================================================================ scores


# Scores of one model in one scores folder, indexed by uid (None if the model was not scored there).
def model_scores(scores_directory: Path, name: str) -> pd.Series | None:
    parts = common.read_cached_parts(scores_directory / name) if (scores_directory / name).is_dir() else None
    if parts is None:
        return None
    return parts.drop_duplicates("uid").set_index("uid").score


# Models <prefix>_s<seed> scored in the folder, ordered by seed.
def seed_models(scores_directory: Path, prefix: str) -> list[str]:
    pattern = re.compile(rf"^{re.escape(prefix)}_s(\d+)$")
    found = [(int(match.group(1)), path.name) for path in scores_directory.iterdir()
             if path.is_dir() and (match := pattern.match(path.name))]
    if not found:
        raise SystemExit(f"Aucune graine {prefix}_s<graine> dans {scores_directory}")
    return [name for _, name in sorted(found)]


# Score of a committee: mean of the bona fide probabilities of its seeds (one column per seed), as
# etape12_synthese.py committee (step 12), so that the committee without normalization is c8_mlp_comite itself.
def committee_score(probabilities: pd.DataFrame) -> pd.Series:
    return pd.Series(probabilities.to_numpy(dtype=np.float64).mean(axis=1), index=probabilities.index)


# {committee name: seed prefix} from "name=prefix,name=prefix".
def parse_committees(text: str) -> dict[str, str]:
    committees = {}
    for specification in filter(None, text.split(",")):
        name, separator, prefix = specification.partition("=")
        if not separator or not name or not prefix:
            raise SystemExit(f"--seed-means mal écrit : {specification} (attendu nom=préfixe)")
        committees[name] = prefix
    return committees


# One row per clip, one column per model and input: <model> without normalization, <model>_niveau with it.
def paired_scores(arguments: argparse.Namespace, models: list[str]) -> tuple[pd.DataFrame, list[str], float]:
    scores_root = common.output_subdirectory(arguments, "E7_finetuning", "scores")
    plain_directory = scores_root / arguments.list_name
    normalized_directory = scores_root / f"{arguments.list_name}{NORMALIZED_SUFFIX}"
    clips = pd.read_parquet(plain_directory / "extraits.parquet")
    normalized_clips = pd.read_parquet(normalized_directory / "extraits.parquet")
    if set(clips.uid) != set(normalized_clips.uid):
        raise SystemExit(f"Les deux dossiers n'ont pas la même liste d'extraits ({len(clips)} contre {len(normalized_clips)})")
    level_dbfs = json.loads((normalized_directory / "normalisation.json").read_text())["level_dbfs"]

    columns = []
    for name in models:
        for directory, column in ((plain_directory, name), (normalized_directory, name + NORMALIZED_SUFFIX)):
            scores = model_scores(directory, name)
            if scores is None:
                raise SystemExit(f"{name} n'a pas de scores dans {directory}")
            clips[column] = clips.uid.map(scores)
            columns.append(column)
    complete = clips[columns].notna().all(axis=1)
    for column in columns:
        missing = int(clips[column].isna().sum())
        if missing:
            print(f"{column} : {missing} extraits sans score")
    if not complete.all():
        print(f"{int((~complete).sum())} extraits écartés (au moins un score manquant)")
    return clips[complete].reset_index(drop=True), columns, level_dbfs



# ================================================================ report


# Rows of eer.csv: EER and interval of each name, without and with normalization, on one group.
def eer_rows_of(names: list[str], frame: pd.DataFrame, group: str, point: pd.Series, draws: pd.DataFrame) -> list[dict]:
    rows = []
    for name in names:
        for column, normalized in ((name, False), (name + NORMALIZED_SUFFIX, True)):
            lower, upper = finetune_eval.interval(draws[column])
            rows.append({"modele": name, "normalisation": normalized, "groupe": group, "extraits": len(frame),
                         "vrais": int((frame.label == 1).sum()), "faux": int((frame.label == 0).sum()),
                         "locuteurs": frame.speaker.nunique(), "eer": point[column],
                         "eer_ic_bas": lower, "eer_ic_haut": upper, "tirages": len(draws)})
    return rows


# Rows of differences.csv: paired difference with normalization - without of each name, on one group.
def difference_rows_of(names: list[str], group: str, point: pd.Series, draws: pd.DataFrame) -> list[dict]:
    rows = []
    for name in names:
        lower, upper = finetune_eval.interval(draws[name + NORMALIZED_SUFFIX] - draws[name])
        rows.append({"modele": name, "groupe": group, "difference": point[name + NORMALIZED_SUFFIX] - point[name],
                     "ic_bas": lower, "ic_haut": upper, "tirages": len(draws)})
    return rows


# EER per model, input and group, and the paired difference with normalization - without, with the same draws for
# every column of a group (the runs, the MLP seeds and their means).
def report(arguments: argparse.Namespace) -> None:
    models = arguments.models.split(",") if arguments.models else []
    committees = parse_committees(arguments.seed_means or "")
    plain_directory = common.output_subdirectory(arguments, "E7_finetuning", "scores", arguments.list_name)
    seeds_of = {name: seed_models(plain_directory, prefix) for name, prefix in committees.items()}
    seeds = [seed for name in committees for seed in seeds_of[name]]
    clips, columns, level_dbfs = paired_scores(arguments, models + seeds)
    for name in committees:
        for suffix in ("", NORMALIZED_SUFFIX):
            clips[name + suffix] = committee_score(clips[[seed + suffix for seed in seeds_of[name]]])
            columns.append(name + suffix)
    main_names = models + list(committees)
    output_directory = common.output_subdirectory(arguments, "E13_niveau")

    eer_rows, difference_rows = [], []
    for group, _ in finetune_eval.GROUPS:
        frame = finetune_eval.group_rows(clips, group)
        if frame.empty or frame.label.nunique() < 2:
            continue
        point, draws = finetune_eval.eer_draws(frame, columns, arguments.n_boot, arguments.seed)
        eer_rows += eer_rows_of(main_names + seeds, frame, group, point, draws)
        difference_rows += difference_rows_of(main_names + seeds, group, point, draws)

    eers, differences = pd.DataFrame(eer_rows), pd.DataFrame(difference_rows)
    common.write_csv(eers, output_directory / "eer.csv", index=False)
    common.write_csv(differences, output_directory / "differences.csv", index=False)
    write_summary(arguments, main_names, seeds_of, eers, differences, level_dbfs)
    table = eers.assign(eer=100 * eers.eer).pivot(index=["modele", "normalisation"], columns="groupe", values="eer")
    rows = pd.MultiIndex.from_product([main_names + seeds, [False, True]], names=["modele", "normalisation"])
    print(table.reindex(index=rows, columns=[group for group, _ in finetune_eval.GROUPS if group in set(eers.groupe)])
          .round(1).to_string())
    print("Écrit :", output_directory)


# Markdown rows: EER of each name, without then with normalization.
def eer_table(names: list[str], eers: pd.DataFrame, groups: list[tuple[str, str]], level_dbfs: float) -> list[str]:
    eer_of = eers.set_index(["modele", "normalisation", "groupe"])
    lines = ["| Modèle | Entrée | " + " | ".join(title for _, title in groups) + " |", "|---|---" + "|---" * len(groups) + "|"]
    for name in names:
        for normalized in (False, True):
            cells = [finetune_eval.with_interval(eer_of.loc[(name, normalized, group), "eer"],
                                                 (eer_of.loc[(name, normalized, group), "eer_ic_bas"],
                                                  eer_of.loc[(name, normalized, group), "eer_ic_haut"])) for group, _ in groups]
            entry = f"{level_dbfs:g} dBFS" if normalized else "telle quelle"
            lines.append(f"| {name} | {entry} | " + " | ".join(cells) + " |")
    return lines


# Markdown rows: paired difference with normalization - without of each name.
def difference_table(names: list[str], differences: pd.DataFrame, groups: list[tuple[str, str]]) -> list[str]:
    difference_of = differences.set_index(["modele", "groupe"])
    lines = ["| Modèle | " + " | ".join(title for _, title in groups) + " |", "|---" + "|---" * len(groups) + "|"]
    for name in names:
        cells = [finetune_eval.with_interval(difference_of.loc[(name, group), "difference"],
                                             (difference_of.loc[(name, group), "ic_bas"],
                                              difference_of.loc[(name, group), "ic_haut"]), sign=True) for group, _ in groups]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


# Fragment resume/130_niveau.md: EER and paired differences of the runs and MLP means, then of each MLP seed.
def write_summary(arguments: argparse.Namespace, main_names: list[str], seeds_of: dict[str, list[str]],
                  eers: pd.DataFrame, differences: pd.DataFrame, level_dbfs: float) -> None:
    groups = [(group, title) for group, title in finetune_eval.GROUPS if group in set(eers.groupe)]
    seeds = [name for names in seeds_of.values() for name in names]
    first = eers[(eers.modele == main_names[0]) & ~eers.normalisation].set_index("groupe")
    counts = ", ".join(f"{title} {int(first.loc[group, 'vrais'])} vrais et {int(first.loc[group, 'faux'])} faux / "
                       f"{int(first.loc[group, 'locuteurs'])} locuteurs" for group, title in groups)
    draws = ", ".join(f"{title} {int(first.loc[group, 'tirages'])}" for group, title in groups)
    mlp_lines = ""
    if seeds_of:
        means = "; ".join(f"{name} = moyenne des probabilités de {', '.join(names)}" for name, names in seeds_of.items())
        mlp_lines = f"""
- Comité de MLP de l'étape 12 (c8_mlp_comite) : les 5 têtes l8_scl025_mlp_s* de head_ablation.py capacity (une couche
  cachée, ensemble scl025) sur la couche 8, moyennée dans le temps, du réseau de coupe8_C2 figé (etape9/evaluation/
  E11_tete/tetes_capacite.joblib). Sans normalisation : plongements de l'étape 9 relus ; à {level_dbfs:g} dBFS : extraits
  de nouveau par l'export au format de Tak de coupe8_C2, audio normalisé. {means}, comme etape12_synthese.py
  committee. Ligne principale fixée avant les résultats ; les graines sont rapportées à part."""
    seed_section = ""
    if seeds:
        seed_section = f"""
### Comité de MLP, graine par graine : EER (%)

{chr(10).join(eer_table(seeds, eers, groups, level_dbfs))}

### Comité de MLP, graine par graine : différence appariée « {level_dbfs:g} dBFS − telle quelle » (points)

{chr(10).join(difference_table(seeds, differences, groups))}
"""
    text = f"""
## Étape 13, partie A : niveau sonore ramené à {level_dbfs:g} dBFS au scoring

- Extraits : {counts}. ML-ITW : partie diagnostic seulement.
- Entrée de eval_eer.py (pas de RawBoost, répétition jusqu'à 64 600 échantillons). « {level_dbfs:g} dBFS » : chaque
  extrait, vrai ou faux, ramené à ce niveau RMS par degrade_itw.niveau_rms (condition « niveau » de l'étape 5 ; RMS
  sur tout l'extrait, puis division par le pic s'il dépasse 1), sur l'audio décodé à 16 kHz, avant la coupe.
- Modèles : depart = Best_LA_model_for_DF.pth sans fine-tuning, C1 = run C1 de l'étape 7, coupe8_C2 = modèle coupé
  après la couche 8 de l'étape 9 (retenu.pth). Aucun réentraînement.{mlp_lines}
- IC 95 % par bootstrap sur les locuteurs ({arguments.n_boot} tirages demandés, graine {arguments.seed}), les mêmes tirages
  pour toutes les lignes et les deux entrées d'un groupe : les différences sont appariées. Tirages valides : {draws}.

### EER (%)

{chr(10).join(eer_table(main_names, eers, groups, level_dbfs))}

### Différence appariée « {level_dbfs:g} dBFS − telle quelle » (points d'EER, négatif = la normalisation fait mieux)

{chr(10).join(difference_table(main_names, differences, groups))}
{seed_section}"""
    common.write_summary_fragment(arguments, "130_niveau", text)



# ================================================================ main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    report_parser = common.add_common_arguments(commands.add_parser("report"))
    report_parser.add_argument("--list-name", default="evaluation", help="liste notée sans normalisation (evaluation)")
    report_parser.add_argument("--models", default="depart,C1,coupe8_C2", help="modèles, dans l'ordre du tableau")
    report_parser.add_argument("--seed-means", default="c8_mlp_comite=c8_l8_scl025_mlp",
                               help="comités nom=préfixe des têtes MLP par graine (<préfixe>_s<graine>), vide pour aucun")
    report_parser.add_argument("--n-boot", type=int, default=1000)
    arguments = parser.parse_args()
    if arguments.list_name != "evaluation":
        raise SystemExit("Étape 13 : partie diagnostic d'ML-ITW seulement (--list-name evaluation)")
    common.seed_everything(arguments.seed)
    {"report": report}[arguments.command](arguments)


if __name__ == "__main__":
    main()
