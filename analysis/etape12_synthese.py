"""Étape 12. Synthèse des têtes sur la couche 8 : comité de graines, tableau commun et analyse des erreurs d'ML-ITW.

Lit seulement des scores déjà calculés (aucun réseau, aucun GPU) et n'écrit que dans --out.

  committee  moyenne des probabilités de plusieurs têtes (une graine par fichier) -> un seul fichier de scores
  report     EER de chaque modèle par groupe (IC 95 % par bootstrap des locuteurs, mêmes tirages pour tous les
             modèles, donc différences appariées), différences avec un ou plusieurs modèles de référence, puis sur
             ML-ITW (partie diagnostic) l'EER par plateforme et par langue, et les erreurs au seuil unique (seuil de
             l'EER global d'ML-ITW de chaque modèle) : vraies voix rejetées et faux acceptés par plateforme et langue

Un modèle se donne comme nom=chemin, le chemin étant un fichier .parquet (uid, score) ou un dossier de parts
(part_*.parquet, comme E7_finetuning/scores/<liste>/lin_<nom>). Le score est la probabilité d'être une vraie voix.

Exemples :
  python analysis/etape12_synthese.py committee --out-file comite.parquet a.parquet b.parquet c.parquet
  python analysis/etape12_synthese.py report --clips extraits.parquet --platforms mlitw_plateformes.csv \\
      --model coupe8_C2=.../lin_l8_coupe8_C2 --model c8_mlp_comite=comite.parquet --reference coupe8_C2 --out etape12
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from finetune_eval import GROUPS, eer_draws, group_rows, interval, with_interval  # noqa: E402

FINAL_PART_MARKER = "finale"
MIN_SPEAKERS = 4  # cells with fewer speakers: EER shown but flagged, no interval



# ================================================================ inputs


def read_scores(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.is_dir():
        frame = common.read_cached_parts(path)
        if frame is None:
            raise SystemExit(f"Aucune part_*.parquet dans {path}")
    elif path.exists():
        frame = pd.read_parquet(path)
    else:
        raise SystemExit(f"Scores absents : {path}")
    return frame[["uid", "score"]].drop_duplicates("uid")


def parse_models(specifications: list[str]) -> dict[str, str]:
    models = {}
    for specification in specifications:
        name, separator, path = specification.partition("=")
        if not separator or not name or not path:
            raise SystemExit(f"Modèle mal écrit : {specification} (attendu nom=chemin)")
        if FINAL_PART_MARKER in path:
            raise SystemExit(f"{path} : la partie finale d'ML-ITW reste réservée")
        models[name] = path
    return models


def load_clips(arguments: argparse.Namespace, models: dict[str, str]) -> pd.DataFrame:
    if FINAL_PART_MARKER in str(arguments.clips):
        raise SystemExit(f"{arguments.clips} : la partie finale d'ML-ITW reste réservée")
    clips = pd.read_parquet(arguments.clips)
    if arguments.platforms:
        platforms = pd.read_csv(arguments.platforms)[["uid", "platform"]].drop_duplicates("uid")
        clips = clips.merge(platforms, on="uid", how="left")
    for name, path in models.items():
        clips[name] = clips.uid.map(read_scores(path).set_index("uid").score)
    complete = clips[list(models)].notna().all(axis=1)
    missing = {name: int(clips[name].isna().sum()) for name in models if clips[name].isna().any()}
    if missing:
        print(f"Scores manquants (extraits écartés) : {missing}")
    return clips[complete].reset_index(drop=True)



# ================================================================ committee


def committee(arguments: argparse.Namespace) -> None:
    frames = [read_scores(path).set_index("uid").score.rename(str(index)) for index, path in enumerate(arguments.files)]
    table = pd.concat(frames, axis=1, join="inner")
    dropped = max(len(frame) for frame in frames) - len(table)
    if dropped:
        print(f"{dropped} extraits absents d'au moins un fichier : écartés")
    output = pd.DataFrame({"uid": table.index.astype(str), "score": table.mean(axis=1).astype(np.float32).to_numpy()})
    Path(arguments.out_file).parent.mkdir(parents=True, exist_ok=True)
    output.to_parquet(arguments.out_file, index=False)
    print(f"Comité de {len(frames)} têtes : {len(output)} scores -> {arguments.out_file}")



# ================================================================ report


def eer_table(clips: pd.DataFrame, names: list[str], references: list[str], draws: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    eer_rows, difference_rows = [], []
    for group, title in GROUPS:
        frame = group_rows(clips, group)
        if frame.empty or frame.label.nunique() < 2:
            continue
        point, sample = eer_draws(frame, names, draws, seed)
        for name in names:
            lower, upper = interval(sample[name])
            eer_rows.append({"modele": name, "groupe": group, "titre": title, "extraits": len(frame),
                             "vrais": int(frame.label.sum()), "locuteurs": frame.speaker.nunique(),
                             "eer": point[name], "ic_bas": lower, "ic_haut": upper})
            for reference in references:
                # each pair of references once (the later one minus the earlier one)
                if reference == name or (name in references and references.index(name) < references.index(reference)):
                    continue
                lower, upper = interval(sample[name] - sample[reference])
                difference_rows.append({"modele": name, "reference": reference, "groupe": group, "titre": title,
                                        "points": point[name] - point[reference], "ic_bas": lower, "ic_haut": upper})
    return pd.DataFrame(eer_rows), pd.DataFrame(difference_rows)


# EER per platform or language of ML-ITW, with a speaker-bootstrap interval for the chosen models.
def breakdown(mlitw: pd.DataFrame, column: str, names: list[str], interval_names: list[str], draws: int, seed: int) -> pd.DataFrame:
    rows = []
    for value, frame in sorted(mlitw.groupby(column), key=lambda item: -len(item[1])):
        row = {column: value, "locuteurs": frame.speaker.nunique(), "vrais": int(frame.label.sum()),
               "faux": int((frame.label == 0).sum())}
        row["fiable"] = bool(row["locuteurs"] >= MIN_SPEAKERS and row["vrais"] and row["faux"])
        if not (row["vrais"] and row["faux"]):
            rows.append(row)
            continue
        wanted = interval_names if row["fiable"] else []
        point, sample = eer_draws(frame.reset_index(drop=True), names, draws if wanted else 0, seed)
        for name in names:
            row[name] = point[name]
        for name in wanted:
            row[f"ic_bas {name}"], row[f"ic_haut {name}"] = interval(sample[name])
        rows.append(row)
    return pd.DataFrame(rows)


# Errors at one threshold per model: the threshold of its global EER on ML-ITW (diagnostic part).
def single_threshold_errors(mlitw: pd.DataFrame, column: str, name: str) -> tuple[pd.DataFrame, float]:
    _, threshold = common.compute_eer_and_threshold(mlitw.label.to_numpy(), mlitw[name].to_numpy())
    rejected = (mlitw.label == 1) & (mlitw[name] < threshold)
    accepted = (mlitw.label == 0) & (mlitw[name] >= threshold)
    total = int(rejected.sum() + accepted.sum())
    table = (mlitw.assign(vrai_rejete=rejected, faux_accepte=accepted)
             .groupby(column).agg(locuteurs=("speaker", "nunique"), vrais=("label", "sum"),
                                  faux=("label", lambda labels: int((labels == 0).sum())),
                                  vrais_rejetes=("vrai_rejete", "sum"), faux_acceptes=("faux_accepte", "sum")))
    table["pct_vrais_rejetes"] = 100 * table.vrais_rejetes / table.vrais.where(table.vrais > 0)
    table["pct_faux_acceptes"] = 100 * table.faux_acceptes / table.faux.where(table.faux > 0)
    table["part_des_erreurs"] = 100 * (table.vrais_rejetes + table.faux_acceptes) / total
    table.insert(0, "modele", name)
    return table.sort_values("part_des_erreurs", ascending=False).reset_index(), float(threshold)


def percent(value: float, digits: int = 1) -> str:
    return "—" if not np.isfinite(value) else f"{value:.{digits}f}"


def markdown(header: list[str], lines: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(line) + " |" for line in lines])


def report(arguments: argparse.Namespace) -> None:
    timer = common.Timer()
    models = parse_models(arguments.model)
    names = list(models)
    references = [name for name in arguments.reference.split(",") if name]
    interval_names = [name for name in (arguments.breakdown_intervals or "").split(",") if name] or references
    error_names = [name for name in (arguments.error_models or "").split(",") if name] or names
    unknown = sorted(set(references + interval_names + error_names) - set(names))
    if unknown:
        raise SystemExit(f"Modèles inconnus : {unknown} (donnés : {names})")
    clips = load_clips(arguments, models)
    out = Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(clips)} extraits, {len(names)} modèles | {timer}", flush=True)

    eers, differences = eer_table(clips, names, references, arguments.n_boot, arguments.seed)
    common.write_csv(eers, out / "eer.csv", index=False)
    common.write_csv(differences, out / "differences.csv", index=False)
    print(f"EER par groupe | {timer}", flush=True)

    groups = [group for group, _ in GROUPS if group in set(eers.groupe)]
    titles = dict(GROUPS)
    eer_of = eers.set_index(["modele", "groupe"])
    eer_lines = [[name] + [with_interval(eer_of.loc[(name, group), "eer"], (eer_of.loc[(name, group), "ic_bas"], eer_of.loc[(name, group), "ic_haut"]))
                           for group in groups] for name in names]
    difference_lines = []
    if not differences.empty:
        difference_of = differences.set_index(["modele", "reference", "groupe"])
        for name, reference in dict.fromkeys(zip(differences.modele, differences.reference)):
            difference_lines.append([f"{name} − {reference}"] + [
                with_interval(difference_of.loc[(name, reference, group), "points"],
                              (difference_of.loc[(name, reference, group), "ic_bas"], difference_of.loc[(name, reference, group), "ic_haut"]), sign=True)
                for group in groups])

    sections = [f"## {arguments.title}", "",
                "- ML-ITW : partie diagnostic seulement (la partie finale n'est jamais lue).",
                f"- IC 95 % par bootstrap sur les locuteurs ({arguments.n_boot} tirages, graine {arguments.seed}), mêmes tirages pour tous "
                "les modèles : les différences sont appariées.",
                *[f"- `{name}` : {models[name]}" for name in names], "",
                "### EER (%)", "", markdown(["Modèle"] + [titles[group] for group in groups], eer_lines), "",
                "### Différences appariées (points d'EER, négatif = EER plus bas que la référence)", "",
                markdown(["Différence"] + [titles[group] for group in groups], difference_lines) if difference_lines else "—", ""]

    # ---- ML-ITW, per platform and per language
    mlitw = clips[clips.corpus == "mlitw"].reset_index(drop=True)
    columns = [column for column in ("platform", "language") if column in mlitw and mlitw[column].notna().any()]
    for column in columns:
        table = breakdown(mlitw, column, names, interval_names, arguments.n_boot, arguments.seed)
        common.write_csv(table, out / f"mlitw_par_{column}.csv", index=False)
        lines = []
        for _, row in table.iterrows():
            cells = [str(row[column]) + ("" if row["fiable"] else " *"), str(row["locuteurs"]), str(row["vrais"]), str(row["faux"])]
            for name in names:
                value = 100 * row.get(name, np.nan)
                if name in interval_names and np.isfinite(row.get(f"ic_bas {name}", np.nan)):
                    cells.append(f"{value:.1f} [{100 * row[f'ic_bas {name}']:.0f}-{100 * row[f'ic_haut {name}']:.0f}]")
                else:
                    cells.append(percent(value))
            lines.append(cells)
        label = {"platform": "plateforme", "language": "langue"}[column]
        sections += [f"### ML-ITW par {label}, EER (%)", "",
                     markdown([label.capitalize(), "Locuteurs", "Vrais", "Faux"] + names, lines), "",
                     f"\\* moins de {MIN_SPEAKERS} locuteurs ou une seule classe : EER peu fiable, sans intervalle.", ""]
        print(f"ML-ITW par {label} | {timer}", flush=True)

        error_tables = []
        for name in error_names:
            errors, threshold = single_threshold_errors(mlitw, column, name)
            errors.insert(1, "seuil", threshold)
            error_tables.append(errors)
        errors = pd.concat(error_tables, ignore_index=True)
        common.write_csv(errors, out / f"mlitw_erreurs_par_{column}.csv", index=False)
        order = errors[errors.modele == error_names[0]][column].tolist()
        error_of = errors.set_index(["modele", column])
        lines = [[str(value)] + [f"{percent(error_of.loc[(name, value), 'pct_vrais_rejetes'])} / {percent(error_of.loc[(name, value), 'pct_faux_acceptes'])}"
                                 for name in error_names] for value in order]
        thresholds = ", ".join(f"{name} {errors[errors.modele == name].seuil.iloc[0]:.4f}" for name in error_names)
        sections += [f"### ML-ITW par {label}, au seuil unique de chaque modèle : % vrais rejetés / % faux acceptés", "",
                     f"Seuil de l'EER global d'ML-ITW de chaque modèle ({thresholds}). Lignes dans l'ordre de la part des erreurs de "
                     f"{error_names[0]}.", "",
                     markdown([label.capitalize()] + error_names, lines), ""]

    text = "\n".join(sections)
    (out / "rapport.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    print("Écrit :", out, "|", timer)



# ================================================================ main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    committee_parser = commands.add_parser("committee")
    committee_parser.add_argument("files", nargs="+", help="fichiers ou dossiers de scores, un par graine")
    committee_parser.add_argument("--out-file", required=True)

    report_parser = commands.add_parser("report")
    report_parser.add_argument("--clips", required=True, help="extraits.parquet de E7_finetuning/scores/evaluation")
    report_parser.add_argument("--platforms", default=None, help="mlitw_plateformes.csv (uid, platform)")
    report_parser.add_argument("--model", action="append", required=True, help="nom=chemin, répétable")
    report_parser.add_argument("--reference", default="", help="modèles de référence des différences, séparés par des virgules")
    report_parser.add_argument("--breakdown-intervals", default="", help="modèles avec IC par plateforme et langue (défaut : les références)")
    report_parser.add_argument("--error-models", default="", help="modèles du tableau au seuil unique (défaut : tous)")
    report_parser.add_argument("--title", default="Étape 12, synthèse")
    report_parser.add_argument("--out", required=True)
    report_parser.add_argument("--n-boot", type=int, default=1000)
    report_parser.add_argument("--seed", type=int, default=7030)

    arguments = parser.parse_args()
    {"committee": committee, "report": report}[arguments.command](arguments)


if __name__ == "__main__":
    main()
