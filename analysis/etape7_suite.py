"""Étape 7, suite. Analyses on the existing scores, and the runs added after the first ten.

Runs added (same updates, batch and selection rule as step 7; lists in <protocoles>/listes/):
  C1_s2    the list of C1, training seed 2 instead of 1234 (run-to-run variability)
  G1b_s2   the list of G1b, training seed 2
  C1sansM  the bona fide files of C1 and their mirrors except MatchaTTS (A08, A09, A10)
  C1sansG  the bona fide files of C1 and their mirrors except GradTTS (A05, A06, A07)
C1sansM and C1sansG keep the bona fide share of C1 in the SpoofCeleb slots (like V, F, G1, G1b and G3mix),
so only the spoofed files change.

Commands:
  protocols  (Colab) adds the four runs to <protocoles>/runs.json and listes/, and a section to composition.md.
             The first ten runs are not touched.
  analyses   (Colab CPU or Mac) from the scores of finetune_eval.py score (<out>/E7_finetuning/scores/evaluation),
             writes <out>/E7_finetuning/suite/ and the fragment resume/78_suite.md:
             1. comparisons with paired 95 % intervals (bootstrap over speakers, the same draws as
                finetune_eval.py report): the planned ones of step 7, G1b − G3mix (exploratory, added after the
                results) and the planned ones of the added runs;
             2. the same comparisons and the EER of every model under two other measures, on ML-ITW and
                In-the-Wild: every speaker weighted equally within each class, and only the speakers that have
                both classes;
             3. ML-ITW by platform for G1, G1b and G3mix, with the paired differences;
             4. ML-ITW by speaker for every model, and the speakers whose errors change most between G1 and G1b;
             5. the ML-ITW spoofs that G1b scores under PEAK_THRESHOLD (threshold fixed before looking), by
                platform, language and speaker, and how the other models score them;
             6. the quarter each run would keep with ASVspoof dev only, SpoofCeleb dev only and, for runs that
                saved their selection scores (selection_scores_q*.csv), SpoofCeleb dev without A06 and A07;
             7. score histograms of the added runs next to their references.
             Numbers only. Comparisons of models without scores are skipped.

Example:
  python analysis/etape7_suite.py protocols --protocols <drive>/etape7/protocoles
  python analysis/etape7_suite.py analyses --out <drive>/etape7/evaluation --runs <drive>/etape7/runs \
      --protocols <drive>/etape7/protocoles --platforms <drive>/mlitw_plateformes.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import common
import finetune_eval as fe

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from build_spoofceleb_protocol import LIST_COLUMNS, SPOOFCELEB_FAMILY, describe  # noqa: E402


TRAINING_SEED = 1234                     # seed of the first ten runs (train_mirror.py default)
REPLICATES = {"C1_s2": "C1", "G1b_s2": "G1b"}
REPLICATE_SEED = 2
WITHOUT_FAMILY = {"C1sansM": "MatchaTTS", "C1sansG": "GradTTS"}
ADDED_RUNS = list(REPLICATES) + list(WITHOUT_FAMILY)

PLANNED_STEP7 = [(run, reference, question, "prévue (étape 7)") for run, reference, question in fe.COMPARISONS]
EXPLORATORY = [("G1b", "G3mix", "une famille contre trois familles, à 3 générateurs", "exploratoire (ajoutée après les résultats)")]
PLANNED_SUITE = [("C1_s2", "C1", "même liste, autre graine d'entraînement", "prévue (suite)"),
                 ("G1b_s2", "G1b", "même liste, autre graine d'entraînement", "prévue (suite)"),
                 ("G1b_s2", "G1", "une famille contre une autre (G1b, graine 2)", "prévue (suite)"),
                 ("G1b_s2", "G3mix", "une famille contre trois familles (G1b, graine 2)", "prévue (suite)"),
                 ("C1sansM", "C1", "C1 sans MatchaTTS", "prévue (suite)"),
                 ("C1sansG", "C1", "C1 sans GradTTS", "prévue (suite)"),
                 ("C1sansM", "C1sansG", "sans MatchaTTS contre sans GradTTS", "prévue (suite)")]
ALL_PAIRS = PLANNED_STEP7 + EXPLORATORY + PLANNED_SUITE

MEASURES = [("standard", "tous les extraits"), ("pondere", "locuteurs de même poids"), ("deux_classes", "locuteurs à deux classes")]
ROBUST_GROUPS = ["mlitw", "mlitw_anglais", "mlitw_autres", "itw"]
PLATFORM_MODELS = ["G1", "G1b", "G3mix"]
PLATFORM_PAIRS = [("G1b", "G1"), ("G3mix", "G1"), ("G1b", "G3mix")]
CHANGE_FROM, CHANGE_TO = "G1", "G1b"
PEAK_MODEL, PEAK_THRESHOLD = "G1b", -2.5   # fixed before looking at which spoofs fall under it
PEAK_COMPARED = ["T", "C1", "C1_s2", "C1sansM", "C1sansG", "G1", "G3mix", "G1b", "G1b_s2"]
SELECTION_EXCLUDED_ATTACKS = {"A06", "A07"}  # GradTTS attacks of SpoofCeleb dev, seen in training by G1 and G3mix
HISTOGRAM_PAIRS = [("C1", "C1_s2"), ("G1b", "G1b_s2"), ("C1sansM", "C1sansG")]
TOP_SPEAKERS = 15



# ================================================================ protocols (Colab)


def protocols(arguments: argparse.Namespace) -> None:
    directory = Path(arguments.protocols)
    plan = json.loads((directory / "runs.json").read_text())
    c1 = pd.read_csv(directory / "listes" / "C1.csv", dtype=str, keep_default_na=False)
    c1["label"] = c1.label.astype(int)
    fixed_share = plan["runs"]["G1"]["part_vrais_flux"]
    per_update = plan["runs"]["C1"]["extraits_spoofceleb_par_mise_a_jour"]

    for name, family in WITHOUT_FAMILY.items():
        removed = sorted(attack for attack, attack_family in SPOOFCELEB_FAMILY.items() if attack_family == family)
        frame = c1[(c1.label == 1) | ~c1.attaque.isin(removed)].sort_values("chemin")[LIST_COLUMNS]
        path = directory / "listes" / f"{name}.csv"
        if path.exists():
            kept = pd.read_csv(path, dtype=str, keep_default_na=False)
            if not kept.chemin.equals(frame.chemin.reset_index(drop=True)):
                raise SystemExit(f"{path} existe déjà avec d'autres fichiers : le supprimer pour refaire ce run")
        frame.to_csv(path, index=False)
        plan["runs"][name] = {"liste": f"listes/{name}.csv", "extraits_spoofceleb_par_mise_a_jour": per_update,
                              "part_vrais_flux": fixed_share, "graine_entrainement": TRAINING_SEED,
                              "attaques_retirees": removed, **describe(frame)}
    for name, base in REPLICATES.items():
        plan["runs"][name] = {**plan["runs"][base], "graine_entrainement": REPLICATE_SEED, "base": base}

    plan["runs_suite"] = {"repetitions": {name: {"base": base, "graine_entrainement": REPLICATE_SEED} for name, base in REPLICATES.items()},
                          "sans_famille": {name: family for name, family in WITHOUT_FAMILY.items()},
                          "graine_entrainement_des_dix_premiers": TRAINING_SEED}
    (directory / "runs.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n")

    lines = ["", "### Runs de la suite", "",
             f"- C1_s2 et G1b_s2 : les listes de C1 et de G1b, graine d'entraînement {REPLICATE_SEED} au lieu de {TRAINING_SEED}.",
             "- C1sansM et C1sansG : les vrais de C1 et leurs miroirs sauf MatchaTTS (A08, A09, A10), ou sauf GradTTS "
             f"(A05, A06, A07). Part des vrais dans les places de SpoofCeleb fixée à {100 * fixed_share:.1f} %, comme G1.",
             "- Même nombre de mises à jour, même lot et même règle de choix du checkpoint que les dix premiers runs.", "",
             "| Run | Fichiers | Vrais | Faux | Locuteurs | Attaques | Graine |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {name} | {plan['runs'][name]['fichiers']} | {plan['runs'][name]['vrais']} | {plan['runs'][name]['faux']} | "
              f"{plan['runs'][name]['locuteurs']} | {plan['runs'][name]['attaques']} | {plan['runs'][name]['graine_entrainement']} |"
              for name in ADDED_RUNS]
    composition = directory / "composition.md"
    text = composition.read_text() if composition.exists() else ""
    text = text.split("\n### Runs de la suite")[0].rstrip("\n") + "\n" + "\n".join(lines) + "\n"
    composition.write_text(text)
    print("\n".join(lines))



# ================================================================ measures


def weighted_eer(labels: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> float:
    from sklearn.metrics import roc_curve

    false_positive_rate, true_positive_rate, _ = roc_curve(labels, scores, pos_label=1, sample_weight=weights)
    false_negative_rate = 1 - true_positive_rate
    crossing = np.nanargmin(np.abs(false_negative_rate - false_positive_rate))
    return float((false_positive_rate[crossing] + false_negative_rate[crossing]) / 2)


# Rows kept and clip weights of a measure. pondere: each speaker has the same total weight within each class
# (1 / its clips of that class). deux_classes: only the speakers with both classes in the frame.
def measure_frame(frame: pd.DataFrame, measure: str) -> tuple[pd.DataFrame, np.ndarray | None]:
    if measure == "deux_classes":
        classes = frame.groupby("speaker").label.nunique()
        frame = frame[frame.speaker.map(classes) == 2].reset_index(drop=True)
        return frame, None
    frame = frame.reset_index(drop=True)
    if measure == "pondere":
        counts = frame.groupby(["speaker", "label"]).label.transform("size").to_numpy()
        return frame, 1.0 / counts
    return frame, None


def measure_eer(labels: np.ndarray, scores: np.ndarray, weights: np.ndarray | None) -> float:
    return common.compute_eer(labels, scores) if weights is None else weighted_eer(labels, scores, weights)


# Same draws as finetune_eval.eer_draws (same generator, same speaker order, same skipped draws), so the
# standard measure gives the numbers of the step 7 report and every measure is paired across models.
def measure_draws(frame: pd.DataFrame, models: list[str], measure: str, draws: int, seed: int) -> tuple[pd.Series, pd.DataFrame, int, int]:
    frame, weights = measure_frame(frame, measure)
    if frame.empty or frame.label.nunique() < 2:
        return pd.Series(dtype=float), pd.DataFrame(columns=models), 0, len(frame)
    labels = frame.label.to_numpy()
    point = pd.Series({name: measure_eer(labels, frame[name].to_numpy(), weights) for name in models})
    random_generator = np.random.default_rng(seed)
    members = common.group_members(frame)
    rows = []
    for _ in range(draws):
        drawn = common.resample_groups(members, random_generator)
        if labels[drawn].min() == labels[drawn].max():
            continue
        drawn_weights = None if weights is None else weights[drawn]
        rows.append({name: measure_eer(labels[drawn], frame[name].to_numpy()[drawn], drawn_weights) for name in models})
    return point, pd.DataFrame(rows, columns=models), frame.speaker.nunique(), len(frame)


def comparisons_and_eers(clips: pd.DataFrame, models: list[str], arguments: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    comparison_rows, eer_rows = [], []
    for group, _ in fe.GROUPS:
        frame = fe.group_rows(clips, group)
        if frame.empty or frame.label.nunique() < 2:
            continue
        for measure, _ in MEASURES:
            if measure != "standard" and group not in ROBUST_GROUPS:
                continue
            point, draws, speakers, clip_count = measure_draws(frame, models, measure, arguments.n_boot, arguments.seed)
            if point.empty:
                continue
            for name in models:
                lower, upper = fe.interval(draws[name])
                gain_lower, gain_upper = fe.interval(draws["T"] - draws[name]) if "T" in models else (np.nan, np.nan)
                eer_rows.append({"modele": name, "groupe": group, "mesure": measure, "locuteurs": speakers, "extraits": clip_count,
                                 "eer": point[name], "eer_ic_bas": lower, "eer_ic_haut": upper,
                                 "gain_sur_T": point["T"] - point[name] if "T" in models else np.nan,
                                 "gain_ic_bas": gain_lower, "gain_ic_haut": gain_upper, "tirages": len(draws)})
            for run, reference, question, status in ALL_PAIRS:
                if run in models and reference in models:
                    lower, upper = fe.interval(draws[run] - draws[reference])
                    comparison_rows.append({"run": run, "comparaison": reference, "question": question, "statut": status,
                                            "groupe": group, "mesure": measure, "difference": point[run] - point[reference],
                                            "ic_bas": lower, "ic_haut": upper, "tirages": len(draws)})
    return pd.DataFrame(comparison_rows), pd.DataFrame(eer_rows)


def speaker_structure(clips: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group in ROBUST_GROUPS:
        frame = fe.group_rows(clips, group)
        if frame.empty:
            continue
        classes = frame.groupby("speaker").label.nunique()
        single = classes[classes == 1].index
        rows.append({"groupe": group, "locuteurs": len(classes), "locuteurs_une_classe": len(single),
                     "extraits": len(frame), "extraits_une_classe": int(frame.speaker.isin(single).sum()),
                     "vrais_une_classe": int((frame.speaker.isin(single) & (frame.label == 1)).sum()),
                     "faux_une_classe": int((frame.speaker.isin(single) & (frame.label == 0)).sum())})
    return pd.DataFrame(rows)



# ================================================================ ML-ITW by platform and by speaker


def mlitw_frame(clips: pd.DataFrame, platforms_path: str) -> pd.DataFrame:
    mlitw = clips[clips.corpus == "mlitw"].copy()
    platforms = pd.read_csv(platforms_path, dtype=str).drop_duplicates("uid").set_index("uid").platform
    mlitw["platform"] = mlitw.uid.map(platforms).fillna("inconnue")
    return mlitw.reset_index(drop=True)


def by_platform(mlitw: pd.DataFrame, models: list[str], thresholds: dict, arguments: argparse.Namespace) -> pd.DataFrame:
    compared = [name for name in PLATFORM_MODELS if name in models]
    rows = []
    for platform, frame in mlitw.groupby("platform"):
        row = {"plateforme": platform, "locuteurs": frame.speaker.nunique(), "extraits": len(frame),
               "vrais": int((frame.label == 1).sum()), "faux": int((frame.label == 0).sum())}
        for name in compared:
            row.update({f"{key}_{name}": value for key, value in fe.error_rates(frame, name, thresholds[name]).items()})
        if compared and frame.label.nunique() == 2 and frame.speaker.nunique() >= 3:
            point, draws = fe.eer_draws(frame, compared, arguments.n_boot, arguments.seed)
            for name in compared:
                row[f"eer_{name}"] = point[name]
                row[f"eer_{name}_ic_bas"], row[f"eer_{name}_ic_haut"] = fe.interval(draws[name])
            for run, reference in PLATFORM_PAIRS:
                if run in compared and reference in compared:
                    row[f"{run}-{reference}"] = point[run] - point[reference]
                    row[f"{run}-{reference}_ic_bas"], row[f"{run}-{reference}_ic_haut"] = fe.interval(draws[run] - draws[reference])
        rows.append(row)
    return pd.DataFrame(rows).sort_values("extraits", ascending=False)


def by_speaker(mlitw: pd.DataFrame, models: list[str], thresholds: dict) -> pd.DataFrame:
    rows = []
    for speaker, frame in mlitw.groupby("speaker"):
        row = {"locuteur": speaker, "langue": frame.language.mode().iat[0],
               "plateformes": ", ".join(sorted(frame.platform.unique())), "extraits": len(frame),
               "vrais": int((frame.label == 1).sum()), "faux": int((frame.label == 0).sum())}
        for name in models:
            row.update({f"{key}_{name}": value for key, value in fe.error_rates(frame, name, thresholds[name]).items()})
        rows.append(row)
    return pd.DataFrame(rows)



# ================================================================ spoofs of the G1b peak


def peak_analysis(mlitw: pd.DataFrame, models: list[str], thresholds: dict) -> dict[str, pd.DataFrame]:
    spoofs = mlitw[mlitw.label == 0].copy()
    spoofs["pic"] = spoofs[PEAK_MODEL] < PEAK_THRESHOLD
    peak = spoofs[spoofs.pic]
    tables = {}
    for column, name in (("platform", "plateforme"), ("language", "langue"), ("speaker", "locuteur")):
        table = spoofs.groupby(column).agg(faux=("pic", "size"), faux_dans_le_pic=("pic", "sum")).reset_index()
        table = table.rename(columns={column: name})
        table["part_des_faux_dans_le_pic"] = table.faux_dans_le_pic / table.faux
        table["part_du_pic"] = table.faux_dans_le_pic / max(len(peak), 1)
        tables[name] = table.sort_values("faux_dans_le_pic", ascending=False)
    rows = []
    for name in [model for model in PEAK_COMPARED if model in models]:
        under = spoofs[name] < PEAK_THRESHOLD
        rows.append({"modele": name, "mediane_pic": float(peak[name].median()) if len(peak) else np.nan,
                     "mediane_tous_les_faux": float(spoofs[name].median()),
                     "pic_classes_faux": float((peak[name] < thresholds[name]).mean()) if len(peak) else np.nan,
                     "tous_les_faux_classes_faux": float((spoofs[name] < thresholds[name]).mean()),
                     "faux_sous_le_seuil_du_pic": int(under.sum()),
                     "dont_dans_le_pic": int((under & spoofs.pic).sum())})
    tables["modeles"] = pd.DataFrame(rows)
    tables["resume"] = pd.DataFrame([{"faux_mlitw": len(spoofs), "faux_dans_le_pic": len(peak),
                                      "seuil": PEAK_THRESHOLD, "modele": PEAK_MODEL}])
    tables["extraits"] = peak[["uid", "speaker", "language", "platform"] + [m for m in PEAK_COMPARED if m in models]]
    return tables



# ================================================================ checkpoint choice


def quarter_of_lowest(records: list[dict], key: str) -> int | None:
    values = [(record.get(key), record["quarter"]) for record in records if record.get(key) is not None]
    if not values:
        return None
    lowest = min(value for value, _ in values)
    return min(quarter for value, quarter in values if value == lowest)  # earliest on a tie, like train_mirror.py


def checkpoint_choices(runs_directory: Path, protocols_directory: Path | None, models: list[str]) -> pd.DataFrame:
    selection = None
    if protocols_directory is not None and (protocols_directory / "selection.csv").exists():
        selection = pd.read_csv(protocols_directory / "selection.csv", dtype=str, keep_default_na=False)
    rows = []
    for name in models:
        path = runs_directory / name / "run.json"
        if not path.exists():
            continue
        record = json.loads(path.read_text())
        quarters = record.get("selection", [])
        row = {"run": name, "retenu": (record.get("best") or {}).get("quarter"),
               "asvspoof_dev_seul": quarter_of_lowest(quarters, "eer_asvspoof"),
               "spoofceleb_dev_seul": quarter_of_lowest(quarters, "eer_spoofceleb"), "sans_A06_A07": None}
        score_files = sorted((runs_directory / name).glob("selection_scores_q*.csv"))
        if selection is not None and score_files:
            keep = ~(selection.racine.eq("spoofceleb") & selection.attaque.isin(SELECTION_EXCLUDED_ATTACKS)).to_numpy()
            subset_eers = []
            for score_file in score_files:
                scores = pd.read_csv(score_file).sort_values("position")
                if len(scores) != len(selection):
                    raise SystemExit(f"{score_file} : {len(scores)} lignes pour {len(selection)} dans selection.csv")
                quarter = int(score_file.stem.rsplit("q", 1)[1])
                subset_eers.append({"quarter": quarter, "eer": 100 * common.compute_eer(scores.label.to_numpy()[keep],
                                                                                          scores.score.to_numpy()[keep])})
            row["sans_A06_A07"] = quarter_of_lowest(subset_eers, "eer")
            row.update({f"eer_sans_A06_A07_q{item['quarter']}": item["eer"] for item in subset_eers})
        rows.append(row)
    return pd.DataFrame(rows)



# ================================================================ figures


def plot_histograms(mlitw: pd.DataFrame, models: list[str], thresholds: dict, path: Path) -> None:
    pairs = [pair for pair in HISTOGRAM_PAIRS if pair[0] in models and pair[1] in models]
    if not pairs:
        return
    pyplot = common.setup_matplotlib()
    shown = [name for pair in pairs for name in pair]
    low, high = np.percentile(mlitw[shown].to_numpy(), [0.5, 99.5])
    bins = np.linspace(low, high, 60)
    figure, axes = pyplot.subplots(len(pairs), 2, figsize=(6.4, 2.4 * len(pairs)), squeeze=False, sharex=True)
    for axis, name in zip(axes.ravel(), shown):
        axis.hist(mlitw[mlitw.label == 1][name], bins=bins, density=True, alpha=0.6, color=common.CATEGORICAL_COLORS[0], label="vrais")
        axis.hist(mlitw[mlitw.label == 0][name], bins=bins, density=True, alpha=0.6, color=common.CATEGORICAL_COLORS[1], label="faux")
        axis.axvline(thresholds[name], color="#52514e", linewidth=0.8, linestyle="--")
        axis.set_title(f"{name}, EER {100 * common.compute_eer(mlitw.label, mlitw[name]):.1f} %")
        axis.set_yticks([])
    axes.ravel()[0].legend(fontsize=7)
    figure.suptitle("ML-ITW diagnostic, runs de la suite (pointillé = seuil d'EER sur ML-ITW)")
    figure.savefig(path)
    pyplot.close(figure)



# ================================================================ analyses


def analyses(arguments: argparse.Namespace) -> None:
    scores_directory = common.output_subdirectory(arguments, "E7_finetuning", "scores", "evaluation")
    output_directory = common.output_subdirectory(arguments, "E7_finetuning", "suite")
    clips, models = fe.wide_scores(scores_directory)
    print("Modèles notés :", ", ".join(models), flush=True)

    comparisons, eers = comparisons_and_eers(clips, models, arguments)
    structure = speaker_structure(clips)
    mlitw = mlitw_frame(clips, arguments.platforms)
    thresholds = {name: common.compute_eer_and_threshold(mlitw.label, mlitw[name])[1] for name in models}
    platforms = by_platform(mlitw, models, thresholds, arguments)
    speakers = by_speaker(mlitw, models, thresholds)
    peak = peak_analysis(mlitw, models, thresholds) if PEAK_MODEL in models else {}
    choices = checkpoint_choices(Path(arguments.runs), Path(arguments.protocols) if arguments.protocols else None, models)
    plot_histograms(mlitw, models, thresholds, output_directory / "histogrammes_suite.png")

    outputs = {"comparaisons": comparisons, "eer_mesures": eers, "structure_locuteurs": structure,
               "par_plateforme_G": platforms, "par_locuteur_tous": speakers, "choix_checkpoint": choices}
    outputs.update({f"pic_{name}": table for name, table in peak.items()})
    for name, frame in outputs.items():
        common.write_csv(frame, output_directory / f"{name}.csv", index=False)
    write_summary(arguments, models, comparisons, eers, structure, platforms, speakers, peak, choices, output_directory)
    print("Écrit :", output_directory)


def percent(value: float) -> str:
    return "—" if value is None or pd.isna(value) else f"{100 * value:.1f}"


def write_summary(arguments, models, comparisons, eers, structure, platforms, speakers, peak, choices, output_directory) -> None:
    group_title, measure_title = dict(fe.GROUPS), dict(MEASURES)
    lines = ["## Étape 7, suite", "",
             f"- Modèles notés : {', '.join(models)}. ML-ITW : partie diagnostic seulement.",
             f"- IC 95 % par bootstrap sur les locuteurs ({arguments.n_boot} tirages, graine {arguments.seed}), mêmes tirages que "
             "le rapport de l'étape 7 et pour tous les modèles : les différences sont appariées. La mesure « tous les extraits » "
             "redonne donc les chiffres de l'étape 7.",
             "- Mesures. « locuteurs de même poids » donne à chaque locuteur le même poids total dans chaque classe "
             "(poids 1 / nombre de ses extraits de cette classe). « locuteurs à deux classes » ne garde que les locuteurs "
             "qui ont des vrais et des faux dans le groupe.",
             "- Statut des comparaisons. « prévue (étape 7) » et « prévue (suite) » sont fixées avant les résultats des runs "
             "concernés. « exploratoire » est ajoutée après les résultats.",
             "- Aucune interprétation au-delà des chiffres.", "",
             "### Locuteurs à une seule classe", "",
             "| Groupe | Locuteurs | dont une seule classe | Extraits | dont de locuteurs à une seule classe (vrais / faux) |",
             "|---|---|---|---|---|"]
    lines += [f"| {group_title[row.groupe]} | {row.locuteurs} | {row.locuteurs_une_classe} | {row.extraits} | "
              f"{row.extraits_une_classe} ({row.vrais_une_classe} / {row.faux_une_classe}) |" for row in structure.itertuples()]

    if not comparisons.empty:
        for group in ROBUST_GROUPS:
            rows = comparisons[comparisons.groupe == group]
            if rows.empty:
                continue
            lines += ["", f"### Comparaisons, {group_title[group]} (points, négatif = le run fait mieux)", "",
                      "| Différence | Ce qui change | Statut | " + " | ".join(title for _, title in MEASURES) + " |",
                      "|---|---|---|" + "---|" * len(MEASURES)]
            for (run, reference, question, status), pair_rows in rows.groupby(["run", "comparaison", "question", "statut"], sort=False):
                by_measure = pair_rows.set_index("mesure")
                cells = [fe.with_interval(by_measure.loc[measure, "difference"], (by_measure.loc[measure, "ic_bas"], by_measure.loc[measure, "ic_haut"]),
                                          sign=True) if measure in by_measure.index else "—" for measure, _ in MEASURES]
                lines.append(f"| {run} − {reference} | {question} | {status} | " + " | ".join(cells) + " |")
        others = comparisons[~comparisons.groupe.isin(ROBUST_GROUPS) & (comparisons.statut != PLANNED_STEP7[0][3])]
        if not others.empty:
            lines += ["", "### Comparaisons ajoutées, autres groupes (tous les extraits, points)", "",
                      "| Différence | Statut | Groupe | Points [IC] |", "|---|---|---|---|"]
            lines += [f"| {row.run} − {row.comparaison} | {row.statut} | {group_title[row.groupe]} | "
                      f"{fe.with_interval(row.difference, (row.ic_bas, row.ic_haut), sign=True)} |" for row in others.itertuples()]

    mlitw_eers = eers[eers.groupe == "mlitw"]
    if not mlitw_eers.empty:
        lines += ["", "### EER sur ML-ITW selon la mesure (%)", "",
                  "| Modèle | " + " | ".join(title for _, title in MEASURES) + " |", "|---|" + "---|" * len(MEASURES)]
        for name in models:
            by_measure = mlitw_eers[mlitw_eers.modele == name].set_index("mesure")
            lines.append(f"| {name} | " + " | ".join(
                fe.with_interval(by_measure.loc[measure, "eer"], (by_measure.loc[measure, "eer_ic_bas"], by_measure.loc[measure, "eer_ic_haut"]))
                if measure in by_measure.index else "—" for measure, _ in MEASURES) + " |")
        lines.append("- Gains sur T sous chaque mesure et autres groupes : `suite/eer_mesures.csv`.")

    compared = [name for name in PLATFORM_MODELS if name in models]
    if compared:
        pairs = [(run, reference) for run, reference in PLATFORM_PAIRS if run in compared and reference in compared]
        lines += ["", f"### ML-ITW par plateforme, {', '.join(compared)}", "",
                  "| Plateforme | Locuteurs | Vrais | Faux | " + " | ".join(f"EER {name} %" for name in compared) + " | "
                  + " | ".join(f"{run} − {reference} (pts) [IC]" for run, reference in pairs) + " |",
                  "|---|---|---|---|" + "---|" * (len(compared) + len(pairs))]
        for row in platforms.to_dict("records"):
            eer_cells = [fe.with_interval(row.get(f"eer_{name}", np.nan), (row.get(f"eer_{name}_ic_bas", np.nan), row.get(f"eer_{name}_ic_haut", np.nan)))
                         for name in compared]
            pair_cells = [fe.with_interval(row.get(f"{run}-{reference}", np.nan),
                                           (row.get(f"{run}-{reference}_ic_bas", np.nan), row.get(f"{run}-{reference}_ic_haut", np.nan)), sign=True)
                          for run, reference in pairs]
            lines.append(f"| {row['plateforme']} | {row['locuteurs']} | {row['vrais']} | {row['faux']} | " + " | ".join(eer_cells + pair_cells) + " |")
        lines.append("- IC seulement si la plateforme a les deux classes et au moins 3 locuteurs. Erreurs de chaque modèle par "
                     "plateforme : `suite/par_plateforme_G.csv`.")

    if CHANGE_FROM in models and CHANGE_TO in models:
        speakers = speakers.copy()
        speakers["changement_n"] = speakers[f"erreurs_n_{CHANGE_FROM}"] - speakers[f"erreurs_n_{CHANGE_TO}"]
        net = int(speakers.changement_n.sum())
        top = speakers.reindex(speakers.changement_n.abs().sort_values(ascending=False).index).head(max(1, round(len(speakers) / 10)))
        by_language = speakers.assign(groupe=np.where(speakers.langue == "english", "anglais", "autres langues")).groupby("groupe").changement_n.sum()
        eligible = speakers[speakers.extraits >= fe.MIN_SPEAKER_CLIPS]
        lines += ["", f"### ML-ITW par locuteur, de {CHANGE_FROM} à {CHANGE_TO}", "",
                  f"- Erreur d'un extrait lue au seuil d'EER de chaque modèle sur tout ML-ITW. Changement = erreurs de {CHANGE_FROM} "
                  f"− erreurs de {CHANGE_TO} (positif = {CHANGE_TO} se trompe moins).",
                  f"- Changement net sur tout ML-ITW : {net:+d} extraits ({', '.join(f'{name} {int(value):+d}' for name, value in by_language.items())}).",
                  f"- Les {len(top)} locuteurs (10 %) dont le changement est le plus grand en valeur absolue en portent "
                  f"{int(top.changement_n.sum()):+d}, pour {percent(top.extraits.sum() / speakers.extraits.sum())} % des extraits.", ""]
        for title, frame in ((f"où {CHANGE_TO} se trompe le moins par rapport à {CHANGE_FROM}", eligible.sort_values("changement_n", ascending=False)),
                             (f"où {CHANGE_TO} se trompe le plus par rapport à {CHANGE_FROM}", eligible.sort_values("changement_n"))):
            lines += [f"Les {TOP_SPEAKERS} locuteurs {title} (au moins {fe.MIN_SPEAKER_CLIPS} extraits) :", "",
                      f"| Locuteur | Langue | Plateformes | Vrais | Faux | Erreurs {CHANGE_FROM} % | Erreurs {CHANGE_TO} % | Changement (extraits) |",
                      "|---|---|---|---|---|---|---|---|"]
            lines += [f"| {row['locuteur']} | {row['langue']} | {row['plateformes']} | {row['vrais']} | {row['faux']} | "
                      f"{percent(row[f'erreurs_{CHANGE_FROM}'])} | {percent(row[f'erreurs_{CHANGE_TO}'])} | {int(row['changement_n']):+d} |"
                      for row in frame.head(TOP_SPEAKERS).to_dict("records")]
            lines.append("")
        lines.append("- Erreurs de tous les modèles par locuteur : `suite/par_locuteur_tous.csv`.")

    if peak:
        summary = peak["resume"].iloc[0]
        lines += ["", f"### Faux d'ML-ITW sous {PEAK_THRESHOLD} pour {PEAK_MODEL}", "",
                  f"- Seuil fixé avant de regarder les extraits. {int(summary.faux_dans_le_pic)} faux sur {int(summary.faux_mlitw)} "
                  f"({percent(summary.faux_dans_le_pic / summary.faux_mlitw)} %). ML-ITW ne donne pas le générateur de chaque faux.", ""]
        for name in ("plateforme", "langue"):
            lines += [f"| {name.capitalize()} | Faux | dont sous le seuil | Part de ses faux % | Part du pic % |", "|---|---|---|---|---|"]
            lines += [f"| {row[name]} | {row['faux']} | {row['faux_dans_le_pic']} | {percent(row['part_des_faux_dans_le_pic'])} | "
                      f"{percent(row['part_du_pic'])} |" for row in peak[name].to_dict("records")]
            lines.append("")
        lines += [f"Les {TOP_SPEAKERS} locuteurs qui ont le plus de faux sous le seuil :", "",
                  "| Locuteur | Faux | dont sous le seuil | Part de ses faux % | Part du pic % |", "|---|---|---|---|---|"]
        lines += [f"| {row['locuteur']} | {row['faux']} | {row['faux_dans_le_pic']} | {percent(row['part_des_faux_dans_le_pic'])} | "
                  f"{percent(row['part_du_pic'])} |" for row in peak["locuteur"].head(TOP_SPEAKERS).to_dict("records")]
        lines += ["", "Ces faux selon les autres modèles (classé faux = sous le seuil d'EER du modèle sur ML-ITW) :", "",
                  f"| Modèle | Médiane, faux du pic | Médiane, tous les faux | Classés faux, pic % | Classés faux, tous les faux % | "
                  f"Faux sous {PEAK_THRESHOLD} | dont dans le pic de {PEAK_MODEL} |", "|---|---|---|---|---|---|---|"]
        lines += [f"| {row.modele} | {row.mediane_pic:.2f} | {row.mediane_tous_les_faux:.2f} | {percent(row.pic_classes_faux)} | "
                  f"{percent(row.tous_les_faux_classes_faux)} | {row.faux_sous_le_seuil_du_pic} | {row.dont_dans_le_pic} |"
                  for row in peak["modeles"].itertuples()]
        lines.append("- Extraits concernés : `suite/pic_extraits.csv`.")

    if not choices.empty:
        lines += ["", "### Choix du checkpoint selon la partie de la liste de choix (quart retenu)", "",
                  "- SpoofCeleb dev contient A06 et A07 (GradTTS), vues à l'entraînement par G1 et G3mix (A06), par C1, C2, C0_25, "
                  "L20, F, C1sansM et les répétitions de C1. Sans A06 ni A07 : seulement pour les runs qui ont gardé les scores "
                  "de la liste de choix (runs de la suite). Les quarts non retenus ne sont pas gardés : un autre choix n'est "
                  "pas évalué.", "",
                  "| Run | Retenu (toute la liste) | ASVspoof dev seul | SpoofCeleb dev seul | SpoofCeleb sans A06 ni A07, avec ASVspoof dev |",
                  "|---|---|---|---|---|"]
        lines += [f"| {row.run} | {row.retenu} | {row.asvspoof_dev_seul} | {row.spoofceleb_dev_seul} | "
                  f"{'—' if row.sans_A06_A07 is None or pd.isna(row.sans_A06_A07) else int(row.sans_A06_A07)} |" for row in choices.itertuples()]
        lines.append("- Égalité : le quart le plus tôt, comme train_mirror.py.")

    if (output_directory / "histogrammes_suite.png").exists():
        lines += ["", "- Figure : `suite/histogrammes_suite.png`."]
    common.write_summary_fragment(arguments, "78_suite", "\n".join(lines))



# ================================================================ main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    protocols_parser = commands.add_parser("protocols")
    protocols_parser.add_argument("--protocols", required=True, help="dossier de build_spoofceleb_protocol.py (runs.json, listes/)")

    analyses_parser = common.add_common_arguments(commands.add_parser("analyses"))
    analyses_parser.add_argument("--runs", required=True, help="dossier des runs (run.json de chacun)")
    analyses_parser.add_argument("--protocols", help="dossier des protocoles (selection.csv)")
    analyses_parser.add_argument("--platforms", required=True, help="CSV uid, platform des extraits d'ML-ITW")
    analyses_parser.add_argument("--n-boot", type=int, default=1000)
    arguments = parser.parse_args()
    if arguments.command == "analyses":
        common.seed_everything(arguments.seed)
        analyses(arguments)
    else:
        protocols(arguments)


if __name__ == "__main__":
    main()
