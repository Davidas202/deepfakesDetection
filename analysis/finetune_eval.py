"""Étape 7. Evaluation of the validation fine-tunings (<out>/E7_finetuning/).

Commands:
  lists   (Mac) fixed evaluation clips, written next to the ASVspoof pack of
          scripts/build_spoofceleb_protocol.py (--pack):
            evaluation.parquet         ML-ITW diagnostic (every clip), In-the-Wild (10 000 clips, class shares
                                       kept, spread over speakers), ASVspoof 2019 eval (the 5 000 clips of the
                                       pack, evaluation_asvspoof.csv)
            evaluation_finale.parquet  ML-ITW final part, scored only at the very end, for T and the kept run
          Columns: uid, corpus, label, speaker, language, racine (mlitw, itw, asvspoof or spoofceleb) and chemin
          (Hugging Face path for ML-ITW, otherwise relative to the root of racine).
  score   (Colab) scores each --model name=checkpoint on --list, plus the SpoofCeleb eval files of
          --spoofceleb-list, with the input of eval_eer.py (no RawBoost, repeat to 64 600 samples). Scores are
          cached in <out>/E7_finetuning/scores/<list name>/<model>/part_*.parquet, so a cut loses at most one
          part. --truncated-model name=retenu.pth scores a run of analysis/truncated_model.py (built from --weights,
          then loaded by load_truncated). With --level-dbfs, every clip, bona fide and spoofed, is set to that RMS
          level by degrade_itw.niveau_rms (the "niveau" condition of interventions.py) on the decoded 16 kHz audio,
          before the crop / repeat; the scores then go to scores/<list name>_niveau/ (étape 13).
  report  EER per model and corpus with 95 % intervals (bootstrap over speakers, the same draws for every
          model, so differences between models are paired), the gain over T, the share of the gain of C2
          reached by C0_25 and C1, the comparisons fixed by the design (V, F and G1 against C1, L20 against
          C0_25), the bona fide rejected and spoofs accepted at each model's EER threshold on ASVspoof eval,
          the selection EER of each quarter, the loss curves, and the predictions of step 6 next to the
          results when --predictions is given. Numbers only. Fragment resume/70_finetuning.md.
  breakdown  ML-ITW of --list-name by platform (--platforms, uid and platform) and by speaker, for --models
          (the reference first, T,C1 by default): EER and paired gain per platform, the share of clips each
          model gets wrong at its EER threshold on ML-ITW, the hardest speakers, the AUC and median scores of
          each class, and the score histograms of the runs. Fragment resume/76_decoupage.md.

Example:
  python analysis/finetune_eval.py lists --out outputs/analyse_corpus --pack outputs/etape7_paquet
  python analysis/finetune_eval.py score --out <drive>/analyse_corpus --list /content/etape7_paquet/evaluation.parquet \
      --spoofceleb-list <drive>/etape7/protocoles/evaluation_spoofceleb.csv --la-root /content/etape7_paquet/LA \
      --itw-root /content/release_in_the_wild --spoofceleb-root /content/spoofceleb_audio \
      --model depart=poids/Best_LA_model_for_DF.pth --model T=<drive>/etape7/runs/T/retenu.pth ...
  python analysis/finetune_eval.py report --out <drive>/analyse_corpus --runs <drive>/etape7/runs \
      --protocols <drive>/etape7/protocoles
  python analysis/finetune_eval.py breakdown --out <drive>/etape7/evaluation --platforms <drive>/mlitw_plateformes.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

import common


RUN_ORDER = ["depart", "T", "C0_25", "C1", "C2", "V", "F", "G1", "L20", "G1b", "G3mix",
             "C1_s2", "G1b_s2", "C1sansM", "C1sansG"]
DOSE_PERCENT = {"T": 0.0, "C0_25": 0.25, "C1": 1.0, "C2": 2.0}
# Pairs fixed by the design: (run, reference, question)
COMPARISONS = [("V", "C1", "vrais de SpoofCeleb seuls"), ("F", "C1", "faux de SpoofCeleb seuls"),
               ("G1", "C1", "une seule famille de générateurs"), ("L20", "C0_25", "20 locuteurs"),
               ("G1b", "C1", "une autre famille seule"), ("G1b", "G1", "une famille contre une autre"),
               ("G3mix", "C1", "3 générateurs de 3 familles"), ("G3mix", "G1", "3 familles contre 1, à 3 générateurs")]
GROUPS = [("mlitw", "ML-ITW"), ("mlitw_anglais", "ML-ITW anglais"), ("mlitw_autres", "ML-ITW autres langues"),
          ("itw", "In-the-Wild"), ("asv19_eval", "ASVspoof eval"), ("scl_eval", "SpoofCeleb eval")]
ITW_SIZE = 10_000
PART_SIZE = 2_000



# ================================================================ lists (Mac)


def evaluation_rows(clips: pd.DataFrame, racine: str) -> pd.DataFrame:
    rows = clips[["uid", "corpus", "label", "speaker", "language"]].copy()
    rows["racine"] = racine
    rows["fichier"] = clips.fichier.map(lambda name: Path(str(name)).name)
    if racine == "mlitw":
        rows["chemin"] = clips.chemin
    else:
        rows["chemin"] = clips.fichier.map(lambda name: Path(str(name)).name)
    return rows


def make_lists(arguments: argparse.Namespace) -> None:
    manifest = common.load_manifest(arguments)
    pack = Path(arguments.pack)
    mlitw = manifest[manifest.corpus == "mlitw"]
    itw = manifest[manifest.corpus == "itw"]
    itw_quota = {label: round(ITW_SIZE * share) for label, share in itw.label.value_counts(normalize=True).items()}
    itw_sample = pd.concat([common.stratified_subsample(itw[itw.label == label], quota, arguments.seed, "speaker")
                            for label, quota in itw_quota.items()])
    asvspoof_list = pd.read_csv(pack / "evaluation_asvspoof.csv", dtype=str, keep_default_na=False)
    asvspoof = pd.DataFrame({"uid": "asv19_eval/" + asvspoof_list.cle, "corpus": "asv19_eval",
                             "label": asvspoof_list.label.astype(int), "speaker": asvspoof_list.locuteur,
                             "language": "english", "racine": "asvspoof", "chemin": asvspoof_list.chemin,
                             "fichier": asvspoof_list.chemin.map(lambda path: Path(path).name)})
    evaluation = pd.concat([evaluation_rows(mlitw[mlitw.partie == "diagnostic"], "mlitw"),
                            evaluation_rows(itw_sample, "itw"), asvspoof], ignore_index=True)
    final = evaluation_rows(mlitw[mlitw.partie == "finale"], "mlitw")
    for name, frame in (("evaluation", evaluation), ("evaluation_finale", final)):
        common.write_parquet(frame.sort_values("uid").reset_index(drop=True), pack / f"{name}.parquet")
    counts = evaluation.groupby(["corpus", "label"]).size().unstack()
    print(counts.to_string(), f"\nML-ITW finale : {len(final)} extraits (à part)")



# ================================================================ score (Colab)


def load_evaluation_list(arguments: argparse.Namespace) -> pd.DataFrame:
    clips = pd.read_parquet(arguments.list)
    if arguments.spoofceleb_list:
        spoofceleb = pd.read_csv(arguments.spoofceleb_list, dtype=str, keep_default_na=False)
        clips = pd.concat([clips, pd.DataFrame({
            "uid": "scl_eval/" + spoofceleb.attaque + "/" + spoofceleb.cle, "corpus": "scl_eval",
            "label": spoofceleb.label.astype(int), "speaker": spoofceleb.locuteur, "language": "english",
            "racine": "spoofceleb", "chemin": spoofceleb.chemin,
            "fichier": spoofceleb.chemin.map(lambda path: Path(path).name)})], ignore_index=True)
    roots = {"asvspoof": arguments.la_root, "itw": arguments.itw_root, "spoofceleb": arguments.spoofceleb_root}
    clips["chemin_complet"] = [path if root == "mlitw" else str(Path(roots[root]) / path)
                               for root, path in zip(clips.racine, clips.chemin)]
    return clips.sort_values("uid").reset_index(drop=True)


# Model of a --model (Tak's full model) or of a --truncated-model (layers kept, linear head), ready for inference.
def build_scoring_model(weights: str, truncated: bool, arguments: argparse.Namespace, device: str):
    if not truncated:
        return common.eval_eer.build_model(arguments.ssl_repo, weights, device)
    import truncated_model
    return truncated_model.load_truncated(arguments.ssl_repo, arguments.weights, weights, arguments.truncated_layers, device)


# Transformation of the decoded audio given by --level-dbfs (None without it).
def level_transform(arguments: argparse.Namespace):
    if arguments.level_dbfs is None:
        return None
    import functools
    import degrade_itw
    return functools.partial(degrade_itw.niveau_rms, dbfs=arguments.level_dbfs)


# Scores of one model on every clip, computed by parts of PART_SIZE clips and cached.
def score_model(name: str, weights: str, clips: pd.DataFrame, arguments: argparse.Namespace, scores_directory: Path,
                truncated: bool = False) -> None:
    import torch

    model_directory = scores_directory / name
    model_directory.mkdir(parents=True, exist_ok=True)
    cached = common.read_cached_parts(model_directory)
    done = set() if cached is None else set(cached.uid)
    todo = clips[~clips.uid.isin(done)]
    print(f"{name} : {len(done)} extraits en cache, {len(todo)} à calculer", flush=True)
    if todo.empty:
        return
    device = common.detect_device(arguments.device)
    model = build_scoring_model(weights, truncated, arguments, device)
    transform = level_transform(arguments)
    for start in range(0, len(todo), PART_SIZE):
        part = todo.iloc[start:start + PART_SIZE]
        scores = np.full(len(part), np.nan, dtype=np.float32)
        with torch.no_grad():
            for waveforms, positions in common.make_audio_loader(part.chemin_complet.tolist(), arguments.batch,
                                                                 arguments.workers, transform):
                scores[positions.numpy()] = model(waveforms.to(device))[:, 1].float().cpu().numpy().ravel()
        common.write_parquet(pd.DataFrame({"uid": part.uid.to_numpy(), "score": scores}), common.next_part_path(model_directory))
        print(f"{name} : {min(start + PART_SIZE, len(todo))}/{len(todo)}", flush=True)


# ML-ITW clips are read by their position in the Hugging Face dataset: checks, on a fixed sample, that
# the position still holds the file the list was made from (same dataset revision as on the Mac).
def check_mlitw_order(clips: pd.DataFrame, seed: int, sample_size: int = 500) -> None:
    mlitw = clips[clips.racine == "mlitw"]
    if mlitw.empty:
        return
    sample = mlitw.sample(min(sample_size, len(mlitw)), random_state=seed)
    dataset = common.mlitw_dataset()
    mismatches = [row.uid for row in sample.itertuples()
                  if Path(str(dataset[common.huggingface_index(row.chemin)]["file"]["path"])).name != row.fichier]
    if mismatches:
        raise SystemExit(f"ML-ITW : {len(mismatches)}/{len(sample)} positions ne tiennent plus le même fichier "
                         f"(par exemple {mismatches[0]}) : le jeu Hugging Face a changé")
    print(f"ML-ITW : ordre vérifié sur {len(sample)} extraits")


def score(arguments: argparse.Namespace) -> None:
    clips = load_evaluation_list(arguments)
    check_mlitw_order(clips, arguments.seed)
    missing = [path for root, path in zip(clips.racine, clips.chemin_complet) if root != "mlitw" and not Path(path).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} fichiers audio absents, par exemple {missing[0]}")
    list_name = Path(arguments.list).stem + ("" if arguments.level_dbfs is None else "_niveau")
    scores_directory = common.output_subdirectory(arguments, "E7_finetuning", "scores", list_name)
    check_normalization(scores_directory, arguments.level_dbfs)
    common.write_parquet(clips.drop(columns="chemin_complet"), scores_directory / "extraits.parquet")
    specifications = [(specification, False) for specification in arguments.model or []]
    specifications += [(specification, True) for specification in arguments.truncated_model or []]
    if not specifications:
        raise SystemExit("--model ou --truncated-model : au moins un modèle à noter")
    for specification, truncated in specifications:
        name, weights = specification.split("=", 1)
        score_model(name, weights, clips, arguments, scores_directory, truncated)


# A scores folder holds one input only: the level of --level-dbfs is written in it and checked when a run resumes,
# so scores at two different levels are never mixed.
def check_normalization(scores_directory: Path, level_dbfs: float | None) -> None:
    if level_dbfs is None:
        return
    path = scores_directory / "normalisation.json"
    if path.exists():
        written = json.loads(path.read_text())["level_dbfs"]
        if written != level_dbfs:
            raise SystemExit(f"{scores_directory} contient des scores à {written} dBFS, pas à {level_dbfs}")
        return
    path.write_text(json.dumps({"level_dbfs": level_dbfs, "fonction": "degrade_itw.niveau_rms"}) + "\n")



# ================================================================ report


# One column per model with its score, one row per clip (only clips every model has scored).
def wide_scores(scores_directory: Path) -> tuple[pd.DataFrame, list[str]]:
    clips = pd.read_parquet(scores_directory / "extraits.parquet")
    found = {path.name for path in scores_directory.iterdir() if path.is_dir()}
    models = [name for name in RUN_ORDER if name in found] + sorted(found - set(RUN_ORDER))
    for name in models:
        model_scores = common.read_cached_parts(scores_directory / name).drop_duplicates("uid").set_index("uid").score
        clips[name] = clips.uid.map(model_scores)
    complete = clips[models].notna().all(axis=1)
    if not complete.all():
        print(f"{int((~complete).sum())} extraits sans score pour au moins un modèle : écartés")
    return clips[complete].reset_index(drop=True), models


def group_rows(clips: pd.DataFrame, group: str) -> pd.DataFrame:
    if group == "mlitw_anglais":
        return clips[(clips.corpus == "mlitw") & (clips.language == "english")]
    if group == "mlitw_autres":
        return clips[(clips.corpus == "mlitw") & (clips.language != "english")]
    return clips[clips.corpus == group]


# EER of every model on the group, then on bootstrap draws of the speakers (rows = draws, the same draws
# for every model). Draws missing a class are skipped.
def eer_draws(frame: pd.DataFrame, models: list[str], draws: int, seed: int) -> tuple[pd.Series, pd.DataFrame]:
    labels = frame.label.to_numpy()
    point = pd.Series({name: common.compute_eer(labels, frame[name].to_numpy()) for name in models})
    random_generator = np.random.default_rng(seed)
    members = common.group_members(frame)
    rows = []
    for _ in range(draws):
        drawn = common.resample_groups(members, random_generator)
        if labels[drawn].min() == labels[drawn].max():
            continue
        rows.append({name: common.compute_eer(labels[drawn], frame[name].to_numpy()[drawn]) for name in models})
    return point, pd.DataFrame(rows, columns=models)


def interval(values: pd.Series | np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan
    lower, upper = np.percentile(values, [2.5, 97.5])
    return float(lower), float(upper)


def with_interval(value: float, bounds: tuple[float, float], scale: float = 100, digits: int = 1, sign: bool = False) -> str:
    if not np.isfinite(value):
        return "—"
    text = f"{scale * value:+.{digits}f}" if sign else f"{scale * value:.{digits}f}"
    if np.isfinite(bounds[0]):
        text += f" [{scale * bounds[0]:.{digits}f} ; {scale * bounds[1]:.{digits}f}]"
    return text


# Share of bona fide rejected and spoofs accepted at the model's EER threshold on ASVspoof eval.
def threshold_rates(clips: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    asvspoof = clips[clips.corpus == "asv19_eval"]
    rows = []
    if asvspoof.label.nunique() < 2:
        return pd.DataFrame(rows, columns=["modele", "groupe", "seuil", "vrais_rejetes", "faux_acceptes"])
    for name in models:
        _, threshold = common.compute_eer_and_threshold(asvspoof.label, asvspoof[name])
        for group, _ in GROUPS:
            frame = group_rows(clips, group)
            if frame.empty:
                continue
            rows.append({"modele": name, "groupe": group, "seuil": threshold,
                         "vrais_rejetes": float((frame[frame.label == 1][name] < threshold).mean()),
                         "faux_acceptes": float((frame[frame.label == 0][name] >= threshold).mean())})
    return pd.DataFrame(rows)


def run_records(runs_directory: Path | None, models: list[str]) -> dict[str, dict]:
    records = {}
    for name in models:
        path = runs_directory / name / "run.json" if runs_directory else None
        if path is not None and path.exists():
            records[name] = json.loads(path.read_text())
    return records


def plot_dose_curve(gains: pd.DataFrame, path: Path, pyplot: ModuleType) -> None:
    rows = gains[(gains.groupe == "mlitw") & gains.modele.isin(DOSE_PERCENT) & (gains.modele != "T")].copy()
    if rows.empty:
        return
    rows["pourcent"] = rows.modele.map(DOSE_PERCENT)
    rows = rows.sort_values("pourcent")
    figure, axis = pyplot.subplots(figsize=(5, 3.4))
    axis.errorbar(rows.pourcent, 100 * rows.gain, yerr=[100 * (rows.gain - rows.gain_ic_bas), 100 * (rows.gain_ic_haut - rows.gain)],
                  color=common.CATEGORICAL_COLORS[0], marker="o", capsize=3)
    axis.axhline(0, color="#52514e", linewidth=0.8)
    axis.set_xscale("log")
    # Only the doses as ticks: the minor ticks of the log scale overlapped their labels
    axis.xaxis.set_minor_locator(pyplot.NullLocator())
    axis.set_xticks(rows.pourcent, [f"{value:g} %" for value in rows.pourcent])
    axis.set_xlabel("part de SpoofCeleb train")
    axis.set_ylabel("gain d'EER sur T (points)")
    axis.set_title("Étape 7, ML-ITW diagnostic")
    figure.savefig(path)
    pyplot.close(figure)


def plot_loss_curves(records: dict[str, dict], path: Path, pyplot: ModuleType) -> None:
    curves = {name: record["curve"] for name, record in records.items() if record.get("curve")}
    if not curves:
        return
    figure, axis = pyplot.subplots(figsize=(6, 3.4))
    for position, (name, curve) in enumerate(curves.items()):
        axis.plot([point["update"] for point in curve], [point["train_loss"] for point in curve], label=name,
                  color=common.CATEGORICAL_COLORS[position % len(common.CATEGORICAL_COLORS)], linewidth=1.2)
    axis.set_xlabel("mise à jour")
    axis.set_ylabel("perte d'entraînement")
    axis.legend(fontsize=7, ncol=2)
    figure.savefig(path)
    pyplot.close(figure)


def report(arguments: argparse.Namespace) -> None:
    scores_directory = common.output_subdirectory(arguments, "E7_finetuning", "scores", arguments.list_name)
    # The final part of ML-ITW gets its own folder and fragment, next to the diagnostic ones
    is_main_list = arguments.list_name == "evaluation"
    output_directory = common.output_subdirectory(arguments, "E7_finetuning", *([] if is_main_list else [arguments.list_name]))
    clips, models = wide_scores(scores_directory)
    reference = "T" if "T" in models else None

    eer_rows, gain_rows, share_rows, comparison_rows = [], [], [], []
    for group, _ in GROUPS:
        frame = group_rows(clips, group)
        if frame.empty or frame.label.nunique() < 2:
            continue
        point, draws = eer_draws(frame, models, arguments.n_boot, arguments.seed)
        for name in models:
            lower, upper = interval(draws[name])
            eer_rows.append({"modele": name, "groupe": group, "extraits": len(frame), "locuteurs": frame.speaker.nunique(),
                             "eer": point[name], "eer_ic_bas": lower, "eer_ic_haut": upper, "tirages": len(draws)})
            if reference and name != reference:
                lower, upper = interval(draws[reference] - draws[name])
                gain_rows.append({"modele": name, "groupe": group, "gain": point[reference] - point[name],
                                  "gain_ic_bas": lower, "gain_ic_haut": upper})
        for run, compared, question in COMPARISONS:
            if run in models and compared in models:
                lower, upper = interval(draws[run] - draws[compared])
                comparison_rows.append({"run": run, "comparaison": compared, "question": question, "groupe": group,
                                        "difference": point[run] - point[compared], "ic_bas": lower, "ic_haut": upper})
        if reference and "C2" in models:
            top_gain_draws = draws[reference] - draws["C2"]
            for name in ("C0_25", "C1"):
                if name not in models:
                    continue
                valid = top_gain_draws > 0
                share_draws = (draws[reference] - draws[name])[valid] / top_gain_draws[valid]
                top_gain = point[reference] - point["C2"]
                share = (point[reference] - point[name]) / top_gain if top_gain > 0 else np.nan
                lower, upper = interval(share_draws)
                share_rows.append({"modele": name, "groupe": group, "part_du_gain_C2": share, "ic_bas": lower,
                                   "ic_haut": upper, "tirages_valides": int(valid.sum())})

    eers, gains = pd.DataFrame(eer_rows), pd.DataFrame(gain_rows)
    shares, comparisons = pd.DataFrame(share_rows), pd.DataFrame(comparison_rows)
    rates = threshold_rates(clips, models)
    for name, frame in (("eer", eers), ("gains", gains), ("part_du_gain", shares), ("comparaisons", comparisons), ("seuils", rates)):
        common.write_csv(frame, output_directory / f"{name}.csv", index=False)

    records = run_records(Path(arguments.runs) if arguments.runs else None, models)
    pyplot = common.setup_matplotlib()
    if not gains.empty:
        plot_dose_curve(gains, output_directory / "courbe_dose.png", pyplot)
    plot_loss_curves(records, output_directory / "courbes_perte.png", pyplot)
    predictions = pd.read_csv(arguments.predictions) if arguments.predictions and Path(arguments.predictions).exists() else None
    write_summary(arguments, clips, models, eers, gains, shares, comparisons, rates, records, predictions, output_directory)
    print("Écrit :", output_directory)


def write_summary(arguments, clips, models, eers, gains, shares, comparisons, rates, records, predictions, output_directory) -> None:
    groups = [(group, title) for group, title in GROUPS if group in set(eers.groupe)]
    eer_of = eers.set_index(["modele", "groupe"])
    lines = ["| Modèle | " + " | ".join(title for _, title in groups) + " |", "|---" * (len(groups) + 1) + "|"]
    for name in models:
        cells = [with_interval(eer_of.loc[(name, group), "eer"], (eer_of.loc[(name, group), "eer_ic_bas"],
                                                                     eer_of.loc[(name, group), "eer_ic_haut"])) for group, _ in groups]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    effectifs = ", ".join(f"{title} {int(eer_of.loc[(models[0], group), 'extraits'])} extraits / "
                          f"{int(eer_of.loc[(models[0], group), 'locuteurs'])} locuteurs" for group, title in groups)

    gain_lines = []
    if not gains.empty:
        gain_of = gains.set_index(["modele", "groupe"])
        gain_lines = ["| Run | " + " | ".join(title for _, title in groups) + " |", "|---" * (len(groups) + 1) + "|"]
        for name in [model for model in models if model != "T"]:
            gain_lines.append(f"| {name} | " + " | ".join(
                with_interval(gain_of.loc[(name, group), "gain"], (gain_of.loc[(name, group), "gain_ic_bas"],
                                                                   gain_of.loc[(name, group), "gain_ic_haut"]), sign=True)
                for group, _ in groups) + " |")

    share_lines = [f"| {row.modele} | {dict(GROUPS)[row.groupe]} | {with_interval(row.part_du_gain_C2, (row.ic_bas, row.ic_haut), digits=0)} "
                   f"| {row.tirages_valides} |" for row in shares.itertuples()]
    comparison_lines = [f"| {row.run} − {row.comparaison} | {row.question} | {dict(GROUPS)[row.groupe]} | "
                        f"{with_interval(row.difference, (row.ic_bas, row.ic_haut), sign=True)} |" for row in comparisons.itertuples()]
    rate_lines = [f"| {row.modele} | {dict(GROUPS)[row.groupe]} | {row.seuil:.3f} | {100 * row.vrais_rejetes:.1f} | {100 * row.faux_acceptes:.1f} |"
                  for row in rates.itertuples() if row.groupe in ("mlitw", "itw", "scl_eval")]

    selection_lines = []
    for name, record in records.items():
        for quarter in record.get("selection", []):
            kept = "oui" if record.get("best") and record["best"]["quarter"] == quarter["quarter"] else ""
            selection_lines.append(f"| {name} | {quarter['quarter']} | {quarter['update']} | {quarter.get('eer_all', float('nan')):.2f} | "
                                   f"{quarter.get('eer_asvspoof', float('nan')):.2f} | {quarter.get('eer_spoofceleb', float('nan')):.2f} | {kept} |")
    gpus = sorted({record.get("gpu", "?") for record in records.values()})

    prediction_lines = []
    if predictions is not None and not gains.empty:
        gain_of = gains.set_index(["modele", "groupe"])
        for row in predictions.itertuples():
            key = (row.run, row.groupe)
            measured = with_interval(gain_of.loc[key, "gain"], (gain_of.loc[key, "gain_ic_bas"], gain_of.loc[key, "gain_ic_haut"]),
                                     sign=True) if key in gain_of.index else "—"
            prediction_lines.append(f"| {row.run} | {dict(GROUPS).get(row.groupe, row.groupe)} | {row.prediction} | {measured} |")

    is_main_list = arguments.list_name == "evaluation"
    figures_directory = output_directory.relative_to(common.output_root(arguments))
    text = f"""
## Étape 7, fine-tunings de validation{'' if is_main_list else ' — ML-ITW partie finale'}

- Extraits : {effectifs}. ML-ITW : partie {'diagnostic seulement' if is_main_list else 'finale'}.
- Entrée identique à eval_eer.py (pas de RawBoost, répétition jusqu'à 64 600 échantillons). Checkpoint de chaque
  run : le quart au plus bas EER sur la liste de choix (ASVspoof dev et SpoofCeleb dev). GPU : {', '.join(gpus) or '—'}.
- IC 95 % par bootstrap sur les locuteurs ({arguments.n_boot} tirages), les mêmes tirages pour tous les modèles :
  les gains et les différences sont appariés. « depart » = Best_LA_model_for_DF.pth sans fine-tuning.

### EER (%)

{chr(10).join(lines)}

### Gain d'EER sur T (points, positif = mieux que T)

{chr(10).join(gain_lines) or '—'}

### Part du gain de C2 atteinte (%)

| Run | Groupe | Part [IC] | Tirages où le gain de C2 est positif |
|---|---|---|---|
{chr(10).join(share_lines) or '| — | — | — | — |'}

### Comparaisons prévues (différence d'EER en points, négatif = le run fait mieux)

| Différence | Ce qui change | Groupe | Points [IC] |
|---|---|---|---|
{chr(10).join(comparison_lines) or '| — | — | — | — |'}

### Au seuil d'EER de chaque modèle sur ASVspoof eval

| Modèle | Groupe | Seuil | Vrais rejetés % | Faux acceptés % |
|---|---|---|---|---|
{chr(10).join(rate_lines)}

### Choix du checkpoint (EER % sur la liste de choix, par quart)

| Run | Quart | Mise à jour | Tout | ASVspoof dev | SpoofCeleb dev | Retenu |
|---|---|---|---|---|---|---|
{chr(10).join(selection_lines) or '| — | — | — | — | — | — | — |'}

### Prédictions de l'étape 6 et résultats

| Run | Groupe | Prédiction | Gain mesuré sur T (points) |
|---|---|---|---|
{chr(10).join(prediction_lines) or '| — | — | — | — |'}

- Figures : `{figures_directory}/courbe_dose.png`, `{figures_directory}/courbes_perte.png`.
"""
    common.write_summary_fragment(arguments, "70_finetuning" if is_main_list else "75_finetuning_finale", text)



# ================================================================ breakdown


HISTOGRAM_MODELS = ["depart", "T", "C1", "V", "F", "G1", "G1b", "G3mix"]
HARD_SPEAKER_COUNT = 15
MIN_SPEAKER_CLIPS = 20


# Share of the clips of frame that the model gets wrong at threshold (high score = bona fide).
def error_rates(frame: pd.DataFrame, name: str, threshold: float) -> dict:
    bona_fide, spoofed = frame[frame.label == 1][name], frame[frame.label == 0][name]
    wrong = int((bona_fide < threshold).sum() + (spoofed >= threshold).sum())
    return {"erreurs": wrong / len(frame), "erreurs_n": wrong,
            "vrais_rejetes": float((bona_fide < threshold).mean()) if len(bona_fide) else np.nan,
            "faux_acceptes": float((spoofed >= threshold).mean()) if len(spoofed) else np.nan}


# ML-ITW diagnostic broken down by platform and by speaker, plus the score histograms of each run. A clip's
# error is read at the model's EER threshold on the whole of ML-ITW diagnostic, so the errors of the
# platforms (or of the speakers) add up to the model's errors on the whole part. The EER itself does not
# depend on a fixed threshold: a gain of EER is a better separation of the classes, not a shift of the scores.
def breakdown(arguments: argparse.Namespace) -> None:
    scores_directory = common.output_subdirectory(arguments, "E7_finetuning", "scores", arguments.list_name)
    suffix = "" if arguments.list_name == "evaluation" else f"_{arguments.list_name}"
    output_directory = common.output_subdirectory(arguments, "E7_finetuning", f"decoupage{suffix}")
    clips, models = wide_scores(scores_directory)
    mlitw = clips[clips.corpus == "mlitw"].copy()
    platforms = pd.read_csv(arguments.platforms, dtype=str).drop_duplicates("uid").set_index("uid").platform
    mlitw["platform"] = mlitw.uid.map(platforms).fillna("inconnue")
    compared = [name for name in arguments.models.split(",") if name in models]
    if not compared:
        raise SystemExit(f"aucun des modèles {arguments.models} n'a de scores dans {scores_directory}")
    reference, run = compared[0], compared[-1]
    thresholds = {name: common.compute_eer_and_threshold(mlitw.label, mlitw[name])[1] for name in models}

    platform_rows = []
    for platform, frame in mlitw.groupby("platform"):
        row = {"plateforme": platform, "locuteurs": frame.speaker.nunique(), "extraits": len(frame),
               "vrais": int((frame.label == 1).sum()), "faux": int((frame.label == 0).sum())}
        for name in compared:
            rates = error_rates(frame, name, thresholds[name])
            row.update({f"{key}_{name}": value for key, value in rates.items()})
        if frame.label.nunique() == 2 and frame.speaker.nunique() >= 3:
            point, draws = eer_draws(frame, compared, arguments.n_boot, arguments.seed)
            for name in compared:
                row[f"eer_{name}"], (row[f"eer_{name}_ic_bas"], row[f"eer_{name}_ic_haut"]) = point[name], interval(draws[name])
            if run != reference:
                row["gain"] = point[reference] - point[run]
                row["gain_ic_bas"], row["gain_ic_haut"] = interval(draws[reference] - draws[run])
        platform_rows.append(row)
    by_platform = pd.DataFrame(platform_rows).sort_values("extraits", ascending=False)

    speaker_rows = []
    for speaker, frame in mlitw.groupby("speaker"):
        row = {"locuteur": speaker, "langue": frame.language.mode().iat[0],
               "plateformes": ", ".join(sorted(frame.platform.unique())), "extraits": len(frame),
               "vrais": int((frame.label == 1).sum()), "faux": int((frame.label == 0).sum())}
        for name in compared:
            rates = error_rates(frame, name, thresholds[name])
            row.update({f"{key}_{name}": value for key, value in rates.items()})
        speaker_rows.append(row)
    by_speaker = pd.DataFrame(speaker_rows).sort_values(f"erreurs_{run}", ascending=False)

    separation_rows = []
    for name in models:
        bona_fide, spoofed = mlitw[mlitw.label == 1][name], mlitw[mlitw.label == 0][name]
        separation_rows.append({"modele": name, "eer": common.compute_eer(mlitw.label, mlitw[name]),
                                "auc": common.compute_auc(mlitw.label, mlitw[name]), "seuil_eer_mlitw": thresholds[name],
                                "mediane_vrais": float(bona_fide.median()), "mediane_faux": float(spoofed.median())})
    separation = pd.DataFrame(separation_rows)
    for name, frame in (("par_plateforme", by_platform), ("par_locuteur", by_speaker), ("separation", separation)):
        common.write_csv(frame, output_directory / f"{name}.csv", index=False)

    pyplot = common.setup_matplotlib()
    shown = [name for name in HISTOGRAM_MODELS if name in models]
    low, high = np.percentile(mlitw[shown].to_numpy(), [0.5, 99.5])
    bins = np.linspace(low, high, 60)
    columns = 4
    rows = int(np.ceil(len(shown) / columns))
    figure, axes = pyplot.subplots(rows, columns, figsize=(3.2 * columns, 2.4 * rows), squeeze=False, sharex=True)
    for axis, name in zip(axes.ravel(), shown):
        axis.hist(mlitw[mlitw.label == 1][name], bins=bins, density=True, alpha=0.6, color=common.CATEGORICAL_COLORS[0], label="vrais")
        axis.hist(mlitw[mlitw.label == 0][name], bins=bins, density=True, alpha=0.6, color=common.CATEGORICAL_COLORS[1], label="faux")
        axis.axvline(thresholds[name], color="#52514e", linewidth=0.8, linestyle="--")
        eer = separation.set_index("modele").eer[name]
        axis.set_title(f"{name}, EER {100 * eer:.1f} %")
        axis.set_yticks([])
    for axis in axes.ravel()[len(shown):]:
        axis.set_visible(False)
    axes.ravel()[0].legend(fontsize=7)
    figure.suptitle("ML-ITW diagnostic, scores des vrais et des faux (pointillé = seuil d'EER sur ML-ITW)")
    figure.savefig(output_directory / "histogrammes_mlitw.png")
    pyplot.close(figure)

    write_breakdown_summary(arguments, mlitw, compared, reference, run, by_platform, by_speaker, separation)
    print("Écrit :", output_directory)


def write_breakdown_summary(arguments, mlitw, compared, reference, run, by_platform, by_speaker, separation) -> None:
    percent = lambda value: "—" if pd.isna(value) else f"{100 * value:.1f}"
    lines = [f"## Découpage d'ML-ITW ({arguments.list_name})", "",
             f"- {len(mlitw)} extraits, {mlitw.speaker.nunique()} locuteurs. Erreur d'un extrait lue au seuil d'EER du modèle "
             "sur tout ML-ITW de cette liste ; les erreurs des plateformes (ou des locuteurs) s'additionnent donc à celles du modèle.",
             f"- EER et gain par plateforme : IC 95 % par bootstrap sur les locuteurs de la plateforme ({arguments.n_boot} tirages, "
             "mêmes tirages pour tous les modèles), seulement si la plateforme a les deux classes et au moins 3 locuteurs.",
             "- Aucune interprétation au-delà des chiffres.", "",
             "### Séparation des classes (tout ML-ITW de la liste)", "",
             "| Modèle | EER % | AUC % | Seuil d'EER | Médiane des vrais | Médiane des faux |", "|---|---|---|---|---|---|"]
    lines += [f"| {row.modele} | {percent(row.eer)} | {percent(row.auc)} | {row.seuil_eer_mlitw:.2f} | {row.mediane_vrais:.2f} | "
              f"{row.mediane_faux:.2f} |" for row in separation.itertuples()]
    lines += ["", "- Figure : `histogrammes_mlitw.png`.", "", "### Par plateforme", "",
              "| Plateforme | Locuteurs | Vrais | Faux | " + " | ".join(f"EER {name} % [IC]" for name in compared)
              + (f" | Gain {run} sur {reference} (pts) [IC]" if run != reference else "") + " | "
              + " | ".join(f"Erreurs {name} %" for name in compared) + " |",
              "|---|---|---|---|" + "---|" * (len(compared) * 2 + (run != reference))]
    for row in by_platform.to_dict("records"):
        eers = [with_interval(row.get(f"eer_{name}", np.nan), (row.get(f"eer_{name}_ic_bas", np.nan), row.get(f"eer_{name}_ic_haut", np.nan)))
                for name in compared]
        gain = [with_interval(row.get("gain", np.nan), (row.get("gain_ic_bas", np.nan), row.get("gain_ic_haut", np.nan)), sign=True)] if run != reference else []
        errors = [percent(row[f"erreurs_{name}"]) for name in compared]
        lines.append(f"| {row['plateforme']} | {row['locuteurs']} | {row['vrais']} | {row['faux']} | " + " | ".join(eers + gain + errors) + " |")

    eligible = by_speaker[by_speaker.extraits >= MIN_SPEAKER_CLIPS]
    total_errors = by_speaker[f"erreurs_n_{run}"].sum()
    top_tenth = by_speaker.sort_values(f"erreurs_n_{run}", ascending=False).head(max(1, round(len(by_speaker) / 10)))
    lines += ["", "### Par locuteur", "",
              f"- Locuteurs d'au moins {MIN_SPEAKER_CLIPS} extraits : {len(eligible)} sur {len(by_speaker)}.",
              f"- Avec {run}, {int((eligible[f'erreurs_{run}'] >= 0.5).sum())} d'entre eux ont au moins 50 % d'extraits mal classés "
              f"({int((eligible[f'erreurs_{reference}'] >= 0.5).sum())} avec {reference}).",
              f"- Les {len(top_tenth)} locuteurs (10 %) qui ont le plus d'erreurs de {run} en portent "
              f"{percent(top_tenth[f'erreurs_n_{run}'].sum() / total_errors if total_errors else np.nan)} %, pour "
              f"{percent(top_tenth.extraits.sum() / len(mlitw))} % des extraits.", "",
              f"Les {HARD_SPEAKER_COUNT} locuteurs les plus difficiles pour {run} (au moins {MIN_SPEAKER_CLIPS} extraits) :", "",
              "| Locuteur | Langue | Plateformes | Vrais | Faux | " + " | ".join(f"Erreurs {name} %" for name in compared)
              + f" | Vrais rejetés {run} % | Faux acceptés {run} % |",
              "|---|---|---|---|---|" + "---|" * (len(compared) + 2)]
    for row in eligible.head(HARD_SPEAKER_COUNT).to_dict("records"):
        lines.append(f"| {row['locuteur']} | {row['langue']} | {row['plateformes']} | {row['vrais']} | {row['faux']} | "
                     + " | ".join(percent(row[f"erreurs_{name}"]) for name in compared)
                     + f" | {percent(row[f'vrais_rejetes_{run}'])} | {percent(row[f'faux_acceptes_{run}'])} |")
    lines += ["", "- Tous les locuteurs : `par_locuteur.csv` ; toutes les plateformes : `par_plateforme.csv`."]
    name = "76_decoupage" if arguments.list_name == "evaluation" else f"77_decoupage_{arguments.list_name}"
    common.write_summary_fragment(arguments, name, "\n".join(lines))


# ================================================================ main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    lists_parser = common.add_common_arguments(commands.add_parser("lists"))
    lists_parser.add_argument("--pack", required=True, help="paquet de build_spoofceleb_protocol.py asvspoof-pack")

    score_parser = common.add_common_arguments(commands.add_parser("score"), with_model_options=True)
    score_parser.add_argument("--list", required=True, help="evaluation.parquet ou evaluation_finale.parquet")
    score_parser.add_argument("--spoofceleb-list", help="evaluation_spoofceleb.csv (build_spoofceleb_protocol.py)")
    score_parser.add_argument("--la-root", default="data/LA")
    score_parser.add_argument("--itw-root", default="data/release_in_the_wild")
    score_parser.add_argument("--spoofceleb-root", default="data/spoofceleb")
    score_parser.add_argument("--model", action="append", help="nom=checkpoint, répétable")
    score_parser.add_argument("--truncated-model", action="append",
                              help="nom=retenu.pth d'un run de truncated_model.py, répétable (architecture prise de --weights)")
    score_parser.add_argument("--truncated-layers", type=int, default=8, help="couches de XLS-R gardées par --truncated-model")
    score_parser.add_argument("--level-dbfs", type=float, default=None,
                              help="niveau RMS imposé à chaque extrait avant la coupe (étape 13 : -23)")

    report_parser = common.add_common_arguments(commands.add_parser("report"))
    report_parser.add_argument("--list-name", default="evaluation", help="evaluation ou evaluation_finale")
    report_parser.add_argument("--runs", help="dossier des runs (run.json de chacun)")
    report_parser.add_argument("--predictions", help="CSV run, groupe, prediction (étape 6)")
    report_parser.add_argument("--n-boot", type=int, default=1000)

    breakdown_parser = common.add_common_arguments(commands.add_parser("breakdown"))
    breakdown_parser.add_argument("--list-name", default="evaluation", help="evaluation ou evaluation_finale")
    breakdown_parser.add_argument("--platforms", required=True, help="CSV uid, platform des extraits d'ML-ITW")
    breakdown_parser.add_argument("--models", default="T,C1", help="modèles comparés, la référence en premier")
    breakdown_parser.add_argument("--n-boot", type=int, default=1000)
    arguments = parser.parse_args()
    common.seed_everything(arguments.seed)
    {"lists": make_lists, "score": score, "report": report, "breakdown": breakdown}[arguments.command](arguments)


if __name__ == "__main__":
    main()
