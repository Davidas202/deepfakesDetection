"""Étape 19, bloc A. Le modèle final dépend-il encore des raccourcis du modèle de départ ? (<out>/E19_interventions/)

Mêmes interventions que l'étape 5 (interventions.py, même code de transformation) : ref, silence_1s, vad, niveau,
bande_8k, aac32, opus32, bruit_rsb20 (bruit blanc gaussien à 20 dB de RSB, réglage de l'étape 5). Chaque condition
transforme l'audio décodé à 16 kHz, vrais et faux de la même façon, avant la coupe / répétition à 64 600 échantillons
d'eval_eer.py.

Extraits
  - ASVspoof eval, In-the-Wild et ML-ITW diagnostic : ceux de l'étape 5 (E2_echantillons/intervention.parquet, 1000 vrais
    et 1000 faux par corpus), audio lu dans le paquet de l'étape 2 (--pack, avec son index.csv).
  - SpoofCeleb : les 2000 extraits SpoofCeleb train de l'étape 5 sont tous dans la liste C2, donc vus à l'entraînement
    par c8_mlp_temoin, C2 et coupe8_C2. Ils sont remplacés par des extraits de SpoofCeleb eval, tirés dans la liste
    d'évaluation de l'étape 7 (--spoofceleb-list, aucun locuteur ni fichier en commun avec C2) : au plus 1000 par classe,
    répartis sur les locuteurs, graine 7030. La liste n'a que 500 vrais (40 locuteurs) : tous sont pris, avec 1000 faux.
  La liste notée est écrite dans E19_interventions/extraits.parquet.

Modèles : --model nom=chemin (modèle complet de Tak) et --truncated-model nom=retenu.pth (modèle coupé, lu par
truncated_model.load_truncated, tête linéaire ou comité). Scores en cache par modèle et condition
(E19_interventions/scores/), un score ne dépendant que de l'extrait : un run coupé reprend. Avec --reuse-scores (le cache
de l'étape 5), les scores déjà calculés d'un modèle du même nom sont repris au lieu d'être recalculés.

Mesures par modèle, condition et corpus : EER, Δ = EER(condition) − EER(ref), déplacement moyen du score des vrais et
des faux par rapport à ref (mêmes extraits), ce déplacement divisé par l'écart-type des scores ref du modèle sur le
corpus (les modèles n'ont pas la même échelle de score), vrais rejetés et faux acceptés au seuil du modèle. Seuil, règle
de l'étape 5 : EER d'ASVspoof 2019 eval (A3, scores du manifeste) pour Best_LA_model_for_DF si --manifest est donné,
sinon EER des scores ref du modèle sur les extraits ASVspoof eval de l'échantillon.

IC 95 % par bootstrap sur les locuteurs (1000 tirages, graine 7030), les mêmes tirages pour toutes les conditions et
tous les modèles d'un corpus (finetune_eval.eer_draws), donc Δ et les différences de Δ sont appariés.

Règle fixée avant les résultats, sur ML-ITW. Une intervention fait encore réagir un modèle si |Δ| dépasse --seed-gap
(1,4 point, l'écart entre les deux graines de coupe8_C2) et si l'IC de Δ ne touche pas 0. La différence
Δ(modèle) − Δ(--reference) est rapportée avec son IC, sans verdict. Chiffres seulement.

Sorties : E19_interventions/{extraits.parquet, effets.csv, differences.csv, deplacement_scores.png} et
resume/190_interventions.md.

Exemple :
  python analysis/etape19_interventions.py --out <drive>/etape19/A --clips <...>/E2_echantillons/intervention.parquet \\
      --pack /content/paquet_audio --spoofceleb-list <drive>/etape7/protocoles/evaluation_spoofceleb.csv \\
      --spoofceleb-root /content/spoofceleb_audio --manifest <drive>/analyse_corpus/manifest.parquet \\
      --reuse-scores <drive>/analyse_corpus/scores_interventions --ssl-repo ... --weights poids/Best_LA_model_for_DF.pth \\
      --model Best_LA_model_for_DF=poids/Best_LA_model_for_DF.pth --model C2=<drive>/etape7/runs/C2/retenu.pth \\
      --truncated-model c8_mlp_temoin=<...>/retenu.pth --truncated-model coupe8_C2=<...>/retenu.pth
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

import common
import finetune_eval
from interventions import CONDITION_NAMES, NOISE_SNR_DB, score_condition

OUTPUT_DIRECTORY = "E19_interventions"
SUMMARY_NAME = "190_interventions"
STEP5_CORPORA = ["asv19_eval", "itw", "mlitw"]
CORPUS_ORDER = ["mlitw", "itw", "scl_eval", "asv19_eval"]
CORPUS_TITLE = {"mlitw": "ML-ITW", "itw": "In-the-Wild", "scl_eval": "SpoofCeleb eval", "asv19_eval": "ASVspoof eval"}
VERDICT_CORPUS = "mlitw"
REFERENCE_MODEL = "Best_LA_model_for_DF"
SPOOFCELEB_PER_CLASS = 1000



# ================================================================ clips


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


# Clips of step 5 except SpoofCeleb train, with the path of their copy in the audio pack of step 2.
def step5_clips(clips_path: str, pack: Path) -> pd.DataFrame:
    clips = pd.read_parquet(clips_path)
    clips = clips[clips.corpus.isin(STEP5_CORPORA)].copy()
    mlitw = clips[clips.corpus == "mlitw"]
    if "partie" in clips and (mlitw.partie != "diagnostic").any():
        raise SystemExit("L'échantillon contient des extraits ML-ITW hors de la partie diagnostic")
    index = pd.read_csv(pack / "index.csv").set_index("uid").fichier
    clips["chemin"] = clips.uid.map(index)
    missing = clips[clips.chemin.isna()]
    if len(missing):
        raise SystemExit(f"{len(missing)} extraits absents du paquet {pack} (par exemple {missing.uid.iloc[0]})")
    clips["chemin"] = [str(pack / name) for name in clips.chemin]
    return clips[["uid", "corpus", "label", "speaker", "chemin"]]


# At most per_class clips of each class from the SpoofCeleb eval list of step 7, spread over speakers.
def spoofceleb_eval_clips(list_path: str, root: Path, per_class: int, seed: int) -> pd.DataFrame:
    table = pd.read_csv(list_path, dtype=str, keep_default_na=False)
    clips = pd.DataFrame({"uid": "scl_eval/" + table.attaque + "/" + table.cle, "corpus": "scl_eval",
                          "label": table.label.astype(int), "speaker": table.locuteur,
                          "chemin": [str(root / path) for path in table.chemin]})
    sample = common.stratified_subsample(clips.reset_index(drop=True), per_class, seed, "speaker")
    return sample.sort_values("uid").reset_index(drop=True)


def load_clips(arguments: argparse.Namespace, output_directory: Path) -> pd.DataFrame:
    clips = step5_clips(arguments.clips, Path(arguments.pack))
    if arguments.spoofceleb_list:
        clips = pd.concat([clips, spoofceleb_eval_clips(arguments.spoofceleb_list, Path(arguments.spoofceleb_root),
                                                        arguments.spoofceleb_per_class, arguments.seed)], ignore_index=True)
    if arguments.limit:
        clips = clips.sort_values("uid").groupby(["corpus", "label"]).head(arguments.limit)
    clips = clips.sort_values(["corpus", "uid"]).reset_index(drop=True)
    missing = [path for path in clips.chemin if not Path(path).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} fichiers audio absents, par exemple {missing[0]}")
    common.write_parquet(clips, output_directory / "extraits.parquet")
    print(clips.groupby(["corpus", "label"]).size().unstack().rename(columns=common.CLASS_NAME_PLURAL).to_string(), flush=True)
    return clips



# ================================================================ scores


def build_model(weights: str, truncated: bool, arguments: argparse.Namespace, device: str):
    if not truncated:
        return common.eval_eer.build_model(arguments.ssl_repo, weights, device)
    import truncated_model
    return truncated_model.load_truncated(arguments.ssl_repo, arguments.weights, weights, arguments.truncated_layers, device)


# Copies the step 5 cache of a model and condition into the cache of this step (once), so the clips of step 5 are
# not scored again; clips of other corpora (SpoofCeleb eval) are then missing and scored here.
def take_reused_scores(name: str, condition: str, reuse_directory: Path | None, path: Path) -> None:
    if reuse_directory is None or path.exists():
        return
    reused = reuse_directory / f"{name}_{condition}.parquet"
    if reused.exists():
        shutil.copyfile(reused, path)
        print(f"{name} / {condition} : scores de l'étape 5 repris ({reused})", flush=True)


def scores_for_model(name: str, weights: str, truncated: bool, clips: pd.DataFrame, conditions: list[str],
                     arguments: argparse.Namespace, scores_directory: Path) -> pd.DataFrame:
    reuse_directory = Path(arguments.reuse_scores) if arguments.reuse_scores else None
    model, device = None, None
    frames = []
    for condition in conditions:
        path = scores_directory / f"{name}_{condition}.parquet"
        take_reused_scores(name, condition, reuse_directory, path)
        cached = pd.read_parquet(path) if path.exists() else pd.DataFrame({"uid": [], "score": []})
        missing = clips[~clips.uid.isin(set(cached.uid))]
        if len(missing):
            print(f"{name} / {condition} : {len(missing)} extraits à noter ({len(cached)} en cache)", flush=True)
            if model is None:
                device = common.detect_device(arguments.device)
                model = build_model(weights, truncated, arguments, device)
            cached = pd.concat([cached, score_condition(model, device, missing, condition, arguments)], ignore_index=True)
            common.write_parquet(cached, path)
        scores = cached.drop_duplicates("uid").set_index("uid").score.reindex(clips.uid)
        frames.append(pd.DataFrame({"uid": clips.uid.to_numpy(), "score": scores.to_numpy(), "modele": name, "condition": condition}))
    return pd.concat(frames, ignore_index=True)



# ================================================================ effects


def column_name(model_name: str, condition: str) -> str:
    return f"{model_name}|{condition}"


# EER threshold of each model: the A3 threshold of ASVspoof 2019 eval for the reference model when the manifest holds
# its scores (rule of step 5), otherwise the EER threshold of its ref scores on the ASVspoof eval clips of the sample.
def model_thresholds(wide: pd.DataFrame, models: list[str], manifest_path: str | None) -> dict[str, float]:
    thresholds = {}
    manifest = pd.read_parquet(manifest_path) if manifest_path else None
    asvspoof = wide[wide.corpus == "asv19_eval"]
    for name in models:
        if name == REFERENCE_MODEL and manifest is not None and "score" in manifest and manifest.score.notna().any():
            thresholds[name] = common.asvspoof_eer_threshold(manifest)
        elif asvspoof.label.nunique() == 2:
            thresholds[name] = common.compute_eer_and_threshold(asvspoof.label, asvspoof[column_name(name, "ref")])[1]
        else:
            thresholds[name] = np.nan
    return thresholds


# One row per model, condition and corpus, and one row per (model, condition, corpus) difference with the reference.
def effect_tables(wide: pd.DataFrame, models: list[str], conditions: list[str], reference: str,
                  thresholds: dict[str, float], arguments: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = [column_name(name, condition) for name in models for condition in conditions]
    effect_rows, difference_rows = [], []
    for corpus in [corpus for corpus in CORPUS_ORDER if corpus in set(wide.corpus)]:
        frame = wide[wide.corpus == corpus].reset_index(drop=True)
        point, draws = finetune_eval.eer_draws(frame, columns, arguments.n_boot, arguments.seed)
        for name in models:
            reference_scores = frame[column_name(name, "ref")]
            spread = float(reference_scores.std())
            for condition in conditions:
                column = column_name(name, condition)
                shift = frame[column] - reference_scores
                delta_draws = draws[column] - draws[column_name(name, "ref")]
                eer_bounds = finetune_eval.interval(draws[column])
                delta_bounds = finetune_eval.interval(delta_draws)
                delta = point[column] - point[column_name(name, "ref")]
                row = {"modele": name, "condition": condition, "corpus": corpus, "extraits": len(frame),
                       "locuteurs": frame.speaker.nunique(), "tirages": len(draws),
                       "eer": point[column], "eer_ic_bas": eer_bounds[0], "eer_ic_haut": eer_bounds[1],
                       "delta_eer": delta, "delta_ic_bas": delta_bounds[0], "delta_ic_haut": delta_bounds[1],
                       "seuil": thresholds[name], "ecart_type_ref": spread}
                for label in (1, 0):
                    class_shift = shift[frame.label == label]
                    row[f"score_moyen_{common.CLASS_NAME[label]}"] = float(frame[column][frame.label == label].mean())
                    row[f"deplacement_{common.CLASS_NAME[label]}"] = float(class_shift.mean())
                    row[f"deplacement_reduit_{common.CLASS_NAME[label]}"] = float(class_shift.mean() / spread)
                row["vrais_rejetes"] = float((frame[column][frame.label == 1] < thresholds[name]).mean())
                row["faux_acceptes"] = float((frame[column][frame.label == 0] >= thresholds[name]).mean())
                if corpus == VERDICT_CORPUS and condition != "ref":
                    row["verdict"] = verdict(delta, delta_bounds, arguments.seed_gap)
                effect_rows.append(row)
                if name != reference and condition != "ref":
                    reference_delta_draws = draws[column_name(reference, condition)] - draws[column_name(reference, "ref")]
                    bounds = finetune_eval.interval(delta_draws - reference_delta_draws)
                    reference_delta = point[column_name(reference, condition)] - point[column_name(reference, "ref")]
                    difference_rows.append({"modele": name, "reference": reference, "condition": condition, "corpus": corpus,
                                            "difference": delta - reference_delta, "ic_bas": bounds[0], "ic_haut": bounds[1]})
        print(f"{CORPUS_TITLE[corpus]} : {len(frame)} extraits, {len(draws)} tirages valides", flush=True)
    return pd.DataFrame(effect_rows), pd.DataFrame(difference_rows)


# Rule fixed before the results (see the module docstring)
def verdict(delta: float, bounds: tuple[float, float], seed_gap: float) -> str:
    if abs(delta) > seed_gap and np.isfinite(bounds[0]) and (bounds[0] > 0 or bounds[1] < 0):
        return "réagit"
    return "pas au-delà du bruit"



# ================================================================ figure and summary


# Standardized score shift of every condition, one row of panels per model, one panel per corpus.
def plot_score_shifts(effects: pd.DataFrame, models: list[str], conditions: list[str], path: Path, pyplot: ModuleType) -> None:
    shown_conditions = [condition for condition in conditions if condition != "ref"]
    corpora = [corpus for corpus in CORPUS_ORDER if corpus in set(effects.corpus)]
    figure, axes = pyplot.subplots(len(models), len(corpora), figsize=(3.4 * len(corpora), 2.9 * len(models)),
                                   sharey=True, squeeze=False)
    positions = np.arange(len(shown_conditions))
    for row, name in enumerate(models):
        for column, corpus in enumerate(corpora):
            axis = axes[row][column]
            rows = effects[(effects.modele == name) & (effects.corpus == corpus)].set_index("condition").reindex(shown_conditions)
            for offset, label in ((-0.18, 1), (0.18, 0)):
                axis.bar(positions + offset, rows[f"deplacement_reduit_{common.CLASS_NAME[label]}"], width=0.36,
                         color=common.CLASS_COLOR[label], label=common.CLASS_NAME_PLURAL[label])
            axis.axhline(0, color="#52514e", linewidth=0.8)
            axis.set_xticks(positions, shown_conditions if row == len(models) - 1 else [], rotation=60, fontsize=7)
            axis.set_title(f"{name}, {CORPUS_TITLE[corpus]}", fontsize=8)
        axes[row][0].set_ylabel("déplacement / écart-type ref")
    axes[0][0].legend(fontsize=7)
    figure.suptitle("Étape 19, déplacement moyen du score par intervention (en écarts-types des scores ref du modèle)")
    figure.savefig(path)
    pyplot.close(figure)


def cell(value: float, lower: float, upper: float) -> str:
    return finetune_eval.with_interval(value, (lower, upper), sign=True)


def write_summary(arguments: argparse.Namespace, clips: pd.DataFrame, effects: pd.DataFrame, differences: pd.DataFrame,
                  models: list[str], conditions: list[str], reference: str, reused: list[str]) -> None:
    corpora = [corpus for corpus in CORPUS_ORDER if corpus in set(effects.corpus)]
    of = effects.set_index(["modele", "condition", "corpus"])
    counts = ", ".join(f"{CORPUS_TITLE[corpus]} {int((clips[clips.corpus == corpus].label == 1).sum())} vrais / "
                       f"{int((clips[clips.corpus == corpus].label == 0).sum())} faux "
                       f"({clips[clips.corpus == corpus].speaker.nunique()} locuteurs)" for corpus in corpora)
    lines = ["## Étape 19, bloc A : interventions sur le modèle final", "",
             f"- Extraits : {counts}. ASVspoof eval, In-the-Wild et ML-ITW diagnostic sont ceux de l'étape 5 ; SpoofCeleb eval "
             "remplace SpoofCeleb train (les extraits SpoofCeleb train de l'étape 5 sont tous dans la liste C2).",
             f"- Conditions de l'étape 5, même code (bruit blanc à {NOISE_SNR_DB:.0f} dB de RSB). Δ = EER(condition) − EER(ref), "
             "en points.",
             f"- IC 95 % par bootstrap sur les locuteurs ({arguments.n_boot} tirages, graine {arguments.seed}), mêmes tirages pour "
             "toutes les conditions et tous les modèles d'un corpus : Δ et différences de Δ appariés.",
             f"- Règle fixée avant les résultats, sur ML-ITW : « réagit » si |Δ| > {100 * arguments.seed_gap:.1f} point et IC de Δ "
             "sans 0 ; sinon « pas au-delà du bruit ».",
             f"- Scores de l'étape 5 repris pour : {', '.join(reused) if reused else 'aucun modèle'}.", "",
             "### EER sans intervention (ref), %", "",
             "| Modèle | " + " | ".join(CORPUS_TITLE[corpus] for corpus in corpora) + " |", "|---" * (len(corpora) + 1) + "|"]
    for name in models:
        lines.append(f"| {name} | " + " | ".join(
            finetune_eval.with_interval(of.loc[(name, "ref", corpus), "eer"], (of.loc[(name, "ref", corpus), "eer_ic_bas"],
                                                                                of.loc[(name, "ref", corpus), "eer_ic_haut"]))
            for corpus in corpora) + " |")

    secondary = [corpus for corpus in corpora if corpus != VERDICT_CORPUS]
    lines += ["", "### Δ EER par intervention (points) [IC 95 %]", "",
              "| Modèle | Condition | Δ ML-ITW | Verdict ML-ITW | " + " | ".join(f"Δ {CORPUS_TITLE[corpus]}" for corpus in secondary) + " |",
              "|---|---|---|---|" + "---|" * len(secondary)]
    for name in models:
        for condition in conditions:
            if condition == "ref":
                continue
            main = of.loc[(name, condition, VERDICT_CORPUS)] if (name, condition, VERDICT_CORPUS) in of.index else None
            main_cell = cell(main.delta_eer, main.delta_ic_bas, main.delta_ic_haut) if main is not None else "—"
            main_verdict = main.verdict if main is not None else "—"
            others = [cell(of.loc[(name, condition, corpus), "delta_eer"], of.loc[(name, condition, corpus), "delta_ic_bas"],
                           of.loc[(name, condition, corpus), "delta_ic_haut"]) for corpus in secondary]
            lines.append(f"| {name} | {condition} | {main_cell} | {main_verdict} | " + " | ".join(others) + " |")

    if not differences.empty:
        dof = differences.set_index(["modele", "condition", "corpus"])
        others = [name for name in models if name != reference]
        lines += ["", f"### Δ(modèle) − Δ({reference}), points [IC 95 %], sans verdict", ""]
        for corpus in corpora:
            lines += [f"{CORPUS_TITLE[corpus]}", "", "| Condition | " + " | ".join(others) + " |", "|---" * (len(others) + 1) + "|"]
            for condition in conditions:
                if condition == "ref":
                    continue
                lines.append(f"| {condition} | " + " | ".join(
                    cell(dof.loc[(name, condition, corpus), "difference"], dof.loc[(name, condition, corpus), "ic_bas"],
                         dof.loc[(name, condition, corpus), "ic_haut"]) for name in others) + " |")
            lines.append("")

    lines += [f"### Déplacement des scores et erreurs au seuil du modèle, {CORPUS_TITLE[VERDICT_CORPUS]}", "",
              "Déplacement réduit = déplacement moyen divisé par l'écart-type des scores ref du modèle sur le corpus. Seuil : "
              f"EER d'ASVspoof 2019 eval (A3) pour {REFERENCE_MODEL} si le manifeste est donné, sinon EER des scores ref sur les "
              "extraits ASVspoof eval de l'échantillon.", "",
              "| Modèle | Seuil | Condition | Dépl. vrais | Dépl. faux | Dépl. réduit vrais | Dépl. réduit faux | "
              "Vrais rejetés % | Faux acceptés % |", "|---|---|---|---|---|---|---|---|---|"]
    for name in models:
        for condition in conditions:
            if (name, condition, VERDICT_CORPUS) not in of.index:
                continue
            row = of.loc[(name, condition, VERDICT_CORPUS)]
            lines.append(f"| {name} | {row.seuil:.3f} | {condition} | {row.deplacement_vrai:+.2f} | {row.deplacement_faux:+.2f} | "
                         f"{row.deplacement_reduit_vrai:+.2f} | {row.deplacement_reduit_faux:+.2f} | "
                         f"{100 * row.vrais_rejetes:.1f} | {100 * row.faux_acceptes:.1f} |")
    lines += ["", "- Tous les corpus : `E19_interventions/effets.csv` ; différences : `differences.csv` ; "
              "figure : `deplacement_scores.png`."]
    common.write_summary_fragment(arguments, SUMMARY_NAME, "\n".join(lines))
    print("\n".join(lines))



# ================================================================ main


def main() -> None:
    parser = common.add_common_arguments(argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter), with_model_options=True)
    parser.add_argument("--clips", required=True, help="E2_echantillons/intervention.parquet de l'étape 5")
    parser.add_argument("--pack", required=True, help="paquet audio de l'étape 2 (index.csv)")
    parser.add_argument("--spoofceleb-list", default=None, help="evaluation_spoofceleb.csv de l'étape 7")
    parser.add_argument("--spoofceleb-root", default="data/spoofceleb")
    parser.add_argument("--spoofceleb-per-class", type=int, default=SPOOFCELEB_PER_CLASS)
    parser.add_argument("--manifest", default=None, help="manifeste avec les scores d'ASVspoof eval (seuil A3 du modèle de départ)")
    parser.add_argument("--reuse-scores", default=None, help="cache de l'étape 5 (<nom>_<condition>.parquet)")
    parser.add_argument("--model", action="append", help="nom=checkpoint du modèle complet de Tak, répétable")
    parser.add_argument("--truncated-model", action="append", help="nom=retenu.pth d'un modèle coupé, répétable")
    parser.add_argument("--truncated-layers", type=int, default=8)
    parser.add_argument("--reference", default=REFERENCE_MODEL, help="modèle des différences de Δ")
    parser.add_argument("--figure-models", default=None, help="modèles de la figure, séparés par des virgules")
    parser.add_argument("--conditions", default=",".join(CONDITION_NAMES))
    parser.add_argument("--seed-gap", type=float, default=0.014, help="bruit d'entraînement de référence (fraction d'EER)")
    parser.add_argument("--n-boot", type=int, default=1000)
    arguments = parser.parse_args()
    common.seed_everything(arguments.seed)
    timer = common.Timer()

    conditions = arguments.conditions.split(",")
    if conditions[0] != "ref":
        raise SystemExit("--conditions doit commencer par ref")
    full_models = parse_named(arguments.model, "--model")
    truncated_models = parse_named(arguments.truncated_model, "--truncated-model")
    if set(full_models) & set(truncated_models):
        raise SystemExit(f"Nom donné deux fois : {sorted(set(full_models) & set(truncated_models))}")
    models = list(full_models) + list(truncated_models)
    if arguments.reference not in models:
        raise SystemExit(f"--reference {arguments.reference} n'est pas parmi les modèles notés")
    models = [arguments.reference] + [name for name in models if name != arguments.reference]

    output_directory = common.output_subdirectory(arguments, OUTPUT_DIRECTORY)
    scores_directory = common.output_subdirectory(arguments, OUTPUT_DIRECTORY, "scores")
    clips = load_clips(arguments, output_directory)
    scores = pd.concat([scores_for_model(name, path, name in truncated_models, clips, conditions, arguments, scores_directory)
                        for name, path in {**full_models, **truncated_models}.items()], ignore_index=True)
    print(f"Scores faits | {timer}", flush=True)
    reused = sorted({name for name in models if arguments.reuse_scores
                     and (Path(arguments.reuse_scores) / f"{name}_ref.parquet").exists()})

    if scores.score.isna().any():
        raise SystemExit(f"{int(scores.score.isna().sum())} scores manquants")
    wide = clips[["uid", "corpus", "label", "speaker"]].copy()
    for (name, condition), group in scores.groupby(["modele", "condition"]):
        wide[column_name(name, condition)] = group.set_index("uid").score.reindex(wide.uid).to_numpy()

    thresholds = model_thresholds(wide, models, arguments.manifest)
    effects, differences = effect_tables(wide, models, conditions, arguments.reference, thresholds, arguments)
    common.write_csv(effects, output_directory / "effets.csv", index=False)
    common.write_csv(differences, output_directory / "differences.csv", index=False)
    figure_models = arguments.figure_models.split(",") if arguments.figure_models else models[:2]
    plot_score_shifts(effects, figure_models, conditions, output_directory / "deplacement_scores.png", common.setup_matplotlib())
    write_summary(arguments, clips, effects, differences, models, conditions, arguments.reference, reused)
    print("Écrit :", output_directory, "|", timer)


if __name__ == "__main__":
    main()
