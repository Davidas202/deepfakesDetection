"""Étape 29. Profil par couche appris dans ML-ITW, à côté du profil appris en labo (<out>/E29_couches_domaine/).

Question. La figure du profil par couche (étapes 16 à 16d) montre une tête MLP entraînée sans aucun extrait d'ML-ITW
(ASVspoof train et 0,25 % de SpoofCeleb), testée sur ML-ITW diagnostic : au mieux 26,0 % à la couche 8. Les sondes des
étapes 20 et 22 montrent ce que la couche 8 contient quand la tête est apprise dans ML-ITW (régression logistique
17,3 %, MLP 12,8 % sur le réseau de Tak). Cette étape fait la même chose pour toutes les couches paires de 2 à 24, avec
exactement la tête de la figure. Seules les données d'entraînement changent entre les deux courbes. Analyse
diagnostique : aucun choix de modèle n'en dépend, la partie finale d'ML-ITW n'est jamais lue.

Représentation. Réseau Best_LA_model_for_DF.pth figé (réseau de Tak), sortie de chaque couche moyennée dans le temps,
déjà en cache dans <etape16x>/plongements/diagnostic (étapes 16, 16b, 16c, 16d). Rien n'est recalculé dans le réseau.

Têtes entraînées dans ML-ITW diagnostic, pour chaque couche.
  MLP  exactement la recette des têtes de la figure (etape16_couches.heads, head_ablation.train_network) :
       StandardScaler, une couche cachée de 256 unités, ReLU, Adam, taux 1e-3, lots de 256, alpha 0,1, classe
       minoritaire répétée. Nombre d'époques choisi par graine sur 20 % des locuteurs de la partie entraînement du pli
       mis de côté (perte log équilibrée, patience 10, au plus 100 époques), puis tête réentraînée sur toute la partie
       entraînement du pli. Comité A : graines 0 à 4, probabilités moyennées (comme la figure). Seule différence avec
       la figure : un seul ensemble d'entraînement par pli, là où la figure moyennait aussi des tirages de SpoofCeleb.
  L    régression logistique de probes.py (StandardScaler, classes pondérées), comme aux étapes 20 et 22.
Plis. Les 5 plis externes groupés par locuteur des étapes 20 et 22 (probes.speaker_folds, graine 7030). Les scores hors
pli des 5 plis sont mis ensemble : un EER par tête et par couche sur les 17 050 extraits.

Contrôles.
  - L à la couche 8 doit redonner la régression logistique de l'étape 22 sur Tak (« tous », 17,305 %), mêmes extraits,
    mêmes plis, même cache. Écart de plus de 0,05 point : arrêt avant les MLP (--reference-l8, 0 pour sauter).
  - La tête de labo de la couche 8 (comité A) doit redonner 26,0 % (rapporté, pas bloquant).

Mesures. EER et IC 95 % par bootstrap sur les locuteurs (--n-boot tirages, graine 7030, les mêmes pour toutes les
colonnes, donc différences appariées) pour la tête de labo (comité A, scores des étapes 16x), L et MLP dans le domaine.
Différences appariées par couche : MLP domaine − labo, L domaine − labo, MLP domaine − L domaine.

Lecture fixée avant les résultats (rapportée, ne sert à aucun choix).
  - Par couche, MLP domaine − L domaine « fait mieux » si sous −1,4 point avec un IC entièrement sous 0, « fait pire »
    dans l'autre sens, « indéterminé » sinon (même règle qu'à l'étape 22).
  - Forme des courbes : on rapporte la couche du plus bas EER de chaque courbe, et l'étendue (plus haut − plus bas) des
    couches 8 à 24 pour la courbe de labo et pour le MLP dans le domaine.

Commande
  profil  (CPU) couche par couche, L puis le MLP. Chaque couche finie est écrite dans scores/, chaque (pli, graine) du
          MLP aussi : un run coupé reprend où il était. Ensuite le rapport sur les couches finies (--report-only pour
          refaire seulement le rapport et la figure).
          Sorties : E29_couches_domaine/eer_par_couche.csv, differences_par_couche.csv, reglage_mlp.csv,
          couches_domaine_config.json, profil_couches_domaine.png et .pdf (les deux courbes MLP),
          profil_couches_mlitw_seul.png et .pdf (le MLP dans ML-ITW seul), la régression logistique en plus sur les
          deux figures avec --with-logistic, resume/290_couches_domaine.md.

Exemple (Colab, voir etape29_couches_domaine_colab.ipynb) :
  python analysis/etape29_couches_domaine.py profil --out <drive>/etape29 --clips <...>/extraits.parquet \\
      --platforms <drive>/mlitw_plateformes.csv \\
      --source etape16c=<local>/etape16c --source etape16d=<local>/etape16d \\
      --source etape16=<local>/etape16 --source etape16b=<local>/etape16b \\
      --witness c8_mlp_temoin=<drive>/etape14/evaluation/E7_finetuning/scores/evaluation/c8_mlp_temoin --jobs 12
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import common
import finetune_eval
from etape20_adaptation import model_scores_frame, parse_named

warnings.filterwarnings("ignore", category=UserWarning)

OUTPUT_DIRECTORY = "E29_couches_domaine"
SCORES_DIRECTORY = "scores"
MLP_PARTS_DIRECTORY = "mlp_plis"
COMMITTEE_A = [0, 1, 2, 3, 4]
LAB = "labo"
LOGISTIC = "L"
MLP = "MLP"
COLUMN_TITLE = {LAB: "MLP labo (sans ML-ITW)", LOGISTIC: "L dans ML-ITW", MLP: "MLP dans ML-ITW"}
DEFAULT_LAYERS = "8,2,4,6,10,12,14,16,18,20,22,24"   # la couche 8 d'abord : elle porte le contrôle



# ================================================================ inputs


def parse_layers(text: str) -> list[int]:
    layers = list(dict.fromkeys(int(value) for value in text.split(",") if value.strip()))
    if not layers or min(layers) < 1 or max(layers) > 24:
        raise SystemExit("--layers : couches de 1 à 24 séparées par des virgules")
    return layers


def cache_folder(source: str) -> Path:
    return Path(source) / "plongements" / "diagnostic"


def lab_score_file(source: str, layer: int) -> Path:
    return Path(source) / "scores" / "diagnostic" / f"l{layer}_A.parquet"


def cached_layers(folder: Path) -> list[int]:
    parts = sorted(folder.glob("part_*.npz"))
    if not parts:
        return []
    return sorted(int(key[1:]) for key in np.load(parts[0], allow_pickle=True).files if key[:1] == "l" and key[1:].isdigit())


# Source of each layer: the first --source (in the order given) whose cache has the layer and its lab scores.
def layer_sources(sources: dict[str, str], layers: list[int]) -> dict[int, str]:
    found: dict[int, str] = {}
    for name, folder in sources.items():
        available = cached_layers(cache_folder(folder))
        print(f"{name} : couches en cache {available}", flush=True)
        for layer in available:
            if layer in layers and layer not in found and lab_score_file(folder, layer).exists():
                found[layer] = name
    missing = [layer for layer in layers if layer not in found]
    if missing:
        raise SystemExit(f"Couches sans cache ou sans scores de labo (comité A) : {missing}")
    return found


def layer_features(folder: Path, uids: list[str], layer: int) -> np.ndarray:
    from linear_head import cached_features

    features = cached_features(folder, uids, f"l{layer}")
    if not np.isfinite(features).all():
        raise SystemExit(f"{folder} : valeurs non finies dans l{layer}")
    return features.astype(np.float32)


def lab_scores(source: str, layer: int, uids: pd.Series) -> np.ndarray:
    from etape16_couches import read_scores

    values = uids.map(read_scores(lab_score_file(source, layer)))
    if values.isna().any():
        raise SystemExit(f"l{layer} [A] de {source} : {int(values.isna().sum())} extraits sans score")
    return values.to_numpy(dtype=float)



# ================================================================ heads


def mlp_settings(arguments: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(hidden=arguments.hidden, batch_size=arguments.batch_size, learning_rate=arguments.learning_rate,
                           patience=arguments.patience, max_epochs=arguments.max_epochs)


# Speakers of the training part of a fold put aside to choose the number of epochs (both classes on both sides).
def held_out_rows(train: np.ndarray, labels: np.ndarray, speakers: np.ndarray, share: float, seed: int,
                  fold: int) -> tuple[np.ndarray, np.ndarray]:
    pool = np.unique(speakers[train])
    count = max(1, int(round(share * len(pool))))
    for attempt in range(100):
        chosen = np.random.default_rng([seed, fold, attempt]).permutation(pool)[:count]
        is_held_out = np.isin(speakers[train], chosen)
        kept, held_out = train[~is_held_out], train[is_held_out]
        if len(np.unique(labels[kept])) == 2 and len(np.unique(labels[held_out])) == 2:
            return kept, held_out
    raise SystemExit(f"Pli {fold} : impossible de mettre de côté des locuteurs des deux classes")


# One member of the committee on one fold: number of epochs on the held-out speakers, then refit on the whole training
# part of the fold, bona fide probability of the test clips.
def mlp_task(task: tuple) -> dict:
    from head_ablation import train_network
    from probes import bona_fide_probability

    layer, fold, seed, features, labels, kept, held_out, train, test, alpha, settings = task
    start = time.time()
    _, curve = train_network(features[kept], labels[kept], alpha, seed, settings.max_epochs, settings,
                             (features[held_out], labels[held_out]))
    losses = [loss for loss, _ in curve]
    best = int(np.argmin(losses))
    network, _ = train_network(features[train], labels[train], alpha, seed, best + 1, settings)
    probability = bona_fide_probability(network, features[test].astype(np.float64))
    return {"couche": layer, "pli": fold, "graine": seed, "epoques_faites": len(curve), "meilleure_epoque": best + 1,
            "perte_validation": float(losses[best]), "eer_validation": float(curve[best][1]),
            "secondes": round(time.time() - start, 1), "probabilite": probability}


def logistic_scores(features: np.ndarray, labels: np.ndarray, folds: list) -> np.ndarray:
    from probes import out_of_fold_scores

    scores = out_of_fold_scores(features, labels, folds)
    if np.isnan(scores).any():
        raise SystemExit("Régression logistique : scores manquants (un pli avec une seule classe ?)")
    return scores


def part_path(directory: Path, layer: int, fold: int, seed: int) -> Path:
    return directory / f"l{layer}_pli{fold}_graine{seed}.npz"


def layer_path(directory: Path, layer: int) -> Path:
    return directory / f"l{layer}.parquet"



# ================================================================ run


def run_layer(layer: int, folder: Path, frame: pd.DataFrame, labels: np.ndarray, speakers: np.ndarray, folds: list,
              arguments: argparse.Namespace, score_directory: Path, timer: common.Timer) -> None:
    features = layer_features(folder, frame.uid.tolist(), layer)
    logistic = logistic_scores(features, labels, folds)
    logistic_eer = common.compute_eer(labels, logistic)
    print(f"l{layer} : L dans ML-ITW, EER {100 * logistic_eer:.2f} % | {timer}", flush=True)
    if layer == 8 and arguments.reference_l8 and not arguments.limit:
        gap = 100 * (logistic_eer - arguments.reference_l8)
        print(f"Contrôle : L à la couche 8 {100 * logistic_eer:.3f} % contre {100 * arguments.reference_l8:.3f} % à "
              f"l'étape 22 (écart {gap:+.3f} point)", flush=True)
        if abs(gap) > 0.05:
            raise SystemExit("Contrôle échoué : la régression logistique ne redonne pas l'étape 22. Arrêter ici et "
                             "m'envoyer ce message (autre liste d'extraits, autres plis ou autre cache ?).")

    parts_directory = score_directory / MLP_PARTS_DIRECTORY
    parts_directory.mkdir(parents=True, exist_ok=True)
    settings = mlp_settings(arguments)
    tasks, done = [], {}
    for fold, (train, test) in enumerate(folds):
        kept, held_out = held_out_rows(train, labels, speakers, arguments.held_out_share, arguments.seed, fold)
        for seed in COMMITTEE_A:
            path = part_path(parts_directory, layer, fold, seed)
            if path.exists():
                saved = np.load(path, allow_pickle=True)
                if len(saved["probabilite"]) == len(test):
                    done[(fold, seed)] = {**json.loads(str(saved["reglage"])), "probabilite": saved["probabilite"]}
                    continue
            tasks.append((layer, fold, seed, features, labels, kept, held_out, train, test, arguments.alpha, settings))
    if tasks:
        print(f"l{layer} : MLP dans ML-ITW, {len(tasks)} entraînements ({len(done)} déjà faits), {arguments.jobs} processus "
              f"| {timer}", flush=True)
    for result in common.parallel_map(mlp_task, tasks, arguments.jobs):
        tuning = {key: value for key, value in result.items() if key != "probabilite"}
        np.savez(part_path(parts_directory, layer, result["pli"], result["graine"]), probabilite=result["probabilite"],
                 reglage=json.dumps(tuning))
        done[(result["pli"], result["graine"])] = result

    mlp = np.full(len(frame), np.nan)
    for fold, (_, test) in enumerate(folds):
        mlp[test] = np.mean([done[(fold, seed)]["probabilite"] for seed in COMMITTEE_A], axis=0)
    if np.isnan(mlp).any():
        raise SystemExit(f"l{layer} : scores MLP manquants")
    common.write_parquet(pd.DataFrame({"uid": frame.uid.astype(str), LOGISTIC: logistic, MLP: mlp}),
                         layer_path(score_directory, layer))
    tuning = pd.DataFrame([{key: value for key, value in record.items() if key != "probabilite"} for record in done.values()])
    tuning_file = score_directory / "reglage_mlp.csv"
    previous = pd.read_csv(tuning_file) if tuning_file.exists() else pd.DataFrame()
    if len(previous):
        previous = previous[previous.couche != layer]
    common.write_csv(pd.concat([previous, tuning]).sort_values(["couche", "pli", "graine"]), tuning_file, index=False)
    print(f"l{layer} : MLP dans ML-ITW, EER {100 * common.compute_eer(labels, mlp):.2f} % "
          f"(époques retenues {int(tuning.meilleure_epoque.min())} à {int(tuning.meilleure_epoque.max())}) | {timer}", flush=True)


def profil(arguments: argparse.Namespace) -> None:
    from etape19_langue import probe_frame
    from probes import speaker_folds

    timer = common.Timer()
    output_directory = common.output_subdirectory(arguments, OUTPUT_DIRECTORY)
    score_directory = output_directory / SCORES_DIRECTORY
    score_directory.mkdir(parents=True, exist_ok=True)
    frame = probe_frame(arguments)
    if arguments.limit:
        kept = frame.groupby("label").speaker.unique().explode().groupby(level=0).head(arguments.limit)
        frame = frame[frame.speaker.isin(set(kept))].reset_index(drop=True)
    labels, speakers = frame.label.to_numpy().astype(int), frame.speaker.astype(str).to_numpy()
    layers = parse_layers(arguments.layers)
    sources = parse_named(arguments.source, "--source")
    source_of = layer_sources(sources, layers)
    folds = speaker_folds(frame, labels, arguments.seed)
    print(f"{len(frame)} extraits, {frame.speaker.nunique()} locuteurs, {len(folds)} plis ; couches "
          f"{', '.join(f'l{layer} ({source_of[layer]})' for layer in layers)} | {timer}", flush=True)

    if not arguments.report_only:
        for layer in layers:
            if layer_path(score_directory, layer).exists() and not arguments.force:
                saved = pd.read_parquet(layer_path(score_directory, layer))
                if saved.uid.astype(str).tolist() == frame.uid.astype(str).tolist():
                    print(f"l{layer} : déjà faite (relance avec --force pour la refaire)", flush=True)
                    continue
            run_layer(layer, cache_folder(sources[source_of[layer]]), frame, labels, speakers, folds, arguments,
                      score_directory, timer)

    finished = [layer for layer in layers if layer_path(score_directory, layer).exists()]
    if not finished:
        raise SystemExit("Aucune couche finie, rien à rapporter")
    report(frame, sorted(finished), source_of, sources, arguments, output_directory, score_directory, timer)



# ================================================================ report


def verdict(delta: float, bounds: tuple[float, float], gap: float) -> str:
    if delta < -gap and bounds[1] < 0:
        return "fait mieux"
    if delta > gap and bounds[0] > 0:
        return "fait pire"
    return "indéterminé"


def report(frame: pd.DataFrame, layers: list[int], source_of: dict[int, str], sources: dict[str, str],
           arguments: argparse.Namespace, output_directory: Path, score_directory: Path, timer: common.Timer) -> None:
    wide = frame[["uid", "label", "speaker"]].copy()
    columns = []
    for layer in layers:
        saved = pd.read_parquet(layer_path(score_directory, layer)).set_index("uid")
        wide[f"{LAB}|l{layer}"] = lab_scores(sources[source_of[layer]], layer, wide.uid)
        wide[f"{LOGISTIC}|l{layer}"] = wide.uid.map(saved[LOGISTIC]).to_numpy()
        wide[f"{MLP}|l{layer}"] = wide.uid.map(saved[MLP]).to_numpy()
        columns += [f"{LAB}|l{layer}", f"{LOGISTIC}|l{layer}", f"{MLP}|l{layer}"]
    witness = parse_named(arguments.witness, "--witness")
    if witness:
        witness_frame = model_scores_frame(wide, witness)
        for name in witness:
            wide[f"témoin|{name}"] = witness_frame[name].to_numpy()
            columns.append(f"témoin|{name}")
    if wide[columns].isna().any().any():
        raise SystemExit("Scores manquants dans le tableau du rapport")
    point, bootstrap = finetune_eval.eer_draws(wide, columns, arguments.n_boot, arguments.seed)

    rows = []
    for layer in layers:
        row = {"couche": layer, "source": source_of[layer]}
        for head in (LAB, LOGISTIC, MLP):
            name = f"{head}|l{layer}"
            low, high = finetune_eval.interval(bootstrap[name])
            row.update({f"eer_{head}": point[name], f"ic_bas_{head}": low, f"ic_haut_{head}": high})
        rows.append(row)
    table = pd.DataFrame(rows)
    common.write_csv(table, output_directory / "eer_par_couche.csv", index=False)

    differences = []
    for layer in layers:
        for first, second in ((MLP, LAB), (LOGISTIC, LAB), (MLP, LOGISTIC)):
            a, b = f"{first}|l{layer}", f"{second}|l{layer}"
            delta = point[a] - point[b]
            bounds = finetune_eval.interval(bootstrap[a] - bootstrap[b])
            differences.append({"couche": layer, "difference": f"{first} − {second}", "delta": delta,
                                "ic_bas": bounds[0], "ic_haut": bounds[1],
                                "verdict": verdict(delta, bounds, arguments.seed_gap / 100) if (first, second) == (MLP, LOGISTIC) else ""})
    differences = pd.DataFrame(differences)
    common.write_csv(differences, output_directory / "differences_par_couche.csv", index=False)

    witness_rows = []
    for name in witness:
        low, high = finetune_eval.interval(bootstrap[f"témoin|{name}"])
        witness_rows.append((name, point[f"témoin|{name}"], low, high))
    plot_profile(table, witness_rows, output_directory, arguments.with_logistic)
    plot_profile(table, witness_rows, output_directory, arguments.with_logistic, with_lab=False, name="profil_couches_mlitw_seul")
    write_summary(frame, table, differences, witness_rows, source_of, arguments, output_directory, score_directory)
    print(table.assign(**{f"eer_{head}": (100 * table[f"eer_{head}"]).round(1) for head in (LAB, LOGISTIC, MLP)})
          [["couche", f"eer_{LAB}", f"eer_{LOGISTIC}", f"eer_{MLP}"]].to_string(index=False))
    print(f"Écrit : {output_directory} | {timer}", flush=True)


def plot_profile(table: pd.DataFrame, witness_rows: list, output_directory: Path, with_logistic: bool = False,
                 with_lab: bool = True, name: str = "profil_couches_domaine") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6.6, 3.9))
    styles = [
        (LAB, "MLP entraîné sans ML-ITW (labo)", dict(color="#2c5d8f", marker="o", linestyle="-", linewidth=2, markersize=5), "#9db7d5"),
        (MLP, "MLP entraîné dans ML-ITW", dict(color="#2e7d4f", marker="s", linestyle="-", linewidth=2, markersize=4.5), "#a8d5b5"),
        (LOGISTIC, "Régression logistique entraînée dans ML-ITW",
         dict(color="#6aa884", marker="^", linestyle="--", linewidth=1.2, markersize=3.5), None),
    ]
    for head, label, style, band in styles:
        if (head == LOGISTIC and not with_logistic) or (head == LAB and not with_lab):
            continue
        if band:
            axis.fill_between(table.couche, 100 * table[f"ic_bas_{head}"], 100 * table[f"ic_haut_{head}"], color=band,
                              alpha=0.35, linewidth=0)
        axis.plot(table.couche, 100 * table[f"eer_{head}"], label=label, **style)
    for witness_name, value, _, _ in witness_rows:
        axis.axhline(100 * value, color="#c0504d", linestyle=":", linewidth=1.3,
                     label=f"Notre modèle ({witness_name}), {100 * value:.1f} %".replace(".", ","))
    axis.set_xticks(table.couche)
    axis.set_xlabel("Couche d'XLS-R (réseau de Tak figé)")
    axis.set_ylabel("EER ML-ITW diagnostic (%)")
    axis.set_ylim(bottom=0)
    axis.grid(alpha=0.25)
    axis.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    figure.tight_layout()
    for suffix in ("png", "pdf"):
        figure.savefig(output_directory / f"{name}.{suffix}", dpi=300)
    plt.close(figure)


def percent(value: float) -> str:
    return "—" if not np.isfinite(value) else f"{100 * value:.1f}"


def with_interval(value: float, low: float, high: float, sign: bool = False) -> str:
    return finetune_eval.with_interval(value, (low, high), sign=sign)


def write_summary(frame, table, differences, witness_rows, source_of, arguments, output_directory, score_directory) -> None:
    tuning_file = score_directory / "reglage_mlp.csv"
    tuning = pd.read_csv(tuning_file) if tuning_file.exists() else pd.DataFrame()
    lines = [
        "## Étape 29 : profil par couche appris dans ML-ITW, à côté du profil appris en labo (ML-ITW diagnostic)",
        "",
        f"- {len(frame)} extraits, {frame.speaker.nunique()} locuteurs. Réseau de Tak figé (Best_LA_model_for_DF.pth), sortie de "
        "chaque couche moyennée dans le temps, caches des étapes 16 à 16d. Partie finale d'ML-ITW non lue. Analyse diagnostique, "
        "aucun choix de modèle n'en dépend.",
        "- Labo : tête MLP de la figure (comité A, graines 0 à 4), entraînée sur ASVspoof train et 0,25 % de SpoofCeleb, scores "
        "des étapes 16 à 16d.",
        f"- MLP dans ML-ITW : même recette (256 unités, alpha {arguments.alpha:g}, Adam {arguments.learning_rate:g}, lots de "
        f"{arguments.batch_size}, classe minoritaire répétée), époques choisies sur {round(100 * arguments.held_out_share)} % "
        f"des locuteurs de la partie entraînement du pli (patience {arguments.patience}, au plus {arguments.max_epochs}), "
        "comité A. 5 plis groupés par locuteur (graine 7030), les mêmes qu'aux étapes 20 et 22.",
        "- L dans ML-ITW : régression logistique de probes.py, mêmes plis.",
        f"- IC 95 % par bootstrap sur les locuteurs ({arguments.n_boot} tirages, graine {arguments.seed}), mêmes tirages pour "
        "toutes les colonnes, différences appariées.",
    ]
    if arguments.limit:
        lines.append(f"- **Essai** (--limit {arguments.limit}) : chiffres sans valeur.")
    lines += ["", "EER % [IC 95 %] par couche", "",
              "| Couche | Labo (MLP, sans ML-ITW) | L dans ML-ITW | MLP dans ML-ITW | Source |", "|---|---|---|---|---|"]
    for row in table.itertuples():
        cells = [with_interval(getattr(row, f"eer_{head}"), getattr(row, f"ic_bas_{head}"), getattr(row, f"ic_haut_{head}"))
                 for head in (LAB, LOGISTIC, MLP)]
        lines.append(f"| l{row.couche} | {' | '.join(cells)} | {row.source} |")
    for name, value, low, high in witness_rows:
        lines.append(f"\n- Témoin {name} sur les mêmes extraits : {with_interval(value, low, high)}.")
    lines += ["", "Différences appariées, points [IC 95 %]. Règle fixée avant les résultats pour MLP − L : fait mieux si sous "
              f"−{arguments.seed_gap:g} point avec un IC entièrement sous 0, fait pire dans l'autre sens, indéterminé sinon.", "",
              "| Couche | MLP − labo | L − labo | MLP − L | Verdict MLP − L |", "|---|---|---|---|---|"]
    for layer in table.couche:
        part = differences[differences.couche == layer].set_index("difference")
        cells = [with_interval(part.loc[name, "delta"], part.loc[name, "ic_bas"], part.loc[name, "ic_haut"], sign=True)
                 for name in (f"{MLP} − {LAB}", f"{LOGISTIC} − {LAB}", f"{MLP} − {LOGISTIC}")]
        lines.append(f"| l{layer} | {' | '.join(cells)} | {part.loc[f'{MLP} − {LOGISTIC}', 'verdict']} |")
    lines += ["", "Forme des courbes (lecture fixée d'avance)", ""]
    for head in (LAB, LOGISTIC, MLP):
        best = table.loc[table[f"eer_{head}"].idxmin()]
        deep = table[table.couche >= 8][f"eer_{head}"]
        spread = f"{100 * (deep.max() - deep.min()):.1f} points" if len(deep) > 1 else "—"
        lines.append(f"- {COLUMN_TITLE[head]} : plus bas EER à l{int(best.couche)} ({percent(best[f'eer_{head}'])} %), "
                     f"étendue des couches 8 à 24 {spread}.")
    if len(tuning):
        lines += ["", f"- Époques retenues pour le MLP dans ML-ITW : {int(tuning.meilleure_epoque.min())} à "
                  f"{int(tuning.meilleure_epoque.max())} (médiane {tuning.meilleure_epoque.median():g}), détail dans "
                  "scores/reglage_mlp.csv."]
    lines += ["", "Contrôles", "",
              f"- L à la couche 8 contre l'étape 22 (Tak, « tous », {100 * arguments.reference_l8:.3f} %) : vérifié pendant le "
              "run, arrêt si l'écart dépasse 0,05 point." if arguments.reference_l8 and not arguments.limit else
              "- Contrôle contre l'étape 22 sauté.",
              f"- Labo à la couche 8 (attendu 26,0 % d'après la figure) : "
              f"{percent(table.set_index('couche').eer_labo.get(8, np.nan))} %.",
              "", "Limites", "",
              "- Sondes entraînées et testées dans ML-ITW diagnostic, locuteurs différents mais plateformes et sources partagées "
              "(plateforme seule 33,7 %, niveau seul 39,9 % à l'étape 20).",
              "- Le MLP de labo moyennait aussi des tirages de SpoofCeleb ; ici, un seul ensemble d'entraînement par pli.",
              "- Borne atteinte avec des étiquettes du domaine cible, pas un détecteur proposé.",
              "", "- Tableaux : `E29_couches_domaine/eer_par_couche.csv`, `differences_par_couche.csv`, `scores/`, figure : "
              "`profil_couches_domaine.png` et `.pdf`."]
    summary_directory = common.output_subdirectory(arguments, "resume")
    (summary_directory / "290_couches_domaine.md").write_text("\n".join(lines) + "\n")
    common.save_json({"couches": [int(layer) for layer in table.couche], "source_par_couche": {f"l{k}": v for k, v in source_of.items()},
                      "comite": COMMITTEE_A, "alpha": arguments.alpha, "unites_cachees": arguments.hidden,
                      "taux": arguments.learning_rate, "lots": arguments.batch_size, "patience": arguments.patience,
                      "epoques_max": arguments.max_epochs, "locuteurs_mis_de_cote": arguments.held_out_share,
                      "graine": arguments.seed, "n_boot": arguments.n_boot, "limite": arguments.limit},
                     output_directory / "couches_domaine_config.json")



# ================================================================ main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("profil", help="têtes par couche apprises dans ML-ITW, puis rapport")
    command.add_argument("--out", required=True, help="dossier de l'étape (etape29)")
    command.add_argument("--clips", required=True, help="extraits.parquet de la partie diagnostic (étape 13)")
    command.add_argument("--platforms", required=True, help="mlitw_plateformes.csv")
    command.add_argument("--source", action="append", required=True,
                         help="nom=dossier d'une étape 16x (plongements/diagnostic et scores/diagnostic) ; le premier qui a une couche gagne")
    command.add_argument("--witness", action="append", help="nom=scores d'un modèle à tracer en ligne horizontale")
    command.add_argument("--layers", default=DEFAULT_LAYERS)
    command.add_argument("--hidden", type=int, default=256)
    command.add_argument("--alpha", type=float, default=0.1)
    command.add_argument("--learning-rate", type=float, default=1e-3)
    command.add_argument("--batch-size", type=int, default=256)
    command.add_argument("--max-epochs", type=int, default=100)
    command.add_argument("--patience", type=int, default=10)
    command.add_argument("--held-out-share", type=float, default=0.2)
    command.add_argument("--reference-l8", type=float, default=0.17305089677727634,
                         help="EER de L sur la couche 8 de Tak à l'étape 22 (fewshot_mlp_tous.csv) ; 0 pour sauter")
    command.add_argument("--seed-gap", type=float, default=1.4, help="seuil des verdicts, en points")
    command.add_argument("--n-boot", type=int, default=1000)
    command.add_argument("--seed", type=int, default=common.SEED)
    command.add_argument("--jobs", type=int, default=1)
    command.add_argument("--limit", type=int, default=0, help="essai : locuteurs par classe")
    command.add_argument("--force", action="store_true", help="refaire les couches déjà finies")
    command.add_argument("--report-only", action="store_true", help="rapport et figure sur les couches déjà finies")
    command.add_argument("--with-logistic", action="store_true",
                         help="ajouter la régression logistique à la figure (toujours calculée et rapportée dans le tableau)")
    arguments = parser.parse_args()
    arguments.output_directory = arguments.out
    common.seed_everything(arguments.seed)
    profil(arguments)


if __name__ == "__main__":
    main()
