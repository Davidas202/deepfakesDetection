"""Étape 23. SpoofCeleb et ML-ITW dans la couche 8 de c8_mlp_temoin : la direction vrai/faux est-elle la même ? (<out>/E23_domaines/)

Question. Le fine-tuning de c8_mlp_temoin sur SpoofCeleb a-t-il rapproché la direction qui sépare les vrais des faux dans
SpoofCeleb de celle qui les sépare dans ML-ITW ? À l'étape 4 (couche 8 du réseau de Tak, autre échantillon), le cosinus
entre ces deux directions était de 0,09 et une sonde SpoofCeleb donnait 28,3 % d'EER sur ML-ITW. Ici, la même analyse sur
la couche 8 de c8_mlp_temoin, avec une référence intra-corpus pour lire le cosinus. Analyse diagnostique : sur CPU, sans
réseau, aucun choix de modèle n'en dépend, la partie finale d'ML-ITW n'est jamais lue.

Données (plongements déjà extraits, clé l8, moyenne temporelle de la sortie de la couche 8, et score de la tête)
  - ML-ITW diagnostic : cache de l'étape 19, bloc B (--target-cache), 17 050 extraits, plateformes (--platforms).
  - SpoofCeleb eval et ASVspoof eval : cache source de l'étape 20 (--source-cache, extraits.parquet), aucun locuteur ni
    fichier vu à l'entraînement de c8_mlp_temoin.
  Locuteurs préfixés par le corpus. Étiquette 1 = vrai.

A. Séparabilité des domaines. Pour chaque paire de corpus, une sonde (probes.make_probe) dit de quel corpus vient un
   extrait, sans regarder vrai ou faux. Échantillon équilibré (--per-class extraits par classe et par corpus, répartis sur
   les locuteurs), 5 plis groupés par locuteur, AUC hors pli. Aussi sur les vrais seuls et sur les faux seuls.

B. Transfert. Sonde vrai/faux entraînée sur un corpus (--per-class vrais et autant de faux, répartis sur les locuteurs),
   EER sur tous les extraits d'un autre corpus ; diagonale en 5 plis groupés par locuteur, même taille d'entraînement.
   --draws tirages, sans moyenne des scores entre tirages (elle utiliserait plus d'extraits que --per-class) : EER du tirage
   médian avec son IC 95 % (bootstrap sur les locuteurs du corpus testé, --n-boot tirages), plus bas et plus haut des EER
   des tirages. Variante : chaque corpus standardisé
   sur sa propre moyenne et son propre écart-type (sans étiquette, sur tous ses extraits), puis même procédure.
   Repère : EER de la tête de c8_mlp_temoin sur les mêmes extraits.

C. Directions. Un StandardScaler commun ajusté sur la réunion des échantillons équilibrés des trois corpus. Dans chaque
   corpus, les locuteurs sont coupés en deux moitiés (2 plis stratifiés groupés par locuteur) ; dans chaque moitié, une
   régression logistique (classes pondérées, C = 1) sur --direction-per-class vrais et autant de faux ; vecteur de poids
   normalisé. Cosinus intra (les deux moitiés d'un même corpus) et inter (moyenne des quatre paires de moitiés de deux
   corpus), tous ajustés sur la même taille. Alignement normalisé = inter / racine(intra X × intra Y) : 1 si deux corpus
   ne diffèrent pas plus que deux moitiés d'un même corpus. --draws découpages ; médiane, plus bas et plus haut.
   Aussi, comme à l'étape 4, le cosinus entre sondes ajustées sur --per-class par classe (un seul tirage).

   Règle fixée avant les résultats, sur la paire SpoofCeleb et ML-ITW, médiane des tirages de l'alignement normalisé :
   au moins 0,7 « même direction », au plus 0,3 « directions différentes », entre les deux « partiellement alignées » ;
   « indéterminé » si la médiane du cosinus intra de l'un des deux corpus est sous 0,1 (référence trop bruitée).

D. Carte. --map-per-class extraits par corpus et par classe, standardisés ensemble, ACP à 50 composantes, puis UMAP
   (umap-learn ; t-SNE de scikit-learn s'il manque). Trois panneaux : six groupes (corpus × classe) ; sur les mêmes
   coordonnées, ML-ITW par plateforme ; SpoofCeleb et ML-ITW seuls, chacun standardisé sur ses propres statistiques (sans
   étiquette), projetés à nouveau, pour voir si les vrais et les faux se rangent du même côté une fois le décalage retiré. Illustration seulement : UMAP déforme les distances, rien n'est conclu de la carte.

Sorties : E23_domaines/{separabilite.csv, transfert.csv, directions.csv, directions_tirages.csv, carte.csv, carte.png,
config.json} et resume/230_domaines.md.

Exemple :
  python analysis/etape23_domaines.py --out <drive>/etape23 --clips <...>/evaluation/extraits.parquet \\
      --platforms <drive>/mlitw_plateformes.csv --target-cache <drive>/etape19/B/plongements/c8_mlp_temoin \\
      --source-cache <drive>/etape20/plongements/c8_source
"""
from __future__ import annotations

import argparse
import itertools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

import common
import finetune_eval
from etape20_adaptation import CLIPS_NAME, REPRESENTATION_KEY, aligned, percent, read_cache, with_interval
from probes import bona_fide_probability, make_probe

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

OUTPUT_DIRECTORY = "E23_domaines"
SUMMARY_NAME = "230_domaines"
CORPORA = ["asv19_eval", "scl_eval", "mlitw"]
CORPUS_TITLE = {"asv19_eval": "ASVspoof eval", "scl_eval": "SpoofCeleb eval", "mlitw": "ML-ITW diagnostic"}
VERDICT_PAIR = ("scl_eval", "mlitw")
SAME_DIRECTION, DIFFERENT_DIRECTIONS = 0.7, 0.3
MIN_INTRA_COSINE = 0.1
HEAD = "tête de c8_mlp_temoin"
STEP4_REFERENCE = ("Repère, étape 4 (couche 8 du réseau de Tak, échantillon de l'étape 2, sondes de 3000 extraits par classe) : "
                   "cosinus SpoofCeleb–ML-ITW 0,09 ; sonde SpoofCeleb sur ML-ITW 28,3 % d'EER ; sonde ML-ITW en 5 plis 15,3 %.")
GROUP_COLORS = {("asv19_eval", 1): "#9fc3ee", ("asv19_eval", 0): "#f5b597", ("scl_eval", 1): "#2a78d6",
                ("scl_eval", 0): "#eb6834", ("mlitw", 1): "#1baf7a", ("mlitw", 0): "#e34948"}



# ================================================================ data


def load_data(arguments: argparse.Namespace) -> tuple[pd.DataFrame, np.ndarray]:
    from etape19_langue import probe_frame

    target = probe_frame(arguments)
    target["corpus"] = "mlitw"
    source = pd.read_parquet(Path(arguments.source_cache) / CLIPS_NAME)
    source["uid"] = source.uid.astype(str)
    source = source[source.corpus.isin(CORPORA)].drop_duplicates("uid")
    source["platform"] = np.nan
    columns = ["uid", "corpus", "label", "speaker", "platform"]
    frame = pd.concat([source[columns], target[columns]], ignore_index=True)
    frame["label"] = frame.label.astype(int)
    frame["speaker"] = frame.corpus + "/" + frame.speaker.astype(str)
    if arguments.limit:
        frame = pd.concat([common.stratified_subsample(part.reset_index(drop=True), arguments.limit, arguments.seed, "speaker")
                           for _, part in frame.groupby("corpus")], ignore_index=True)
    frame = frame.sort_values(["corpus", "uid"]).reset_index(drop=True)

    features = np.zeros((len(frame), 0), dtype=np.float32)
    scores = np.full(len(frame), np.nan)
    parts = {}
    for cache, rows in ((arguments.source_cache, frame.corpus != "mlitw"), (arguments.target_cache, frame.corpus == "mlitw")):
        cache_uids, arrays = read_cache(cache, [REPRESENTATION_KEY, "score"])
        parts[cache] = (np.flatnonzero(rows.to_numpy()), aligned(cache_uids, arrays, frame.uid[rows].tolist(), cache))
    dimension = next(iter(parts.values()))[1][REPRESENTATION_KEY].shape[1]
    features = np.zeros((len(frame), dimension), dtype=np.float32)
    for positions, arrays in parts.values():
        features[positions] = arrays[REPRESENTATION_KEY]
        scores[positions] = arrays["score"]
    if not np.isfinite(features).all():
        raise SystemExit("Valeurs non finies dans les plongements")
    frame[HEAD] = scores
    missing = [corpus for corpus in CORPORA if not ((frame.corpus == corpus) & (frame.label == 1)).any()
               or not ((frame.corpus == corpus) & (frame.label == 0)).any()]
    if missing:
        raise SystemExit(f"Une classe manque pour {missing}")
    return frame, features


# Positions of a balanced sample (per_class per label, spread over the speakers) among the given positions.
def balanced_rows(frame: pd.DataFrame, positions: np.ndarray, per_class: int, seed: int) -> np.ndarray:
    part = frame.iloc[positions].assign(position=positions).reset_index(drop=True)
    return np.sort(common.stratified_subsample(part, per_class, seed, "speaker").position.to_numpy())


def corpus_rows(frame: pd.DataFrame, corpus: str) -> np.ndarray:
    return np.flatnonzero((frame.corpus == corpus).to_numpy())


def speaker_folds(frame: pd.DataFrame, positions: np.ndarray, targets: np.ndarray, seed: int, count: int) -> list[tuple[np.ndarray, np.ndarray]]:
    speakers = frame.speaker.to_numpy()[positions]
    count = min(count, len(np.unique(speakers)))
    splitter = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=seed)
    return [(positions[train], positions[test]) for train, test in splitter.split(positions, targets, speakers)]


def standardised_per_corpus(frame: pd.DataFrame, features: np.ndarray) -> np.ndarray:
    adapted = np.empty_like(features)
    for corpus in CORPORA:
        rows = corpus_rows(frame, corpus)
        adapted[rows] = StandardScaler().fit_transform(features[rows].astype(np.float64)).astype(np.float32)
    return adapted



# ================================================================ A. domain separability


def separability(frame: pd.DataFrame, features: np.ndarray, arguments: argparse.Namespace) -> pd.DataFrame:
    rows = []
    sample = {corpus: balanced_rows(frame, corpus_rows(frame, corpus), arguments.per_class, arguments.seed) for corpus in CORPORA}
    for first, second in itertools.combinations(CORPORA, 2):
        for scope, labels in (("tous", (0, 1)), ("vrais seulement", (1,)), ("faux seulement", (0,))):
            positions = np.concatenate([sample[first], sample[second]])
            positions = positions[np.isin(frame.label.to_numpy()[positions], labels)]
            targets = (frame.corpus.to_numpy()[positions] == first).astype(int)
            out_of_fold = np.full(len(positions), np.nan)
            order = pd.Series(np.arange(len(positions)), index=positions)
            for train, test in speaker_folds(frame, positions, targets, arguments.seed, 5):
                probe = make_probe().fit(features[train], targets[order[train].to_numpy()])
                out_of_fold[order[test].to_numpy()] = probe.predict_proba(features[test])[:, 1]
            kept = np.isfinite(out_of_fold)
            rows.append({"corpus_a": first, "corpus_b": second, "portee": scope, "extraits": int(kept.sum()),
                         "auc": roc_auc_score(targets[kept], out_of_fold[kept])})
    return pd.DataFrame(rows)



# ================================================================ B. transfer


def transfer_scores(frame: pd.DataFrame, features: np.ndarray, arguments: argparse.Namespace) -> dict[tuple[str, str], np.ndarray]:
    labels = frame.label.to_numpy()
    scores: dict[tuple[str, str], list[np.ndarray]] = {}
    for draw in range(arguments.draws):
        seed = arguments.seed + 1000 * draw
        for source in CORPORA:
            source_positions = corpus_rows(frame, source)
            train = balanced_rows(frame, source_positions, arguments.per_class, seed)
            probe = make_probe().fit(features[train], labels[train])
            for target in CORPORA:
                if target != source:
                    scores.setdefault((source, target), []).append(bona_fide_probability(probe, features[corpus_rows(frame, target)]))
            diagonal = pd.Series(np.nan, index=source_positions)
            for fold, (fold_train, fold_test) in enumerate(speaker_folds(frame, source_positions, labels[source_positions], seed, 5)):
                drawn = balanced_rows(frame, fold_train, arguments.per_class, seed + fold)
                if len(np.unique(labels[drawn])) < 2:
                    continue
                diagonal[fold_test] = bona_fide_probability(make_probe().fit(features[drawn], labels[drawn]), features[fold_test])
            scores.setdefault((source, source), []).append(diagonal.to_numpy())
    return {pair: np.vstack(values) for pair, values in scores.items()}


def transfer_table(frame: pd.DataFrame, scores_by_variant: dict[str, dict[tuple[str, str], np.ndarray]],
                   arguments: argparse.Namespace) -> pd.DataFrame:
    rows = []
    for target in CORPORA:
        part = frame[frame.corpus == target].reset_index(drop=True)
        labels = part.label.to_numpy()
        columns = {HEAD: part[HEAD].to_numpy()}
        draw_eers: dict[str, list[float]] = {}
        for variant, scores in scores_by_variant.items():
            for source in CORPORA:
                draws = scores[(source, target)]
                eers = [common.compute_eer(labels, draw) if np.isfinite(draw).all() else np.nan for draw in draws]
                draw_eers[f"{variant}|{source}"] = eers
                # The draw whose EER is the median one (no averaging of scores: it would use more clips than per_class)
                median_draw = int(np.argsort(np.nan_to_num(eers, nan=np.inf))[(np.isfinite(eers).sum() - 1) // 2])
                columns[f"{variant}|{source}"] = draws[median_draw]
        wide = pd.concat([part[["uid", "label", "speaker"]], pd.DataFrame(columns)], axis=1)
        point, bootstrap = finetune_eval.eer_draws(wide, list(columns), arguments.n_boot, arguments.seed)
        for column in columns:
            variant, _, source = column.partition("|")
            eers = np.asarray(draw_eers.get(column, []), dtype=float)
            bounds = finetune_eval.interval(bootstrap[column])
            rows.append({"variante": variant if source else "—", "entraine_sur": source or HEAD, "teste_sur": target,
                         "eer": point[column], "eer_ic_bas": bounds[0], "eer_ic_haut": bounds[1],
                         "eer_tirage_min": np.nanmin(eers) if len(eers) else np.nan,
                         "eer_tirage_max": np.nanmax(eers) if len(eers) else np.nan})
    return pd.DataFrame(rows)



# ================================================================ C. directions


def unit_direction(scaled: np.ndarray, labels: np.ndarray) -> np.ndarray:
    weights = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000).fit(scaled, labels).coef_.ravel()
    return weights / np.linalg.norm(weights)


def directions(frame: pd.DataFrame, features: np.ndarray, arguments: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = frame.label.to_numpy()
    full_samples = {corpus: balanced_rows(frame, corpus_rows(frame, corpus), arguments.per_class, arguments.seed) for corpus in CORPORA}
    scaler = StandardScaler().fit(features[np.concatenate(list(full_samples.values()))].astype(np.float64))
    scaled = scaler.transform(features.astype(np.float64))

    full = {corpus: unit_direction(scaled[rows], labels[rows]) for corpus, rows in full_samples.items()}
    draw_rows = []
    for draw in range(arguments.draws):
        seed = arguments.seed + 1000 * draw
        halves = {}
        for corpus in CORPORA:
            positions = corpus_rows(frame, corpus)
            folds = speaker_folds(frame, positions, labels[positions], seed, 2)
            halves[corpus] = [unit_direction(scaled[rows], labels[rows])
                              for rows in (balanced_rows(frame, test, arguments.direction_per_class, seed) for _, test in folds)]
        intra = {corpus: float(halves[corpus][0] @ halves[corpus][1]) for corpus in CORPORA}
        for first, second in itertools.combinations(CORPORA, 2):
            inter = float(np.mean([a @ b for a in halves[first] for b in halves[second]]))
            product = intra[first] * intra[second]
            draw_rows.append({"tirage": draw, "corpus_a": first, "corpus_b": second, "cos_intra_a": intra[first],
                              "cos_intra_b": intra[second], "cos_inter": inter,
                              "alignement": inter / np.sqrt(product) if product > 0 else np.nan})
    draws = pd.DataFrame(draw_rows)
    rows = []
    for (first, second), part in draws.groupby(["corpus_a", "corpus_b"], sort=False):
        row = {"corpus_a": first, "corpus_b": second, "cos_complet": float(full[first] @ full[second])}
        for column in ("cos_intra_a", "cos_intra_b", "cos_inter", "alignement"):
            row[f"{column}_mediane"] = part[column].median()
            row[f"{column}_min"], row[f"{column}_max"] = part[column].min(), part[column].max()
        rows.append(row)
    return pd.DataFrame(rows), draws


def direction_verdict(alignment: float, intra_a: float, intra_b: float) -> str:
    if not np.isfinite(alignment) or min(intra_a, intra_b) < MIN_INTRA_COSINE:
        return f"indéterminé (cosinus intra sous {MIN_INTRA_COSINE}, référence trop bruitée)"
    if alignment >= SAME_DIRECTION:
        return "même direction"
    if alignment <= DIFFERENT_DIRECTIONS:
        return "directions différentes"
    return "partiellement alignées"



# ================================================================ D. map


def embed_2d(values: np.ndarray, seed: int) -> tuple[np.ndarray, str]:
    try:
        import umap
        return umap.UMAP(n_neighbors=30, min_dist=0.2, random_state=seed).fit_transform(values), "UMAP"
    except ImportError:
        from sklearn.manifold import TSNE
        return TSNE(n_components=2, perplexity=30, init="pca", random_state=seed).fit_transform(values), "t-SNE (umap-learn absent)"


def reduce_and_embed(values: np.ndarray, seed: int) -> tuple[np.ndarray, str]:
    from sklearn.decomposition import PCA

    scaled = StandardScaler().fit_transform(values.astype(np.float64))
    reduced = PCA(n_components=min(50, scaled.shape[1], len(scaled) - 1), random_state=seed).fit_transform(scaled)
    return embed_2d(reduced, seed)


def scatter_groups(axis, points: pd.DataFrame, corpora: list[str]) -> None:
    for (corpus, label), color in GROUP_COLORS.items():
        if corpus not in corpora:
            continue
        group = points[(points.corpus == corpus) & (points.label == label)]
        axis.scatter(group.x, group.y, s=5, color=color, alpha=0.7, linewidths=0,
                     label=f"{CORPUS_TITLE[corpus]}, {common.CLASS_NAME_PLURAL[label]} ({len(group)})")
    axis.legend(markerscale=3, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2)


def draw_map(frame: pd.DataFrame, features: np.ndarray, arguments: argparse.Namespace, output_directory: Path) -> tuple[pd.DataFrame, str]:
    positions = np.concatenate([balanced_rows(frame, corpus_rows(frame, corpus), arguments.map_per_class, arguments.seed)
                                for corpus in CORPORA])
    points = frame.iloc[positions][["uid", "corpus", "label", "speaker", "platform"]].reset_index(drop=True)
    coordinates, method = reduce_and_embed(features[positions], arguments.seed)
    points["x"], points["y"] = coordinates[:, 0], coordinates[:, 1]
    # Third panel: SpoofCeleb and ML-ITW only, each standardised on its own statistics (no labels), embedded again
    pair = points.corpus.isin(VERDICT_PAIR).to_numpy()
    pair_features = standardised_per_corpus(frame, features)[positions[pair]]
    pair_coordinates, _ = reduce_and_embed(pair_features, arguments.seed)
    points["x_centre"], points["y_centre"] = np.nan, np.nan
    points.loc[pair, "x_centre"], points.loc[pair, "y_centre"] = pair_coordinates[:, 0], pair_coordinates[:, 1]

    pyplot = common.setup_matplotlib()
    figure, axes = pyplot.subplots(1, 3, figsize=(16, 5))
    scatter_groups(axes[0], points, CORPORA)
    axes[0].set_title("Corpus et classe")
    others = points[points.corpus != "mlitw"]
    axes[1].scatter(others.x, others.y, s=4, color="#e7e6e1", linewidths=0, label="autres corpus")
    target = points[points.corpus == "mlitw"].reset_index(drop=True)
    folded, colors = common.category_colors(target.platform, max_named=6)
    for platform, color in colors.items():
        for label, marker in ((1, "o"), (0, "^")):
            group = target[(folded == platform) & (target.label == label)]
            axes[1].scatter(group.x, group.y, s=7, color=color, marker=marker, alpha=0.8, linewidths=0,
                            label=platform if label == 1 else None)
    axes[1].set_title("ML-ITW par plateforme (ronds : vrais, triangles : faux)")
    axes[1].legend(markerscale=2.5, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=4)
    centred = points[pair].rename(columns={"x_centre": "x", "y_centre": "y", "x": "x_brut", "y": "y_brut"})
    scatter_groups(axes[2], centred, list(VERDICT_PAIR))
    axes[2].set_title("SpoofCeleb et ML-ITW, chacun standardisé sur lui-même")
    for axis in axes:
        axis.set_xticks([]), axis.set_yticks([])
        axis.grid(False)
    figure.suptitle(f"Couche 8 de c8_mlp_temoin, {method} après ACP à 50 composantes (illustration seulement)")
    figure.savefig(output_directory / "carte.png")
    pyplot.close(figure)
    return points, method



# ================================================================ report


def corpus_counts(frame: pd.DataFrame) -> str:
    texts = []
    for corpus in CORPORA:
        part = frame[frame.corpus == corpus]
        texts.append(f"{CORPUS_TITLE[corpus]} {int((part.label == 1).sum())} vrais / {int((part.label == 0).sum())} faux "
                     f"({part.speaker.nunique()} locuteurs)")
    return " ; ".join(texts)


def write_summary(arguments, frame, separation, transfer, direction_table, method) -> None:
    lines = ["## Étape 23 : SpoofCeleb et ML-ITW dans la couche 8 de c8_mlp_temoin", "",
             f"- Extraits : {corpus_counts(frame)}. Partie finale d'ML-ITW non lue, aucun choix de modèle n'en dépend.",
             f"- Sondes de probes.py ; {arguments.per_class} extraits par classe à l'entraînement, répartis sur les locuteurs ; "
             f"{arguments.draws} tirages ; IC 95 % par bootstrap sur les locuteurs du corpus testé ({arguments.n_boot} tirages).",
             f"- {STEP4_REFERENCE}", "", "### A. Séparabilité des domaines (AUC hors pli, 5 plis groupés par locuteur)", "",
             "| Paire | Tous | Vrais seulement | Faux seulement |", "|---|---|---|---|"]
    for (first, second), part in separation.groupby(["corpus_a", "corpus_b"], sort=False):
        values = part.set_index("portee").auc
        lines.append(f"| {CORPUS_TITLE[first]} – {CORPUS_TITLE[second]} | "
                     + " | ".join(f"{values.get(scope, np.nan):.3f}" for scope in ("tous", "vrais seulement", "faux seulement")) + " |")

    titles = {"brut": "B. Transfert, EER % du tirage médian [IC 95 %] (plus bas – plus haut des tirages)",
              "standardisé par corpus": "B, variante : chaque corpus standardisé sur ses propres statistiques (sans étiquette)"}
    for variant, title in titles.items():
        lines += ["", f"### {title}", "", "| Entraînée sur \\ testée sur | " + " | ".join(CORPUS_TITLE[c] for c in CORPORA) + " |",
                  "|---|" + "---|" * len(CORPORA)]
        for source in CORPORA:
            cells = []
            for target in CORPORA:
                row = transfer[(transfer.variante == variant) & (transfer.entraine_sur == source) & (transfer.teste_sur == target)].iloc[0]
                cells.append(f"{with_interval(row.eer, (row.eer_ic_bas, row.eer_ic_haut))} "
                             f"({percent(row.eer_tirage_min)}–{percent(row.eer_tirage_max)})")
            lines.append(f"| {CORPUS_TITLE[source]} | " + " | ".join(cells) + " |")
        lines += ["", "Diagonale : 5 plis groupés par locuteur, même taille d'entraînement."]
    head = transfer[transfer.entraine_sur == HEAD].set_index("teste_sur")
    lines += ["", f"Repère, {HEAD} sur les mêmes extraits, EER % [IC 95 %]", "",
              "| " + " | ".join(CORPUS_TITLE[c] for c in CORPORA) + " |", "|" + "---|" * len(CORPORA),
              "| " + " | ".join(with_interval(head.loc[c, "eer"], (head.loc[c, "eer_ic_bas"], head.loc[c, "eer_ic_haut"]))
                                for c in CORPORA) + " |"]

    lines += ["", "### C. Directions vrai/faux (cosinus, médiane des tirages, plus bas – plus haut)", "",
              f"Moitiés de locuteurs, {arguments.direction_per_class} extraits par classe par moitié. Alignement normalisé = "
              "inter / racine(intra A × intra B). Cosinus complet : sondes sur tout l'échantillon, comme à l'étape 4.", "",
              "| Paire | Intra A | Intra B | Inter | Alignement normalisé | Cosinus complet |", "|---|---|---|---|---|---|"]
    for _, row in direction_table.iterrows():
        cells = [f"{row[f'{name}_mediane']:.2f} ({row[f'{name}_min']:.2f} – {row[f'{name}_max']:.2f})"
                 for name in ("cos_intra_a", "cos_intra_b", "cos_inter", "alignement")]
        lines.append(f"| {CORPUS_TITLE[row.corpus_a]} – {CORPUS_TITLE[row.corpus_b]} | " + " | ".join(cells) + f" | {row.cos_complet:.2f} |")
    verdict_row = direction_table[(direction_table.corpus_a == VERDICT_PAIR[0]) & (direction_table.corpus_b == VERDICT_PAIR[1])].iloc[0]
    lines += ["", f"Règle fixée avant les résultats (SpoofCeleb – ML-ITW, médiane de l'alignement normalisé, au moins "
                  f"{SAME_DIRECTION} même direction, au plus {DIFFERENT_DIRECTIONS} directions différentes, indéterminé si un cosinus "
                  f"intra médian est sous {MIN_INTRA_COSINE}) : "
                  f"**{direction_verdict(verdict_row.alignement_mediane, verdict_row.cos_intra_a_mediane, verdict_row.cos_intra_b_mediane)}** "
                  f"({verdict_row.alignement_mediane:.2f}).",
              "", "### D. Carte", "", f"- `E23_domaines/carte.png` : {method}, {arguments.map_per_class} extraits par corpus et "
              "par classe au plus. Illustration seulement, aucune conclusion n'en est tirée.", "", "Limites", "",
              "- SpoofCeleb eval n'a que 40 locuteurs et 500 vrais : les sondes SpoofCeleb sont petites, d'où la taille "
              "commune des sondes de tous les corpus.",
              "- Une seule représentation (couche 8 de c8_mlp_temoin) ; la comparaison avec le réseau de Tak passe par l'étape 4, "
              "faite sur un autre échantillon avec des sondes plus grandes.",
              "- Le cosinus dépend de la régularisation et de la taille des sondes ; d'où la référence intra-corpus, ajustée "
              "sur la même taille.", "",
              "- Tableaux : `E23_domaines/separabilite.csv`, `transfert.csv`, `directions.csv`, `directions_tirages.csv`, "
              "`carte.csv` ; figure : `carte.png`."]
    common.write_summary_fragment(arguments, SUMMARY_NAME, "\n".join(lines))



# ================================================================ main


def main() -> None:
    parser = common.add_common_arguments(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--clips", required=True, help="extraits.parquet de la partie diagnostic d'ML-ITW")
    parser.add_argument("--platforms", required=True, help="mlitw_plateformes.csv")
    parser.add_argument("--target-cache", required=True, help="plongements de c8_mlp_temoin sur ML-ITW (étape 19, bloc B)")
    parser.add_argument("--source-cache", required=True, help="plongements de c8_mlp_temoin sur les extraits de labo (étape 20)")
    parser.add_argument("--per-class", type=int, default=350)
    parser.add_argument("--direction-per-class", type=int, default=175)
    parser.add_argument("--map-per-class", type=int, default=500)
    parser.add_argument("--draws", type=int, default=5)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--skip-map", action="store_true")
    arguments = parser.parse_args()

    timer = common.Timer()
    output_directory = common.output_subdirectory(arguments, OUTPUT_DIRECTORY)
    frame, features = load_data(arguments)
    print(f"{corpus_counts(frame)} ; dimension {features.shape[1]} | {timer}", flush=True)
    common.save_json({key: value for key, value in vars(arguments).items()}, output_directory / "config.json")

    separation = separability(frame, features, arguments)
    common.write_csv(separation, output_directory / "separabilite.csv", index=False)
    print(f"A. séparabilité faite | {timer}", flush=True)

    scores = {"brut": transfer_scores(frame, features, arguments),
              "standardisé par corpus": transfer_scores(frame, standardised_per_corpus(frame, features), arguments)}
    transfer = transfer_table(frame, scores, arguments)
    common.write_csv(transfer, output_directory / "transfert.csv", index=False)
    print(f"B. transfert fait | {timer}", flush=True)

    direction_table, direction_draws = directions(frame, features, arguments)
    common.write_csv(direction_table, output_directory / "directions.csv", index=False)
    common.write_csv(direction_draws, output_directory / "directions_tirages.csv", index=False)
    print(f"C. directions faites | {timer}", flush=True)

    method = "non tracée (--skip-map)"
    if not arguments.skip_map:
        points, method = draw_map(frame, features, arguments, output_directory)
        common.write_csv(points, output_directory / "carte.csv", index=False)
        print(f"D. carte faite ({method}) | {timer}", flush=True)

    write_summary(arguments, frame, separation, transfer, direction_table, method)
    print((output_directory.parent / "resume" / f"{SUMMARY_NAME}.md").read_text(encoding="utf-8"))
    print(f"Écrit : {output_directory} | {timer}", flush=True)


if __name__ == "__main__":
    main()
