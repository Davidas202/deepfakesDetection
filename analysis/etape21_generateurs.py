"""Étape 21. La variété des générateurs aide-t-elle sur ML-ITW, à nombre de faux égal ? (<out>/E21_generateurs/)

Question. Les étapes 7 et 14 montrent que la quantité de SpoofCeleb plafonne et que des clones F5-TTS en grand nombre
n'apportent rien, alors que G1 (un seul générateur) perdait presque tout le gain. Hypothèse : ce qui compte est la
variété des familles de générateurs, pas le nombre de faux. Test sur représentation gelée, sans fine-tuning.

Réseau. Celui de c8_mlp_temoin (étape 14), figé : sortie de la couche 8 moyennée dans le temps (l'entrée de sa tête),
64 600 échantillons comme eval_eer.py. Le réseau n'a vu aucun des clones (C2 sans clones). Les vraies voix cibles sont
des segments SpoofCeleb train de C2, donc vues par le réseau ; elles sont les mêmes dans tous les bras comparés.

Données (plan). 3 x --per-group cibles tirées au hasard (graine --seed) parmi les clones F5 de l'étape 10
(etape10/clones_c2/clones.csv, paires miroir sur les vraies voix de C2), réparties en trois groupes A, B et C :
  - A garde son clone F5 ;
  - B reçoit un clone XTTS-v2 (même texte, même référence que F5 ; scripts/build_generator_clones.py) ;
  - C reçoit un clone Seed-VC (la vraie voix convertie avec la même référence ; même script).
Chaque cible a aussi son clone F5 de l'étape 10. Seules les cibles qui ont tous leurs clones entrent dans les bras.

Sondes. probes.make_probe (StandardScaler, régression logistique à classes pondérées). Base commune à tous les bras :
la source de labo de l'étape 20 (couche 8 du même réseau sur ASVspoof eval et SpoofCeleb eval, autant de vrais que de
faux par corpus, etape20_adaptation.balanced_source). Bras (V = vraies voix cibles, F = F5, X = XTTS, S = Seed-VC) :
  labo          base seule
  f5_3000       base + V(A,B,C) + F(A,B,C)
  variete_3000  base + V(A,B,C) + F(A) + X(B) + S(C)          ← comparaison principale contre f5_3000
  f5_1000       base + V(A) + F(A)
  xtts_1000     base + V(B) + X(B)
  seedvc_1000   base + V(C) + S(C)
f5_3000 et variete_3000 ont exactement les mêmes vraies voix, les mêmes textes et le même nombre de faux : seule la
famille du générateur change. --draws tirages : dans chaque tirage, une part --fraction des cibles de chaque groupe est
gardée (les mêmes cibles pour tous les bras), puis une sonde par bras. Score d'un bras = probabilité de bona fide
moyennée sur les tirages ; l'EER de chaque tirage est aussi rapporté (plus bas, plus haut).

Évaluation. ML-ITW diagnostic seulement (17 050 extraits, cache de la couche 8 de l'étape 19), la partie finale n'est
jamais lue. EER avec IC 95 % par bootstrap sur les locuteurs (--n-boot tirages, les mêmes pour tous les bras, donc les
différences sont appariées).

Règle fixée avant les résultats, sur variete_3000 − f5_3000 : la variété aide si la différence est ≤ −--seed-gap
(1,4 point) et si son IC est entièrement sous 0 ; elle nuit si ≥ +1,4 point et IC entièrement au-dessus de 0 ; sinon,
pas d'effet net au-delà du bruit. Les autres comparaisons (f5_3000 − labo, variete_3000 − labo, f5_3000 − f5_1000,
xtts_1000 − f5_1000, seedvc_1000 − f5_1000) sont rapportées sans verdict ; les trois dernières ne portent pas sur les
mêmes cibles (groupes différents).

Commandes
  plan     (CPU) tire les cibles, écrit <out>/plan.csv, copie localement (--audio-root) les vraies voix et les
           références depuis les zips SpoofCeleb de Drive.
  extract  (GPU) couche 8 du réseau sur les vraies voix du plan et sur tous les clones (F5, XTTS, Seed-VC), avec le
           niveau RMS et la durée ; cache <out>/plongements/<nom>/part_*.npz et extraits.parquet. Reprend après coupure.
  probes   (CPU) les bras, les tirages, le rapport resume/210_generateurs.md et E21_generateurs/*.csv.

Exemple :
  python analysis/etape21_generateurs.py plan --out <drive>/etape21 --f5-dir <drive>/etape10/clones_c2 \\
      --spoofceleb-drive <drive>/spoofceleb --audio-root /content/spoofceleb_train
  python analysis/etape21_generateurs.py extract --out <drive>/etape21 --plan <drive>/etape21/plan.csv \\
      --audio-root /content/spoofceleb_train --f5-dir <drive>/etape10/clones_c2 \\
      --clone-dir xtts=<drive>/etape21/clones_xtts --clone-dir seedvc=<drive>/etape21/clones_seedvc \\
      --truncated-model c8_mlp_temoin=<drive>/etape14/runs/c8_mlp_temoin/retenu.pth --ssl-repo ... --weights ...
  python analysis/etape21_generateurs.py probes --out <drive>/etape21 --plan <drive>/etape21/plan.csv \\
      --train-cache <drive>/etape21/plongements/c8_mlp_temoin --source-cache <drive>/etape20/plongements/c8_source \\
      --clips <...>/extraits.parquet --platforms <drive>/mlitw_plateformes.csv \\
      --target-cache <drive>/etape19/B/plongements/c8_mlp_temoin --model-scores c8_mlp_temoin=<...> --jobs 8
"""
from __future__ import annotations

import argparse
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import common
import finetune_eval
from etape20_adaptation import (CLIPS_NAME, DURATION_KEY, LEVEL_KEY, REPRESENTATION_KEY, aligned, balanced_source,
                                parse_named, percent, read_cache, representation_features, with_interval)

OUTPUT_DIRECTORY = "E21_generateurs"
SUMMARY_NAME = "210_generateurs"
GROUPS = ["A", "B", "C"]
GENERATOR_OF_GROUP = {"A": "f5", "B": "xtts", "C": "seedvc"}
REAL = "vrai"
MAIN = ("variete_3000", "f5_3000")
# Bras : groupes dont on prend les vraies voix, et (groupe, générateur) des faux
ARMS = {
    "labo": ([], []),
    "f5_3000": (GROUPS, [("A", "f5"), ("B", "f5"), ("C", "f5")]),
    "variete_3000": (GROUPS, [("A", "f5"), ("B", "xtts"), ("C", "seedvc")]),
    "f5_1000": (["A"], [("A", "f5")]),
    "xtts_1000": (["B"], [("B", "xtts")]),
    "seedvc_1000": (["C"], [("C", "seedvc")]),
}
SECONDARY = [("f5_3000", "labo"), ("variete_3000", "labo"), ("f5_3000", "f5_1000"),
             ("xtts_1000", "f5_1000"), ("seedvc_1000", "f5_1000")]
PLAN_COLUMNS = ["groupe", "cle_source", "uid_vrai", "locuteur", "texte", "reference_cle", "uid_f5", "chemin_f5",
                "chemin_vrai", "chemin_reference"]



# ================================================================ plan (CPU)


class SpoofCelebArchives:
    """Bona fide SpoofCeleb train files read from the zips on Drive, copied once under --audio-root with their path in
    the archive (the layout of build_spoofceleb_clones.py)."""

    def __init__(self, drive_directory: Path, audio_root: Path) -> None:
        self.drive_directory, self.audio_root = drive_directory, audio_root
        self.open_archives: dict[str, zipfile.ZipFile] = {}

    def copy(self, row: pd.Series) -> Path:
        path = self.audio_root / row.chemin
        if path.exists():
            return path
        zip_name = row.zip or row.zip_complet
        if zip_name not in self.open_archives:
            self.open_archives[zip_name] = zipfile.ZipFile(self.drive_directory / zip_name)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_name(path.name + ".tmp")
        with self.open_archives[zip_name].open(row.chemin) as source, open(temporary_path, "wb") as target:
            shutil.copyfileobj(source, target)
        temporary_path.rename(path)
        return path


def bona_fide_segments(drive_directory: Path) -> pd.DataFrame:
    manifest = pd.read_csv(drive_directory / "manifeste.csv", dtype=str, keep_default_na=False)
    bona_fide = manifest[(manifest.partie == "train") & (manifest.attaque == "bonafide")
                         & ((manifest.zip != "") | (manifest.zip_complet != ""))]
    return bona_fide.drop_duplicates("cle").set_index("cle", drop=False)


def plan(arguments: argparse.Namespace) -> None:
    timer = common.Timer()
    out_directory = common.output_root(arguments)
    f5_directory = Path(arguments.f5_dir)
    clones = pd.read_csv(f5_directory / "clones.csv", dtype=str, keep_default_na=False).drop_duplicates("cle_source")
    segments = bona_fide_segments(Path(arguments.spoofceleb_drive))
    usable = clones[clones.cle_source.isin(segments.index) & clones.reference_cle.isin(segments.index)
                    & (clones.texte.str.strip() != "")].sort_values("cle_source").reset_index(drop=True)
    present = usable.chemin.map(lambda relative: (f5_directory / relative).exists())
    print(f"Clones F5 : {len(clones)}, utilisables {len(usable)} (fichier F5 absent : {int((~present).sum())}) | {timer}",
          flush=True)
    usable = usable[present].reset_index(drop=True)
    per_group = arguments.limit or arguments.per_group
    if 3 * per_group > len(usable):
        raise SystemExit(f"{3 * per_group} cibles demandées, {len(usable)} utilisables")
    order = np.random.default_rng(arguments.seed).permutation(len(usable))[:3 * per_group]
    chosen = usable.iloc[order].reset_index(drop=True)
    chosen["groupe"] = np.repeat(GROUPS, per_group)
    archives = SpoofCelebArchives(Path(arguments.spoofceleb_drive), Path(arguments.audio_root))
    rows = []
    for position, clone in chosen.iterrows():
        target, reference = segments.loc[clone.cle_source], segments.loc[clone.reference_cle]
        archives.copy(target)
        if clone.groupe != "A":  # A garde son clone F5 : la référence ne sert qu'aux générateurs de B et C
            archives.copy(reference)
        rows.append({"groupe": clone.groupe, "cle_source": clone.cle_source, "uid_vrai": clone.uid_source,
                     "locuteur": clone.locuteur, "texte": clone.texte, "reference_cle": clone.reference_cle,
                     "uid_f5": clone.uid, "chemin_f5": clone.chemin, "chemin_vrai": target.chemin,
                     "chemin_reference": reference.chemin})
        if (position + 1) % 500 == 0:
            print(f"{position + 1}/{len(chosen)} cibles copiées | {timer}", flush=True)
    table = pd.DataFrame(rows, columns=PLAN_COLUMNS)
    common.write_csv(table, out_directory / "plan.csv", index=False)
    print(table.groupby("groupe").agg(cibles=("cle_source", "size"), locuteurs=("locuteur", "nunique")).to_string())
    print("Écrit :", out_directory / "plan.csv", "|", timer)



# ================================================================ extract (GPU)


# Every clip of the arms: the real targets of the plan, the F5 clone of every target, the XTTS and Seed-VC clones made.
def training_clips(arguments: argparse.Namespace) -> pd.DataFrame:
    table = pd.read_csv(arguments.plan, dtype=str, keep_default_na=False)
    group_of = table.set_index("cle_source").groupe
    audio_root, f5_directory = Path(arguments.audio_root), Path(arguments.f5_dir)
    parts = [pd.DataFrame({"uid": table.uid_vrai, "source": REAL, "groupe": table.groupe, "cle_source": table.cle_source,
                           "label": 1, "speaker": table.locuteur, "chemin": [str(audio_root / p) for p in table.chemin_vrai]}),
             pd.DataFrame({"uid": table.uid_f5, "source": "f5", "groupe": table.groupe, "cle_source": table.cle_source,
                           "label": 0, "speaker": table.locuteur, "chemin": [str(f5_directory / p) for p in table.chemin_f5]})]
    for name, folder in parse_named(arguments.clone_dir, "--clone-dir").items():
        manifest_path = Path(folder) / "clones.csv"
        if not manifest_path.exists():
            print(f"{name} : pas de clones.csv dans {folder}, ignoré")
            continue
        made = pd.read_csv(manifest_path, dtype=str, keep_default_na=False).drop_duplicates("cle_source")
        made = made[made.cle_source.isin(group_of.index)]
        parts.append(pd.DataFrame({"uid": made.uid, "source": name, "groupe": made.cle_source.map(group_of),
                                   "cle_source": made.cle_source, "label": 0, "speaker": made.locuteur,
                                   "chemin": [str(Path(folder) / p) for p in made.chemin]}))
    clips = pd.concat(parts, ignore_index=True)
    if clips.uid.duplicated().any():
        raise SystemExit(f"uid en double : {clips.uid[clips.uid.duplicated()].iloc[0]}")
    return clips


def extract(arguments: argparse.Namespace) -> None:
    import torch
    import truncated_model
    from torch.utils.data import DataLoader
    from etape20_adaptation import LevelAudioDataset
    from extract_embeddings import cached_uids, save_embedding_part

    timer = common.Timer()
    named = parse_named(arguments.truncated_model, "--truncated-model")
    if len(named) != 1:
        raise SystemExit("extract : un seul --truncated-model nom=retenu.pth")
    (name, weights), = named.items()
    cache_folder = common.output_subdirectory(arguments, "plongements", name)
    clips = training_clips(arguments)
    missing = [path for path in clips.chemin if not Path(path).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} fichiers audio absents, par exemple {missing[0]} (relancer plan ?)")
    common.write_parquet(clips.drop(columns="chemin"), cache_folder / CLIPS_NAME)
    print(clips.groupby(["source", "groupe"]).size().unstack(fill_value=0).to_string())
    clips = clips[~clips.uid.isin(cached_uids(cache_folder))].reset_index(drop=True)
    print(f"{name} : {len(clips)} extraits à passer dans le réseau | {timer}", flush=True)
    if len(clips):
        device = common.detect_device(arguments.device)
        model = truncated_model.load_truncated(arguments.ssl_repo, arguments.weights, weights, arguments.truncated_layers, device)
        if not hasattr(model, "embed"):
            raise SystemExit(f"{weights} garde AASIST : pas de représentation d'entrée de tête à extraire")
        loader = DataLoader(LevelAudioDataset(clips.chemin.tolist(), None), batch_size=arguments.batch, shuffle=False,
                            num_workers=arguments.workers)
        part_number = len(list(cache_folder.glob("part_*.npz")))
        empty = lambda: {"uid": [], REPRESENTATION_KEY: [], "score": [], LEVEL_KEY: [], DURATION_KEY: []}  # noqa: E731
        buffer, done, start = empty(), 0, time.time()
        with torch.no_grad():
            for waveforms, positions, levels, durations in loader:
                embedding = model.embed(waveforms.to(device))
                buffer["uid"] += clips.uid.iloc[positions.numpy()].tolist()
                buffer[REPRESENTATION_KEY].append(embedding.float().cpu().numpy())
                buffer["score"].append(model.head(embedding).float().cpu().numpy().ravel())
                buffer[LEVEL_KEY].append(levels.numpy().astype(np.float32))
                buffer[DURATION_KEY].append(durations.numpy().astype(np.float32))
                done += len(waveforms)
                if len(buffer["uid"]) >= arguments.save_every:
                    save_embedding_part(cache_folder, part_number, buffer)
                    part_number, buffer = part_number + 1, empty()
                    print(f"{done}/{len(clips)} ({done / (time.time() - start):.1f} extraits/s) | {timer}", flush=True)
        if buffer["uid"]:
            save_embedding_part(cache_folder, part_number, buffer)
    print("Écrit :", cache_folder, "|", timer)



# ================================================================ probes (CPU)


# Targets that enter the arms: every target has its real voice and its F5 clone; B needs its XTTS clone, C its Seed-VC clone.
def complete_targets(train: pd.DataFrame) -> dict[str, np.ndarray]:
    kept = {}
    for group in GROUPS:
        part = train[train.groupe == group]
        needed = {REAL, "f5", GENERATOR_OF_GROUP[group]}
        sources = part.groupby("cle_source").source.agg(set)
        kept[group] = np.array(sorted(key for key, present in sources.items() if needed <= present))
    return kept


# Training rows (positions in the training table) of one arm for the kept targets of one draw.
def arm_rows(train: pd.DataFrame, base_rows: np.ndarray, arm: str, draw_keys: dict[str, np.ndarray]) -> np.ndarray:
    real_groups, fakes = ARMS[arm]
    selected = [base_rows]
    for group in real_groups:
        selected.append(np.flatnonzero((train.source == REAL).to_numpy() & train.cle_source.isin(draw_keys[group]).to_numpy()))
    for group, source in fakes:
        selected.append(np.flatnonzero((train.source == source).to_numpy() & train.cle_source.isin(draw_keys[group]).to_numpy()))
    return np.sort(np.concatenate(selected))


def fit_and_score(task: tuple) -> np.ndarray:
    from probes import bona_fide_probability, make_probe

    train_features, train_labels, test_features = task
    probe = make_probe().fit(train_features, train_labels)
    return bona_fide_probability(probe, test_features)


def verdict(difference: float, bounds: tuple[float, float], gap: float) -> str:
    if difference <= -gap and bounds[1] < 0:
        return "la variété aide"
    if difference >= gap and bounds[0] > 0:
        return "la variété nuit"
    return "pas d'effet net au-delà du bruit"


def probes(arguments: argparse.Namespace) -> None:
    from joblib import Parallel, delayed
    from etape19_langue import probe_frame

    timer = common.Timer()
    output_directory = common.output_subdirectory(arguments, OUTPUT_DIRECTORY)

    # ML-ITW diagnostic (test)
    frame = probe_frame(arguments)
    if arguments.limit:
        kept = frame.groupby("label").speaker.unique().explode().groupby(level=0).head(arguments.limit)
        frame = frame[frame.speaker.isin(set(kept))].reset_index(drop=True)
    test_features = representation_features(arguments.target_cache, frame.uid.tolist())

    # Training table: lab source (base) + real targets and clones of the plan
    source_table = pd.read_parquet(Path(arguments.source_cache) / CLIPS_NAME)
    source_table["uid"] = source_table.uid.astype(str)
    base = balanced_source(source_table, arguments.seed)
    base = base.assign(source="labo_" + base.corpus.astype(str), groupe="", cle_source="")[
        ["uid", "source", "groupe", "cle_source", "label", "speaker"]]
    clips = pd.read_parquet(Path(arguments.train_cache) / CLIPS_NAME)
    clips["uid"] = clips.uid.astype(str)
    plan_table = pd.read_csv(arguments.plan, dtype=str, keep_default_na=False)
    clips = clips[clips.cle_source.isin(set(plan_table.cle_source))]
    train = pd.concat([base, clips[base.columns]], ignore_index=True)
    train["label"] = train.label.astype(int)
    base_features = representation_features(arguments.source_cache, base.uid.tolist())
    clip_uids, clip_arrays = read_cache(arguments.train_cache, [REPRESENTATION_KEY, LEVEL_KEY, DURATION_KEY])
    clip_rows = aligned(clip_uids, clip_arrays, clips.uid.tolist(), arguments.train_cache)
    train_features = np.concatenate([base_features, clip_rows[REPRESENTATION_KEY].astype(np.float32)])
    if not np.isfinite(train_features).all():
        raise SystemExit("valeurs non finies dans les représentations d'entraînement")
    base_rows = np.arange(len(base))

    kept = complete_targets(train)
    smallest = min(len(keys) for keys in kept.values())
    if smallest < 2:
        raise SystemExit(f"Trop peu de cibles complètes par groupe : { {group: len(keys) for group, keys in kept.items()} }")
    # Same number of targets in every group, so that the three-group arms hold equal thirds
    for group in GROUPS:
        kept[group] = np.sort(np.random.default_rng([arguments.seed, GROUPS.index(group)]).permutation(kept[group])[:smallest])
    print(f"ML-ITW : {len(frame)} extraits, {frame.speaker.nunique()} locuteurs ; base de labo {len(base)} extraits "
          f"({base.groupby(['source', 'label']).size().to_dict()}) ; cibles complètes gardées : {smallest} par groupe | {timer}",
          flush=True)

    # Draws: the same kept targets for every arm
    per_draw = max(2, int(round(arguments.fraction * smallest)))
    tasks, keys, sizes = [], [], []
    for draw in range(arguments.draws):
        generator = np.random.default_rng([arguments.seed, 21, draw])
        draw_keys = {group: generator.choice(kept[group], per_draw, replace=False) for group in GROUPS}
        for arm in ARMS:
            rows = arm_rows(train, base_rows, arm, draw_keys)
            labels = train.label.to_numpy()[rows]
            tasks.append((train_features[rows], labels, test_features))
            keys.append((arm, draw))
            sizes.append({"bras": arm, "tirage": draw, "vrais": int((labels == 1).sum()), "faux": int((labels == 0).sum()),
                          **{f"faux_{source}": int(((train.source.to_numpy()[rows] == source) & (labels == 0)).sum())
                             for source in ("f5", "xtts", "seedvc")}})
    print(f"{len(tasks)} sondes à entraîner ({arguments.draws} tirages x {len(ARMS)} bras, {per_draw} cibles par groupe "
          f"et par tirage) | {timer}", flush=True)
    results = Parallel(n_jobs=arguments.jobs)(delayed(fit_and_score)(task) for task in tasks)
    print(f"Sondes faites | {timer}", flush=True)

    labels = frame.label.to_numpy().astype(int)
    per_draw_scores = {key: scores for key, scores in zip(keys, results)}
    draw_eers = pd.DataFrame([{"bras": arm, "tirage": draw, "eer": common.compute_eer(labels, scores)}
                              for (arm, draw), scores in per_draw_scores.items()])
    wide = frame.copy()
    for arm in ARMS:
        wide[arm] = np.mean([per_draw_scores[(arm, draw)] for draw in range(arguments.draws)], axis=0)
    model_scores = parse_named(arguments.model_scores, "--model-scores")
    if model_scores:
        from etape20_adaptation import model_scores_frame
        wide = pd.concat([wide, model_scores_frame(wide, model_scores)], axis=1)
    columns = list(ARMS) + list(model_scores)
    point, bootstrap = finetune_eval.eer_draws(wide, columns, arguments.n_boot, arguments.seed)

    table = []
    for arm in columns:
        arm_draws = draw_eers[draw_eers.bras == arm].eer
        table.append({"bras": arm, "eer": point[arm], **dict(zip(("ic_bas", "ic_haut"), finetune_eval.interval(bootstrap[arm]))),
                      "eer_tirage_min": arm_draws.min() if len(arm_draws) else np.nan,
                      "eer_tirage_max": arm_draws.max() if len(arm_draws) else np.nan})
    table = pd.DataFrame(table)
    comparisons = []
    for first, second in [MAIN] + SECONDARY:
        difference = point[first] - point[second]
        bounds = finetune_eval.interval(bootstrap[first] - bootstrap[second])
        draw_differences = (draw_eers[draw_eers.bras == first].set_index("tirage").eer
                            - draw_eers[draw_eers.bras == second].set_index("tirage").eer)
        comparisons.append({"comparaison": f"{first} − {second}", "difference": difference, "ic_bas": bounds[0],
                            "ic_haut": bounds[1], "tirage_min": draw_differences.min(), "tirage_max": draw_differences.max(),
                            "verdict": verdict(difference, bounds, arguments.seed_gap) if (first, second) == MAIN else ""})
    comparisons = pd.DataFrame(comparisons)

    groups = []
    for group_name, part in wide.groupby("groupe"):
        groups.append({"groupe": group_name, "extraits": len(part), "locuteurs": part.speaker.nunique(),
                       **{arm: common.compute_eer(part.label.to_numpy(), part[arm].to_numpy()) for arm in columns}})
    groups = pd.DataFrame(groups)
    durations = (pd.DataFrame({"source": clips.source.to_numpy(), "duree": clip_rows[DURATION_KEY],
                               "niveau": clip_rows[LEVEL_KEY]})
                 .groupby("source").agg(extraits=("duree", "size"), duree_mediane=("duree", "median"),
                                        niveau_median=("niveau", "median")).reset_index())

    common.write_csv(table, output_directory / "eer_bras.csv", index=False)
    common.write_csv(comparisons, output_directory / "comparaisons.csv", index=False)
    common.write_csv(draw_eers, output_directory / "eer_tirages.csv", index=False)
    common.write_csv(pd.DataFrame(sizes), output_directory / "tailles.csv", index=False)
    common.write_csv(groups, output_directory / "eer_langue.csv", index=False)
    common.write_csv(durations, output_directory / "durees.csv", index=False)
    common.write_parquet(wide[["uid"] + columns], output_directory / "scores_bras.parquet")
    write_summary(arguments, frame, base, smallest, per_draw, table, comparisons, groups, durations, pd.DataFrame(sizes),
                  list(model_scores))
    print("Écrit :", output_directory, "|", timer)


def write_summary(arguments, frame, base, smallest, per_draw, table, comparisons, groups, durations, sizes, model_names) -> None:
    main = comparisons.iloc[0]
    lines = ["## Étape 21 : variété des générateurs contre F5 seul, à nombre de faux égal (sonde sur la couche 8 figée de "
             "c8_mlp_temoin)", "",
             f"- ML-ITW diagnostic : {len(frame)} extraits, {frame.speaker.nunique()} locuteurs. Partie finale non lue.",
             f"- Base de labo commune à tous les bras : {len(base)} extraits (ASVspoof eval et SpoofCeleb eval, autant de "
             "vrais que de faux par corpus).",
             f"- Cibles complètes gardées : {smallest} par groupe (A = F5, B = XTTS-v2, C = Seed-VC). {arguments.draws} tirages "
             f"de {per_draw} cibles par groupe, les mêmes pour tous les bras ; score d'un bras = probabilité moyenne des tirages.",
             "- Sonde de probes.py (StandardScaler, régression logistique à classes pondérées). IC 95 % par bootstrap sur les "
             f"locuteurs ({arguments.n_boot} tirages, appariés entre bras).", "",
             f"**Comparaison principale, {main.comparaison}** : {with_interval(main.difference, (main.ic_bas, main.ic_haut), sign=True)} "
             f"point → **{main.verdict}** (règle fixée avant les résultats : aide si ≤ −{100 * arguments.seed_gap:.1f} point "
             "et IC sous 0).", "",
             "| Bras | EER % [IC 95 %] | EER des tirages (plus bas – plus haut) | Vrais / faux à l'entraînement (tirage 0) |",
             "|---|---|---|---|"]
    first_draw = sizes[sizes.tirage == 0].set_index("bras")
    for row in table.itertuples():
        size = (f"{first_draw.loc[row.bras, 'vrais']} / {first_draw.loc[row.bras, 'faux']}"
                if row.bras in first_draw.index else "—")
        spread = (f"{percent(row.eer_tirage_min)} – {percent(row.eer_tirage_max)}" if np.isfinite(row.eer_tirage_min)
                  else "tête du modèle")
        lines.append(f"| {row.bras} | {with_interval(row.eer, (row.ic_bas, row.ic_haut))} | {spread} | {size} |")
    lines += ["", "Différences d'EER, points [IC 95 %, apparié] et écart entre tirages (plus bas – plus haut)", "",
              "| Comparaison | Différence | Tirages | Verdict |", "|---|---|---|---|"]
    for row in comparisons.itertuples():
        lines.append(f"| {row.comparaison} | {with_interval(row.difference, (row.ic_bas, row.ic_haut), sign=True)} | "
                     f"{100 * row.tirage_min:+.1f} – {100 * row.tirage_max:+.1f} | {row.verdict or 'sans verdict'} |")
    lines += ["", "Les comparaisons à 1 000 (xtts_1000, seedvc_1000 contre f5_1000) portent sur des cibles différentes.",
              "", "EER % par groupe de langue d'ML-ITW", "",
              "| Groupe | Extraits (locuteurs) | " + " | ".join(table.bras) + " |", "|---|---|" + "---|" * len(table)]
    for _, row in groups.iterrows():
        lines.append(f"| {row['groupe']} | {row['extraits']} ({row['locuteurs']}) | "
                     + " | ".join(percent(row[arm]) for arm in table.bras) + " |")
    lines += ["", "Durée et niveau des extraits d'entraînement par source (avant la coupe de 64 600 échantillons)", "",
              "| Source | Extraits | Durée médiane (s) | Niveau médian (dBFS) |", "|---|---|---|---|"]
    lines += [f"| {row.source} | {row.extraits} | {row.duree_mediane:.2f} | {row.niveau_median:.1f} |"
              for row in durations.itertuples()]
    lines += ["", f"- Tableaux : `{OUTPUT_DIRECTORY}/*.csv`, scores par bras : `{OUTPUT_DIRECTORY}/scores_bras.parquet`."]
    common.write_summary_fragment(arguments, SUMMARY_NAME, "\n".join(lines))
    print("\n".join(lines))



def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    plan_parser = common.add_common_arguments(commands.add_parser("plan"))
    plan_parser.add_argument("--f5-dir", required=True, help="etape10/clones_c2 (clones.csv et audio/)")
    plan_parser.add_argument("--spoofceleb-drive", required=True, help="dossier des zips et de manifeste.csv")
    plan_parser.add_argument("--audio-root", required=True, help="copie locale des vraies voix et des références")
    plan_parser.add_argument("--per-group", type=int, default=1000)

    extract_parser = common.add_common_arguments(commands.add_parser("extract"), with_model_options=True)
    extract_parser.add_argument("--plan", required=True)
    extract_parser.add_argument("--audio-root", required=True)
    extract_parser.add_argument("--f5-dir", required=True)
    extract_parser.add_argument("--clone-dir", action="append", default=[], help="nom=dossier de clones (xtts, seedvc)")
    extract_parser.add_argument("--truncated-model", action="append", required=True, help="nom=retenu.pth")
    extract_parser.add_argument("--truncated-layers", type=int, default=8)
    extract_parser.add_argument("--save-every", type=int, default=1000)

    probe_parser = common.add_common_arguments(commands.add_parser("probes"))
    probe_parser.add_argument("--plan", required=True)
    probe_parser.add_argument("--train-cache", required=True, help="plongements de extract (vraies voix et clones)")
    probe_parser.add_argument("--source-cache", required=True, help="etape20/plongements/c8_source")
    probe_parser.add_argument("--clips", required=True, help="extraits.parquet de la partie diagnostic")
    probe_parser.add_argument("--platforms", required=True)
    probe_parser.add_argument("--target-cache", required=True, help="couche 8 du même réseau sur ML-ITW diagnostic")
    probe_parser.add_argument("--model-scores", action="append", help="nom=scores du modèle (référence)")
    probe_parser.add_argument("--draws", type=int, default=10)
    probe_parser.add_argument("--fraction", type=float, default=0.8)
    probe_parser.add_argument("--seed-gap", type=float, default=0.014, help="seuil de la règle, en fraction (0,014 = 1,4 point)")
    probe_parser.add_argument("--n-boot", type=int, default=1000)
    probe_parser.add_argument("--jobs", type=int, default=1)

    arguments = parser.parse_args()
    common.seed_everything(arguments.seed)
    {"plan": plan, "extract": extract, "probes": probes}[arguments.command](arguments)


if __name__ == "__main__":
    main()
