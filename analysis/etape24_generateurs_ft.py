"""Étape 24. Fine-tuning avec les faux SpoofCeleb d'origine et des clones de trois générateurs, avec et sans les
augmentations de David par-dessus RawBoost. (<out>/E24_generateurs_ft/)

Question. À l'étape 14c, 4 498 clones F5-TTS ajoutés au fine-tuning ne changent rien (21,4 % contre 21,8 % pour
c8_mlp_temoin). À l'étape 21, sur la couche 8 figée, la variété des générateurs (F5, XTTS-v2, Seed-VC) va dans le bon
sens sans passer la règle (−1,1 point). Ici, le même fine-tuning que c8_mlp_temoin, avec beaucoup plus de clones de chaque
générateur, les faux SpoofCeleb d'origine gardés :

  c8_mlp_gen3         C2 + clones F5, XTTS-v2 et Seed-VC (un clone par vraie voix et par générateur), RawBoost algo 3
  c8_mlp_gen3_david   la même chose, avec en plus les augmentations de David (réverbération, bruit MUSAN, MP3 ou Opus)
                      après RawBoost

Les deux partent de c8_mlp_comite et refont la recette de c8_mlp_temoin (6 376 mises à jour, graine 1234,
--extra-bonafide-share de C2), comme c8_mlp_f5c2x10.

Clones. Les cibles sont les vraies voix de C2 qui ont un clone F5 à l'étape 10 (etape10/clones_c2). XTTS-v2 et Seed-VC
sont faits par scripts/build_generator_clones.py, mêmes réglages qu'à l'étape 21 (même texte et même référence que F5) ;
les 1 000 clones de chaque générateur de l'étape 21 sont repris. Seules les cibles qui ont leurs trois clones entrent dans
la liste, donc chaque générateur a le même nombre de clones. Chaque clone est ramené au niveau RMS de sa vraie voix
(les clones XTTS-v2 sont environ 10 dB plus forts que les vraies voix, un raccourci possible), sans dépasser une crête de
0,999 ; écrit en FLAC 16 bits sous --normalized-root. Les clones sont répétés --repeat fois dans la liste, pour qu'ils
fassent à peu près la même part des faux SpoofCeleb qu'à l'étape 14c (environ la moitié).

Règles fixées avant les résultats, sur ML-ITW diagnostic, différences appariées comparées à l'écart entre les deux
graines de coupe8_C2 (1,4 point) :
  Q1, clones de trois générateurs   c8_mlp_gen3 − c8_mlp_temoin
  Q2, David par-dessus RawBoost     c8_mlp_gen3_david − c8_mlp_gen3
  aide si la différence ≤ −écart et IC entièrement sous 0 ; nuit si ≥ +écart et IC entièrement au-dessus de 0 ; sinon pas
  d'effet net au-delà du bruit de graine. Rapportées sans verdict : c8_mlp_gen3 − c8_mlp_f5c2x10 (trois générateurs
  contre F5 seul, à dose de clones proche, mais niveau des clones normalisé ici seulement), c8_mlp_gen3_david − c8_mlp_temoin.
La partie finale d'ML-ITW n'est jamais lue.

Commandes
  plan     (CPU) toutes les cibles utilisables (groupe T), écrit <out>/plan.csv, copie les vraies voix et les références
           sous --audio-root depuis les zips SpoofCeleb de Drive (seulement les fichiers absents).
  listes   (CPU) clones normalisés sous --normalized-root, liste d'entraînement (C2 + clones x --repeat), niveaux.csv.
  report   (CPU) EER, différences appariées, verdicts, resume/240_generateurs_ft.md.

Exemple :
  python analysis/etape24_generateurs_ft.py plan --out <drive>/etape24 --f5-dir <drive>/etape10/clones_c2 \\
      --spoofceleb-drive <drive>/spoofceleb --audio-root /content/spoofceleb_audio
  python analysis/etape24_generateurs_ft.py listes --out <drive>/etape24 --plan <drive>/etape24/plan.csv \\
      --c2-list <drive>/etape7/protocoles/listes/C2.csv --audio-root /content/spoofceleb_audio \\
      --f5-dir <drive>/etape10/clones_c2 --clone-dir xtts=<drive>/etape24/clones_xtts \\
      --clone-dir seedvc=<drive>/etape24/clones_seedvc --normalized-root /content/spoofceleb_audio/gen3 --jobs 8
  python analysis/etape24_generateurs_ft.py report --out <drive>/etape24/evaluation --clips <...>/extraits.parquet \\
      --score c8_mlp_gen3=<...> --score c8_mlp_gen3_david=<...> --score c8_mlp_temoin=<...> ... --run nom=run.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import common
import finetune_eval
from etape20_adaptation import parse_named

OUTPUT_DIRECTORY = "E24_generateurs_ft"
SUMMARY_NAME = "240_generateurs_ft"
GROUP = "T"
GENERATORS = ["f5", "xtts", "seedvc"]
ATTACK_NAME = {"f5": "F5", "xtts": "XTTS", "seedvc": "SEEDVC"}
PEAK_LIMIT = 0.999
VERDICT_GROUP = "mlitw"
QUESTIONS = [("Q1, clones de trois générateurs", ("c8_mlp_gen3", "c8_mlp_temoin")),
             ("Q2, augmentations de David par-dessus RawBoost", ("c8_mlp_gen3_david", "c8_mlp_gen3"))]
SECONDARY = [("c8_mlp_gen3", "c8_mlp_f5c2x10"), ("c8_mlp_gen3_david", "c8_mlp_temoin")]
SEED_GAP = ("coupe8_C2_s2", "coupe8_C2")



# ================================================================ plan (CPU)


def plan(arguments: argparse.Namespace) -> None:
    from etape21_generateurs import PLAN_COLUMNS, SpoofCelebArchives, bona_fide_segments

    timer = common.Timer()
    out_directory = common.output_root(arguments)
    f5_directory = Path(arguments.f5_dir)
    clones = pd.read_csv(f5_directory / "clones.csv", dtype=str, keep_default_na=False).drop_duplicates("cle_source")
    segments = bona_fide_segments(Path(arguments.spoofceleb_drive))
    usable = clones[clones.cle_source.isin(segments.index) & clones.reference_cle.isin(segments.index)
                    & (clones.texte.str.strip() != "")].sort_values("cle_source").reset_index(drop=True)
    present = usable.chemin.map(lambda relative: (f5_directory / relative).exists())
    usable = usable[present].reset_index(drop=True)
    if arguments.limit:
        usable = usable.head(arguments.limit)
    print(f"Clones F5 : {len(clones)}, cibles utilisables {len(usable)} (fichier F5 absent : {int((~present).sum())}) | {timer}",
          flush=True)
    archives = SpoofCelebArchives(Path(arguments.spoofceleb_drive), Path(arguments.audio_root))
    rows = []
    for position, clone in usable.iterrows():
        target, reference = segments.loc[clone.cle_source], segments.loc[clone.reference_cle]
        archives.copy(target)
        archives.copy(reference)
        rows.append({"groupe": GROUP, "cle_source": clone.cle_source, "uid_vrai": clone.uid_source,
                     "locuteur": clone.locuteur, "texte": clone.texte, "reference_cle": clone.reference_cle,
                     "uid_f5": clone.uid, "chemin_f5": clone.chemin, "chemin_vrai": target.chemin,
                     "chemin_reference": reference.chemin})
        if (position + 1) % 500 == 0:
            print(f"{position + 1}/{len(usable)} cibles prêtes | {timer}", flush=True)
    table = pd.DataFrame(rows, columns=PLAN_COLUMNS)
    common.write_csv(table, out_directory / "plan.csv", index=False)
    print(f"{len(table)} cibles, {table.locuteur.nunique()} locuteurs. Écrit : {out_directory / 'plan.csv'} | {timer}")



# ================================================================ listes (CPU)


def read_mono_16k(path: str) -> np.ndarray:
    import soundfile
    import soxr

    audio, sample_rate = soundfile.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sample_rate != 16000:
        audio = soxr.resample(audio, sample_rate, 16000, quality="VHQ")
    return np.ascontiguousarray(audio, dtype=np.float32)


def rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))) if len(audio) else 0.0


def decibels(value: float) -> float:
    return float(20 * np.log10(max(value, 1e-10)))


# One clone brought to the RMS level of its real voice (peak at most PEAK_LIMIT), written as 16-bit FLAC
def normalize_one(task: tuple[str, str, str, str, str]) -> dict:
    import soundfile

    generator, key, real_path, clone_path, output_path = task
    row = {"generateur": generator, "cle_source": key}
    try:
        real, clone = read_mono_16k(real_path), read_mono_16k(clone_path)
        real_level, clone_level = rms(real), rms(clone)
        if real_level < 1e-6 or clone_level < 1e-6:
            return {**row, "erreur": "audio silencieux"}
        gain = real_level / clone_level
        peak = float(np.abs(clone).max()) * gain
        limited = peak > PEAK_LIMIT
        if limited:
            gain *= PEAK_LIMIT / peak
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(output.stem + ".tmp.flac")
        soundfile.write(temporary, np.clip(clone * gain, -1.0, 1.0), 16000, subtype="PCM_16", format="FLAC")
        temporary.replace(output)
        return {**row, "niveau_vrai_dbfs": decibels(real_level), "niveau_clone_dbfs": decibels(clone_level),
                "niveau_final_dbfs": decibels(clone_level * gain), "gain_db": decibels(gain), "crete_limitee": limited,
                "duree_s": len(clone) / 16000, "erreur": ""}
    except Exception as error:  # reported in niveaux.csv, the target is then left out of the list
        return {**row, "erreur": f"{type(error).__name__}: {error}"}


def clone_tables(arguments: argparse.Namespace) -> dict[str, pd.DataFrame]:
    f5 = pd.read_csv(Path(arguments.f5_dir) / "clones.csv", dtype=str, keep_default_na=False).drop_duplicates("cle_source")
    tables = {"f5": f5.assign(fichier=[str(Path(arguments.f5_dir) / path) for path in f5.chemin])}
    folders = parse_named(arguments.clone_dir, "--clone-dir")
    for name in GENERATORS[1:]:
        if name not in folders:
            raise SystemExit(f"--clone-dir {name}=dossier manquant")
        made = pd.read_csv(Path(folders[name]) / "clones.csv", dtype=str, keep_default_na=False).drop_duplicates("cle_source")
        tables[name] = made.assign(fichier=[str(Path(folders[name]) / path) for path in made.chemin])
    return tables


def listes(arguments: argparse.Namespace) -> None:
    timer = common.Timer()
    out_directory = common.output_subdirectory(arguments, "listes")
    targets = pd.read_csv(arguments.plan, dtype=str, keep_default_na=False)
    c2 = pd.read_csv(arguments.c2_list, dtype=str, keep_default_na=False)
    c2_real_keys = set(c2[c2.label == "1"].cle)
    tables = clone_tables(arguments)
    complete = targets[targets.cle_source.isin(c2_real_keys)]
    for name, table in tables.items():
        complete = complete[complete.cle_source.isin(set(table.cle_source))]
    if arguments.limit:
        complete = complete.head(arguments.limit)
    counts = {name: int(targets.cle_source.isin(set(table.cle_source)).sum()) for name, table in tables.items()}
    print(f"Cibles du plan {len(targets)} ; clones par générateur {counts} ; cibles avec les trois clones et un vrai "
          f"dans C2 : {len(complete)} | {timer}", flush=True)
    if complete.empty:
        raise SystemExit("Aucune cible complète")

    root = Path(arguments.normalized_root)
    tasks = []
    for name, table in tables.items():
        file_of = table.set_index("cle_source").fichier
        for target in complete.itertuples():
            tasks.append((name, target.cle_source, str(Path(arguments.audio_root) / target.chemin_vrai),
                          file_of[target.cle_source], str(root / name / f"{target.cle_source}.flac")))
    with ProcessPoolExecutor(max_workers=max(1, arguments.jobs)) as pool:
        levels = pd.DataFrame(list(pool.map(normalize_one, tasks, chunksize=64)))
    common.write_csv(levels, out_directory / "niveaux.csv", index=False)
    failed = set(levels[levels.erreur != ""].cle_source)
    kept = complete[~complete.cle_source.isin(failed)]
    print(f"Clones normalisés : {int((levels.erreur == '').sum())} ; cibles écartées (un clone en erreur) : {len(failed)} | {timer}",
          flush=True)

    # Paths of the list are relative to the extra root (train_mirror.py --extra-root), the parent of --normalized-root
    prefix = Path(arguments.normalized_root).relative_to(Path(arguments.extra_root))
    clone_rows = pd.concat([pd.DataFrame({"racine": "spoofceleb", "chemin": [str(prefix / name / f"{key}.flac") for key in kept.cle_source],
                                          "label": "0", "locuteur": kept.locuteur.to_numpy(), "attaque": ATTACK_NAME[name],
                                          "cle": kept.cle_source.to_numpy()}) for name in GENERATORS], ignore_index=True)
    training = pd.concat([c2] + [clone_rows] * arguments.repeat, ignore_index=True)
    list_path = out_directory / f"C2_gen3x{arguments.repeat}.csv"
    common.write_csv(training, list_path, index=False)

    good = levels[levels.erreur == ""]
    summary = good.groupby("generateur").agg(clones=("cle_source", "size"), vrai_dbfs=("niveau_vrai_dbfs", "median"),
                                             avant_dbfs=("niveau_clone_dbfs", "median"), apres_dbfs=("niveau_final_dbfs", "median"),
                                             gain_db=("gain_db", "median"), crete_limitee=("crete_limitee", "mean"),
                                             duree_s=("duree_s", "median")).reindex(GENERATORS)
    spoofs = training[training.label == "0"]
    share = float(spoofs.attaque.isin(ATTACK_NAME.values()).mean())
    print(summary.round(2).to_string())
    print(f"Liste : {len(training)} lignes ({int((training.label == '1').sum())} vrais, {len(spoofs)} faux, dont "
          f"{share:.1%} de clones) ; part de vrais dans C2 {(c2.label == '1').mean():.4f}, à garder avec --extra-bonafide-share")
    common.save_json({"cibles": len(kept), "repetition": arguments.repeat, "part_clones_parmi_faux": share,
                      "liste": str(list_path), "racine_normalisee": str(root),
                      "niveaux_medians": summary.round(3).reset_index().to_dict(orient="records")},
                     out_directory / "liste.json")
    print(f"Écrit : {list_path} | {timer}")



# ================================================================ report (CPU)


def verdict(difference: float, bounds: tuple[float, float], seed_gap: float) -> str:
    if difference <= -seed_gap and bounds[1] < 0:
        return "aide"
    if difference >= seed_gap and bounds[0] > 0:
        return "nuit"
    return "pas d'effet net au-delà du bruit de graine"


def report(arguments: argparse.Namespace) -> None:
    from augmentation_finetune import wide_scores
    from etape12_synthese import parse_models

    models = parse_models(arguments.score)
    runs = parse_models(arguments.run or [])
    pairs = [pair for _, pair in QUESTIONS] + SECONDARY + [SEED_GAP]
    missing = {name for pair in pairs for name in pair} - set(models)
    if missing:
        raise SystemExit(f"--score manquant pour {sorted(missing)}")
    names = list(models)
    clips = wide_scores(Path(arguments.clips), models)
    output_directory = common.output_subdirectory(arguments, OUTPUT_DIRECTORY)
    eer_rows, difference_rows = [], []
    for group, _ in finetune_eval.GROUPS:
        frame = finetune_eval.group_rows(clips, group)
        if frame.empty or frame.label.nunique() < 2:
            continue
        point, draws = finetune_eval.eer_draws(frame, names, arguments.n_boot, arguments.seed)
        for name in names:
            bounds = finetune_eval.interval(draws[name])
            eer_rows.append({"modele": name, "groupe": group, "extraits": len(frame), "vrais": int((frame.label == 1).sum()),
                             "faux": int((frame.label == 0).sum()), "locuteurs": frame.speaker.nunique(),
                             "eer": point[name], "eer_ic_bas": bounds[0], "eer_ic_haut": bounds[1]})
        for first, second in pairs:
            bounds = finetune_eval.interval(draws[first] - draws[second])
            difference_rows.append({"a": first, "b": second, "groupe": group, "valeur": point[first] - point[second],
                                    "ic_bas": bounds[0], "ic_haut": bounds[1]})
    eers, differences = pd.DataFrame(eer_rows), pd.DataFrame(difference_rows)
    if VERDICT_GROUP not in set(eers.groupe):
        raise SystemExit("ML-ITW absent de la liste : pas de verdict")
    common.write_csv(eers, output_directory / "eer.csv", index=False)
    common.write_csv(differences, output_directory / "differences.csv", index=False)
    difference_of = differences.set_index(["a", "b", "groupe"])
    seed_gap = abs(float(difference_of.loc[(*SEED_GAP, VERDICT_GROUP), "valeur"]))
    verdicts = []
    for title, pair in QUESTIONS:
        row = difference_of.loc[(*pair, VERDICT_GROUP)]
        verdicts.append((title, pair, float(row.valeur), (float(row.ic_bas), float(row.ic_haut)),
                         verdict(float(row.valeur), (float(row.ic_bas), float(row.ic_haut)), seed_gap)))
    write_summary(arguments, models, runs, pairs, eers, difference_of, seed_gap, verdicts)
    print((common.output_root(arguments) / "resume" / f"{SUMMARY_NAME}.md").read_text(encoding="utf-8"))


def write_summary(arguments, models, runs, pairs, eers, difference_of, seed_gap, verdicts) -> None:
    from augmentation_finetune import run_lines

    groups = [(group, title) for group, title in finetune_eval.GROUPS if group in set(eers.groupe)]
    eer_of = eers.set_index(["modele", "groupe"])
    first = eer_of.loc[list(models)[0]]
    counts = ", ".join(f"{title} {int(first.loc[group, 'vrais'])} vrais et {int(first.loc[group, 'faux'])} faux / "
                       f"{int(first.loc[group, 'locuteurs'])} locuteurs" for group, title in groups)
    header = " | ".join(title for _, title in groups)
    lines = ["## Étape 24 : clones de trois générateurs et augmentations de David pendant le fine-tuning", "",
             f"- Extraits, {counts}. ML-ITW, partie diagnostic seulement.",
             "- Les runs partent de c8_mlp_comite et refont la recette de c8_mlp_temoin (C2, 6 376 mises à jour, graine 1234, "
             "RawBoost algo 3). c8_mlp_gen3 ajoute les clones F5, XTTS-v2 et Seed-VC des vraies voix de C2 (un par vraie voix "
             "et par générateur, niveau ramené à celui de la vraie voix) ; c8_mlp_gen3_david ajoute en plus les augmentations "
             "de David après RawBoost.",
             f"- IC 95 % par bootstrap sur les locuteurs ({arguments.n_boot} tirages, graine {arguments.seed}), appariés entre modèles.",
             f"- Écart entre graines |{SEED_GAP[0]} − {SEED_GAP[1]}| sur ML-ITW : {100 * seed_gap:.1f} point."]
    if runs:
        lines += ["- Runs"] + run_lines(runs)
    lines += ["", "### Verdicts (règles fixées avant les résultats, ML-ITW diagnostic)", ""]
    for title, pair, value, bounds, decision in verdicts:
        lines.append(f"- **{title}**, {pair[0]} − {pair[1]} : {100 * value:+.1f} [{100 * bounds[0]:.1f} ; {100 * bounds[1]:.1f}] "
                     f"point → **{decision}**.")
    lines += ["", "### EER (%)", "", f"| Modèle | {header} |", "|---" + "|---" * len(groups) + "|"]
    for name in models:
        cells = [finetune_eval.with_interval(eer_of.loc[(name, group), "eer"],
                                             (eer_of.loc[(name, group), "eer_ic_bas"], eer_of.loc[(name, group), "eer_ic_haut"]))
                 for group, _ in groups]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "### Différences appariées (points d'EER, négatif = le premier modèle fait mieux)", "",
              f"| Différence | {header} |", "|---" + "|---" * len(groups) + "|"]
    for pair in pairs:
        cells = [finetune_eval.with_interval(difference_of.loc[(*pair, group), "valeur"],
                                             (difference_of.loc[(*pair, group), "ic_bas"], difference_of.loc[(*pair, group), "ic_haut"]),
                                             sign=True) for group, _ in groups]
        lines.append(f"| {pair[0]} − {pair[1]} | " + " | ".join(cells) + " |")
    lines += ["", "- c8_mlp_gen3 − c8_mlp_f5c2x10 compare trois générateurs à F5 seul à dose de clones proche ; le niveau des "
              "clones n'est normalisé que dans c8_mlp_gen3. Sans verdict.",
              "- Tableaux : `E24_generateurs_ft/eer.csv`, `differences.csv`."]
    common.write_summary_fragment(arguments, SUMMARY_NAME, "\n".join(lines))



# ================================================================ main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    plan_parser = common.add_common_arguments(commands.add_parser("plan"))
    plan_parser.add_argument("--f5-dir", required=True, help="etape10/clones_c2 (clones.csv et audio/)")
    plan_parser.add_argument("--spoofceleb-drive", required=True, help="dossier des zips et de manifeste.csv")
    plan_parser.add_argument("--audio-root", required=True, help="copie locale des vraies voix et des références")

    list_parser = common.add_common_arguments(commands.add_parser("listes"))
    list_parser.add_argument("--plan", required=True)
    list_parser.add_argument("--c2-list", required=True, help="etape7/protocoles/listes/C2.csv")
    list_parser.add_argument("--audio-root", required=True, help="dossier des vraies voix (chemin_vrai du plan)")
    list_parser.add_argument("--f5-dir", required=True)
    list_parser.add_argument("--clone-dir", action="append", default=[], help="xtts=dossier, seedvc=dossier")
    list_parser.add_argument("--extra-root", required=True, help="--extra-root de train_mirror.py (spoofceleb_audio)")
    list_parser.add_argument("--normalized-root", required=True, help="dossier des clones normalisés, sous --extra-root")
    list_parser.add_argument("--repeat", type=int, default=3)
    list_parser.add_argument("--jobs", type=int, default=1)

    report_parser = common.add_common_arguments(commands.add_parser("report"))
    report_parser.add_argument("--clips", required=True, help="extraits.parquet de la liste notée")
    report_parser.add_argument("--score", action="append", required=True, help="nom=dossier ou fichier de scores")
    report_parser.add_argument("--run", action="append", help="nom=run.json, rappelé dans le rapport")
    report_parser.add_argument("--n-boot", type=int, default=1000)

    arguments = parser.parse_args()
    {"plan": plan, "listes": listes, "report": report}[arguments.command](arguments)


if __name__ == "__main__":
    main()
