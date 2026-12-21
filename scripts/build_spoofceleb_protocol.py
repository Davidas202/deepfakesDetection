"""Étape 7. File lists of the validation fine-tunings: what each run takes from SpoofCeleb.

Every run starts from Best_LA_model_for_DF.pth and makes the same number of updates. Each update sees
--batch x --accumulation files (4 x 3 = 12): --extra-per-update of them (8) come from the run's SpoofCeleb
list, the others (4) from ASVspoof 2019 LA train (scripts/train_mirror.py --extra-list). The number of
updates is fixed so that the largest list (C2) is seen once; smaller lists are repeated.

Runs (SpoofCeleb train, written to Drive by spoofceleb_buckets.py; a "key" is a bona fide segment and its
mirrors, which share speaker, text and bucket):
  T      nothing from SpoofCeleb (ASVspoof only, same number of updates)
  C0_25  a quarter of the keys of bucket 0, round-robin over speakers (as many speakers as possible)
  C1     bucket 0 (1 % of the train)
  C2     buckets 0 and 1 (2 %), seen once
  V      the bona fide files of C1 only; the spoofed slots are filled from ASVspoof train
  F      the spoofed files of C1 only; the bona fide slots are filled from ASVspoof train
  G1     the bona fide files of C1 and their mirrors of one generator family only (--g1-family)
V, F and G1 keep the bona fide share of C1 in the SpoofCeleb slots (train_mirror.py
--extra-bonafide-share), so every run sees the same class mix and only the source of one class, or the
variety of generators, changes.
  L20    as many keys as C0_25, from the 20 complete speakers with the most videos, spread over their
         videos
Every key keeps all its files (one bona fide and its mirrors, about 1 for 10), except V, F and G1.

Commands:
  asvspoof-pack  (Mac) copies ASVspoof 2019 LA train, a fixed selection of 2 000 dev files and 5 000 eval
                 files, and the protocols, into --pack/LA/ in the LA layout, with selection_asvspoof.csv
                 (the dev files used to pick the checkpoint) and evaluation_asvspoof.csv.
  build          (Colab) reads <spoofceleb-drive>/manifeste.csv and writes in --out: listes/<run>.csv,
                 selection.csv (2 000 ASVspoof dev + 2 000 SpoofCeleb dev files, speakers of no run),
                 evaluation_spoofceleb.csv (5 000 SpoofCeleb eval files), runs.json and composition.md.
  add-runs       (Colab) adds G1b (the bona fide files of C1 and the mirrors of one other family, --g1b-family)
                 and G3mix (the same bona fide files and one attack from each of 3 families, --g3mix-attacks)
                 to the lists and runs.json of build, without touching the first eight runs.
  extract        (Colab) extracts from the Drive zips every SpoofCeleb file the lists name, into
                 --audio-root (archive paths kept); files already there are skipped.

List format (CSV): racine (asvspoof or spoofceleb), chemin (relative to that root), label (1 bona fide,
0 spoof), locuteur, attaque, cle, video, zip.

Example:
  python scripts/build_spoofceleb_protocol.py asvspoof-pack --la-root data/LA --pack outputs/etape7_paquet
  python scripts/build_spoofceleb_protocol.py build --spoofceleb-drive <drive>/spoofceleb \
      --asvspoof-selection /content/etape7_paquet/selection_asvspoof.csv --out <drive>/etape7/protocoles
  python scripts/build_spoofceleb_protocol.py extract --spoofceleb-drive <drive>/spoofceleb \
      --out <drive>/etape7/protocoles --audio-root /content/spoofceleb_audio
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

from spoofceleb_buckets import SEED, stable_hash

RUN_NAMES = ["T", "C0_25", "C1", "C2", "V", "F", "G1", "L20"]
SPOOFCELEB_FAMILY = {"A01": "VITS", "A02": "jetons", "A03": "jetons", "A04": "jetons",
                     "A05": "GradTTS", "A06": "GradTTS", "A07": "GradTTS",
                     "A08": "MatchaTTS", "A09": "MatchaTTS", "A10": "MatchaTTS"}
LIST_COLUMNS = ["racine", "chemin", "label", "locuteur", "attaque", "cle", "video", "zip"]
L20_SPEAKER_COUNT = 20
SELECTION_PER_CORPUS = 2_000
SPOOFCELEB_EVALUATION_SIZE = 5_000
ASVSPOOF_EVALUATION_SIZE = 5_000
ASVSPOOF_PROTOCOLS = {
    "train": "ASVspoof2019.LA.cm.train.trn.txt",
    "dev": "ASVspoof2019.LA.cm.dev.trl.txt",
    "eval": "ASVspoof2019.LA.cm.eval.trl.txt",
}



# ================================================================ fixed selections


# Rows of frame ordered round-robin over the values of group_column: the first row of every group
# (in hash order), then the second, and so on. Taking the head of the result spreads it over groups.
def round_robin_order(frame: pd.DataFrame, group_column: str, item_column: str, salt: str, seed: int) -> pd.DataFrame:
    ordered = frame.assign(
        _item_hash=[stable_hash(f"{salt}:item:{item}", seed) for item in frame[item_column]],
        _group_hash=[stable_hash(f"{salt}:group:{group}", seed) for group in frame[group_column]],
    ).sort_values(["_group_hash", "_item_hash"])
    ordered["_rank"] = ordered.groupby(group_column, sort=False).cumcount()
    return ordered.sort_values(["_rank", "_group_hash"]).drop(columns=["_item_hash", "_group_hash", "_rank"])


# size rows, the class proportions of frame kept, each class spread round-robin over strata
# (the attack for spoofed files, the speaker for bona fide files).
def stratified_pick(frame: pd.DataFrame, size: int, salt: str, seed: int, item_column: str) -> pd.DataFrame:
    if len(frame) <= size:
        return frame
    picked = []
    bona_fide_quota = round(size * (frame.label == 1).mean())
    for label, quota in ((1, bona_fide_quota), (0, size - bona_fide_quota)):
        class_rows = frame[frame.label == label]
        strata_column = "locuteur" if label == 1 else "attaque"
        picked.append(round_robin_order(class_rows, strata_column, item_column, f"{salt}:{label}", seed).head(quota))
    return pd.concat(picked)



# ================================================================ asvspoof-pack (Mac)


def read_asvspoof_protocol(la_root: Path, split: str) -> pd.DataFrame:
    protocol_path = la_root / "ASVspoof2019_LA_cm_protocols" / ASVSPOOF_PROTOCOLS[split]
    rows = [line.split() for line in protocol_path.read_text().splitlines() if line.strip()]
    frame = pd.DataFrame(rows, columns=["locuteur", "cle", "_", "attaque", "etiquette"])
    frame["attaque"] = frame.attaque.where(frame.attaque != "-", "bonafide")
    frame["label"] = (frame.etiquette == "bonafide").astype(int)
    frame["chemin"] = f"ASVspoof2019_LA_{split}/flac/" + frame.cle + ".flac"
    frame["racine"] = "asvspoof"
    frame["video"] = ""
    frame["zip"] = ""
    return frame


def asvspoof_pack(arguments: argparse.Namespace) -> None:
    la_root, pack_la = Path(arguments.la_root), Path(arguments.pack) / "LA"
    train = read_asvspoof_protocol(la_root, "train")
    selection = stratified_pick(read_asvspoof_protocol(la_root, "dev"), SELECTION_PER_CORPUS, "selection_asv", arguments.seed, "cle")
    evaluation = stratified_pick(read_asvspoof_protocol(la_root, "eval"), ASVSPOOF_EVALUATION_SIZE, "evaluation_asv",
                                 arguments.seed, "cle")
    protocol_directory = pack_la / "ASVspoof2019_LA_cm_protocols"
    protocol_directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(la_root / "ASVspoof2019_LA_cm_protocols" / ASVSPOOF_PROTOCOLS["train"],
                    protocol_directory / ASVSPOOF_PROTOCOLS["train"])
    for frame in (train, selection, evaluation):
        for relative_path in frame.chemin:
            destination = pack_la / relative_path
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(la_root / relative_path, destination)
    selection[LIST_COLUMNS].to_csv(Path(arguments.pack) / "selection_asvspoof.csv", index=False)
    evaluation[LIST_COLUMNS].to_csv(Path(arguments.pack) / "evaluation_asvspoof.csv", index=False)
    print(f"Paquet ASVspoof dans {pack_la} : train {len(train)}, dev (choix du checkpoint) {len(selection)} "
          f"({int(selection.label.sum())} vrais), eval {len(evaluation)} ({int(evaluation.label.sum())} vrais)")



# ================================================================ build (Colab)


def read_spoofceleb_manifest(drive_directory: Path) -> pd.DataFrame:
    manifest = pd.read_csv(drive_directory / "manifeste.csv", dtype=str, keep_default_na=False)
    manifest = manifest[manifest.partie.isin(["train", "dev", "eval"]) & (manifest.label != "")].copy()
    manifest["label"] = manifest.label.astype(int)
    manifest["seau"] = pd.to_numeric(manifest.seau, errors="coerce").astype("Int64")
    manifest["racine"] = "spoofceleb"
    manifest["complet"] = manifest.zip_complet != ""
    # Every file of a complete speaker is in a complets_ zip, whatever its bucket: read it from there
    manifest["zip"] = manifest.zip_complet.where(manifest.complet, manifest.zip)
    return manifest


# Keys (bona fide segments) of the train files, one row per key, with speaker, video and bucket.
def train_keys(train: pd.DataFrame) -> pd.DataFrame:
    return train[train.label == 1][["cle", "locuteur", "video", "seau", "complet"]].drop_duplicates("cle")


# Every train file of the chosen keys (a bona fide segment and its mirrors).
def files_of_keys(train: pd.DataFrame, keys: pd.Series) -> pd.DataFrame:
    return train[train.cle.isin(set(keys))]


# The 20 complete speakers with the most videos, among those with enough keys; key_count keys spread
# evenly over them and, within a speaker, round-robin over its videos.
def l20_keys(keys: pd.DataFrame, key_count: int, seed: int) -> tuple[pd.Series, pd.DataFrame]:
    complete = keys[keys.complet]
    per_speaker = math.ceil(key_count / L20_SPEAKER_COUNT)
    speakers = complete.groupby("locuteur").agg(videos=("video", "nunique"), cles=("cle", "size")).reset_index()
    speakers = speakers[speakers.cles >= per_speaker]
    speakers["_hash"] = [stable_hash(f"l20:{speaker}", seed) for speaker in speakers.locuteur]
    chosen = speakers.sort_values(["videos", "_hash"], ascending=[False, True]).head(L20_SPEAKER_COUNT)
    if len(chosen) < L20_SPEAKER_COUNT:
        raise SystemExit(f"L20 : seulement {len(chosen)} locuteurs complets ont {per_speaker} segments")
    taken = []
    for position, speaker in enumerate(chosen.locuteur):
        quota = key_count // L20_SPEAKER_COUNT + (1 if position < key_count % L20_SPEAKER_COUNT else 0)
        speaker_keys = complete[complete.locuteur == speaker]
        taken.append(round_robin_order(speaker_keys, "video", "cle", f"l20:{speaker}", seed).head(quota))
    return pd.concat(taken).cle, chosen.drop(columns="_hash")


def describe(frame: pd.DataFrame) -> dict:
    return {"fichiers": len(frame), "vrais": int((frame.label == 1).sum()), "faux": int((frame.label == 0).sum()),
            "locuteurs": int(frame.locuteur.nunique()), "videos": int(frame[["locuteur", "video"]].drop_duplicates().shape[0]),
            "cles": int(frame.cle.nunique()), "attaques": ",".join(sorted(frame[frame.label == 0].attaque.unique()))}


def build(arguments: argparse.Namespace) -> None:
    output_directory = Path(arguments.out)
    (output_directory / "listes").mkdir(parents=True, exist_ok=True)
    manifest = read_spoofceleb_manifest(Path(arguments.spoofceleb_drive))
    train = manifest[manifest.partie == "train"]
    keys = train_keys(train)
    bucket_zero = keys[keys.seau == 0]

    quarter = round_robin_order(bucket_zero, "locuteur", "cle", "c025", arguments.seed).head(round(len(bucket_zero) / 4))
    lists = {
        "C1": files_of_keys(train, bucket_zero.cle),
        "C2": files_of_keys(train, keys[keys.seau.isin([0, 1])].cle),
        "C0_25": files_of_keys(train, quarter.cle),
    }
    lists["V"] = lists["C1"][lists["C1"].label == 1]
    lists["F"] = lists["C1"][lists["C1"].label == 0]
    family_attacks = [attack for attack, family in SPOOFCELEB_FAMILY.items() if family == arguments.g1_family]
    lists["G1"] = lists["C1"][(lists["C1"].label == 1) | lists["C1"].attaque.isin(family_attacks)]
    l20_key_list, l20_speakers = l20_keys(keys, quarter.cle.nunique(), arguments.seed)
    lists["L20"] = files_of_keys(train, l20_key_list)

    files_per_update = arguments.batch * arguments.accumulation
    updates = math.ceil(len(lists["C2"]) / arguments.extra_per_update)
    c1_bona_fide_share = float((lists["C1"].label == 1).mean())
    runs = {"T": {"liste": None, "extraits_spoofceleb_par_mise_a_jour": 0, "part_vrais_flux": None}}
    for name in RUN_NAMES[1:]:
        path = output_directory / "listes" / f"{name}.csv"
        lists[name].sort_values("chemin")[LIST_COLUMNS].to_csv(path, index=False)
        runs[name] = {"liste": f"listes/{name}.csv", "extraits_spoofceleb_par_mise_a_jour": arguments.extra_per_update,
                      "part_vrais_flux": c1_bona_fide_share if name in ("V", "F", "G1") else None, **describe(lists[name])}

    # Checkpoint selection: SpoofCeleb dev (speakers of no run) next to the ASVspoof dev files of the pack
    spoofceleb_dev = stratified_pick(manifest[manifest.partie == "dev"], SELECTION_PER_CORPUS, "selection_scl", arguments.seed, "chemin")
    asvspoof_selection = pd.read_csv(arguments.asvspoof_selection, dtype=str, keep_default_na=False)
    selection = pd.concat([asvspoof_selection, spoofceleb_dev[LIST_COLUMNS].astype(str)], ignore_index=True)
    selection.to_csv(output_directory / "selection.csv", index=False)
    evaluation = stratified_pick(manifest[manifest.partie == "eval"], SPOOFCELEB_EVALUATION_SIZE, "evaluation_scl",
                                 arguments.seed, "chemin")
    evaluation[LIST_COLUMNS].to_csv(output_directory / "evaluation_spoofceleb.csv", index=False)

    plan = {"mises_a_jour": updates, "fichiers_par_mise_a_jour": files_per_update, "lot": arguments.batch,
            "accumulation": arguments.accumulation, "famille_G1": arguments.g1_family, "graine": arguments.seed,
            "locuteurs_L20": l20_speakers.to_dict(orient="records"), "runs": runs}
    (output_directory / "runs.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n")
    write_composition(output_directory, plan, lists, selection, evaluation)
    print((output_directory / "composition.md").read_text())


def write_composition(output_directory: Path, plan: dict, lists: dict[str, pd.DataFrame],
                      selection: pd.DataFrame, evaluation: pd.DataFrame) -> None:
    updates, per_update = plan["mises_a_jour"], plan["fichiers_par_mise_a_jour"]
    lines = ["## Étape 7, composition des runs", "",
             f"- {updates} mises à jour par run, {per_update} fichiers chacune (lot {plan['lot']} × accumulation "
             f"{plan['accumulation']}), soit {updates * per_update} fichiers vus. Départ de Best_LA_model_for_DF.pth.",
             f"- Runs avec SpoofCeleb : {plan['runs']['C1']['extraits_spoofceleb_par_mise_a_jour']} fichiers de SpoofCeleb "
             f"et {per_update - plan['runs']['C1']['extraits_spoofceleb_par_mise_a_jour']} d'ASVspoof train par mise à jour. "
             f"T : {per_update} d'ASVspoof train.",
             f"- V, F et G1 : part des vrais dans les places de SpoofCeleb fixée à celle de C1 "
             f"({100 * plan['runs']['G1']['part_vrais_flux']:.1f} %) ; la classe absente de la liste (faux pour V, vrais "
             f"pour F) est prise dans ASVspoof train. G1 : famille {plan['famille_G1']} seulement.", "",
             "| Run | Fichiers | Vrais | Faux | Locuteurs | Vidéos | Segments | Attaques | Passages vrais | Passages faux |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    lines.append("| T | 0 | 0 | 0 | 0 | 0 | 0 | — | — | — |")
    for name in RUN_NAMES[1:]:
        run = plan["runs"][name]
        slots = updates * run["extraits_spoofceleb_par_mise_a_jour"]
        share = run["part_vrais_flux"] if run["part_vrais_flux"] is not None else run["vrais"] / run["fichiers"]
        passes = {label: slots * class_share / run[label] if run[label] else None
                  for label, class_share in (("vrais", share), ("faux", 1 - share))}
        lines.append(f"| {name} | {run['fichiers']} | {run['vrais']} | {run['faux']} | {run['locuteurs']} | {run['videos']} | "
                     f"{run['cles']} | {run['attaques'] or '—'} | "
                     + " | ".join("—" if value is None else f"{value:.2f}" for value in passes.values()) + " |")
    lines += ["", "- Passages = fois que chaque fichier de SpoofCeleb de cette classe est vu, en moyenne.",
              f"- Choix du checkpoint : {len(selection)} fichiers "
              + ", ".join(f"{root} {int((selection.racine == root).sum())} ({int(selection[selection.racine == root].label.astype(int).sum())} vrais)"
                          for root in ("asvspoof", "spoofceleb")) + ".",
              f"- Évaluation SpoofCeleb : {len(evaluation)} fichiers de l'eval ({int(evaluation.label.sum())} vrais, "
              f"{evaluation.locuteur.nunique()} locuteurs, attaques {', '.join(sorted(evaluation[evaluation.label == 0].attaque.unique()))}).",
              "- Locuteurs de L20 : " + ", ".join(f"{row['locuteur']} ({row['videos']} vidéos)" for row in plan["locuteurs_L20"]) + "."]
    (output_directory / "composition.md").write_text("\n".join(lines) + "\n", encoding="utf-8")



# ================================================================ extract (Colab)


def extract(arguments: argparse.Namespace) -> None:
    output_directory, audio_root = Path(arguments.out), Path(arguments.audio_root)
    list_paths = sorted((output_directory / "listes").glob("*.csv")) + [output_directory / "selection.csv",
                                                                        output_directory / "evaluation_spoofceleb.csv"]
    wanted = pd.concat([pd.read_csv(path, dtype=str, keep_default_na=False) for path in list_paths])
    wanted = wanted[wanted.racine == "spoofceleb"].drop_duplicates("chemin")
    missing = wanted[[not (audio_root / path).exists() for path in wanted.chemin]]
    print(f"SpoofCeleb : {len(wanted)} fichiers dans les listes, {len(missing)} à extraire", flush=True)
    drive_directory = Path(arguments.spoofceleb_drive)
    for position, (zip_name, members) in enumerate(missing.groupby("zip"), start=1):
        # Copied to the local disk first: reading members one by one through Drive is slow
        with tempfile.TemporaryDirectory() as temporary_directory:
            local_zip = Path(temporary_directory) / zip_name
            shutil.copyfile(drive_directory / zip_name, local_zip)
            with zipfile.ZipFile(local_zip) as archive:
                for member in members.chemin:
                    archive.extract(member, audio_root)
        print(f"[{position}/{missing.zip.nunique()}] {zip_name} : {len(members)} fichiers", flush=True)
    still_missing = [path for path in wanted.chemin if not (audio_root / path).exists()]
    if still_missing:
        raise SystemExit(f"{len(still_missing)} fichiers introuvables après extraction, par exemple {still_missing[0]}")
    print("Extraction complète :", audio_root)



# ================================================================ runs added after the first eight


# G1b and G3mix keep the bona fide files of C1, like G1, and change only which mirrors come with them.
# G1b = one other family (3 attacks, the same design as G1), G3mix = one attack from each of 3 families
# (3 attacks too, so G3mix and G1 see the same number of generators and only the variety of families
# changes). The first eight lists stay as they are; runs.json gains the new runs.
def add_runs(arguments: argparse.Namespace) -> None:
    output_directory = Path(arguments.out)
    plan = json.loads((output_directory / "runs.json").read_text())
    c1 = pd.read_csv(output_directory / "listes" / "C1.csv", dtype=str, keep_default_na=False)
    c1["label"] = c1.label.astype(int)
    bona_fide = c1[c1.label == 1]
    family_attacks = sorted(attack for attack, family in SPOOFCELEB_FAMILY.items() if family == arguments.g1b_family)
    mix_attacks = sorted(arguments.g3mix_attacks.split(","))
    mix_families = sorted({SPOOFCELEB_FAMILY[attack] for attack in mix_attacks})
    if arguments.g1b_family == plan["famille_G1"]:
        raise SystemExit(f"G1b doit prendre une autre famille que G1 ({plan['famille_G1']})")
    if len(mix_families) != len(mix_attacks):
        raise SystemExit(f"G3mix : une seule attaque par famille ({', '.join(mix_attacks)} -> {', '.join(mix_families)})")
    new_lists = {"G1b": pd.concat([bona_fide, c1[c1.attaque.isin(family_attacks)]]),
                 "G3mix": pd.concat([bona_fide, c1[c1.attaque.isin(mix_attacks)]])}
    reference = plan["runs"]["G1"]
    for name, frame in new_lists.items():
        path = output_directory / "listes" / f"{name}.csv"
        frame = frame.sort_values("chemin")[LIST_COLUMNS]
        if path.exists():
            kept = pd.read_csv(path, dtype=str, keep_default_na=False)
            if not kept.chemin.equals(frame.chemin.reset_index(drop=True)):
                raise SystemExit(f"{path} existe déjà avec d'autres fichiers : le supprimer pour retirer ce run")
        frame.to_csv(path, index=False)
        plan["runs"][name] = {"liste": f"listes/{name}.csv",
                              "extraits_spoofceleb_par_mise_a_jour": reference["extraits_spoofceleb_par_mise_a_jour"],
                              "part_vrais_flux": reference["part_vrais_flux"], **describe(frame)}
    plan["runs_ajoutes"] = {"G1b": {"famille": arguments.g1b_family, "attaques": family_attacks},
                            "G3mix": {"attaques": mix_attacks, "familles": mix_families}}
    (output_directory / "runs.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n")
    lines = ["", "### Runs ajoutés", "",
             f"- G1b : les vrais de C1 et leurs miroirs de la famille {arguments.g1b_family} seulement ({', '.join(family_attacks)}).",
             f"- G3mix : les vrais de C1 et leurs miroirs de {', '.join(mix_attacks)}, une attaque par famille "
             f"({', '.join(mix_families)}). Même nombre d'attaques que G1, seule la variété des familles change.",
             "- Même part de vrais dans les places de SpoofCeleb que C1, V, F et G1.", "",
             "| Run | Fichiers | Vrais | Faux | Locuteurs | Attaques |", "|---|---|---|---|---|---|"]
    lines += [f"| {name} | {plan['runs'][name]['fichiers']} | {plan['runs'][name]['vrais']} | {plan['runs'][name]['faux']} | "
              f"{plan['runs'][name]['locuteurs']} | {plan['runs'][name]['attaques']} |" for name in ("G1", "G1b", "G3mix")]
    composition = output_directory / "composition.md"
    text = composition.read_text() if composition.exists() else ""
    text = text.split("\n### Runs ajoutés")[0].rstrip("\n") + "\n" + "\n".join(lines) + "\n"
    composition.write_text(text)
    print("\n".join(lines))


# ================================================================ main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    pack_parser = commands.add_parser("asvspoof-pack")
    pack_parser.add_argument("--la-root", default="data/LA")
    pack_parser.add_argument("--pack", required=True)

    build_parser = commands.add_parser("build")
    build_parser.add_argument("--spoofceleb-drive", required=True, help="dossier spoofceleb/ de l'étape 1")
    build_parser.add_argument("--asvspoof-selection", required=True, help="selection_asvspoof.csv du paquet")
    build_parser.add_argument("--out", required=True)
    build_parser.add_argument("--g1-family", default="GradTTS", choices=sorted(set(SPOOFCELEB_FAMILY.values())))
    build_parser.add_argument("--batch", type=int, default=4)
    build_parser.add_argument("--accumulation", type=int, default=3)
    build_parser.add_argument("--extra-per-update", type=int, default=8)

    add_runs_parser = commands.add_parser("add-runs")
    add_runs_parser.add_argument("--out", required=True, help="dossier écrit par build (runs.json, listes/)")
    add_runs_parser.add_argument("--g1b-family", default="MatchaTTS", choices=sorted(set(SPOOFCELEB_FAMILY.values())))
    add_runs_parser.add_argument("--g3mix-attacks", default="A01,A03,A06", help="une attaque par famille, séparées par des virgules")

    extract_parser = commands.add_parser("extract")
    extract_parser.add_argument("--spoofceleb-drive", required=True)
    extract_parser.add_argument("--out", required=True, help="dossier écrit par build")
    extract_parser.add_argument("--audio-root", required=True)

    for command_parser in (pack_parser, build_parser, add_runs_parser, extract_parser):
        command_parser.add_argument("--seed", type=int, default=SEED)
    arguments = parser.parse_args()
    {"asvspoof-pack": asvspoof_pack, "build": build, "add-runs": add_runs, "extract": extract}[arguments.command](arguments)


if __name__ == "__main__":
    main()
