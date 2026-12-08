"""Extraits à écouter pour l'analyse et la présentation.

Crée <out>/ avec trois dossiers de .wav et un index.csv :
  1_asvspoof_silence/   vraies voix et synthétiques d'ASVspoof 2019 eval, silence initial typique de chaque classe
  2_mlitw_plateformes/  un vrai et un faux par plateforme (partie diagnostic de ML-ITW seulement)
  3_erreurs_sc_aug/     les vrais classés le plus « faux » et les faux classés le plus « vrais » par le modèle
                        (partie diagnostic seulement)

La partie finale de ML-ITW n'est jamais lue.

Exemple :
  python scripts/extraits_presentation.py --model sc_aug --out extraits_presentation
"""
import argparse
import csv
import os
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

SR = 16000


def lire_split(path):
    """Locuteurs de la partie diagnostic, d'après splits/mlitw_speaker_split.csv."""
    split = pd.read_csv(path)
    col_loc = next(c for c in split.columns if "speaker" in c.lower() or "locuteur" in c.lower())
    col_part = next(c for c in split.columns if "part" in c.lower())
    diag = split[split[col_part].astype(str).str.lower().str.startswith("diag")][col_loc]
    return set(diag.astype(str))


def asvspoof(args, out, rows):
    """Vraies voix et synthétiques au silence initial le plus proche de la médiane de leur classe."""
    import json
    bounds = json.load(open(args.vad_asv))["bounds"]
    scores = pd.read_csv(args.scores_dir / f"{args.asv_model}_asv19.csv")
    scores["debut_s"] = scores["utt"].map(lambda u: bounds.get(u, {}).get("start", np.nan) / SR)
    scores = scores.dropna(subset=["debut_s"])
    dossier = out / "1_asvspoof_silence"
    dossier.mkdir(parents=True, exist_ok=True)
    for label, nom in [(1, "vrai"), (0, "faux")]:
        classe = scores[scores.label == label]
        mediane = classe.debut_s.median()
        choix = classe.iloc[(classe.debut_s - mediane).abs().argsort()[: args.n_asv]]
        print(f"ASVspoof {nom} : silence initial médian {mediane:.2f} s")
        for _, r in choix.iterrows():
            src = args.asv_flac / f"{r.utt}.flac"
            audio, sr = sf.read(src)
            dest = dossier / f"asv_{nom}_{r.utt}_silence{r.debut_s:.2f}s.wav"
            sf.write(dest, audio, sr)
            rows.append({"fichier": str(dest.relative_to(out)), "corpus": "asvspoof2019_eval", "vrai_ou_faux": nom,
                         "silence_debut_s": round(r.debut_s, 3), f"score_{args.asv_model}": round(r.score_authentique, 3)})


def mlitw(args, out, rows):
    from datasets import Audio, load_dataset

    diag = lire_split(args.split)
    scores = pd.read_csv(args.scores_dir / f"{args.model}_mlitw.csv")
    scores = scores[scores.speaker.astype(str).isin(diag)].copy()
    print(f"ML-ITW diagnostic : {len(scores)} extraits, {scores.speaker.nunique()} locuteurs")

    rng = np.random.default_rng(args.seed)
    voulus = {}  # utt -> (dossier, nom, ligne de scores)

    # 2. un vrai et un faux par plateforme
    for plateforme, groupe in scores.groupby("platform"):
        for label, nom in [(1, "vrai"), (0, "faux")]:
            cand = groupe[groupe.label == label]
            if len(cand):
                r = cand.iloc[rng.integers(len(cand))]
                voulus[r.utt] = ("2_mlitw_plateformes", f"{plateforme}_{nom}", r)

    # 3. erreurs les plus confiantes du modèle
    vrais = scores[scores.label == 1].nsmallest(args.n_err, "score_authentique")
    faux = scores[scores.label == 0].nlargest(args.n_err, "score_authentique")
    for rang, (_, r) in enumerate(vrais.iterrows(), 1):
        voulus[r.utt] = ("3_erreurs_" + args.model, f"vrai_classe_faux_{rang}", r)
    for rang, (_, r) in enumerate(faux.iterrows(), 1):
        voulus[r.utt] = ("3_erreurs_" + args.model, f"faux_classe_vrai_{rang}", r)

    # récupérer l'audio dans le jeu Hugging Face (même source qu'eval_eer.py)
    ds = load_dataset("nccm2p2/ML-ITW", split="eval")
    col_audio = "file" if "file" in ds.column_names else "audio"
    ds = ds.cast_column(col_audio, Audio(decode=False))
    trouves = 0
    for i in range(len(ds)):
        ex = ds[i]
        utt = os.path.basename(ex[col_audio]["path"] or "")
        if utt not in voulus:
            continue
        dossier, nom, r = voulus[utt]
        # contrôle : le locuteur du jeu doit être celui du CSV de scores
        if "speaker" in ex and str(ex["speaker"]) != str(r.speaker):
            raise SystemExit(f"Correspondance douteuse pour {utt} : {ex['speaker']} != {r.speaker}")
        d = out / dossier
        d.mkdir(parents=True, exist_ok=True)
        dest = d / f"{nom}_{r.language}_{r.speaker}_{utt}"
        with open(dest, "wb") as f:
            f.write(ex[col_audio]["bytes"])
        rows.append({"fichier": str(dest.relative_to(out)), "corpus": "mlitw_diagnostic",
                     "vrai_ou_faux": "vrai" if r.label == 1 else "faux", "plateforme": r.platform,
                     "langue": r.language, "locuteur": r.speaker, "duree_s": r.duree_s,
                     f"score_{args.model}": round(r.score_authentique, 3)})
        trouves += 1
        if trouves == len(voulus):
            break
    print(f"ML-ITW : {trouves} / {len(voulus)} extraits retrouvés")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="sc_aug", help="modèle dont on écoute les erreurs (scores/<model>_mlitw.csv)")
    p.add_argument("--asv_model", default="tak", help="modèle pour les scores ASVspoof affichés")
    p.add_argument("--scores_dir", type=Path, default=Path("scores"))
    p.add_argument("--split", type=Path, default=Path("splits/mlitw_speaker_split.csv"))
    p.add_argument("--vad_asv", default="data/vad_asv19_eval.json")
    p.add_argument("--asv_flac", type=Path, default=Path("data/LA/ASVspoof2019_LA_eval/flac"))
    p.add_argument("--n_asv", type=int, default=2)
    p.add_argument("--n_err", type=int, default=5)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--out", type=Path, default=Path("extraits_presentation"))
    a = p.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    asvspoof(a, a.out, rows)
    mlitw(a, a.out, rows)

    cols = sorted({k for r in rows for k in r}, key=lambda c: (c != "fichier", c))
    with open(a.out / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} extraits écrits dans {a.out}/ (voir index.csv)")


if __name__ == "__main__":
    main()