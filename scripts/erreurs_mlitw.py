"""Erreurs d'un modèle sur la partie diagnostic de ML-ITW, au seuil EER de la diagnostic.

Écrit dans <out>/ :
  erreurs.csv               toutes les erreurs (vrais classés faux, faux classés vrais), les plus confiantes d'abord
  resume_locuteurs.csv      nombre et taux d'erreurs par locuteur
  vrai_classe_faux/*.wav    audio d'un échantillon (ou de tout, avec --tout)
  faux_classe_vrai/*.wav

L'échantillon garde, pour chaque type d'erreur x langue x plateforme, les --max_par_groupe erreurs
les plus confiantes (score le plus loin du seuil). La partie finale de ML-ITW n'est jamais lue.

Exemple :
  python scripts/erreurs_mlitw.py --model sc_aug --max_par_groupe 5
  python scripts/erreurs_mlitw.py --model sc_aug --tout
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve


def diagnostic(split_path):
    sp = pd.read_csv(split_path)
    loc = next(c for c in sp.columns if "speaker" in c.lower() or "locuteur" in c.lower())
    part = next(c for c in sp.columns if "part" in c.lower())
    return set(sp[sp[part].astype(str).str.lower().str.startswith("diag")][loc].astype(str))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="sc_aug")
    p.add_argument("--scores_dir", type=Path, default=Path("scores"))
    p.add_argument("--split", type=Path, default=Path("splits/mlitw_speaker_split.csv"))
    p.add_argument("--max_par_groupe", type=int, default=5)
    p.add_argument("--tout", action="store_true", help="exporter l'audio de toutes les erreurs")
    p.add_argument("--pas_audio", action="store_true", help="seulement les CSV")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    out = a.out or Path(f"erreurs_{a.model}")
    out.mkdir(parents=True, exist_ok=True)

    s = pd.read_csv(a.scores_dir / f"{a.model}_mlitw.csv")
    s = s[s.speaker.astype(str).isin(diagnostic(a.split))].copy()
    fpr, tpr, thr = roc_curve(s.label, s.score_authentique, pos_label=1)
    i = np.nanargmin(np.abs(1 - tpr - fpr))
    seuil, eer = float(thr[i]), 100 * (fpr[i] + 1 - tpr[i]) / 2
    print(f"{a.model} sur la diagnostic : {len(s)} extraits, seuil EER {seuil:.3f}, EER {eer:.1f} %")

    vrais_rejetes = (s.label == 1) & (s.score_authentique < seuil)
    faux_acceptes = (s.label == 0) & (s.score_authentique >= seuil)
    s["erreur"] = np.select([vrais_rejetes, faux_acceptes], ["vrai_classe_faux", "faux_classe_vrai"], "")
    s["confiance"] = (s.score_authentique - seuil).abs().round(3)
    err = s[s.erreur != ""].sort_values(["erreur", "confiance"], ascending=[True, False])
    err.to_csv(out / "erreurs.csv", index=False)
    print(f"  vrais classés faux : {int(vrais_rejetes.sum())} / {int((s.label == 1).sum())}")
    print(f"  faux classés vrais : {int(faux_acceptes.sum())} / {int((s.label == 0).sum())}")

    res = (s.groupby(["speaker", "language", "label"])
             .agg(n=("erreur", "size"), erreurs=("erreur", lambda e: (e != "").sum()))
             .reset_index())
    res["classe"] = res.label.map({1: "vrais", 0: "faux"})
    res["taux_erreur_%"] = (100 * res.erreurs / res.n).round(1)
    res = res.drop(columns="label").sort_values("erreurs", ascending=False)
    res.to_csv(out / "resume_locuteurs.csv", index=False)
    for classe in ["vrais", "faux"]:
        r = res[res.classe == classe]
        tot = r.erreurs.sum()
        top = r.head(5)
        part = 100 * top.erreurs.sum() / max(tot, 1)
        print(f"\n  {classe} : les 5 locuteurs les plus touchés font {part:.0f} % des erreurs")
        print(top[["speaker", "language", "n", "erreurs", "taux_erreur_%"]].to_string(index=False))

    if a.pas_audio:
        return
    choix = err if a.tout else (err.groupby(["erreur", "language", "platform"], group_keys=False)
                                   .head(a.max_par_groupe))
    print(f"\nExport audio : {len(choix)} extraits")
    voulus = {r.utt: r for r in choix.itertuples()}

    from datasets import Audio, load_dataset
    ds = load_dataset("nccm2p2/ML-ITW", split="eval")
    col = "file" if "file" in ds.column_names else "audio"
    ds = ds.cast_column(col, Audio(decode=False))
    n = 0
    for k in range(len(ds)):
        ex = ds[k]
        utt = os.path.basename(ex[col]["path"] or "")
        r = voulus.get(utt)
        if r is None:
            continue
        if "speaker" in ex and str(ex["speaker"]) != str(r.speaker):
            raise SystemExit(f"Correspondance douteuse pour {utt} : {ex['speaker']} != {r.speaker}")
        d = out / r.erreur
        d.mkdir(exist_ok=True)
        nom = f"{r.language}_{r.platform}_{r.speaker}_score{r.score_authentique:.2f}_{utt}"
        with open(d / nom, "wb") as f:
            f.write(ex[col]["bytes"])
        n += 1
        if n == len(voulus):
            break
    print(f"{n} / {len(voulus)} fichiers audio écrits dans {out}/")


if __name__ == "__main__":
    main()