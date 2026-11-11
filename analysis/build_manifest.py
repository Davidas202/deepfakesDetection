"""A1. One manifest (parquet) for every corpus, plus the speaker split of ML-ITW.

Columns: uid, chemin, corpus, label (1 = bona fide, 0 = spoof), label_txt, speaker, language,
platform, attack, duree_s, partie.
  corpus  asv19_train, asv19_dev, asv19_eval, itw, mlitw
  partie  ML-ITW only: diagnostic (60 % of speakers) or finale (40 %); empty elsewhere.

ML-ITW audio stays in the Hugging Face cache: chemin = "hf:nccm2p2/ML-ITW:eval:<index>".

The split is stratified by each speaker's majority language (fixed seed) and saved in
<out>/decoupage_mlitw_locuteurs.csv. Once written it is reused as is; --resplit rebuilds it.

Example:
  python analysis/build_manifest.py
  python analysis/build_manifest.py --itw-root data/release_in_the_wild
  python analysis/build_manifest.py --limit 50
"""
import argparse
import io
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

import common


def make_split(meta, seed, diag_frac):
    spk = meta.groupby("speaker").agg(
        langue_majoritaire=("language", lambda s: s.value_counts().index[0]),
        n_extraits=("label", "size"), n_vrais=("label", "sum"))
    spk["n_faux"] = spk.n_extraits - spk.n_vrais
    rng = np.random.default_rng(seed)
    spk["partie"] = "finale"
    for _, g in spk.groupby("langue_majoritaire"):
        names = rng.permutation(np.sort(g.index.to_numpy()))
        n_diag = int(round(diag_frac * len(names)))
        spk.loc[names[:n_diag], "partie"] = "diagnostic"
    return spk.reset_index()


def mlitw_rows(args, cache_dir):
    ds = common.mlitw_dataset()
    meta = ds.select_columns(["speaker", "language", "platform", "label"]).to_pandas()
    meta["label_txt"] = meta.label
    meta["label"] = (meta.label == "bona-fide").astype(int)
    meta["index"] = np.arange(len(meta))

    cache = cache_dir / "durees_mlitw.parquet"
    if cache.exists():
        dur = pd.read_parquet(cache)
    else:
        rows = []
        for i in tqdm(range(len(ds)), desc="Durées ML-ITW"):
            a = ds[i]["file"]
            info = sf.info(io.BytesIO(a["bytes"])) if a.get("bytes") else sf.info(a["path"])
            rows.append((i, info.frames / info.samplerate, info.samplerate, a.get("path")))
        dur = pd.DataFrame(rows, columns=["index", "duree_s", "sr_natif", "fichier"])
        common.write_parquet(dur, cache)
    meta = meta.merge(dur, on="index")
    meta["uid"] = "mlitw/" + meta["index"].astype(str)
    meta["chemin"] = common.MLITW_PREFIX + meta["index"].astype(str)
    meta["corpus"] = "mlitw"
    meta["attack"] = None
    return meta.drop(columns="index")


def asv_rows(root, subset, cache_dir):
    proto_name = {"train": "ASVspoof2019.LA.cm.train.trn.txt", "dev": "ASVspoof2019.LA.cm.dev.trl.txt",
                  "eval": "ASVspoof2019.LA.cm.eval.trl.txt"}[subset]
    proto = Path(root) / "ASVspoof2019_LA_cm_protocols" / proto_name
    rows = []
    for line in open(proto):
        spk, utt, _, attack, key = line.split()
        rows.append((spk, utt, attack, key))
    df = pd.DataFrame(rows, columns=["speaker", "utt", "attack", "label_txt"])
    df["attack"] = df.attack.replace("-", "bonafide")
    df["label"] = (df.label_txt == "bonafide").astype(int)
    df["chemin"] = [str(Path(root) / f"ASVspoof2019_LA_{subset}" / "flac" / f"{u}.flac") for u in df.utt]
    cache = cache_dir / f"durees_asv19_{subset}.parquet"
    if cache.exists():
        dur = pd.read_parquet(cache)
    else:
        infos = [sf.info(p) for p in tqdm(df.chemin, desc=f"Durées ASVspoof {subset}")]
        dur = pd.DataFrame({"utt": df.utt, "duree_s": [i.frames / i.samplerate for i in infos],
                            "sr_natif": [i.samplerate for i in infos]})
        common.write_parquet(dur, cache)
    df = df.merge(dur, on="utt")
    df["uid"] = f"asv19_{subset}/" + df.utt
    df["corpus"] = f"asv19_{subset}"
    df["language"] = "english"
    df["platform"] = None
    df["fichier"] = df.utt + ".flac"
    return df.drop(columns="utt")


def itw_rows(root, cache_dir):
    meta = pd.read_csv(Path(root) / "meta.csv")
    meta["chemin"] = [str(Path(root) / f) for f in meta.file]
    meta["label_txt"] = meta.label
    meta["label"] = (meta.label == "bona-fide").astype(int)
    cache = cache_dir / "durees_itw.parquet"
    if cache.exists():
        dur = pd.read_parquet(cache)
    else:
        infos = [sf.info(p) for p in tqdm(meta.chemin, desc="Durées ITW")]
        dur = pd.DataFrame({"file": meta.file, "duree_s": [i.frames / i.samplerate for i in infos],
                            "sr_natif": [i.samplerate for i in infos]})
        common.write_parquet(dur, cache)
    meta = meta.merge(dur, on="file")
    meta["uid"] = "itw/" + meta.file
    meta["corpus"] = "itw"
    meta["language"] = "english"
    meta["platform"] = None
    meta["attack"] = None
    return meta.rename(columns={"file": "fichier"})


def main():
    p = common.add_common_args(argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--asv-root", default=str(common.DEFAULT_ASV))
    p.add_argument("--asv-subsets", default="train,dev,eval")
    p.add_argument("--itw-root", default=None, help="In-the-Wild (dossier avec meta.csv), optionnel")
    p.add_argument("--diag-frac", type=float, default=0.6)
    p.add_argument("--resplit", action="store_true", help="refaire le découpage (écrase l'ancien)")
    a = p.parse_args()
    common.seed_everything(a.seed)
    cache_dir = common.sub_dir(argparse.Namespace(out=a.out, limit=None), "cache")
    t = common.Timer()

    parts = [mlitw_rows(a, cache_dir)]
    for s in a.asv_subsets.split(","):
        parts.append(asv_rows(a.asv_root, s, cache_dir))
    if a.itw_root:
        parts.append(itw_rows(a.itw_root, cache_dir))
    else:
        print("ITW absent (--itw-root non fourni) : corpus ignoré.")

    # ---- speaker split of ML-ITW, computed on the full corpus, then frozen
    mlitw = parts[0]
    sp = common.split_path(a)
    if sp.exists() and not a.resplit:
        split = pd.read_csv(sp)
        missing = set(mlitw.speaker) - set(split.speaker)
        if missing:
            raise SystemExit(f"Découpage existant incomplet ({len(missing)} locuteurs absents). --resplit ?")
        print("Découpage existant réutilisé :", sp)
    else:
        split = make_split(mlitw, a.seed, a.diag_frac)
        common.write_csv(split, sp, index=False)
        common.save_json({"graine": a.seed, "part_diagnostic": a.diag_frac,
                          "strate": "langue majoritaire du locuteur"}, sp.with_suffix(".json"))
        print("Découpage écrit :", sp)
    parts[0] = mlitw.merge(split[["speaker", "partie"]], on="speaker", how="left")

    man = pd.concat(parts, ignore_index=True)
    cols = ["uid", "chemin", "corpus", "label", "label_txt", "speaker", "language", "platform",
            "attack", "duree_s", "sr_natif", "fichier", "partie"]
    man = man[cols]
    assert man.uid.is_unique

    if a.limit:
        # in a trial, keep only diagnostic ML-ITW clips, as every analysis does
        man = man[(man.corpus != "mlitw") | (man.partie == "diagnostic")]
        man = pd.concat([g.sample(min(a.limit, len(g)), random_state=a.seed)
                         for _, g in man.groupby(["corpus", "label"])])
    man = man.sort_values("uid").reset_index(drop=True)
    common.write_parquet(man, common.manifest_path(a))

    # ---- report
    count = man.groupby(["corpus", "partie", "label"], dropna=False).size().unstack(fill_value=0)
    count.columns = ["faux" if c == 0 else "vrais" for c in count.columns]
    common.write_csv(count, common.base_dir(a) / "manifeste_effectifs.csv")
    m = mlitw.merge(split[["speaker", "partie"]], on="speaker")
    spk = split.groupby("partie").size()
    clips = m.groupby(["partie", "label"]).size().unstack()
    print(count.to_string())
    print(f"Locuteurs ML-ITW : {spk.to_dict()} | {t}")
    lines = [f"| {pt} | {spk[pt]} | {clips.loc[pt, 1]} | {clips.loc[pt, 0]} |" for pt in ["diagnostic", "finale"]]
    common.write_summary_fragment(a, "01_manifeste", f"""
## A1, manifeste et découpage d'ML-ITW

- Hypothèse visée : aucune (préparation).
- Découpage par locuteur, graine {a.seed}, strate = langue majoritaire du locuteur, {int(100 * a.diag_frac)} % diagnostic.
  Fichier `decoupage_mlitw_locuteurs.csv`. Toutes les analyses suivantes n'utilisent que la partie diagnostic.

| Partie | Locuteurs | Vrais | Faux |
|---|---|---|---|
{chr(10).join(lines)}

- Corpus du manifeste : {", ".join(sorted(man.corpus.unique()))}.{"" if a.itw_root else " ITW absent."}
- ML-ITW est fourni à 16 kHz (WAV) : la bande passante d'origine des plateformes n'est pas observable.
""")


if __name__ == "__main__":
    main()
