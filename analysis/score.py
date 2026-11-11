"""A2. Model score per clip, written into the manifest (column score).

Scored: ASVspoof 2019 LA eval, ITW (if in the manifest) and the diagnostic part of ML-ITW.
The final part of ML-ITW is never scored here.
Preprocessing and score convention of scripts/eval_eer.py (out[:, 1], higher = bona fide).

Scores are cached per clip in <out>/cache/scores_<weights>/part_*.parquet; an interrupted run
resumes where it stopped. --asv-max-per-class scores a stratified subset (by attack) of
ASVspoof eval instead of all 71 237 clips.

Example:
  python analysis/score.py --limit 50
  python analysis/score.py --asv-max-per-class 7355
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

import common


def main():
    p = common.add_common_args(argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter), model=True)
    p.add_argument("--corpora", default="asv19_eval,itw,mlitw")
    p.add_argument("--asv-max-per-class", type=int, default=None,
                   help="sous-échantillon d'ASVspoof eval par classe, stratifié par attaque")
    p.add_argument("--save-every", type=int, default=400, help="extraits entre deux sauvegardes")
    a = p.parse_args()
    common.seed_everything(a.seed)
    t = common.Timer()

    man = common.load_manifest(a)
    wanted = man[man.corpus.isin(a.corpora.split(","))]
    wanted = wanted[(wanted.corpus != "mlitw") | (wanted.partie == "diagnostic")]
    if a.asv_max_per_class:
        asv = wanted[wanted.corpus == "asv19_eval"]
        asv = common.stratified_subsample(asv, a.asv_max_per_class, a.seed, "attack")
        wanted = pd.concat([wanted[wanted.corpus != "asv19_eval"], asv])

    folder = common.cache_dir(a, f"scores_{Path(a.weights).stem}")
    done = common.read_parts(folder)
    done_uids = set() if done is None else set(done.uid)
    todo = wanted[~wanted.uid.isin(done_uids)]
    print(f"À scorer : {len(wanted)} | déjà en cache : {len(wanted) - len(todo)} | restants : {len(todo)}")

    if len(todo):
        model, device = common.load_model(a)
        print("Appareil :", device)
        loader = common.make_loader(todo.chemin.tolist(), a.batch, a.workers)
        buf = []
        with torch.no_grad():
            for x, i in tqdm(loader, desc="Scores"):
                s = model(x.to(device))[:, 1].float().cpu().numpy().ravel()
                buf.append(pd.DataFrame({"uid": todo.uid.iloc[i.numpy()].to_numpy(), "score": s}))
                if sum(len(b) for b in buf) >= a.save_every:
                    common.write_parquet(pd.concat(buf), common.next_part(folder))
                    buf = []
        if buf:
            common.write_parquet(pd.concat(buf), common.next_part(folder))
        done = common.read_parts(folder)

    scores = done.drop_duplicates("uid").set_index("uid").score
    man["score"] = man.uid.map(scores)
    man["score_utilise"] = man.uid.isin(wanted.uid)  # what the analyses below use
    common.write_parquet(man, common.manifest_path(a))
    n = man[man.score_utilise].groupby(["corpus", "label"]).size().unstack(fill_value=0)
    print(n.to_string())
    print("Manifeste mis à jour :", common.manifest_path(a), "|", t)


if __name__ == "__main__":
    main()
