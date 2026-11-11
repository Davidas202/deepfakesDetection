"""C1. Time-averaged embeddings on a stratified subset (no training).

Subset: at most --max-per-class clips per corpus and class; ML-ITW diagnostic part stratified by
language, ASVspoof by attack type. Representations, each averaged over time:
  conv    output of the convolutional encoder of XLS-R (512)
  l4 ... l24  output of transformer layers 4, 8, 12, 16, 20, 24 (1024; before the final layer norm)
  aasist  last hidden vector of AASIST, the input of its output layer (160; fine-tuned model only)
--model finetune : XLS-R inside Best_LA_model_for_DF.pth (and the model score, for checking)
--model pretrained : xlsr2_300m.pt, not fine-tuned (no AASIST)

Writes <out>/C1_embeddings/<model>/index.parquet (uid + metadata, row order) and one <rep>.npy per
representation, aligned on index.parquet. Batches are cached and the run resumes.

Example:
  python analysis/extract_embeddings.py --limit 50
  python analysis/extract_embeddings.py --model finetune
  python analysis/extract_embeddings.py --model pretrained
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

import common


class Recorder:
    """Forward hooks storing time-averaged activations of the current batch."""

    def __init__(self, w2v, aasist_model=None):
        self.store, self.handles = {}, []
        self.handles.append(w2v.feature_extractor.register_forward_hook(
            lambda m, i, o: self.store.__setitem__("conv", o.float().mean(dim=2))))  # B x C x T
        for k in common.TRANSFORMER_LAYERS:
            self.handles.append(w2v.encoder.layers[k - 1].register_forward_hook(
                lambda m, i, o, k=k: self.store.__setitem__(f"l{k}", o[0].float().mean(dim=0))))  # T x B x C
        if aasist_model is not None:
            self.handles.append(aasist_model.out_layer.register_forward_pre_hook(
                lambda m, i: self.store.__setitem__("aasist", i[0].float())))

    def pop(self):
        out = {k: v.cpu().numpy().astype(np.float32) for k, v in self.store.items()}
        self.store = {}
        return out


def load_pretrained(ssl_repo, device):
    import fairseq
    models, _, _ = fairseq.checkpoint_utils.load_model_ensemble_and_task([str(Path(ssl_repo) / "xlsr2_300m.pt")])
    return models[0].to(device).eval()


def main():
    p = common.add_common_args(argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter), model=True)
    p.add_argument("--model", default="finetune", choices=["finetune", "pretrained"])
    p.add_argument("--corpora", default="asv19_train,asv19_eval,itw,mlitw")
    p.add_argument("--max-per-class", type=int, default=3000)
    p.add_argument("--save-every", type=int, default=200)
    a = p.parse_args()
    common.seed_everything(a.seed)
    t = common.Timer()

    man = common.load_manifest(a)
    man = man[man.corpus.isin(a.corpora.split(","))]
    subset = common.embedding_subset(man, a.max_per_class, a.seed)
    out = common.sub_dir(a, "C1_embeddings", a.model)
    meta_cols = ["uid", "corpus", "label", "speaker", "language", "platform", "attack", "duree_s", "partie"]
    common.write_parquet(subset[meta_cols], out / "index.parquet")
    print(subset.groupby(["corpus", "label"]).size().unstack().to_string())

    tag = Path(a.weights).stem if a.model == "finetune" else "xlsr2_300m"
    folder = common.cache_dir(a, f"embeddings_{tag}")
    done_uids = set()
    for f in sorted(folder.glob("part_*.npz")):
        done_uids.update(np.load(f, allow_pickle=True)["uid"].tolist())
    todo = subset[~subset.uid.isin(done_uids)]
    print(f"Embeddings ({a.model}) : {len(subset)} extraits, {len(todo)} à calculer")

    if len(todo):
        device = common.detect_device(a.device)
        if a.model == "finetune":
            model, device = common.load_model(a)
            rec = Recorder(model.ssl_model.model, model)
            run = lambda x: model(x)[:, 1]
        else:
            w2v = load_pretrained(a.ssl_repo, device)
            rec = Recorder(w2v)
            run = lambda x: w2v(x, mask=False, features_only=True)["x"][:, 0, 0]
        print("Appareil :", device)
        loader = common.make_loader(todo.chemin.tolist(), a.batch, a.workers)
        buf, n_buf = {"uid": [], "score": []}, 0
        part = len(list(folder.glob("part_*.npz")))

        def flush():
            nonlocal part, buf, n_buf
            arrays = {k: (np.concatenate(v) if k not in ("uid",) else np.array(v, dtype=object))
                      for k, v in buf.items()}
            tmp = folder / f"part_{part:05d}.tmp.npz"
            np.savez(tmp, **arrays)
            tmp.rename(folder / f"part_{part:05d}.npz")
            part += 1
            buf, n_buf = {"uid": [], "score": []}, 0

        with torch.no_grad():
            for x, i in tqdm(loader, desc="Embeddings"):
                s = run(x.to(device)).float().cpu().numpy().ravel()
                acts = rec.pop()
                buf["uid"] += todo.uid.iloc[i.numpy()].tolist()
                buf["score"].append(s)
                for k, v in acts.items():
                    buf.setdefault(k, []).append(v)
                n_buf += len(x)
                if n_buf >= a.save_every:
                    flush()
        if n_buf:
            flush()

    # ---- assemble in the order of index.parquet
    pos = {u: j for j, u in enumerate(subset.uid)}
    arrays = {}
    for f in sorted(folder.glob("part_*.npz")):
        z = np.load(f, allow_pickle=True)
        rows = [pos.get(u, -1) for u in z["uid"].tolist()]
        keep = np.array([r >= 0 for r in rows])
        for k in z.files:
            if k == "uid":
                continue
            if k not in arrays:
                arrays[k] = np.full((len(subset),) + z[k].shape[1:], np.nan, dtype=np.float32)
            arrays[k][np.array(rows)[keep]] = z[k][keep]
    for k, v in arrays.items():
        missing = np.isnan(v.reshape(len(v), -1)).all(axis=1).sum()
        if missing:
            raise SystemExit(f"{k} : {missing} extraits manquants, relance le script")
        np.save(out / f"{k}.npy", v)
    if a.model == "finetune" and "score" in man and man.score.notna().any():
        ref = subset.uid.map(man.set_index("uid").score)
        ok = ref.notna().to_numpy()
        if ok.any():
            print(f"Écart max avec score.py : {np.abs(arrays['score'][ok] - ref[ok].to_numpy()).max():.4f}")
    print("Représentations :", {k: v.shape for k, v in arrays.items()})
    print("Écrit :", out, "|", t)


if __name__ == "__main__":
    main()
