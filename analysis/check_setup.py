"""Step 0: sanity check and throughput.

c. EER on N bona fide + N spoof clips of ASVspoof 2019 LA eval (fixed seed); expected close to 0.15 %.
d. Device detection and throughput (clips per second, data loading included) per batch size.

Example:
  python analysis/check_setup.py --n 500
  python analysis/check_setup.py --limit 50          # quick run: 25 + 25 clips
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

import common


def asv_eval_items(asv_root):
    proto = Path(asv_root) / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.eval.trl.txt"
    rows = []
    for line in open(proto):
        spk, utt, _, attack, key = line.split()
        rows.append((utt, str(Path(asv_root) / "ASVspoof2019_LA_eval" / "flac" / f"{utt}.flac"),
                     1 if key == "bonafide" else 0, attack))
    return pd.DataFrame(rows, columns=["utt", "path", "label", "attack"])


def main():
    p = common.add_common_args(argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter), model=True)
    p.add_argument("--asv-root", default=str(common.DEFAULT_ASV))
    p.add_argument("--n", type=int, default=500, help="extraits par classe")
    p.add_argument("--batches", default="1,4,8,16", help="tailles de lot pour le débit")
    p.add_argument("--throughput-clips", type=int, default=64, help="extraits par mesure de débit")
    a = p.parse_args()
    common.seed_everything(a.seed)
    n = a.limit // 2 if a.limit else a.n
    out = common.sub_dir(a, "etape0")

    items = asv_eval_items(a.asv_root)
    sample = pd.concat([g.sample(n, random_state=a.seed) for _, g in items.groupby("label")])
    sample = sample.sort_values("utt").reset_index(drop=True)

    model, device = common.load_model(a)
    print("Appareil :", device, "|", torch.__version__)

    # ---- c. sanity check, cached per clip so an interrupted run resumes
    cache = out / f"bon_sens_scores_n{n}.csv"
    done = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["utt", "score"])
    todo = sample[~sample.utt.isin(done.utt)]
    print(f"Test de bon sens : {len(sample)} extraits, {len(todo)} à calculer")
    loader = common.make_loader(todo.path.tolist(), a.batch, a.workers)
    t0, new = time.time(), []
    with torch.no_grad():
        for x, i in tqdm(loader):
            s = model(x.to(device))[:, 1].float().cpu().numpy().ravel()
            new += list(zip(todo.utt.iloc[i.numpy()].tolist(), s.tolist()))
            if len(new) >= 200:
                done = pd.concat([done, pd.DataFrame(new, columns=["utt", "score"])])
                common.write_csv(done, cache, index=False)
                new = []
    done = pd.concat([done, pd.DataFrame(new, columns=["utt", "score"])])
    common.write_csv(done, cache, index=False)
    elapsed = time.time() - t0
    res = sample.merge(done, on="utt")
    e, thr = common.eer_threshold(res.label, res.score)
    au = common.auc(res.label, res.score)
    print(f"EER {100 * e:.2f} % | AUC {100 * au:.2f} | seuil {thr:.3f} "
          f"| moyenne vrais {res[res.label == 1].score.mean():.2f}, faux {res[res.label == 0].score.mean():.2f}")

    # ---- d. throughput, data loading included; the first batches (worker start-up) are not timed
    rates = []
    for b in [int(v) for v in a.batches.split(",")]:
        clips = (sample.path.tolist() * 4)[:max(a.throughput_clips, 4 * b * max(1, a.workers))]
        loader = common.make_loader(clips, b, a.workers)
        it = iter(loader)
        with torch.no_grad():
            for _ in range(max(1, a.workers)):
                x, _ = next(it)
                model(x.to(device))[:, 1].cpu()
            t, k = time.time(), 0
            for x, _ in it:
                model(x.to(device))[:, 1].cpu()
                k += len(x)
        rate = k / (time.time() - t) if k else np.nan
        rates.append({"batch": b, "extraits_par_s": rate})
        print(f"Lot {b:>2} : {rate:.1f} extraits/s ({k} extraits chronométrés)")
    rates = pd.DataFrame(rates)
    common.write_csv(rates, out / "debit.csv", index=False)

    summary = {
        "appareil": device, "torch": torch.__version__, "n_par_classe": n,
        "eer": e, "auc": au, "seuil_eer": thr, "eer_attendu": 0.0015,
        "debit_max_extraits_par_s": float(rates.extraits_par_s.max()),
        "meilleur_lot": int(rates.loc[rates.extraits_par_s.idxmax(), "batch"]),
    }
    common.save_json(summary, out / "etape0.json")
    ok = e < 0.01
    common.write_summary_fragment(a, "00_etape0", f"""
## Étape 0, test de bon sens et débit

- Hypothèse visée : aucune (vérification du chargement, du prétraitement et du sens du score).
- ASVspoof 2019 LA eval, {n} vrais + {n} faux tirés au hasard (graine {a.seed}).
- EER {common.pct(e)} % (attendu ≈ 0,15 %), AUC {common.pct(au)} %. {"Conforme." if ok else "**Non conforme, à vérifier.**"}
- Avec {n} extraits par classe, la résolution de l'EER est d'environ {100 / n:.2f} point ; aucun intervalle n'est calculé ici.
- Appareil {device}, débit maximal {summary['debit_max_extraits_par_s']:.1f} extraits/s (lot {summary['meilleur_lot']}, chargement audio compris).
""")
    print("Écrit :", out)


if __name__ == "__main__":
    main()
