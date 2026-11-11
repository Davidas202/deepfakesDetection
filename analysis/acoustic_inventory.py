"""A4. Acoustic inventory, without the model.

Per clip (audio at 16 kHz, the model's rate; ML-ITW is distributed at 16 kHz):
  duree_s          duration of the original clip
  part_silence     share of 25 ms frames (10 ms hop) more than 35 dB below the loudest frame
  silence_debut_s, silence_fin_s   leading and trailing silence with the same rule
  rms_dbfs         RMS level of the whole clip
  bp99_hz          effective bandwidth: frequency below which 99 % of the spectral energy lies
  rsb_db           estimated SNR: 95th minus 10th percentile of the frame energy (dB);
                   no reference noise is available, so this is a dynamic-range proxy
Long-term average spectrum (STFT 512 points, power normalised to 1 per clip) per corpus and class.

Clips: every diagnostic ML-ITW clip, and for the other corpora at most --max-per-class clips per
class (ASVspoof stratified by attack). Results are cached per clip and the run resumes.
For ML-ITW, each measure alone is used as a bona fide / spoof score: an AUC far from 50 %
means real and fake clips differ on that measure (possible source bias).

Example:
  python analysis/acoustic_inventory.py --limit 50 --n-boot 50
  python analysis/acoustic_inventory.py --jobs 8
"""
import argparse
from multiprocessing import get_context

import numpy as np
import pandas as pd
from tqdm import tqdm

import common

FEATURES = ["duree_s", "part_silence", "silence_debut_s", "silence_fin_s", "rms_dbfs", "bp99_hz", "rsb_db"]
N_FFT, WIN, HOP, SIL_DB = 512, 400, 160, 35.0
N_BINS = N_FFT // 2 + 1


def measure(item):
    uid, path = item
    import librosa
    x, sr, _ = common.read_raw(path, common.SR)
    if len(x) < WIN:
        x = np.pad(x, (0, WIN - len(x)))
    frames = librosa.util.frame(np.pad(x, (0, HOP)), frame_length=WIN, hop_length=HOP)
    e_db = 10 * np.log10(np.mean(frames ** 2, axis=0) + 1e-12)
    voiced = e_db >= e_db.max() - SIL_DB
    first, last = np.argmax(voiced), len(voiced) - 1 - np.argmax(voiced[::-1])
    spec = np.abs(librosa.stft(x, n_fft=N_FFT, hop_length=HOP, win_length=WIN)) ** 2
    ltas = spec.mean(axis=1)
    total = ltas.sum() + 1e-20
    cum = np.cumsum(ltas) / total
    freqs = np.linspace(0, sr / 2, N_BINS)
    row = {
        "uid": uid,
        "duree_s": len(x) / sr,
        "part_silence": float(1 - voiced.mean()),
        "silence_debut_s": first * HOP / sr,
        "silence_fin_s": (len(voiced) - 1 - last) * HOP / sr,
        "rms_dbfs": float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)),
        "bp99_hz": float(freqs[np.searchsorted(cum, 0.99)]),
        "rsb_db": float(np.percentile(e_db, 95) - np.percentile(e_db, 10)),
    }
    return row, (ltas / total).astype(np.float32)


def select_clips(man, max_per_class, seed):
    parts = []
    for corpus, g in man.groupby("corpus"):
        if corpus == "mlitw":
            parts.append(g[g.partie == "diagnostic"])
        elif corpus in ("asv19_train", "asv19_eval"):
            parts.append(common.stratified_subsample(g, max_per_class, seed, "attack"))
        elif corpus == "itw":
            parts.append(common.stratified_subsample(g, max_per_class, seed, "speaker"))
    return pd.concat(parts)


def run_measures(clips, folder, jobs, save_every):
    done = common.read_parts(folder)
    done_uids = set() if done is None else set(done.uid)
    todo = clips[~clips.uid.isin(done_uids)]
    print(f"Mesures : {len(clips)} extraits, {len(todo)} à calculer")
    if len(todo):
        items = list(zip(todo.uid, todo.chemin))
        buf = []

        def flush():
            rows = pd.DataFrame([r for r, _ in buf])
            ltas = np.stack([l for _, l in buf])
            rows = pd.concat([rows, pd.DataFrame(ltas, columns=[f"ltas_{i}" for i in range(N_BINS)])], axis=1)
            common.write_parquet(rows, common.next_part(folder))

        with get_context("spawn").Pool(jobs) as pool:
            for res in tqdm(pool.imap(measure, items, chunksize=16), total=len(items), desc="Acoustique"):
                buf.append(res)
                if len(buf) >= save_every:
                    flush()
                    buf = []
        if buf:
            flush()
        done = common.read_parts(folder)
    return done.drop_duplicates("uid")


def feature_auc_table(ml, n_boot, seed, group=None):
    rows = []
    groups = [("tout", ml)] if group is None else list(ml.groupby(group))
    for key, g in groups:
        real, fake = (g.label == 1).sum(), (g.label == 0).sum()
        for f in FEATURES:
            r = {"groupe": key, "mesure": f, "n_vrais": int(real), "n_faux": int(fake),
                 "mediane_vrais": g[g.label == 1][f].median(), "mediane_faux": g[g.label == 0][f].median(),
                 "non_fiable": bool(real < common.MIN_PER_CLASS or fake < common.MIN_PER_CLASS)}
            if real and fake and g[f].nunique() > 1:
                r["auc"] = common.auc(g.label, g[f])
                if n_boot:
                    r["auc_ic_bas"], r["auc_ic_haut"], _ = common.speaker_bootstrap(
                        g, lambda d, f=f: common.auc(d.label, d[f]) if d[f].nunique() > 1 else 0.5, n_boot, seed)
            rows.append(r)
    return pd.DataFrame(rows)


def main():
    p = common.add_common_args(argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--max-per-class", type=int, default=3000, help="hors ML-ITW, par corpus et par classe")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--save-every", type=int, default=500)
    a = p.parse_args()
    common.seed_everything(a.seed)
    plt = common.setup_mpl()
    t = common.Timer()
    out = common.sub_dir(a, "A4_acoustique")

    man = common.load_manifest(a)
    clips = select_clips(man, a.max_per_class, a.seed)
    meas = run_measures(clips, common.cache_dir(a, "acoustique"), a.jobs, a.save_every)
    ltas_cols = [f"ltas_{i}" for i in range(N_BINS)]
    df = clips[["uid", "corpus", "label", "speaker", "language", "platform", "partie"]].merge(
        meas.drop(columns="duree_s").merge(clips[["uid", "duree_s"]], on="uid"), on="uid")
    common.write_parquet(df.drop(columns=ltas_cols), out / "acoustique_par_extrait.parquet")

    # ---- table per corpus and class: median [Q1 ; Q3]
    rows = []
    for (c, lab), g in df.groupby(["corpus", "label"]):
        r = {"corpus": c, "classe": common.CLASS_NAME[lab], "n": len(g)}
        for f in FEATURES:
            q1, med, q3 = g[f].quantile([0.25, 0.5, 0.75])
            r[f"{f}_mediane"], r[f"{f}_q1"], r[f"{f}_q3"] = med, q1, q3
        rows.append(r)
    per_class = pd.DataFrame(rows)
    common.write_csv(per_class, out / "acoustique_par_corpus_classe.csv", index=False)

    # ---- ML-ITW: does each measure alone separate real from fake?
    ml = df[df.corpus == "mlitw"]
    auc_all = feature_auc_table(ml, a.n_boot, a.seed)
    common.write_csv(auc_all, out / "mlitw_auc_par_mesure.csv", index=False)
    auc_plat = feature_auc_table(ml, 0, a.seed, group="platform")
    common.write_csv(auc_plat, out / "mlitw_auc_par_mesure_et_plateforme.csv", index=False)

    # ---- figures: long-term spectrum, then distributions
    corpora = sorted(df.corpus.unique())
    freqs = np.linspace(0, common.SR / 2, N_BINS)
    fig, axes = plt.subplots(1, len(corpora), figsize=(4 * len(corpora), 3.2), sharey=True, squeeze=False)
    for ax, c in zip(axes[0], corpora):
        for lab in [1, 0]:
            g = df[(df.corpus == c) & (df.label == lab)]
            if len(g):
                ax.plot(freqs, 10 * np.log10(g[ltas_cols].mean().to_numpy() + 1e-20),
                        color=common.CLASS_COLOR[lab], label=f"{common.CLASS_NAME[lab]} (n = {len(g)})")
        ax.set_title(c)
        ax.set_xlabel("fréquence (Hz)")
        ax.legend()
    axes[0][0].set_ylabel("puissance relative (dB)")
    fig.savefig(out / "spectre_moyen_long_terme.png")
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    groups = [(c, lab) for c in corpora for lab in [1, 0]]
    for ax, f in zip(axes.ravel(), FEATURES):
        data = [df[(df.corpus == c) & (df.label == lab)][f].dropna() for c, lab in groups]
        bp = ax.boxplot(data, showfliers=False, patch_artist=True, widths=0.6,
                        medianprops={"color": "#0b0b0b", "linewidth": 1.5})
        for patch, (_, lab) in zip(bp["boxes"], groups):
            patch.set_facecolor(common.CLASS_COLOR[lab])
            patch.set_alpha(0.5)
        ax.set_xticks(range(1, len(groups) + 1), [f"{c}\n{common.CLASS_NAME[lab]}" for c, lab in groups],
                      rotation=60, fontsize=7)
        ax.set_title(f)
    axes.ravel()[-1].axis("off")
    fig.tight_layout()
    fig.savefig(out / "mesures_par_corpus_classe.png")
    plt.close(fig)

    lines = []
    for _, r in auc_all.iterrows():
        ci = "" if pd.isna(r.get("auc_ic_bas")) else f" [{common.pct(r.auc_ic_bas, 1)} ; {common.pct(r.auc_ic_haut, 1)}]"
        lines.append(f"| {r.mesure} | {r.mediane_vrais:.3g} | {r.mediane_faux:.3g} | {common.pct(r.get('auc'), 1)}{ci} |")
    nr, nf = (ml.label == 1).sum(), (ml.label == 0).sum()
    common.write_summary_fragment(a, "04_acoustique", f"""
## A4, inventaire acoustique (sans modèle)

- Hypothèses visées : H1 (canal, bande passante, niveau), H5 (silences), biais de source entre vrais et faux d'ML-ITW.
- ML-ITW diagnostic : {nr} vrais, {nf} faux. Autres corpus : au plus {a.max_per_class} extraits par classe.
- Silence = trame de 25 ms plus de {SIL_DB:.0f} dB sous la trame la plus forte. RSB estimé = P95 − P10 de
  l'énergie par trame (pas de bruit de référence, c'est une mesure de dynamique).
- ML-ITW est fourni à 16 kHz : bp99_hz ne peut pas dépasser 8 000 Hz.
- AUC d'une mesure seule comme score « vrai » (50 % = aucune différence ; IC 95 % bootstrap locuteurs, {a.n_boot} tirages).

| Mesure | Médiane vrais | Médiane faux | AUC % [IC 95 %] |
|---|---|---|---|
{chr(10).join(lines)}

- Détail par plateforme (sans IC) : `A4_acoustique/mlitw_auc_par_mesure_et_plateforme.csv` ; cases de moins de
  {common.MIN_PER_CLASS} extraits par classe marquées `non_fiable`.
- Figures : `A4_acoustique/spectre_moyen_long_terme.png`, `A4_acoustique/mesures_par_corpus_classe.png`.
""")
    print(auc_all[["mesure", "mediane_vrais", "mediane_faux", "auc"]].to_string())
    print("Écrit :", out, "|", t)


if __name__ == "__main__":
    main()
