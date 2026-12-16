"""Étape 14b. Le canal audio de ML-ITW explique-t-il la perte du run augmenté ?

Hypothèse à tester. Le témoin (c8_mlp_temoin, RawBoost) reconnaît une partie des faux de ML-ITW,
surtout en anglais, grâce à des traces de canal (bande passante, bruit de fond, compression, silences).
L'augmentation de David (bruit, réverbération, codec) apprend au modèle à ignorer ces traces, d'où
les faux anglais acceptés et les vrais d'autres langues rejetés par c8_mlp_aug.

Ce que le script fait, sur CPU seulement, pour les extraits de ML-ITW (partie diagnostic)
1. Mesure le canal de chaque extrait à sa fréquence d'échantillonnage d'origine.
2. Décrit ces mesures par langue (anglais / autres) et par classe (vrai / faux).
3. Classifieur « canal seul », validé par locuteur (aucun locuteur à la fois en entraînement et en test).
   Une AUC nettement au-dessus de 0,5 veut dire que le canal suffit en partie à séparer vrais et faux.
4. Faux basculés. Faux détectés par le témoin mais acceptés par c8_mlp_aug, comparés aux faux que les
   deux détectent. Pareil pour les vrais basculés (acceptés par le témoin, rejetés par c8_mlp_aug).
5. À classe fixée, corrélation entre le score de chaque modèle et la prédiction du canal seul.
   Si le témoin s'appuie plus sur le canal, sa corrélation doit être plus forte que celle de c8_mlp_aug.

Sorties dans etape14/evaluation/E14_canal/ (mesures.parquet, resume.md). Rien n'est modifié ailleurs.
"""

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

DRIVE = "/content/drive/MyDrive/deepfakesDetection"

# Mesures de canal (sans la durée, qui dépend du contenu plutôt que du canal)
CHANNEL = ["sr", "niveau_dbfs", "bruit_dbfs", "rsb_db", "silence_numerique", "ecretage",
           "bande_99_hz", "bande_99_rel", "coupure_hz", "energie_4k", "energie_7k"]
MEASURES = CHANNEL + ["duree_s"]
FRAME_S = 0.02


def channel_measures(x, sr):
    """Mesures de canal d'un extrait (forme d'onde, fréquence d'échantillonnage d'origine)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=-1)
    x = x - x.mean()
    nyquist = sr / 2
    out = {"sr": float(sr), "duree_s": len(x) / sr}
    rms = np.sqrt(np.mean(x ** 2)) + 1e-12
    out["niveau_dbfs"] = 20 * np.log10(rms)
    out["ecretage"] = float(np.mean(np.abs(x) >= 0.999))
    # Énergie par trame de 20 ms. Bruit de fond = 10e centile, parole = 95e centile.
    hop = max(1, int(FRAME_S * sr))
    n = len(x) // hop
    if n >= 5:
        frames = x[: n * hop].reshape(n, hop)
        energy = 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)
        out["bruit_dbfs"] = float(np.percentile(energy, 10))
        out["rsb_db"] = float(np.percentile(energy, 95) - out["bruit_dbfs"])
        out["silence_numerique"] = float(np.mean(energy < -80))  # trames quasi nulles, typiques d'une synthèse
    else:
        out["bruit_dbfs"] = out["rsb_db"] = out["silence_numerique"] = np.nan
    # Spectre moyen
    nperseg = int(min(2048, len(x)))
    if nperseg >= 64:
        freq, psd = welch(x, fs=sr, nperseg=nperseg)
        total = psd.sum() + 1e-20
        cumulative = np.cumsum(psd) / total
        out["bande_99_hz"] = float(freq[min(np.searchsorted(cumulative, 0.99), len(freq) - 1)])
        out["bande_99_rel"] = out["bande_99_hz"] / nyquist
        # Coupure : plus haute fréquence encore à moins de 60 dB du maximum (lissé), trace typique d'un codec ou d'un rééchantillonnage
        db = 10 * np.log10(np.convolve(psd, np.ones(5) / 5, mode="same") + 1e-20)
        above = np.nonzero(db > db.max() - 60)[0]
        out["coupure_hz"] = float(freq[above[-1]]) if len(above) else np.nan
        out["energie_4k"] = float(psd[freq >= 4000].sum() / total) if nyquist > 4000 else 0.0
        out["energie_7k"] = float(psd[freq >= 7000].sum() / total) if nyquist > 7000 else 0.0
    else:
        for key in ("bande_99_hz", "bande_99_rel", "coupure_hz", "energie_4k", "energie_7k"):
            out[key] = np.nan
    return out


def measure_mlitw(clips, workers):
    """Charge ML-ITW depuis Hugging Face et mesure les extraits listés (partie diagnostic)."""
    from datasets import Audio, load_dataset

    mlitw = clips[clips.corpus == "mlitw"].copy()
    mlitw["indice"] = mlitw.chemin.str.extract(r":eval:(\d+)$")[0].astype(int)
    dataset = load_dataset("nccm2p2/ML-ITW", split="eval")
    audio_column = next(name for name, feature in dataset.features.items() if isinstance(feature, Audio))
    dataset = dataset.select(mlitw.indice.tolist()).select_columns([audio_column])

    def batch_measures(batch):
        rows = [channel_measures(audio["array"], audio["sampling_rate"]) for audio in batch[audio_column]]
        return {key: [row[key] for row in rows] for key in MEASURES}

    measured = dataset.map(batch_measures, batched=True, batch_size=32, num_proc=workers,
                           remove_columns=[audio_column], desc="Mesures du canal")
    frame = measured.to_pandas()
    frame.index = mlitw.uid.values
    return frame


def load_scores(directory):
    parts = sorted(glob.glob(f"{directory}/part_*.parquet"))
    frame = pd.concat([pd.read_parquet(path) for path in parts]).drop_duplicates("uid")
    return frame.set_index("uid").score.astype(float)


def eer_threshold(label, score):
    order = np.argsort(-score)
    sorted_label = label[order]
    positives = sorted_label.sum()
    negatives = len(sorted_label) - positives
    frr = 1 - np.cumsum(sorted_label) / positives
    far = np.cumsum(1 - sorted_label) / negatives
    best = np.argmin(np.abs(frr - far))
    return score[order][best], (frr[best] + far[best]) / 2 * 100


def channel_only_auc(frame, features, seed=0):
    """AUC d'un classifieur canal seul, prédictions hors pli, plis groupés par locuteur."""
    data = frame.dropna(subset=features)
    folds = GroupKFold(n_splits=min(5, data.speaker.nunique()))
    prediction = pd.Series(np.nan, index=data.index)
    for train, test in folds.split(data, data.label, groups=data.speaker):
        model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                               l2_regularization=1.0, random_state=seed)
        model.fit(data.iloc[train][features], data.iloc[train].label)
        prediction.iloc[test] = model.predict_proba(data.iloc[test][features])[:, 1]
    return roc_auc_score(data.label, prediction), prediction


def univariate_auc(values, target):
    keep = ~np.isnan(values)
    if keep.sum() < 10 or len(np.unique(target[keep])) < 2:
        return np.nan
    return roc_auc_score(target[keep], values[keep])


def analyse(frame, lines):
    def say(text=""):
        print(text)
        lines.append(text)

    frame = frame.copy()
    frame["langue"] = np.where(frame.language == "english", "anglais", "autres")
    frame["classe"] = np.where(frame.label == 1, "vrai", "faux")

    for model in ("temoin", "aug"):
        threshold, eer = eer_threshold(frame.label.values, frame[model].values)
        frame[f"rejet_{model}"] = frame[model] < threshold  # True = classé faux
        say(f"{model}, EER ML-ITW {eer:.1f} %, seuil {threshold:.2f}")

    say("\n## 1. Fréquences d'échantillonnage d'origine (nombre d'extraits)\n")
    say(pd.crosstab([frame.langue, frame.classe], frame.sr.astype(int)).to_string())

    say("\n## 2. Médianes des mesures par langue et par classe\n")
    say(frame.groupby(["langue", "classe"])[MEASURES].median().round(3).T.to_string())

    say("\n## 3. Classifieur canal seul (plis groupés par locuteur)\n")
    say("Durée exclue. AUC 0,5 = le canal ne dit rien sur la classe.\n")
    rows = []
    frame["canal_prob"] = np.nan
    for name, part in [("ML-ITW", frame), ("anglais", frame[frame.langue == "anglais"]),
                       ("autres", frame[frame.langue == "autres"])]:
        auc, prediction = channel_only_auc(part, CHANNEL)
        auc_duration, _ = channel_only_auc(part, ["duree_s"])
        if name != "ML-ITW":
            frame.loc[prediction.index, "canal_prob"] = prediction
        rows.append({"groupe": name, "locuteurs": part.speaker.nunique(), "AUC canal": round(auc, 3),
                     "AUC durée seule": round(auc_duration, 3),
                     "AUC témoin": round(roc_auc_score(part.label, part.temoin), 3),
                     "AUC aug": round(roc_auc_score(part.label, part.aug), 3)})
    say(pd.DataFrame(rows).to_string(index=False))

    say("\n## 4. Extraits basculés entre le témoin et c8_mlp_aug\n")
    say("AUC univariée de chaque mesure pour séparer basculés et non basculés (0,5 = aucune différence).\n")
    flips = []
    for language in ("anglais", "autres"):
        part = frame[frame.langue == language]
        fakes = part[(part.label == 0) & part.rejet_temoin]           # faux détectés par le témoin
        fake_flip = (~fakes.rejet_aug).values.astype(int)             # 1 = accepté par aug
        reals = part[(part.label == 1) & ~part.rejet_temoin]          # vrais acceptés par le témoin
        real_flip = reals.rejet_aug.values.astype(int)                # 1 = rejeté par aug
        for kind, subset, target in [("faux acceptés par aug", fakes, fake_flip),
                                     ("vrais rejetés par aug", reals, real_flip)]:
            row = {"langue": language, "bascule": kind, "n": len(subset), "basculés": int(target.sum())}
            for measure in MEASURES:
                row[measure] = round(univariate_auc(subset[measure].values, target), 3)
            flips.append(row)
            if target.sum() >= 10:
                medians = subset.groupby(target)[MEASURES].median().rename(index={0: "non basculés", 1: "basculés"})
                say(f"\n{language}, {kind}, médianes\n")
                say(medians.round(3).T.to_string())
    say("\n" + pd.DataFrame(flips).to_string(index=False))

    say("\n## 5. Dépendance au canal à classe fixée (Spearman entre le score et la prédiction canal seul)\n")
    say("Plus |rho| est grand, plus le score du modèle suit le canal à l'intérieur d'une même classe.\n")
    rows = []
    for language in ("anglais", "autres"):
        for label, name in ((1, "vrais"), (0, "faux")):
            part = frame[(frame.langue == language) & (frame.label == label)].dropna(subset=["canal_prob"])
            row = {"langue": language, "classe": name, "n": len(part)}
            for model in ("temoin", "aug"):
                row[f"rho {model}"] = round(spearmanr(part[model], part.canal_prob).statistic, 3)
            rows.append(row)
    say(pd.DataFrame(rows).to_string(index=False))

    say("\n## 6. Locuteurs qui portent la perte\n")
    for model in ("temoin", "aug"):
        frame[f"erreur_{model}"] = frame[f"rejet_{model}"] != (frame.label == 0)
    focus = frame.groupby(["speaker", "langue"]).agg(
        n=("label", "size"), vrais=("label", "sum"), sr=("sr", "median"), coupure_hz=("coupure_hz", "median"),
        rsb_db=("rsb_db", "median"), silence=("silence_numerique", "median"),
        erreurs_temoin=("erreur_temoin", "sum"), erreurs_aug=("erreur_aug", "sum"))
    focus["en_plus"] = focus.erreurs_aug - focus.erreurs_temoin
    say(focus.sort_values("en_plus", ascending=False).head(15).round(2).to_string())
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clips", default=f"{DRIVE}/etape13/evaluation/E7_finetuning/scores/evaluation/extraits.parquet")
    parser.add_argument("--scores", default=f"{DRIVE}/etape14/evaluation/E7_finetuning/scores/evaluation")
    parser.add_argument("--out", default=f"{DRIVE}/etape14/evaluation/E14_canal")
    parser.add_argument("--measures", help="mesures.parquet déjà calculé (saute le chargement de l'audio)")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    arguments = parser.parse_args()
    os.makedirs(arguments.out, exist_ok=True)

    clips = pd.read_parquet(arguments.clips)
    measures_path = arguments.measures or f"{arguments.out}/mesures.parquet"
    if os.path.exists(measures_path):
        measures = pd.read_parquet(measures_path)
        print(f"Mesures relues : {measures_path} ({len(measures)} extraits)")
    else:
        measures = measure_mlitw(clips, arguments.workers)
        measures.to_parquet(f"{arguments.out}/mesures.parquet")
        print(f"Mesures écrites : {arguments.out}/mesures.parquet ({len(measures)} extraits)")

    scores = pd.DataFrame({"temoin": load_scores(f"{arguments.scores}/c8_mlp_temoin"),
                           "aug": load_scores(f"{arguments.scores}/c8_mlp_aug")})
    frame = (clips[clips.corpus == "mlitw"].set_index("uid")[["label", "speaker", "language"]]
             .join(measures, how="inner").join(scores, how="inner"))
    print(f"Extraits analysés : {len(frame)} ({int(frame.label.sum())} vrais, {int((frame.label == 0).sum())} faux)")

    lines = ["# Étape 14b, canal audio de ML-ITW et perte du run augmenté\n"]
    analyse(frame, lines)
    with open(f"{arguments.out}/resume.md", "w") as handle:
        handle.write("\n".join(lines) + "\n")
    print(f"\nÉcrit : {arguments.out}/resume.md")


if __name__ == "__main__":
    main()
