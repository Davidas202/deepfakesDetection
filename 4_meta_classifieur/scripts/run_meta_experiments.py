"""Suite d'expériences du méta-classifieur multi-experts (IFT-7030).

Protocole aligné sur analysis/common.py et splits/mlitw_speaker_split.csv :
  - identifiants locuteurs normalisés en Unicode NFC (110 diagnostic / 70 finale) ;
  - intervalles de confiance à 95 % par bootstrap apparié par locuteur (1 000 tirages, graine 7030) ;
  - polarité spoof-positif (1 = faux, 0 = vrai).

Expériences :
  A. Progression selon E1, fuite locuteur, incertitude du comité et fusion multi-E1.
  B. Effet de la durée (< 2,5 s, 2,5-4 s, 4-6 s, > 6 s) et fenêtres glissantes (> 6 s).
  C. Transfert hors-domaine : LOLO (11 langues), EN -> autres langues, LOPO (7 plateformes),
     et transfert inter-corpus ITW (1 500) -> ML-ITW.
  D. Comparaison avec une sonde linéaire couche 8 sur f5eleven (plafond et courbe few-shot).
"""
from __future__ import annotations

import argparse
import inspect
import unicodedata
import warnings
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

SEED = 7030
N_BOOT = 1000

E2A_COLS = ["e2a_pause_ratio", "e2a_pause_rate_min", "e2a_n_pauses", "e2a_max_speech_s"]
E2B_COLS = ["e2b_breath_ratio", "e2b_flatness_ratio"]
E3_COLS = [
    "e3_avg_logprob",
    "e3_compression_ratio",
    "e3_no_speech_prob",
    "e3_wps",
    "e3_disfluency_rate",
    "e3_midword_pause_ratio",
    "e3_punct_dist_s",
]
DUR_COLS = ["duration_s"]
COMM_COLS = ["e1_comm_std", "e1_comm_iqr", "e1_comm_entropy"]

BIO_FULL = E2A_COLS + E2B_COLS + E3_COLS + DUR_COLS       # 14 cols (+ e1 = 15)
BIO_NO_E2B = E2A_COLS + E3_COLS + DUR_COLS                 # 12 cols (+ e1 = 13)
BIO_E2A_ONLY = E2A_COLS + DUR_COLS                         # 5 cols (+ e1 = 6)

HAS_MONO = "monotonic_cst" in inspect.signature(HistGradientBoostingClassifier.__init__).parameters


def norm_spk(s: str) -> str:
    return unicodedata.normalize("NFC", str(s))


def safe_logit(prob: np.ndarray, clip_eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(prob, dtype=np.float64), clip_eps, 1.0 - clip_eps)
    return np.log(p / (1.0 - p))


def compute_eer_sklearn(y: np.ndarray, s: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y, s, pos_label=1)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    return float((fpr[idx] + fnr[idx]) / 2.0) * 100.0


def fast_eer(y: np.ndarray, s: np.ndarray) -> float:
    """Fast exact-matching EER via sorting (avoids sklearn overhead in bootstrap loops)."""
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    n_pos = float(ys.sum())
    n_neg = float(len(ys) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return np.nan
    tp = np.cumsum(ys)
    fp = np.arange(1, len(ys) + 1) - tp
    tpr = tp / n_pos
    fpr = fp / n_neg
    fnr = 1.0 - tpr
    idx = int(np.argmin(np.abs(fpr - fnr)))
    return float((fpr[idx] + fnr[idx]) * 50.0)


def eval_metrics(y: np.ndarray, score: np.ndarray, is_prob: bool = True) -> dict[str, float]:
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=np.float64)
    if len(np.unique(y)) < 2:
        return {"EER": np.nan, "AUC": np.nan, "Bal_ACC": np.nan, "F1": np.nan}
    eer = compute_eer_sklearn(y, score)
    auc = float(roc_auc_score(y, score)) * 100.0
    if is_prob:
        pred = (score >= 0.5).astype(int)
    else:
        pred = (score >= 0.0).astype(int)
    bacc = float(balanced_accuracy_score(y, pred)) * 100.0
    f1 = float(f1_score(y, pred, zero_division=0)) * 100.0
    return {"EER": eer, "AUC": auc, "Bal_ACC": bacc, "F1": f1}


def build_bootstrap_indices(speakers: np.ndarray, y: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Pre-draw speaker-bootstrap multiplicities (exact match to analysis/common.py, ~40x faster)."""
    rng = np.random.default_rng(seed)
    spks = np.asarray([norm_spk(s) for s in speakers])
    _, inv = np.unique(spks, return_inverse=True)
    n_g = int(inv.max()) + 1
    y = np.asarray(y, dtype=int)
    pos_per_g = np.bincount(inv, weights=y, minlength=n_g)
    neg_per_g = np.bincount(inv, weights=1 - y, minlength=n_g)
    counts_list: list[np.ndarray] = []
    for _ in range(n_boot):
        g_idx = rng.integers(0, n_g, n_g)
        c = np.bincount(g_idx, minlength=n_g).astype(np.float64)
        if np.dot(c, pos_per_g) == 0 or np.dot(c, neg_per_g) == 0:
            continue
        counts_list.append(c)
    return {"inv": inv, "counts": counts_list}


def _weighted_eer_sorted(ys: np.ndarray, gs: np.ndarray, uniq_end: np.ndarray, c: np.ndarray) -> float:
    w = c[gs]
    tp = np.cumsum(ys * w)[uniq_end]
    fp = np.cumsum((1 - ys) * w)[uniq_end]
    n_pos = tp[-1]
    n_neg = fp[-1]
    tpr = tp / n_pos
    fpr = fp / n_neg
    fnr = 1.0 - tpr
    idx = int(np.argmin(np.abs(fpr - fnr)))
    return float((fpr[idx] + fnr[idx]) * 50.0)


def _prep_sorted(y: np.ndarray, s: np.ndarray, inv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(-s, kind="mergesort")
    s_ord = s[order]
    uniq_end = np.r_[np.diff(s_ord) != 0, True]
    return y[order].astype(np.float64), inv[order], uniq_end


def bootstrap_eer_ci(y: np.ndarray, s: np.ndarray, draws: dict) -> tuple[float, float, float]:
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=np.float64)
    pt = compute_eer_sklearn(y, s)
    ys, gs, uniq_end = _prep_sorted(y, s, draws["inv"])
    vals = [_weighted_eer_sorted(ys, gs, uniq_end, c) for c in draws["counts"]]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return pt, float(lo), float(hi)


def paired_bootstrap_diff(
    y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray, draws: dict
) -> tuple[float, float, float]:
    """EER(A) - EER(B) in percentage points (negative = A is better)."""
    y = np.asarray(y, dtype=int)
    s_a = np.asarray(s_a, dtype=np.float64)
    s_b = np.asarray(s_b, dtype=np.float64)
    pt = compute_eer_sklearn(y, s_a) - compute_eer_sklearn(y, s_b)
    ya, ga, ua = _prep_sorted(y, s_a, draws["inv"])
    yb, gb, ub = _prep_sorted(y, s_b, draws["inv"])
    diffs = [_weighted_eer_sorted(ya, ga, ua, c) - _weighted_eer_sorted(yb, gb, ub, c) for c in draws["counts"]]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(pt), float(lo), float(hi)


def fmt_ci(val: float, lo: float, hi: float) -> str:
    return f"{val:.2f} [{lo:.2f} ; {hi:.2f}]"


def fmt_delta(val: float, lo: float, hi: float) -> str:
    return f"{val:+.2f} [{lo:+.2f} ; {hi:+.2f}]"


def make_gbdt(max_depth: int = 4, max_iter: int = 100, lr: float = 0.06, min_leaf: int = 30,
              l2: float = 0.0, mono: list[int] | None = None) -> HistGradientBoostingClassifier:
    kw: dict = dict(
        max_depth=max_depth,
        max_iter=max_iter,
        learning_rate=lr,
        min_samples_leaf=min_leaf,
        l2_regularization=l2,
        class_weight="balanced",
        random_state=42,
    )
    if mono is not None and HAS_MONO:
        kw["monotonic_cst"] = mono
    return HistGradientBoostingClassifier(**kw)


def make_logreg(c: float = 1.0) -> object:
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c, class_weight="balanced", max_iter=1500, random_state=42),
    )


def ensure_columns(df: pd.DataFrame, split_map: dict[str, str]) -> pd.DataFrame:
    df = df.copy()
    df["speaker_norm"] = df["speaker"].map(norm_spk)
    df["split_part"] = df["speaker_norm"].map(split_map)
    assert df["split_part"].isna().sum() == 0, "Unmapped speakers!"
    if "e1_logit" not in df.columns:
        df["e1_logit"] = safe_logit(df["e1_prob"].values)
    df["e1_logit_clip"] = np.clip(df["e1_logit"].values.astype(np.float64), -12.0, 12.0)
    return df


def oof_predict(df: pd.DataFrame, folds: list[tuple[np.ndarray, np.ndarray]],
                fit_pred_fn: Callable[[pd.DataFrame, np.ndarray, np.ndarray], np.ndarray]) -> np.ndarray:
    oof = np.zeros(len(df), dtype=np.float64)
    for tr, va in folds:
        oof[va] = fit_pred_fn(df, tr, va)
    return oof


def fit_pred_cols(cols: list[str], model_fn: Callable[[], object]) -> Callable:
    def _fn(df: pd.DataFrame, tr: np.ndarray, va: np.ndarray) -> np.ndarray:
        X = df[cols].values
        y = df["label"].values
        m = model_fn()
        m.fit(X[tr], y[tr])
        return m.predict_proba(X[va])[:, 1]
    return _fn


def fit_pred_mono(cols: list[str]) -> Callable:
    mono = [1] + [0] * (len(cols) - 1)
    return fit_pred_cols(cols, lambda: make_gbdt(max_depth=2, max_iter=80, lr=0.05, min_leaf=50, l2=5.0, mono=mono))


def make_row(model_lbl: str, method: str, protocol: str, y: np.ndarray, score: np.ndarray,
             draws: list[np.ndarray], e1_score: np.ndarray | None = None, is_prob: bool = True) -> dict:
    m = eval_metrics(y, score, is_prob=is_prob)
    eer, lo, hi = bootstrap_eer_ci(y, score, draws)
    row = {
        "Modele_E1": model_lbl,
        "Methode": method,
        "Protocole": protocol,
        "N": len(y),
        "EER (%)": round(eer, 2),
        "EER_IC_bas": round(lo, 2),
        "EER_IC_haut": round(hi, 2),
        "EER_IC": fmt_ci(eer, lo, hi),
        "AUC (%)": round(m["AUC"], 2),
        "Bal_ACC (%)": round(m["Bal_ACC"], 2),
        "F1 (%)": round(m["F1"], 2),
    }
    if e1_score is not None:
        d, dlo, dhi = paired_bootstrap_diff(y, score, e1_score, draws)
        row["Delta_vs_E1 (pts)"] = round(d, 2)
        row["Delta_IC_bas"] = round(dlo, 2)
        row["Delta_IC_haut"] = round(dhi, 2)
        row["Delta_IC"] = fmt_delta(d, dlo, dhi)
    else:
        row["Delta_vs_E1 (pts)"] = 0.0
        row["Delta_IC_bas"] = 0.0
        row["Delta_IC_haut"] = 0.0
        row["Delta_IC"] = "—"
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    base_dir = Path(__file__).resolve().parents[1]
    repo_root = Path(__file__).resolve().parents[2]
    parser.add_argument("--csv-dir", default="work_meta/csv")
    parser.add_argument("--cache-dir", default="work_meta/cache")
    parser.add_argument("--split-csv", default=str(repo_root / "splits" / "mlitw_speaker_split.csv"))
    parser.add_argument("--out-dir", default=str(base_dir / "resultats"))
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    args = parser.parse_args()

    csv_dir = Path(args.csv_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sp_df = pd.read_csv(args.split_csv)
    split_map = {norm_spk(r["speaker"]): r["part"] for _, r in sp_df.iterrows()}

    # Load all available E1 datasets
    candidates = [
        ("baseline", "Baseline (Tak LA)", csv_dir / "raw_features_mlitw_full_24k.csv"),
        ("david", "E1_David (sc_aug)", csv_dir / "raw_features_mlitw_full_24k_david.csv"),
        ("alex", "E1_Alex (coupe8_C2)", csv_dir / "raw_features_mlitw_full_24k_alex_coupe8_c2.csv"),
        ("temoin", "temoin_s1235 (C2+MLP)", csv_dir / "raw_features_mlitw_full_24k_temoin_s1235.csv"),
        ("f5", "f5_s1235 (+F5-TTS)", csv_dir / "raw_features_mlitw_full_24k_f5_s1235.csv"),
        ("f5eleven", "f5eleven_s1235 (+F5+11Labs)", csv_dir / "raw_features_mlitw_full_24k_f5eleven_s1235.csv"),
    ]
    models: dict[str, tuple[str, pd.DataFrame]] = {}
    for key, label, path in candidates:
        if path.exists():
            df = ensure_columns(pd.read_csv(path), split_map)
            models[key] = (label, df)
            print(f"[Loaded] {key:10s} -> {label:30s} ({len(df)} rows)")
    assert "f5eleven" in models, "f5eleven CSV missing!"

    ref_df = models["f5eleven"][1]
    y_all = ref_df["label"].values
    spk_all = ref_df["speaker_norm"].values
    mask_diag = ref_df["split_part"].values == "diagnostic"
    mask_fin = ref_df["split_part"].values == "final"
    mask_long = ref_df["duration_s"].values > 6.0
    mask_fin_long = mask_fin & mask_long
    mask_diag_long = mask_diag & mask_long

    # Vérification d'alignement entre tous les modèles chargés
    for k, (_, d) in models.items():
        assert len(d) == 24529
        assert (d["speaker_norm"].values == spk_all).all(), f"Speaker mismatch for {k}"
        assert (d["label"].values == y_all).all(), f"Label mismatch for {k}"

    # Precompute shared speaker bootstrap draws (exact paired CIs!)
    print(f"\nBuilding speaker bootstrap draws (n_boot={args.n_boot}, seed={SEED})...")
    draws_all = build_bootstrap_indices(spk_all, y_all, args.n_boot, SEED)
    draws_fin = build_bootstrap_indices(spk_all[mask_fin], y_all[mask_fin], args.n_boot, SEED)
    draws_diag = build_bootstrap_indices(spk_all[mask_diag], y_all[mask_diag], args.n_boot, SEED)
    draws_long = build_bootstrap_indices(spk_all[mask_long], y_all[mask_long], args.n_boot, SEED)
    draws_fin_long = build_bootstrap_indices(spk_all[mask_fin_long], y_all[mask_fin_long], args.n_boot, SEED)
    draws_non_en = build_bootstrap_indices(spk_all[ref_df["language"].values != "english"],
                                           y_all[ref_df["language"].values != "english"], args.n_boot, SEED)

    # Shared folds
    gkf_all = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(ref_df, y_all, spk_all))
    skf_rand = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(ref_df, y_all))
    idx_diag = np.flatnonzero(mask_diag)
    idx_fin = np.flatnonzero(mask_fin)

    # Verify fast_eer parity vs sklearn
    e_sk = compute_eer_sklearn(y_all, ref_df["e1_logit"].values)
    e_fa = fast_eer(y_all, ref_df["e1_logit"].values)
    print(f"fast_eer check on f5eleven: sklearn={e_sk:.4f}% vs fast={e_fa:.4f}% (diff={abs(e_sk-e_fa):.4f})")

    # =========================================================================
    # EXPERIMENT A — Multi-model progression, architectures, leakage, diag->fin
    # =========================================================================
    print("\n================ EXPERIMENT A ================")
    expA_rows = []
    expA_leak_rows = []
    expA_fin_rows = []
    oof_store: dict[str, dict[str, np.ndarray]] = {}

    for key, (lbl, df) in models.items():
        oof_store[key] = {}
        e1_p = df["e1_prob"].values
        e1_l = df["e1_logit"].values
        oof_store[key]["e1"] = e1_l

        # E1 zero-shot
        expA_rows.append(make_row(lbl, "E1 seul (zero-shot)", "Complet 24k", y_all, e1_l, draws_all, None, is_prob=False))
        expA_fin_rows.append(make_row(lbl, "E1 seul (zero-shot)", "Finale 7.5k", y_all[mask_fin], e1_l[mask_fin], draws_fin, None, is_prob=False))

        # Modality-only baselines (once, stored under baseline or f5eleven)
        if key == "f5eleven":
            for m_name, cols in [("E2A seul (Pauses Silero+RMS)", E2A_COLS), ("E3 seul (Whisper+DTW)", E3_COLS)]:
                p_oof = oof_predict(df, gkf_all, fit_pred_cols(cols, lambda: make_logreg(1.0)))
                expA_rows.append(make_row("— (Sans E1)", m_name, "GroupKFold 5-plis", y_all, p_oof, draws_all, e1_l))
                p_fin = fit_pred_cols(cols, lambda: make_logreg(1.0))(df, idx_diag, idx_fin)
                expA_fin_rows.append(make_row("— (Sans E1)", m_name, "Diag -> Finale", y_all[mask_fin], p_fin, draws_fin, e1_l[mask_fin]))

        # Architectures (GroupKFold 5-plis)
        variants = [
            ("logreg15", "Fusion Linéaire (15 vars)", fit_pred_cols(["e1_prob"] + BIO_FULL, lambda: make_logreg(1.0))),
            ("gbdt_e2a", "GBDT E1 + E2A + durée (6 vars)", fit_pred_cols(["e1_prob"] + BIO_E2A_ONLY, make_gbdt)),
            ("gbdt13", "GBDT sans E2B (13 vars)", fit_pred_cols(["e1_prob"] + BIO_NO_E2B, make_gbdt)),
            ("gbdt15", "GBDT complet (15 vars, avec E2B)", fit_pred_cols(["e1_prob"] + BIO_FULL, make_gbdt)),
            ("gbdt_mono", "GBDT Monotone (+1 e1_logit, 13 vars)", fit_pred_mono(["e1_logit_clip"] + BIO_NO_E2B)),
        ]
        if all(c in df.columns for c in COMM_COLS):
            variants.append((
                "gbdt_comm",
                "GBDT + Incertitude comité 25 MLP (16 vars)",
                fit_pred_cols(["e1_prob"] + COMM_COLS + BIO_NO_E2B, make_gbdt),
            ))
            variants.append((
                "gbdt_comm_only",
                "GBDT E1 + Incertitude comité (4 vars)",
                fit_pred_cols(["e1_prob"] + COMM_COLS, make_gbdt),
            ))

        for vkey, vname, fn in variants:
            p_oof = oof_predict(df, gkf_all, fn)
            oof_store[key][vkey] = p_oof
            expA_rows.append(make_row(lbl, vname, "GroupKFold 5-plis", y_all, p_oof, draws_all, e1_l))
            # Official paper split: diagnostic -> final
            p_fin = fn(df, idx_diag, idx_fin)
            oof_store[key][f"{vkey}_fin"] = p_fin
            expA_fin_rows.append(make_row(lbl, vname, "Diag -> Finale", y_all[mask_fin], p_fin, draws_fin, e1_l[mask_fin]))

        # Speaker leakage audit: Random 5-fold StratifiedKFold vs GroupKFold
        p_rand = oof_predict(df, skf_rand, fit_pred_cols(["e1_prob"] + BIO_FULL, make_gbdt))
        p_grp = oof_store[key]["gbdt15"]
        e_e1 = compute_eer_sklearn(y_all, e1_l)
        e_r, rlo, rhi = bootstrap_eer_ci(y_all, p_rand, draws_all)
        e_g, glo, ghi = bootstrap_eer_ci(y_all, p_grp, draws_all)
        expA_leak_rows.append({
            "Modele_E1": lbl,
            "E1_ZeroShot_EER (%)": round(e_e1, 2),
            "GBDT_RandomCV_EER (%)": round(e_r, 2),
            "GBDT_RandomCV_IC": fmt_ci(e_r, rlo, rhi),
            "GBDT_GroupKFold_EER (%)": round(e_g, 2),
            "GBDT_GroupKFold_IC": fmt_ci(e_g, glo, ghi),
            "Fuite_Locuteur (pts)": round(e_g - e_r, 2),
            "Gain_Reel_vs_E1 (pts)": round(e_g - e_e1, 2),
        })
        print(f"  {lbl:30s}: E1={e_e1:5.2f}% | RandCV={e_r:5.2f}% | GroupKFold={e_g:5.2f}% | Fuite={e_g-e_r:+.2f} pts")

    # Multi-E1 heterogeneous fusion (zero-shot & supervised)
    print("\n--- Multi-E1 Heterogeneous Fusion ---")
    multi_df = ref_df[["speaker_norm", "language", "platform", "label", "split_part"] + BIO_NO_E2B].copy()
    multi_df["e1_f5eleven_logit"] = np.clip(models["f5eleven"][1]["e1_logit"].values, -12.0, 12.0)
    multi_df["e1_f5eleven_prob"] = models["f5eleven"][1]["e1_prob"].values
    multi_df["e1_david_logit"] = np.clip(models["david"][1]["e1_logit"].values, -12.0, 12.0)
    multi_df["e1_david_prob"] = models["david"][1]["e1_prob"].values
    multi_df["e1_alex_logit"] = np.clip(models["alex"][1]["e1_logit"].values, -12.0, 12.0)
    multi_df["e1_alex_prob"] = models["alex"][1]["e1_prob"].values
    if "e1_comm_std" in models["f5eleven"][1].columns:
        for c in COMM_COLS:
            multi_df[c] = models["f5eleven"][1][c].values

    def zscore(x: np.ndarray) -> np.ndarray:
        return (x - x.mean()) / (x.std() + 1e-8)

    # Unsupervised z-score logit averaging (0 ML-ITW labels!)
    f5e_l = multi_df["e1_f5eleven_logit"].values
    dav_l = multi_df["e1_david_logit"].values
    alx_l = multi_df["e1_alex_logit"].values
    zs_fd_avg = 0.5 * (zscore(f5e_l) + zscore(dav_l))
    zs_fda_avg = (zscore(f5e_l) + zscore(dav_l) + zscore(alx_l)) / 3.0
    zs_fd_w = 0.65 * zscore(f5e_l) + 0.35 * zscore(dav_l)
    zs_fa_avg = 0.5 * (zscore(f5e_l) + zscore(alx_l))
    raw_fd_avg = 0.5 * (f5e_l + dav_l)

    multi_rows = []
    for name, s, prot, mask, dr, ref_s in [
        ("f5eleven seul (référence)", f5e_l, "Complet 24k", np.ones(len(y_all), bool), draws_all, None),
        ("f5eleven + David (moy. logits brute, 0 label)", raw_fd_avg, "Complet 24k", np.ones(len(y_all), bool), draws_all, f5e_l),
        ("f5eleven + David (moy. z-score 50/50, 0 label)", zs_fd_avg, "Complet 24k", np.ones(len(y_all), bool), draws_all, f5e_l),
        ("f5eleven + David (z-score 65/35, 0 label)", zs_fd_w, "Complet 24k", np.ones(len(y_all), bool), draws_all, f5e_l),
        ("f5eleven + Alex (moy. z-score 50/50, 0 label)", zs_fa_avg, "Complet 24k", np.ones(len(y_all), bool), draws_all, f5e_l),
        ("f5eleven + David + Alex (moy. z-score, 0 label)", zs_fda_avg, "Complet 24k", np.ones(len(y_all), bool), draws_all, f5e_l),
        ("f5eleven seul (référence)", f5e_l, "Finale 7.5k", mask_fin, draws_fin, None),
        ("f5eleven + David (moy. z-score 50/50, 0 label)", zs_fd_avg, "Finale 7.5k", mask_fin, draws_fin, f5e_l),
        ("f5eleven + David (z-score 65/35, 0 label)", zs_fd_w, "Finale 7.5k", mask_fin, draws_fin, f5e_l),
        ("f5eleven + David + Alex (moy. z-score, 0 label)", zs_fda_avg, "Finale 7.5k", mask_fin, draws_fin, f5e_l),
    ]:
        multi_rows.append(
            make_row("Multi-E1", name, prot, y_all[mask], s[mask], dr, None if ref_s is None else ref_s[mask], is_prob=False)
        )

    # Supervised multi-E1 (GroupKFold & Diag -> Finale)
    for mname, cols, mfn in [
        ("LogReg (f5eleven + David logits)", ["e1_f5eleven_logit", "e1_david_logit"], lambda: make_logreg(1.0)),
        ("LogReg (f5eleven + David + Alex logits)", ["e1_f5eleven_logit", "e1_david_logit", "e1_alex_logit"], lambda: make_logreg(1.0)),
        ("LogReg (f5eleven + David + E2A + E3)", ["e1_f5eleven_logit", "e1_david_logit"] + BIO_NO_E2B, lambda: make_logreg(0.5)),
        ("GBDT (f5eleven + David + E2A + E3)", ["e1_f5eleven_prob", "e1_david_prob"] + BIO_NO_E2B, make_gbdt),
        ("GBDT (f5eleven + David + Alex + E2A + E3)", ["e1_f5eleven_prob", "e1_david_prob", "e1_alex_prob"] + BIO_NO_E2B, make_gbdt),
        ("GBDT Monotone (f5eleven + David + E2A + E3)", ["e1_f5eleven_logit", "e1_david_logit"] + BIO_NO_E2B,
         lambda: make_gbdt(max_depth=2, max_iter=80, lr=0.05, min_leaf=50, l2=5.0, mono=[1, 1] + [0] * len(BIO_NO_E2B))),
    ]:
        fn = fit_pred_cols(cols, mfn)
        p_gk = oof_predict(multi_df, gkf_all, fn)
        p_fi = fn(multi_df, idx_diag, idx_fin)
        multi_rows.append(make_row("Multi-E1", mname, "GroupKFold 5-plis", y_all, p_gk, draws_all, f5e_l))
        multi_rows.append(make_row("Multi-E1", mname, "Diag -> Finale", y_all[mask_fin], p_fi, draws_fin, f5e_l[mask_fin]))

    pd.DataFrame(expA_rows).to_csv(out_dir / "expA_progression_et_architectures.csv", index=False)
    pd.DataFrame(expA_fin_rows).to_csv(out_dir / "expA_diag_vers_finale.csv", index=False)
    pd.DataFrame(expA_leak_rows).to_csv(out_dir / "expA_fuite_locuteur.csv", index=False)
    pd.DataFrame(multi_rows).to_csv(out_dir / "expA_multi_e1.csv", index=False)

    print("\nSummary Multi-E1 (Complet / GroupKFold):")
    for r in multi_rows:
        if r["Protocole"] in ("Complet 24k", "GroupKFold 5-plis"):
            print(f"  {r['Methode']:48s}: EER={r['EER_IC']} | Delta={r['Delta_IC']}")

    # =========================================================================
    # EXPÉRIENCE B — Effet de la durée et contrôle par fenêtres glissantes (> 6 s)
    # =========================================================================
    print("\n================ EXPERIMENT B ================")
    dur = ref_df["duration_s"].values
    buckets = [
        ("Très court (< 2.5s)", dur < 2.5),
        ("Court (2.5 - 4s)", (dur >= 2.5) & (dur <= 4.0)),
        ("Moyen (4 - 6s)", (dur > 4.0) & (dur <= 6.0)),
        ("Long (> 6s)", dur > 6.0),
    ]
    dur_rows = []
    # Compute E2A-only and E3-only OOF once (independent of E1)
    oof_e2a_only = oof_predict(ref_df, gkf_all, fit_pred_cols(E2A_COLS, lambda: make_logreg(1.0)))
    oof_e3_only = oof_predict(ref_df, gkf_all, fit_pred_cols(E3_COLS, lambda: make_logreg(1.0)))

    for bname, bm in buckets:
        n_b = int(bm.sum())
        n_r = int((y_all[bm] == 0).sum())
        n_f = int((y_all[bm] == 1).sum())
        m_e2a = eval_metrics(y_all[bm], oof_e2a_only[bm])
        m_e3 = eval_metrics(y_all[bm], oof_e3_only[bm])
        for key in ["baseline", "david", "alex", "f5eleven"]:
            if key not in models:
                continue
            lbl = models[key][0]
            e1_l = oof_store[key]["e1"]
            gb13 = oof_store[key]["gbdt13"]
            m_e1 = eval_metrics(y_all[bm], e1_l[bm], is_prob=False)
            m_gb = eval_metrics(y_all[bm], gb13[bm])
            dur_rows.append({
                "Tranche": bname, "N": n_b, "Reels": n_r, "Faux": n_f,
                "Modele_E1": lbl,
                "E1_EER (%)": round(m_e1["EER"], 2), "E1_AUC (%)": round(m_e1["AUC"], 2),
                "E2A_EER (%)": round(m_e2a["EER"], 2), "E2A_AUC (%)": round(m_e2a["AUC"], 2),
                "E3_EER (%)": round(m_e3["EER"], 2), "E3_AUC (%)": round(m_e3["AUC"], 2),
                "GBDT13_EER (%)": round(m_gb["EER"], 2), "GBDT13_AUC (%)": round(m_gb["AUC"], 2),
                "Gain_GBDT_vs_E1 (pts)": round(m_gb["EER"] - m_e1["EER"], 2),
            })
    pd.DataFrame(dur_rows).to_csv(out_dir / "expB_evolution_duree.csv", index=False)

    # Sliding-window control (> 6s)
    sl_paths = {
        "alex": ("E1_Alex (coupe8_C2)", csv_dir / "sliding_long6s_alex.csv"),
        "david": ("E1_David (sc_aug)", csv_dir / "sliding_long6s_david.csv"),
        "f5eleven": ("f5eleven_s1235 (+F5+11Labs)", csv_dir / "sliding_long6s_f5eleven_s1235.csv"),
    }
    sl_rows_all = []
    sl_rows_fin = []

    for skey, (slbl, spath) in sl_paths.items():
        if not spath.exists():
            continue
        sdf = ensure_columns(pd.read_csv(spath), split_map)
        y_l = sdf["label"].values
        spk_l = sdf["speaker_norm"].values
        m_fl = sdf["split_part"].values == "final"
        m_dl = sdf["split_part"].values == "diagnostic"
        idx_dl = np.flatnonzero(m_dl)
        idx_fl = np.flatnonzero(m_fl)
        gkf_l = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(sdf, y_l, spk_l))

        # Verify exact match with draws_long speaker ordering
        dr_l = build_bootstrap_indices(spk_l, y_l, args.n_boot, SEED)
        dr_fl = build_bootstrap_indices(spk_l[m_fl], y_l[m_fl], args.n_boot, SEED)

        e4_l = sdf["e1_4s_logit"].values
        es_l = sdf["e1_sliding_logit"].values

        # Zero-shot rows (4s and sliding mean + extra aggregations if available)
        sl_rows_all.append(make_row(slbl, "1. E1 seul (4 premières s)", "Long >6s (4.6k)", y_l, e4_l, dr_l, None, is_prob=False))
        sl_rows_all.append(make_row(slbl, "2. E1 seul (fenêtres glissantes, moy. logits)", "Long >6s (4.6k)", y_l, es_l, dr_l, e4_l, is_prob=False))
        sl_rows_fin.append(make_row(slbl, "1. E1 seul (4 premières s)", "Finale >6s (1.5k)", y_l[m_fl], e4_l[m_fl], dr_fl, None, is_prob=False))
        sl_rows_fin.append(make_row(slbl, "2. E1 seul (fenêtres glissantes, moy. logits)", "Finale >6s (1.5k)", y_l[m_fl], es_l[m_fl], dr_fl, e4_l[m_fl], is_prob=False))

        if "e1_sliding_max_logit" in sdf.columns:
            for col_agg, lbl_agg in [
                ("e1_sliding_median_logit", "2b. E1 glissant (médiane logits, 0-shot)"),
                ("e1_sliding_top2_logit", "2c. E1 glissant (moy. top-2 spoof, 0-shot)"),
                ("e1_sliding_max_logit", "2d. E1 glissant (max spoof, 0-shot)"),
                ("e1_sliding_min_logit", "2e. E1 glissant (min spoof, 0-shot)"),
                ("e1_sliding_prob_avg", "2f. E1 glissant (moy. probabilités, 0-shot)"),
            ]:
                vals = sdf[col_agg].values
                sl_rows_all.append(make_row(slbl, lbl_agg, "Long >6s (4.6k)", y_l, vals, dr_l, es_l, is_prob=col_agg.endswith("_avg")))
                sl_rows_fin.append(make_row(slbl, lbl_agg, "Finale >6s (1.5k)", y_l[m_fl], vals[m_fl], dr_fl, es_l[m_fl], is_prob=col_agg.endswith("_avg")))

        # Meta GBDT rows (reference for delta is E1 sliding mean!)
        gb_cfgs = [
            ("3. E1 (4s) + E2A + E3 (GBDT)", ["e1_4s_prob"] + BIO_NO_E2B),
            ("4. E1 (glissant moy.) + E2A + E3 (GBDT)", ["e1_sliding_prob"] + BIO_NO_E2B),
            ("5. E1 (glissant moy.) + E2A seul (GBDT)", ["e1_sliding_prob"] + BIO_E2A_ONLY),
        ]
        if "e1_sliding_max_logit" in sdf.columns:
            gb_cfgs.append((
                "6. E1 (glissant moy/max/std) + E2A + E3 (GBDT)",
                ["e1_sliding_logit", "e1_sliding_max_logit", "e1_sliding_std_logit"] + BIO_NO_E2B,
            ))
        for cname, ccols in gb_cfgs:
            fn = fit_pred_cols(ccols, make_gbdt)
            p_gk = oof_predict(sdf, gkf_l, fn)
            p_fl = fn(sdf, idx_dl, idx_fl)
            sl_rows_all.append(make_row(slbl, cname, "GroupKFold >6s (4.6k)", y_l, p_gk, dr_l, es_l))
            sl_rows_fin.append(make_row(slbl, cname, "Diag>6s -> Finale>6s", y_l[m_fl], p_fl, dr_fl, es_l[m_fl]))

    pd.DataFrame(sl_rows_all).to_csv(out_dir / "expB_sliding_long6s.csv", index=False)
    pd.DataFrame(sl_rows_fin).to_csv(out_dir / "expB_sliding_long6s_finale.csv", index=False)

    print("Summary Sliding >6s (Delta relative to E1 sliding mean):")
    for r in sl_rows_all:
        print(f"  {r['Modele_E1']:28s} | {r['Methode']:46s}: EER={r['EER_IC']} | Delta={r['Delta_IC']}")

    # =========================================================================
    # EXPERIMENT C — Out-of-domain: LOLO, English->10 langs, LOPO, ITW->ML-ITW
    # =========================================================================
    print("\n================ EXPERIMENT C ================")
    lolo_detail, lolo_resume = [], []
    lopo_detail, lopo_resume = [], []
    en_other_rows = []

    for key in ["david", "alex", "f5eleven"]:
        if key not in models:
            continue
        lbl, df = models[key]
        y = df["label"].values
        e1_l = df["e1_logit"].values

        # Helper for Leave-One-Group-Out
        def eval_logo(group_col: str, detail_list: list, resume_list: list) -> None:
            gvals = df[group_col].values
            variants_c = [
                ("GBDT E1+E2A+E3+dur", fit_pred_cols(["e1_prob"] + BIO_NO_E2B, make_gbdt)),
                ("GBDT E1+E2A+dur (sans Whisper)", fit_pred_cols(["e1_prob"] + BIO_E2A_ONLY, make_gbdt)),
                ("GBDT Monotone E1+E2A+dur", fit_pred_mono(["e1_logit_clip"] + BIO_E2A_ONLY)),
                ("GBDT Monotone E1+E2A+E3+dur", fit_pred_mono(["e1_logit_clip"] + BIO_NO_E2B)),
                ("LogReg E1_logit+E2A+dur", fit_pred_cols(["e1_logit_clip"] + BIO_E2A_ONLY, lambda: make_logreg(0.2))),
            ]
            e1_map = {}
            per_v_eers = {vn: [] for vn, _ in variants_c}
            per_v_aucs = {vn: [] for vn, _ in variants_c}
            per_v_deg = {vn: 0 for vn, _ in variants_c}
            e1_eers, e1_aucs = [], []

            for tr, va in LeaveOneGroupOut().split(df, y, gvals):
                if (y[va] == 0).sum() < 20 or (y[va] == 1).sum() < 20:
                    continue
                gname = str(gvals[va[0]])
                me1 = eval_metrics(y[va], e1_l[va], is_prob=False)
                e1_map[gname] = me1
                e1_eers.append(me1["EER"])
                e1_aucs.append(me1["AUC"])
                row_d = {
                    "Modele_E1": lbl, group_col.capitalize(): gname,
                    "N": len(va), "Reels": int((y[va] == 0).sum()), "Faux": int((y[va] == 1).sum()),
                    "E1_EER (%)": round(me1["EER"], 2), "E1_AUC (%)": round(me1["AUC"], 2),
                }
                for vn, fn in variants_c:
                    pv = fn(df, tr, va)
                    mv = eval_metrics(y[va], pv)
                    per_v_eers[vn].append(mv["EER"])
                    per_v_aucs[vn].append(mv["AUC"])
                    if mv["EER"] > me1["EER"]:
                        per_v_deg[vn] += 1
                    short = vn.replace(" ", "_").replace("+", "_").replace("(", "").replace(")", "")
                    row_d[f"{short}_EER"] = round(mv["EER"], 2)
                    row_d[f"{short}_Delta"] = round(mv["EER"] - me1["EER"], 2)
                detail_list.append(row_d)

            n_g = len(e1_eers)
            resume_list.append({
                "Modele_E1": lbl, "Methode": "E1 seul (zero-shot)",
                "Nb_groupes": n_g,
                "EER_moy (%)": round(float(np.mean(e1_eers)), 2),
                "AUC_moy (%)": round(float(np.mean(e1_aucs)), 2),
                "Delta_moy (pts)": 0.0,
                "Groupes_degrades": f"0/{n_g}",
            })
            for vn, _ in variants_c:
                me = float(np.mean(per_v_eers[vn]))
                ma = float(np.mean(per_v_aucs[vn]))
                resume_list.append({
                    "Modele_E1": lbl, "Methode": vn,
                    "Nb_groupes": n_g,
                    "EER_moy (%)": round(me, 2),
                    "AUC_moy (%)": round(ma, 2),
                    "Delta_moy (pts)": round(me - float(np.mean(e1_eers)), 2),
                    "Groupes_degrades": f"{per_v_deg[vn]}/{n_g}",
                })

        eval_logo("language", lolo_detail, lolo_resume)
        eval_logo("platform", lopo_detail, lopo_resume)

        # English -> 10+ unseen non-English languages
        tr_en = np.flatnonzero(df["language"].values == "english")
        va_other = np.flatnonzero(df["language"].values != "english")
        en_other_rows.append(make_row(lbl, "E1 seul (zero-shot)", "EN -> non-EN (16k)", y[va_other], e1_l[va_other], draws_non_en, None, is_prob=False))
        for vn, fn in [
            ("GBDT E1+E2A+E3+dur", fit_pred_cols(["e1_prob"] + BIO_NO_E2B, make_gbdt)),
            ("GBDT E1+E2A+dur (sans Whisper)", fit_pred_cols(["e1_prob"] + BIO_E2A_ONLY, make_gbdt)),
            ("GBDT Monotone E1+E2A+dur", fit_pred_mono(["e1_logit_clip"] + BIO_E2A_ONLY)),
            ("LogReg E1_logit+E2A+dur", fit_pred_cols(["e1_logit_clip"] + BIO_E2A_ONLY, lambda: make_logreg(0.2))),
        ]:
            pv = fn(df, tr_en, va_other)
            en_other_rows.append(make_row(lbl, vn, "EN -> non-EN (16k)", y[va_other], pv, draws_non_en, e1_l[va_other]))

    pd.DataFrame(lolo_detail).to_csv(out_dir / "expC_lolo_detail.csv", index=False)
    pd.DataFrame(lolo_resume).to_csv(out_dir / "expC_lolo_resume.csv", index=False)
    pd.DataFrame(lopo_detail).to_csv(out_dir / "expC_lopo_detail.csv", index=False)
    pd.DataFrame(lopo_resume).to_csv(out_dir / "expC_lopo_resume.csv", index=False)
    pd.DataFrame(en_other_rows).to_csv(out_dir / "expC_en_vers_autres_langues.csv", index=False)

    print("Summary LOLO (avg EER across 11 languages):")
    for r in lolo_resume:
        print(f"  {r['Modele_E1']:28s} | {r['Methode']:32s}: EER={r['EER_moy (%)']:5.2f}% (Delta={r['Delta_moy (pts)']:+.2f}, deg={r['Groupes_degrades']})")

    print("\nSummary EN -> non-EN (16,000 clips):")
    for r in en_other_rows:
        print(f"  {r['Modele_E1']:28s} | {r['Methode']:32s}: EER={r['EER_IC']} | Delta={r['Delta_IC']}")

    # Strict Zero-Shot Inter-Corpus: ITW (1,500) -> ML-ITW (24,529 / Finale 7,479 / >6s 4,601)
    itw_path = csv_dir / "itw_external_1500_with_f5eleven.csv"
    if not itw_path.exists():
        itw_path = csv_dir / "itw_external_1500.csv"
    df_itw = pd.read_csv(itw_path)
    y_itw = df_itw["label"].values
    zs_rows = []

    for key, col_pref in [("david", "e1_david"), ("alex", "e1_alex"), ("f5eleven", "e1_f5eleven")]:
        if f"{col_pref}_logit" not in df_itw.columns or key not in models:
            continue
        lbl, df_ml = models[key]
        y_ml = df_ml["label"].values
        e1_itw_l = np.clip(df_itw[f"{col_pref}_logit"].values, -12.0, 12.0)
        e1_itw_p = df_itw[f"{col_pref}_prob"].values
        e1_ml_l = df_ml["e1_logit_clip"].values
        e1_ml_p = df_ml["e1_prob"].values
        itw_eer = compute_eer_sklearn(y_itw, e1_itw_l)

        def _add_zs(mname: str, preds: np.ndarray, is_prob: bool = True, ref_s: np.ndarray | None = None) -> None:
            for pname, pmask, pdr in [
                ("Complet 24k", np.ones(len(y_ml), bool), draws_all),
                ("Finale 7.5k", mask_fin, draws_fin),
                ("Long >6s (4.6k)", mask_long, draws_long),
            ]:
                r = make_row(lbl, mname, f"ITW->{pname}", y_ml[pmask], preds[pmask], pdr,
                             None if ref_s is None else ref_s[pmask], is_prob=is_prob)
                r["ITW_Train_E1_EER (%)"] = round(itw_eer, 2)
                zs_rows.append(r)

        _add_zs("E1 seul (zero-shot)", e1_ml_l, is_prob=False, ref_s=None)

        # LogReg contraint (13 vars: e1_logit + E2A + E3 + dur)
        X_tr = np.column_stack([e1_itw_l, df_itw[BIO_NO_E2B].values])
        X_te = np.column_stack([e1_ml_l, df_ml[BIO_NO_E2B].values])
        m = make_logreg(0.2).fit(X_tr, y_itw)
        _add_zs("LogReg E1+E2A+E3+dur", m.predict_proba(X_te)[:, 1], ref_s=e1_ml_l)

        # LogReg contraint (E1 + E2A + dur only)
        X_tr = np.column_stack([e1_itw_l, df_itw[BIO_E2A_ONLY].values])
        X_te = np.column_stack([e1_ml_l, df_ml[BIO_E2A_ONLY].values])
        m = make_logreg(0.2).fit(X_tr, y_itw)
        _add_zs("LogReg E1+E2A+dur (sans Whisper)", m.predict_proba(X_te)[:, 1], ref_s=e1_ml_l)

        # LogReg + unsupervised z-score E2A/E3
        sc_tr = StandardScaler().fit_transform(df_itw[BIO_NO_E2B].values)
        sc_te = StandardScaler().fit_transform(df_ml[BIO_NO_E2B].values)
        m = LogisticRegression(C=0.2, class_weight="balanced", max_iter=1500, random_state=42)
        m.fit(np.column_stack([e1_itw_l, sc_tr]), y_itw)
        _add_zs("LogReg + Z-score E2A/E3", m.predict_proba(np.column_stack([e1_ml_l, sc_te]))[:, 1], ref_s=e1_ml_l)

        # LogReg + unsupervised z-score E2A only
        sc_tr2 = StandardScaler().fit_transform(df_itw[BIO_E2A_ONLY].values)
        sc_te2 = StandardScaler().fit_transform(df_ml[BIO_E2A_ONLY].values)
        m = LogisticRegression(C=0.2, class_weight="balanced", max_iter=1500, random_state=42)
        m.fit(np.column_stack([e1_itw_l, sc_tr2]), y_itw)
        _add_zs("LogReg + Z-score E2A seul", m.predict_proba(np.column_stack([e1_ml_l, sc_te2]))[:, 1], ref_s=e1_ml_l)

        # GBDT sans E2B
        m = make_gbdt(max_depth=3, max_iter=80, lr=0.05, min_leaf=30)
        m.fit(np.column_stack([e1_itw_p, df_itw[BIO_NO_E2B].values]), y_itw)
        _add_zs("GBDT E1+E2A+E3+dur", m.predict_proba(np.column_stack([e1_ml_p, df_ml[BIO_NO_E2B].values]))[:, 1], ref_s=e1_ml_l)

        # GBDT E1 + E2A only
        m = make_gbdt(max_depth=3, max_iter=80, lr=0.05, min_leaf=30)
        m.fit(np.column_stack([e1_itw_p, df_itw[BIO_E2A_ONLY].values]), y_itw)
        _add_zs("GBDT E1+E2A+dur (sans Whisper)", m.predict_proba(np.column_stack([e1_ml_p, df_ml[BIO_E2A_ONLY].values]))[:, 1], ref_s=e1_ml_l)

    # Multi-E1 f5eleven + david calibré uniquement sur ITW (1 500)
    if "e1_f5eleven_logit" in df_itw.columns and "e1_david_logit" in df_itw.columns:
        X_tr_m = np.column_stack([
            np.clip(df_itw["e1_f5eleven_logit"].values, -12, 12),
            np.clip(df_itw["e1_david_logit"].values, -12, 12),
        ])
        X_te_m = np.column_stack([
            models["f5eleven"][1]["e1_logit_clip"].values,
            models["david"][1]["e1_logit_clip"].values,
        ])
        m_me1 = make_logreg(0.5).fit(X_tr_m, y_itw)
        p_me1 = m_me1.predict_proba(X_te_m)[:, 1]
        ref_f5e = models["f5eleven"][1]["e1_logit_clip"].values
        for pname, pmask, pdr in [
            ("Complet 24k", np.ones(len(y_all), bool), draws_all),
            ("Finale 7.5k", mask_fin, draws_fin),
            ("Long >6s (4.6k)", mask_long, draws_long),
        ]:
            r = make_row("Multi-E1 (f5eleven+David)", "LogReg logits calibré sur ITW", f"ITW->{pname}",
                         y_all[pmask], p_me1[pmask], pdr, ref_f5e[pmask])
            r["ITW_Train_E1_EER (%)"] = round(compute_eer_sklearn(y_itw, m_me1.predict_proba(X_tr_m)[:, 1]), 2)
            zs_rows.append(r)

        # Multi-E1 + z-scored E2A/E3 calibrated on ITW
        sc_tr = StandardScaler().fit_transform(df_itw[BIO_NO_E2B].values)
        sc_te = StandardScaler().fit_transform(models["f5eleven"][1][BIO_NO_E2B].values)
        m_me1b = make_logreg(0.2).fit(np.column_stack([X_tr_m, sc_tr]), y_itw)
        p_me1b = m_me1b.predict_proba(np.column_stack([X_te_m, sc_te]))[:, 1]
        for pname, pmask, pdr in [
            ("Complet 24k", np.ones(len(y_all), bool), draws_all),
            ("Finale 7.5k", mask_fin, draws_fin),
            ("Long >6s (4.6k)", mask_long, draws_long),
        ]:
            r = make_row("Multi-E1 (f5eleven+David)", "LogReg logits + Z-score E2A/E3 (ITW)", f"ITW->{pname}",
                         y_all[pmask], p_me1b[pmask], pdr, ref_f5e[pmask])
            r["ITW_Train_E1_EER (%)"] = round(compute_eer_sklearn(y_itw, m_me1b.predict_proba(np.column_stack([X_tr_m, sc_tr]))[:, 1]), 2)
            zs_rows.append(r)

    pd.DataFrame(zs_rows).to_csv(out_dir / "expC_zeroshot_itw_to_mlitw.csv", index=False)
    print("\nSummary Zero-Shot ITW -> ML-ITW Complet 24k:")
    for r in zs_rows:
        if r["Protocole"] == "ITW->Complet 24k":
            print(f"  {r['Modele_E1']:28s} | {r['Methode']:38s}: EER={r['EER_IC']} | Delta={r['Delta_IC']}")

    # =========================================================================
    # EXPERIMENT D — Bridge with Track 1: Few-shot Layer-8 probes vs Meta
    # =========================================================================
    l8_path = Path(args.cache_dir) / "f5eleven_s1235_l8.npz"
    if l8_path.exists():
        print("\n================ EXPERIMENT D ================")
        l8_all = np.load(l8_path)["l8"].astype(np.float32)
        assert l8_all.shape == (24529, 1024)

        df_d = models["f5eleven"][1].iloc[idx_diag].copy().reset_index(drop=True)
        l8_d = l8_all[idx_diag]
        y_d = df_d["label"].values
        spk_d = df_d["speaker_norm"].values
        e1_d_l = df_d["e1_logit_clip"].values
        l8_f = l8_all[idx_fin]
        y_f = y_all[idx_fin]
        df_f = models["f5eleven"][1].iloc[idx_fin].copy().reset_index(drop=True)
        e1_f_l = df_f["e1_logit_clip"].values

        # 5 external speaker-disjoint folds matching analysis/probes.py (seed 7030)
        folds_d = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(df_d, y_d, spk_d))

        # Full ("tous") Layer-8 probe OOF + Multimodal fusion (nested or OOF probe logit)
        probe_oof_logit = np.zeros(len(df_d), dtype=np.float64)
        for tr, va in folds_d:
            pr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))
            pr.fit(l8_d[tr], y_d[tr])
            probe_oof_logit[va] = pr.decision_function(l8_d[va])
        # Note: in sklearn LogisticRegression classes_ is [0, 1] -> positive = spoof (label 1)
        df_d["probe_l8_logit"] = probe_oof_logit
        df_d["probe_l8_prob"] = 1.0 / (1.0 + np.exp(-np.clip(probe_oof_logit, -30, 30)))

        # Fit probe on full diagnostic -> transform final (for honest final evaluation!)
        pr_full = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))
        pr_full.fit(l8_d, y_d)
        df_f["probe_l8_logit"] = pr_full.decision_function(l8_f)
        df_f["probe_l8_prob"] = 1.0 / (1.0 + np.exp(-np.clip(df_f["probe_l8_logit"].values, -30, 30)))

        # Honest nested multimodal stacking on diagnostic: inside each fold, compute inner OOF probe logit
        # to train meta combiner without leakage!
        meta_probe_e2a_e3 = np.zeros(len(df_d), dtype=np.float64)
        meta_probe_e2a = np.zeros(len(df_d), dtype=np.float64)
        meta_probe_lr = np.zeros(len(df_d), dtype=np.float64)
        meta_light_gbdt = np.zeros(len(df_d), dtype=np.float64)
        meta_light_lr = np.zeros(len(df_d), dtype=np.float64)

        for tr, va in folds_d:
            # Inner 4-fold OOF for probe logit so meta never sees in-sample probe score
            inner_oof = np.zeros(len(tr), dtype=np.float64)
            inner_gkf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
            for itr, iva in inner_gkf.split(l8_d[tr], y_d[tr], spk_d[tr]):
                ipr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))
                ipr.fit(l8_d[tr[itr]], y_d[tr[itr]])
                inner_oof[iva] = ipr.decision_function(l8_d[tr[iva]])
            va_pr_l = probe_oof_logit[va]

            X_tr_all = np.column_stack([inner_oof, df_d[BIO_NO_E2B].values[tr]])
            X_va_all = np.column_stack([va_pr_l, df_d[BIO_NO_E2B].values[va]])
            meta_probe_e2a_e3[va] = make_gbdt().fit(X_tr_all, y_d[tr]).predict_proba(X_va_all)[:, 1]
            meta_probe_lr[va] = make_logreg(0.2).fit(X_tr_all, y_d[tr]).predict_proba(X_va_all)[:, 1]

            X_tr_e2a = np.column_stack([inner_oof, df_d[BIO_E2A_ONLY].values[tr]])
            X_va_e2a = np.column_stack([va_pr_l, df_d[BIO_E2A_ONLY].values[va]])
            meta_probe_e2a[va] = make_gbdt().fit(X_tr_e2a, y_d[tr]).predict_proba(X_va_e2a)[:, 1]

            X_tr_lt = df_d[["e1_prob"] + BIO_NO_E2B].values[tr]
            X_va_lt = df_d[["e1_prob"] + BIO_NO_E2B].values[va]
            meta_light_gbdt[va] = make_gbdt().fit(X_tr_lt, y_d[tr]).predict_proba(X_va_lt)[:, 1]
            X_tr_ll = df_d[["e1_logit_clip"] + BIO_NO_E2B].values[tr]
            X_va_ll = df_d[["e1_logit_clip"] + BIO_NO_E2B].values[va]
            meta_light_lr[va] = make_logreg(0.2).fit(X_tr_ll, y_d[tr]).predict_proba(X_va_ll)[:, 1]

        # Also evaluate honest Diagnostic -> Final multimodal fusion (using 5-fold OOF probe logit on diag to train combiner!)
        X_diag_pr = np.column_stack([probe_oof_logit, df_d[BIO_NO_E2B].values])
        X_fin_pr = np.column_stack([df_f["probe_l8_logit"].values, df_f[BIO_NO_E2B].values])
        fin_pr_gbdt = make_gbdt().fit(X_diag_pr, y_d).predict_proba(X_fin_pr)[:, 1]
        fin_pr_lr = make_logreg(0.2).fit(X_diag_pr, y_d).predict_proba(X_fin_pr)[:, 1]
        fin_pr_e2a = make_gbdt().fit(
            np.column_stack([probe_oof_logit, df_d[BIO_E2A_ONLY].values]), y_d
        ).predict_proba(np.column_stack([df_f["probe_l8_logit"].values, df_f[BIO_E2A_ONLY].values]))[:, 1]
        fin_lt_gbdt = make_gbdt().fit(df_d[["e1_prob"] + BIO_NO_E2B].values, y_d).predict_proba(
            df_f[["e1_prob"] + BIO_NO_E2B].values
        )[:, 1]

        # Ceiling summary table (Diagnostic OOF, Diagnostic >6s, Final, Final >6s)
        ceil_rows = []
        d_long_m = df_d["duration_s"].values > 6.0
        f_long_m = df_f["duration_s"].values > 6.0
        dr_d_long = build_bootstrap_indices(spk_d[d_long_m], y_d[d_long_m], args.n_boot, SEED)
        dr_f_long = build_bootstrap_indices(df_f["speaker_norm"].values[f_long_m], y_f[f_long_m], args.n_boot, SEED)

        for name, s, is_p, ref_s in [
            ("f5eleven tête gelée (0 locuteur)", e1_d_l, False, None),
            ("Méta léger GBDT (e1 + E2A + E3 + dur)", meta_light_gbdt, True, e1_d_l),
            ("Méta léger LogReg (e1 + E2A + E3 + dur)", meta_light_lr, True, e1_d_l),
            ("Sonde linéaire Couche 8 (f5eleven, 1024-d)", probe_oof_logit, False, e1_d_l),
            ("Sonde C8 + E2A pauses (GBDT, nested OOF)", meta_probe_e2a, True, probe_oof_logit),
            ("Sonde C8 + E2A + E3 (GBDT, nested OOF)", meta_probe_e2a_e3, True, probe_oof_logit),
            ("Sonde C8 + E2A + E3 (LogReg, nested OOF)", meta_probe_lr, True, probe_oof_logit),
        ]:
            ceil_rows.append(make_row("f5eleven_s1235", name, "Diagnostic (17k, 5-plis)", y_d, s, draws_diag, ref_s, is_prob=is_p))
            ceil_rows.append(make_row("f5eleven_s1235", name, "Diagnostic >6s (3.1k)", y_d[d_long_m], s[d_long_m], dr_d_long,
                                      None if ref_s is None else ref_s[d_long_m], is_prob=is_p))

        for name, s, is_p, ref_s in [
            ("f5eleven tête gelée (0 locuteur)", e1_f_l, False, None),
            ("Méta léger GBDT (e1 + E2A + E3 + dur)", fin_lt_gbdt, True, e1_f_l),
            ("Sonde linéaire Couche 8 (f5eleven, 1024-d)", df_f["probe_l8_logit"].values, False, e1_f_l),
            ("Sonde C8 + E2A pauses (GBDT)", fin_pr_e2a, True, df_f["probe_l8_logit"].values),
            ("Sonde C8 + E2A + E3 (GBDT)", fin_pr_gbdt, True, df_f["probe_l8_logit"].values),
            ("Sonde C8 + E2A + E3 (LogReg)", fin_pr_lr, True, df_f["probe_l8_logit"].values),
        ]:
            ceil_rows.append(make_row("f5eleven_s1235", name, "Finale (7.5k, inédits)", y_f, s, draws_fin, ref_s, is_prob=is_p))
            ceil_rows.append(make_row("f5eleven_s1235", name, "Finale >6s (1.5k)", y_f[f_long_m], s[f_long_m], dr_f_long,
                                      None if ref_s is None else ref_s[f_long_m], is_prob=is_p))

        pd.DataFrame(ceil_rows).to_csv(out_dir / "expD_plafond_multimodal.csv", index=False)
        print("Summary Multimodal Ceiling (Diagnostic & Finale):")
        for r in ceil_rows:
            if r["Protocole"] in ("Diagnostic (17k, 5-plis)", "Finale (7.5k, inédits)"):
                print(f"  {r['Protocole']:24s} | {r['Methode']:42s}: EER={r['EER_IC']} | Delta={r['Delta_IC']}")

        # Few-shot curve (k = 2, 4, 8, 16, 32, tous locuteurs/classe, 10 draws per k)
        # Note: matches etape20/22 setup on diagnostic 5 folds (seed 7030)
        print("\nRunning Few-Shot curve (k = 2, 4, 8, 16, 32, tous; 10 draws/k)...")
        rng_fs = np.random.default_rng(SEED)
        k_list = [2, 4, 8, 16, 32]
        fs_rows = []
        frozen_eer = compute_eer_sklearn(y_d, e1_d_l)

        # Precompute per-fold speakers with real / fake clips
        fold_spks = []
        for tr, va in folds_d:
            tr_spks_0 = np.unique(spk_d[tr][y_d[tr] == 0])
            tr_spks_1 = np.unique(spk_d[tr][y_d[tr] == 1])
            fold_spks.append((tr, va, tr_spks_0, tr_spks_1))

        X_lt_lr_all = df_d[["e1_logit_clip"] + BIO_NO_E2B].values
        X_lt_gb_all = df_d[["e1_prob"] + BIO_NO_E2B].values

        for k in k_list:
            eers_pr, eers_mlr, eers_mgb, eers_fuse = [], [], [], []
            n_real_list, n_fake_list = [], []
            for draw_i in range(10):
                oof_pr = np.zeros(len(df_d))
                oof_mlr = np.zeros(len(df_d))
                oof_mgb = np.zeros(len(df_d))
                oof_fuse = np.zeros(len(df_d))
                nr_tot, nf_tot = 0, 0
                for tr, va, s0, s1 in fold_spks:
                    pick0 = rng_fs.choice(s0, size=min(k, len(s0)), replace=False)
                    pick1 = rng_fs.choice(s1, size=min(k, len(s1)), replace=False)
                    sel_mask = (np.isin(spk_d[tr], pick0) & (y_d[tr] == 0)) | (np.isin(spk_d[tr], pick1) & (y_d[tr] == 1))
                    sub = tr[sel_mask]
                    nr_tot += int((y_d[sub] == 0).sum())
                    nf_tot += int((y_d[sub] == 1).sum())

                    # Linear probe on Layer 8
                    pr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000))
                    pr.fit(l8_d[sub], y_d[sub])
                    oof_pr[va] = pr.decision_function(l8_d[va])

                    # Light meta LogReg (e1 + E2A + E3 + dur)
                    mlr = make_logreg(0.2)
                    mlr.fit(X_lt_lr_all[sub], y_d[sub])
                    oof_mlr[va] = mlr.decision_function(X_lt_lr_all[va])

                    # Light meta GBDT (e1 + E2A + E3 + dur) — use min_samples_leaf scaled for small k
                    mgb = make_gbdt(max_depth=3, max_iter=60, lr=0.06, min_leaf=max(5, min(25, len(sub) // 10)))
                    mgb.fit(X_lt_gb_all[sub], y_d[sub])
                    oof_mgb[va] = mgb.predict_proba(X_lt_gb_all[va])[:, 1]

                    # Fusion simple normalisée uniquement sur les statistiques du pli d'entraînement
                    pr_sub = pr.decision_function(l8_d[sub])
                    mlr_sub = mlr.decision_function(X_lt_lr_all[sub])
                    zp = (oof_pr[va] - pr_sub.mean()) / (pr_sub.std() + 1e-8)
                    zm = (oof_mlr[va] - mlr_sub.mean()) / (mlr_sub.std() + 1e-8)
                    oof_fuse[va] = 0.6 * zp + 0.4 * zm

                eers_pr.append(fast_eer(y_d, oof_pr))
                eers_mlr.append(fast_eer(y_d, oof_mlr))
                eers_mgb.append(fast_eer(y_d, oof_mgb))
                eers_fuse.append(fast_eer(y_d, oof_fuse))
                n_real_list.append(nr_tot / 5.0)
                n_fake_list.append(nf_tot / 5.0)

            for mlabel, arr in [
                ("Sonde linéaire C8 (1024-d)", eers_pr),
                ("Méta léger LogReg (13 vars)", eers_mlr),
                ("Méta léger GBDT (13 vars)", eers_mgb),
                ("Fusion Sonde C8 + Méta LogReg", eers_fuse),
            ]:
                fs_rows.append({
                    "k": str(k),
                    "Methode": mlabel,
                    "EER_mediane (%)": round(float(np.median(arr)), 2),
                    "EER_min (%)": round(float(np.min(arr)), 2),
                    "EER_max (%)": round(float(np.max(arr)), 2),
                    "Part_sous_gele (%)": round(100.0 * float(np.mean(np.array(arr) < frozen_eer)), 1),
                    "Vrais_moy": round(float(np.mean(n_real_list)), 0),
                    "Faux_moy": round(float(np.mean(n_fake_list)), 0),
                    "EER_tete_gelee (%)": round(frozen_eer, 2),
                })

        # Add "tous" row
        nr_all = float(np.mean([(y_d[tr] == 0).sum() for tr, _ in folds_d]))
        nf_all = float(np.mean([(y_d[tr] == 1).sum() for tr, _ in folds_d]))
        for mlabel, s_oof in [
            ("Sonde linéaire C8 (1024-d)", probe_oof_logit),
            ("Méta léger LogReg (13 vars)", meta_light_lr),
            ("Méta léger GBDT (13 vars)", meta_light_gbdt),
            ("Fusion Sonde C8 + Méta (nested)", meta_probe_e2a_e3),
        ]:
            ev = compute_eer_sklearn(y_d, s_oof)
            fs_rows.append({
                "k": "tous",
                "Methode": mlabel,
                "EER_mediane (%)": round(ev, 2),
                "EER_min (%)": round(ev, 2),
                "EER_max (%)": round(ev, 2),
                "Part_sous_gele (%)": 100.0 if ev < frozen_eer else 0.0,
                "Vrais_moy": round(nr_all, 0),
                "Faux_moy": round(nf_all, 0),
                "EER_tete_gelee (%)": round(frozen_eer, 2),
            })

        pd.DataFrame(fs_rows).to_csv(out_dir / "expD_fewshot_sondes_vs_meta.csv", index=False)
        print("Few-shot summary (median EER %):")
        for r in fs_rows:
            print(f"  k={r['k']:4s} | {r['Methode']:32s}: {r['EER_mediane (%)']:5.2f}% [{r['EER_min (%)']:.2f}–{r['EER_max (%)']:.2f}]")

    print(f"\nAll experiment tables written to {out_dir}")


if __name__ == "__main__":
    main()
