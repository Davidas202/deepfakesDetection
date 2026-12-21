"""Génère les 4 figures PNG (300 DPI) de la section méta-classifieur.

Sorties dans `4_meta_classifieur/figures/` :
  1. fig_meta_synthese_article.png     : figure à 2 panneaux pour l'article
  2. fig_duree_et_sliding_f5eleven.png : effet de la durée et fenêtres glissantes (> 6 s)
  3. fig_fewshot_sondes_vs_meta.png    : courbe few-shot (sonde couche 8 vs méta léger)
  4. fig_fuite_locuteur.png            : CV aléatoire vs GroupKFold par locuteur
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "legend.fontsize": 7.6,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

# Coherent colorblind-friendly palette
C_E1 = "#C0392B"        # red (E1 zero-shot 4s)
C_SLIDE = "#E67E22"     # orange (E1 sliding >6s)
C_META = "#1F618D"      # deep blue (GBDT meta E1+E2A+E3)
C_META_E2A = "#1E8449"  # green (GBDT E1+E2A no Whisper)
C_LEAK = "#F39C12"      # amber (random CV leakage)
C_GRAY = "#7F8C8D"      # muted gray
C_PROBE = "#6C3483"     # purple (Layer-8 linear probe)


def short_model_name(lbl: str) -> str:
    if "Tak" in lbl:
        return "Tak LA\n(Départ)"
    if "David" in lbl:
        return "David\n(sc_aug)"
    if "Alex" in lbl:
        return "Alex\n(C8 lin.)"
    if "f5eleven" in lbl:
        return "f5eleven\n(F5+11L)"
    if "f5_s1235" in lbl:
        return "f5\n(+F5)"
    if "temoin" in lbl:
        return "temoin\n(C2 MLP)"
    return lbl


def short_model_name_en(lbl: str) -> str:
    if "Tak" in lbl:
        return "Tak LA\n(Baseline)"
    if "David" in lbl:
        return "AASIST\n(sc_aug)"
    if "Alex" in lbl:
        return "Layer-8\n(Linear)"
    if "f5eleven" in lbl:
        return "Layer-8 MLP\n(f5eleven)"
    if "f5_s1235" in lbl:
        return "f5\n(+F5)"
    if "temoin" in lbl:
        return "temoin\n(C2 MLP)"
    return lbl


def fig_synthese_article(res_dir: Path, out_path: Path) -> None:
    """Compact 2-panel English figure for the 2-column ICASSP paper."""
    expA = pd.read_csv(res_dir / "expA_progression_et_architectures.csv")
    expB_sl = pd.read_csv(res_dir / "expB_sliding_long6s.csv")
    expC_lolo = pd.read_csv(res_dir / "expC_lolo_resume.csv")
    expC_zs = pd.read_csv(res_dir / "expC_zeroshot_itw_to_mlitw.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 2.9), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.02]})

    # --- Panel A: E1 strength progression (Full 24k) ---
    order_keys = ["Baseline (Tak LA)", "E1_David (sc_aug)", "E1_Alex (coupe8_C2)", "f5eleven_s1235 (+F5+11Labs)"]
    present = [k for k in order_keys if k in expA["Modele_E1"].values]
    x = np.arange(len(present))
    w = 0.27

    e1_vals, meta13_vals, meta15_vals = [], [], []
    for k in present:
        r_e1 = expA[(expA["Modele_E1"] == k) & (expA["Methode"] == "E1 seul (zero-shot)")].iloc[0]
        r_m13 = expA[(expA["Modele_E1"] == k) & (expA["Methode"] == "GBDT sans E2B (13 vars)")].iloc[0]
        r_m15 = expA[(expA["Modele_E1"] == k) & (expA["Methode"].str.contains("GBDT complet"))].iloc[0]
        e1_vals.append(r_e1["EER (%)"])
        meta13_vals.append(r_m13["EER (%)"])
        meta15_vals.append(r_m15["EER (%)"])

    b1 = ax1.bar(x - w, e1_vals, width=w, color=C_E1, label="E1 alone (0-shot, 24k)")
    b2 = ax1.bar(x, meta13_vals, width=w, color=C_META, label="Meta GBDT 13f (spk.-disjoint)")
    b3 = ax1.bar(x + w, meta15_vals, width=w, color=C_META_E2A, label="Meta GBDT 15f (+E2B)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if np.isfinite(h):
                ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.7, f"{h:.1f}",
                         ha="center", va="bottom", fontsize=5.6, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([short_model_name_en(k) for k in present], fontsize=7.4)
    ax1.set_ylabel("EER (%) ↓ (lower is better)")
    ax1.set_ylim(0, max(e1_vals) + 10)
    ax1.set_title("A. Meta-classifier gain vs. E1 strength (24k)", pad=6)
    ax1.grid(axis="y")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.3)

    # --- Panel B: Out-of-domain generalization (Layer-8 Linear vs f5eleven) ---
    models_b = [m for m in ["E1_Alex (coupe8_C2)", "f5eleven_s1235 (+F5+11Labs)"] if m in expC_lolo["Modele_E1"].values]
    cats = ["E1 alone\n(24k)", "GroupKFold\n(13f, 24k)", "LOLO avg.\n(+Whisper)", "LOLO avg.\n(E2A only)", "ITW→ML\n(0-shot)"]
    xb = np.arange(len(cats))
    wb = 0.36
    colors_m = {"E1_Alex (coupe8_C2)": "#5DADE2", "f5eleven_s1235 (+F5+11Labs)": "#1B4F72"}

    for idx_m, mkey in enumerate(models_b):
        v_e1 = expA[(expA["Modele_E1"] == mkey) & (expA["Methode"] == "E1 seul (zero-shot)")].iloc[0]["EER (%)"]
        v_gk = expA[(expA["Modele_E1"] == mkey) & (expA["Methode"] == "GBDT sans E2B (13 vars)")].iloc[0]["EER (%)"]
        sub_l = expC_lolo[expC_lolo["Modele_E1"] == mkey]
        v_lw = sub_l[sub_l["Methode"] == "GBDT E1+E2A+E3+dur"].iloc[0]["EER_moy (%)"]
        v_le = sub_l[sub_l["Methode"] == "GBDT E1+E2A+dur (sans Whisper)"].iloc[0]["EER_moy (%)"]
        sub_z = expC_zs[(expC_zs["Modele_E1"] == mkey) & (expC_zs["Protocole"] == "ITW->Complet 24k")]
        v_zs = sub_z[sub_z["Methode"] == "GBDT E1+E2A+E3+dur"].iloc[0]["EER (%)"]

        vals = [v_e1, v_gk, v_lw, v_le, v_zs]
        offset = -wb / 2 if idx_m == 0 else wb / 2
        mlbl = "Layer-8 (Linear)" if "Alex" in mkey else "Layer-8 MLP (f5eleven)"
        bars = ax2.bar(xb + offset, vals, width=wb, color=colors_m[mkey], label=mlbl)
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=5.9, fontweight="bold")
        ax2.axhline(v_e1, color=colors_m[mkey], linestyle=":", linewidth=0.9, alpha=0.7)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats, fontsize=6.5)
    ax2.set_ylabel("EER (%) ↓")
    ax2.set_ylim(0, 45)
    ax2.set_title("B. Out-of-domain transfer (LOLO & ITW)", pad=6)
    ax2.grid(axis="y")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.1)
    ax2.text(
        4.45, 43.2,
        "LOLO E1 avg. (11 langs):\nLinear 28.7% | f5eleven 20.5%",
        ha="right", va="top", fontsize=5.4, color="#2C3E50",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F4F6F7", edgecolor="#BDC3C7", linewidth=0.5),
    )

    fig.tight_layout(pad=0.9)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_duree_et_sliding(res_dir: Path, out_path: Path) -> None:
    expB_d = pd.read_csv(res_dir / "expB_evolution_duree.csv")
    expB_s = pd.read_csv(res_dir / "expB_sliding_long6s.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8), dpi=300)

    # Panel A: AUC vs clip duration on f5eleven
    sub = expB_d[expB_d["Modele_E1"] == "f5eleven_s1235 (+F5+11Labs)"].copy()
    tranches = ["Très court (< 2.5s)", "Court (2.5 - 4s)", "Moyen (4 - 6s)", "Long (> 6s)"]
    sub["ord"] = sub["Tranche"].map({t: i for i, t in enumerate(tranches)})
    sub = sub.sort_values("ord")
    x = np.arange(len(sub))
    xlabels = [f"{r['Tranche'].split(' (')[0]}\n(N={int(r['N'])})" for _, r in sub.iterrows()]

    ax1.plot(x, sub["GBDT13_AUC (%)"], "-o", color=C_META_E2A, linewidth=2.2, label="GBDT (f5eleven + E2A + E3)")
    ax1.plot(x, sub["E1_AUC (%)"], "-s", color=C_E1, linewidth=2.0, label="f5eleven seul (4 premières s)")
    ax1.plot(x, sub["E3_AUC (%)"], "-^", color=C_SLIDE, linewidth=1.6, label="E3 Whisper + DTW seul")
    ax1.plot(x, sub["E2A_AUC (%)"], "-D", color=C_META, linewidth=1.6, label="E2A Pauses Silero+RMS seul")
    for i, (_, r) in enumerate(sub.iterrows()):
        v_e1 = float(r["E1_AUC (%)"])
        v_gb = float(r["GBDT13_AUC (%)"])
        if v_e1 >= v_gb:
            ax1.text(i, v_e1 + 0.9, f"{v_e1:.1f}", ha="center", fontsize=7.2, color=C_E1, fontweight="bold")
            ax1.text(i, v_gb - 2.4, f"{v_gb:.1f}", ha="center", fontsize=7.2, color=C_META_E2A, fontweight="bold")
        else:
            ax1.text(i, v_gb + 0.9, f"{v_gb:.1f}", ha="center", fontsize=7.2, color=C_META_E2A, fontweight="bold")
            ax1.text(i, v_e1 - 2.4, f"{v_e1:.1f}", ha="center", fontsize=7.2, color=C_E1, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels)
    ax1.set_ylabel("ROC-AUC (%) ↑")
    ax1.set_ylim(54, 96)
    ax1.set_title("A. Effet de la durée sur f5eleven (24 529 extraits)")
    ax1.grid(True)
    ax1.legend(loc="center left", bbox_to_anchor=(0.01, 0.42), frameon=True)

    # Panneau B : contrôle par fenêtres glissantes sur extraits > 6 s (N = 4 601)
    models_b = [m for m in ["E1_David (sc_aug)", "E1_Alex (coupe8_C2)", "f5eleven_s1235 (+F5+11Labs)"] if m in expB_s["Modele_E1"].values]
    xb = np.arange(len(models_b))
    wb = 0.19
    series = [
        ("1.", "E1 seul (4 s)", C_E1),
        ("2.", "E1 seul (glissant 100 %)", C_SLIDE),
        ("3.", "E1 (4 s) + E2A + E3", C_META),
        ("4.", "E1 (glissant) + E2A + E3", C_META_E2A),
    ]
    for s_idx, (pref, slbl, col) in enumerate(series):
        vals = []
        for m in models_b:
            row = expB_s[(expB_s["Modele_E1"] == m) & (expB_s["Methode"].str.startswith(pref))].iloc[0]
            vals.append(row["EER (%)"])
        bars = ax2.bar(xb + (s_idx - 1.5) * wb, vals, width=wb, color=col, label=slbl)
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=6.8, fontweight="bold")

    ax2.set_xticks(xb)
    ax2.set_xticklabels([short_model_name(m) for m in models_b])
    ax2.set_ylabel("EER (%) ↓ sur extraits > 6 s (N = 4 601)")
    ax2.set_ylim(0, 38)
    ax2.set_title("B. Contrôle fenêtres glissantes (> 6 s, hors-locuteur)")
    ax2.grid(axis="y")
    ax2.legend(loc="upper right", frameon=True, fontsize=7.2)

    fig.tight_layout(pad=1.2)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_fewshot_sondes_vs_meta(res_dir: Path, out_path: Path) -> None:
    fs_path = res_dir / "expD_fewshot_sondes_vs_meta.csv"
    if not fs_path.exists():
        print(f"Skipping few-shot figure ({fs_path} absent)")
        return
    df = pd.read_csv(fs_path)
    ks = ["2", "4", "8", "16", "32", "tous"]
    x_map = {k: i for i, k in enumerate(ks)}
    frozen = float(df["EER_tete_gelee (%)"].iloc[0])

    fig, ax = plt.subplots(figsize=(6.8, 3.9), dpi=300)
    styles = [
        ("Méta léger LogReg (13 vars)", C_SLIDE, "--", "s"),
        ("Méta léger GBDT (13 vars)", C_META, "-", "^"),
        ("Sonde linéaire C8 (1024-d)", C_PROBE, "-", "o"),
        ("Fusion Sonde C8 + Méta LogReg", C_META_E2A, "-", "D"),
        ("Fusion Sonde C8 + Méta (nested)", C_META_E2A, "-", "D"),
    ]
    plotted = set()
    for m_name, col, ls, mk in styles:
        sub = df[df["Methode"] == m_name].copy()
        if m_name == "Fusion Sonde C8 + Méta LogReg":
            sub2 = df[df["Methode"] == "Fusion Sonde C8 + Méta (nested)"]
            sub = pd.concat([sub, sub2], ignore_index=True)
            lbl = "Fusion Sonde C8 + Méta"
        elif m_name == "Fusion Sonde C8 + Méta (nested)":
            continue
        else:
            lbl = m_name
        if lbl in plotted or len(sub) == 0:
            continue
        plotted.add(lbl)
        sub["x"] = sub["k"].astype(str).map(x_map)
        sub = sub.sort_values("x")
        ax.plot(sub["x"], sub["EER_mediane (%)"], linestyle=ls, marker=mk, color=col, linewidth=2.0, label=lbl)
        ax.fill_between(sub["x"], sub["EER_min (%)"], sub["EER_max (%)"], color=col, alpha=0.10)

    ax.axhline(frozen, color=C_E1, linestyle=":", linewidth=1.6, label=f"f5eleven tête gelée (0 locuteur : {frozen:.1f} %)")
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([f"k = {k}" if k != "tous" else "Tous\n(~88 loc.)" for k in ks])
    ax.set_ylabel("EER (%) ↓ sur ML-ITW diagnostic (5 plis hors-locuteur)")
    ax.set_xlabel("Locuteurs étiquetés par classe dans chaque pli d'entraînement")
    ax.set_title("Few-shot sur f5eleven : méta-classifieur léger vs sonde Couche 8")
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_fuite_locuteur(res_dir: Path, out_path: Path) -> None:
    df = pd.read_csv(res_dir / "expA_fuite_locuteur.csv")
    x = np.arange(len(df))
    w = 0.26

    fig, ax = plt.subplots(figsize=(6.8, 3.6), dpi=300)
    b1 = ax.bar(x - w, df["E1_ZeroShot_EER (%)"], width=w, color=C_E1, label="E1 seul (0-shot)")
    b2 = ax.bar(x, df["GBDT_RandomCV_EER (%)"], width=w, color=C_LEAK, label="GBDT CV aléatoire (fuite locuteur)")
    b3 = ax.bar(x + w, df["GBDT_GroupKFold_EER (%)"], width=w, color=C_META_E2A, label="GBDT GroupKFold strict (0 locuteur commun)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}",
                    ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([short_model_name(m) for m in df["Modele_E1"]])
    ax.set_ylabel("EER (%) ↓ sur ML-ITW complet (24 529 extraits)")
    ax.set_ylim(0, max(df["E1_ZeroShot_EER (%)"]) + 8)
    ax.set_title("Impact de la fuite de locuteur (CV aléatoire vs GroupKFold)")
    ax.grid(axis="y")
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    base_dir = Path(__file__).resolve().parents[1]
    parser.add_argument("--res-dir", default=str(base_dir / "resultats"))
    parser.add_argument("--out-dir", default=str(base_dir / "figures"))
    args = parser.parse_args()

    res_dir = Path(args.res_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig_synthese_article(res_dir, out_dir / "fig_meta_synthese_article.png")
    fig_duree_et_sliding(res_dir, out_dir / "fig_duree_et_sliding_f5eleven.png")
    fig_fewshot_sondes_vs_meta(res_dir, out_dir / "fig_fewshot_sondes_vs_meta.png")
    fig_fuite_locuteur(res_dir, out_dir / "fig_fuite_locuteur.png")
    print(f"Generated figures in {out_dir}")


if __name__ == "__main__":
    main()
