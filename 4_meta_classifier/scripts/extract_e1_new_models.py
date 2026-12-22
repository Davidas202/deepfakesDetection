"""Extrait les scores d'un modèle XLS-R couche 8 + comité de 25 MLP en ONNX FP32 :
  - ML-ITW complet (24 529 extraits) et plongements couche 8 (1 024 dims)
  - fenêtres glissantes sur les extraits > 6 s (4 601 extraits)
  - incertitude du comité (écart-type, IQR, entropie)
  - sous-échantillon externe In-the-Wild (1 500 extraits)

Sauvegarde incrémentale par blocs pour reprendre une extraction interrompue.
"""
from __future__ import annotations

import argparse
import io
import re
import sys
import time
import unicodedata
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from remotezip import RemoteZip
from scipy.special import expit, logsumexp
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from xlsr_layer8_model import (  # noqa: E402
    _pad_waveform,
    build_ort_session,
    compute_uncertainty_features,
    export_onnx,
    load_xlsr_layer8_checkpoint,
)


def decode_audio_bytes(raw_b: bytes) -> np.ndarray:
    w, sr = sf.read(io.BytesIO(raw_b))
    if w.ndim > 1:
        w = np.mean(w, axis=1)
    if sr != 16000:
        w = librosa.resample(w, orig_sr=sr, target_sr=16000)
    return np.asarray(w, dtype=np.float32)


def get_raw_bytes(row) -> bytes:
    fobj = row["file"]
    if isinstance(fobj, dict):
        return fobj["bytes"]
    return row["file.bytes"]


def committee_bf_logit_f64(member_logits_bf: np.ndarray) -> np.ndarray:
    """Exact log(mean(p_m)) - log(mean(1 - p_m)) in float64 to avoid float32 cancellation."""
    ml = np.asarray(member_logits_bf, dtype=np.float64)
    log_m = np.log(ml.shape[1])
    # log_sigmoid(x) = -logaddexp(0, -x)
    log_p = -np.logaddexp(0.0, -ml)
    log_1mp = -np.logaddexp(0.0, ml)
    log_bf = logsumexp(log_p, axis=1) - log_m
    log_sp = logsumexp(log_1mp, axis=1) - log_m
    return log_bf - log_sp


def compute_eer_auc(y_spoof: np.ndarray, score_spoof: np.ndarray) -> tuple[float, float]:
    fpr, tpr, _ = roc_curve(y_spoof, score_spoof, pos_label=1)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    eer = float((fpr[idx] + fnr[idx]) / 2.0) * 100.0
    auc = float(roc_auc_score(y_spoof, score_spoof)) * 100.0
    return eer, auc


def sliding_windows(wav: np.ndarray, win: int = 64600, hop: int = 32300) -> list[np.ndarray]:
    if len(wav) <= win:
        return [_pad_waveform(wav, win)]
    starts = list(range(0, max(1, len(wav) - win + 1), hop))
    if starts[-1] + win < len(wav):
        starts.append(len(wav) - win)
    return [wav[s : s + win] for s in starts]


def run_ort_batches(sess, clips: np.ndarray, batch_size: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(clips)
    bf_list, ml_list, l8_list = [], [], []
    for i in range(0, n, batch_size):
        bf, ml, l8 = sess.run(None, {"waveform": clips[i : i + batch_size]})
        bf_list.append(bf)
        ml_list.append(ml)
        l8_list.append(l8)
    return np.concatenate(bf_list, axis=0), np.concatenate(ml_list, axis=0), np.concatenate(l8_list, axis=0)


def normalize_speaker(s: str) -> str:
    return unicodedata.normalize("NFC", str(s))


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract new E1 model scores on ML-ITW 24k, sliding >6s, and ITW 1500.")
    parser.add_argument("--tag", default="f5eleven_s1235")
    parser.add_argument("--short-tag", default="f5eleven")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--onnx-path", default=None)
    repo_root = Path(__file__).resolve().parents[2]
    parser.add_argument("--data-dir", default="work_meta/data")
    parser.add_argument("--ref-csv", default="work_meta/csv/raw_features_mlitw_full_24k_alex_coupe8_c2.csv")
    parser.add_argument("--split-csv", default=str(repo_root / "splits" / "mlitw_speaker_split.csv"))
    parser.add_argument("--itw-prev-csv", default="work_meta/csv/itw_external_1500.csv")
    parser.add_argument("--cache-dir", default="work_meta/cache")
    parser.add_argument("--out-dir", default="work_meta/csv")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--sanity-only", action="store_true", help="Only run and check first 1,000 clips of eval_0.parquet")
    parser.add_argument("--skip-sliding", action="store_true")
    parser.add_argument("--skip-itw", action="store_true")
    parser.add_argument("--budget-seconds", type=int, default=0, help="Graceful stop budget in seconds (0 = unlimited)")
    args = parser.parse_args()
    t_run_start = time.time()

    def budget_exceeded() -> bool:
        return args.budget_seconds > 0 and (time.time() - t_run_start) >= args.budget_seconds

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = Path(args.onnx_path) if args.onnx_path else cache_dir / f"{args.tag}.onnx"

    if not onnx_path.exists():
        print(f"[{args.tag}] Exporting ONNX to {onnx_path}...", flush=True)
        model = load_xlsr_layer8_checkpoint(args.ckpt, device="cpu")
        export_onnx(model, onnx_path, seq_len=64600)
        del model
        print(f"[{args.tag}] ONNX ready ({onnx_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    sess = build_ort_session(onnx_path, intra_threads=args.threads)
    ref_df = pd.read_csv(args.ref_csv)
    print(f"[{args.tag}] Reference CSV loaded: {len(ref_df)} rows | batch_size={args.batch_size}, threads={args.threads}", flush=True)

    # ---------- 1. Sanity check mode ----------
    if args.sanity_only:
        df0 = pd.read_parquet(Path(args.data_dir) / "eval_0.parquet").iloc[:1000]
        wavs, lbls = [], []
        for _, row in df0.iterrows():
            w = decode_audio_bytes(get_raw_bytes(row))
            wavs.append(_pad_waveform(w, 64600))
            lbls.append(1 if "spoof" in str(row["label"]).lower() else 0)
        clips = np.stack(wavs)
        lbls = np.asarray(lbls)
        t0 = time.time()
        bf_ort, ml_ort, _ = run_ort_batches(sess, clips, args.batch_size)
        dt = time.time() - t0
        bf_f64 = committee_bf_logit_f64(ml_ort)
        spoof_l = -bf_f64
        eer, auc = compute_eer_auc(lbls, spoof_l)
        print(
            f"[SANITY 1000] {dt:.1f}s ({1000/dt:.2f} clips/s) | EER={eer:.2f}% | AUC={auc:.2f}% | "
            f"max|bf_f64-bf_ort|={np.max(np.abs(bf_f64-bf_ort)):.4e} | "
            f"mean spoof_logit real={spoof_l[lbls==0].mean():.3f} spoof={spoof_l[lbls==1].mean():.3f}",
            flush=True,
        )
        # Also print split breakdown on these 1000 clips
        sp_df = pd.read_csv(args.split_csv)
        sp_map = {normalize_speaker(r["speaker"]): r["part"] for _, r in sp_df.iterrows()}
        parts = np.array([sp_map[normalize_speaker(s)] for s in df0["speaker"].values])
        for p_name in ["diagnostic", "final"]:
            m = parts == p_name
            if len(np.unique(lbls[m])) == 2:
                ep, ap = compute_eer_auc(lbls[m], spoof_l[m])
                print(f"  part={p_name:10s}: N={int(m.sum()):4d} (real={int((lbls[m]==0).sum())}, spoof={int((lbls[m]==1).sum())}) EER={ep:.2f}% AUC={ap:.2f}%", flush=True)
        return

    # ---------- 2. Full ML-ITW 24,529 extraction (shard-checkpointed) ----------
    shard_offsets = []
    offset = 0
    shard_npzs = []
    max_dur_diff = 0.0
    t_all = time.time()

    for idx_b in range(4):
        pq_path = Path(args.data_dir) / f"eval_{idx_b}.parquet"
        ckpt_npz = cache_dir / f"{args.tag}_b{idx_b}.npz"
        df_b = pd.read_parquet(pq_path)
        n_b = len(df_b)
        shard_offsets.append((offset, n_b))

        # Check metadata alignment with reference CSV slice
        ref_slice = ref_df.iloc[offset : offset + n_b]
        assert (df_b["speaker"].astype(str).values == ref_slice["speaker"].astype(str).values).all(), f"Speaker mismatch shard {idx_b}"
        assert (df_b["language"].astype(str).values == ref_slice["language"].astype(str).values).all(), f"Language mismatch shard {idx_b}"
        assert (df_b["platform"].astype(str).values == ref_slice["platform"].astype(str).values).all(), f"Platform mismatch shard {idx_b}"
        lbl_b = df_b["label"].astype(str).str.lower().str.contains("spoof").astype(int).values
        assert (lbl_b == ref_slice["label"].values).all(), f"Label mismatch shard {idx_b}"

        if ckpt_npz.exists():
            print(f"[Shard {idx_b}/3] Cache hit: {ckpt_npz}", flush=True)
            shard_npzs.append(ckpt_npz)
            offset += n_b
            continue

        print(f"[Shard {idx_b}/3] Decoding & scoring {n_b} clips (offset={offset})...", flush=True)
        t_s = time.time()
        bf_all = np.zeros(n_b, dtype=np.float64)
        bf_ort_all = np.zeros(n_b, dtype=np.float32)
        ml_all = np.zeros((n_b, 25), dtype=np.float32)
        l8_all = np.zeros((n_b, 1024), dtype=np.float16)
        durs_b = np.zeros(n_b, dtype=np.float32)

        sub_chunk = 256
        for s0 in range(0, n_b, sub_chunk):
            s1 = min(n_b, s0 + sub_chunk)
            sub_npz = cache_dir / f"{args.tag}_b{idx_b}_c{s0}.npz"
            if sub_npz.exists():
                sub_d = np.load(sub_npz)
                bf_ort_all[s0:s1] = sub_d["bona_fide_logit_ort"]
                bf_all[s0:s1] = sub_d["bona_fide_logit"]
                ml_all[s0:s1] = sub_d["member_logits"]
                l8_all[s0:s1] = sub_d["l8"]
                durs_b[s0:s1] = sub_d["duration_s"]
                continue

            if budget_exceeded():
                print(f"STATUS=CONTINUE phase=mlitw24k done={offset + s0}/24529 elapsed={time.time()-t_run_start:.1f}s", flush=True)
                return

            wavs = []
            for j in range(s0, s1):
                w = decode_audio_bytes(get_raw_bytes(df_b.iloc[j]))
                durs_b[j] = len(w) / 16000.0
                wavs.append(_pad_waveform(w, 64600))
            clips = np.stack(wavs)
            bf_o, ml_o, l8_o = run_ort_batches(sess, clips, args.batch_size)
            bf_f = committee_bf_logit_f64(ml_o)
            l8_f16 = l8_o.astype(np.float16)

            bf_ort_all[s0:s1] = bf_o
            bf_all[s0:s1] = bf_f
            ml_all[s0:s1] = ml_o
            l8_all[s0:s1] = l8_f16

            sub_tmp = sub_npz.with_suffix(".tmp.npz")
            np.savez(
                sub_tmp,
                bona_fide_logit=bf_f,
                bona_fide_logit_ort=bf_o,
                member_logits=ml_o,
                l8=l8_f16,
                duration_s=durs_b[s0:s1],
            )
            sub_tmp.replace(sub_npz)

            done = s1
            elapsed = time.time() - t_s
            cps = done / max(elapsed, 1e-6)
            if done == 256 or done % 1024 == 0 or done == n_b:
                eer_so_far, auc_so_far = compute_eer_auc(lbl_b[:done], -bf_all[:done])
                print(
                    f"  [Shard {idx_b}/3] {done:4d}/{n_b} ({elapsed:6.1f}s, {cps:.2f} clips/s) | "
                    f"running EER={eer_so_far:.2f}% AUC={auc_so_far:.2f}%",
                    flush=True,
                )

        dur_diff = float(np.max(np.abs(durs_b - ref_slice["duration_s"].values)))
        max_dur_diff = max(max_dur_diff, dur_diff)
        print(f"[Shard {idx_b}/3] Done in {time.time() - t_s:.1f}s | max|dur_diff|={dur_diff:.5f}s", flush=True)

        tmp_npz = ckpt_npz.with_suffix(".tmp.npz")
        np.savez(
            tmp_npz,
            bona_fide_logit=bf_all,
            bona_fide_logit_ort=bf_ort_all,
            member_logits=ml_all,
            l8=l8_all,
            duration_s=durs_b,
        )
        tmp_npz.replace(ckpt_npz)
        # Clean up sub-chunks once merged shard is committed
        for s0 in range(0, n_b, sub_chunk):
            (cache_dir / f"{args.tag}_b{idx_b}_c{s0}.npz").unlink(missing_ok=True)
        shard_npzs.append(ckpt_npz)
        offset += n_b

    # Merge all 4 shards
    bf_full = np.concatenate([np.load(p)["bona_fide_logit"] for p in shard_npzs])
    bf_ort_full = np.concatenate([np.load(p)["bona_fide_logit_ort"] for p in shard_npzs])
    ml_full = np.concatenate([np.load(p)["member_logits"] for p in shard_npzs])
    l8_full = np.concatenate([np.load(p)["l8"] for p in shard_npzs])
    durs_full = np.concatenate([np.load(p)["duration_s"] for p in shard_npzs])
    assert len(bf_full) == 24529

    # Save merged l8 embeddings
    l8_out = cache_dir / f"{args.tag}_l8.npz"
    np.savez(l8_out, l8=l8_full)
    print(f"[{args.tag}] Saved l8 embeddings: {l8_out} ({l8_out.stat().st_size / 1e6:.1f} MB)", flush=True)

    # Polarité spoof-positif (label=1 faux, 0 vrai)
    e1_logit = -bf_full
    e1_prob = expit(np.clip(e1_logit, -50.0, 50.0))
    unc = compute_uncertainty_features(ml_full)

    # Join with reference CSV (keeps E2A, E2B, E3, metadata identical!)
    out_df = ref_df.copy()
    if "e1_asvspoof_prob" in out_df.columns:
        out_df = out_df.drop(columns=["e1_asvspoof_prob"])
    out_df["e1_bona_fide_logit"] = bf_full
    out_df["e1_logit"] = e1_logit
    out_df["e1_prob"] = e1_prob
    for k, v in unc.items():
        out_df[k] = v

    # Attach official diagnostic/final split
    sp_df = pd.read_csv(args.split_csv)
    sp_map = {normalize_speaker(r["speaker"]): r["part"] for _, r in sp_df.iterrows()}
    out_df["split_part"] = [sp_map[normalize_speaker(s)] for s in out_df["speaker"].values]

    full_csv = out_dir / f"raw_features_mlitw_full_24k_{args.tag}.csv"
    out_df.to_csv(full_csv, index=False)
    print(f"[{args.tag}] Saved 24k CSV: {full_csv}", flush=True)

    # Vérification sur docs/MODELES.md
    y_all = out_df["label"].values
    eer_c, auc_c = compute_eer_auc(y_all, e1_logit)
    m_d = out_df["split_part"].values == "diagnostic"
    m_f = out_df["split_part"].values == "final"
    eer_d, auc_d = compute_eer_auc(y_all[m_d], e1_logit[m_d])
    eer_f, auc_f = compute_eer_auc(y_all[m_f], e1_logit[m_f])
    eer_cp, _ = compute_eer_auc(y_all, e1_prob)
    print("\n================ VERIFICATION MODELES.MD ================", flush=True)
    print(f"Model: {args.tag} | max|bf_f64 - bf_ort|={np.max(np.abs(bf_full - bf_ort_full)):.4e} | max|dur_diff|={max_dur_diff:.5f}s", flush=True)
    print(f"  Complet   (N={len(y_all):5d}): EER(logit)={eer_c:.2f}% | EER(prob)={eer_cp:.2f}% | AUC={auc_c:.2f}%", flush=True)
    print(f"  Diagnostic(N={int(m_d.sum()):5d}): EER={eer_d:.2f}% | AUC={auc_d:.2f}%", flush=True)
    print(f"  Finale    (N={int(m_f.sum()):5d}): EER={eer_f:.2f}% | AUC={auc_f:.2f}%", flush=True)
    print("  (Reference docs/MODELES.md for f5eleven_s1235: Complet 18.9% / Finale 21.4% / Diagnostic 16.7%)", flush=True)
    print("===================================================\n", flush=True)

    # ---------- 3. Sliding windows on all clips > 6s (N=4,601) ----------
    if not args.skip_sliding:
        sl_csv = out_dir / f"sliding_long6s_{args.tag}.csv"
        if sl_csv.exists():
            print(f"[{args.tag}] Sliding CSV already exists: {sl_csv}", flush=True)
        else:
            is_long = out_df["duration_s"].values > 6.0
            long_idx = np.where(is_long)[0]
            print(f"[{args.tag}] Sliding windows on {len(long_idx)} clips > 6s (reusing window 0 from 24k pass)...", flush=True)
            t_sl = time.time()

            sl_rows = []
            # Process shard by shard with 256-window incremental checkpointing
            for idx_b, (off, n_b) in enumerate(shard_offsets):
                sel = long_idx[(long_idx >= off) & (long_idx < off + n_b)]
                if len(sel) == 0:
                    continue
                sl_shard_npz = cache_dir / f"{args.tag}_sl_b{idx_b}.npz"
                df_b = pd.read_parquet(Path(args.data_dir) / f"eval_{idx_b}.parquet")
                win_bank = []
                meta_slice = []
                for g_i in sel:
                    wav = decode_audio_bytes(get_raw_bytes(df_b.iloc[int(g_i - off)]))
                    ws = sliding_windows(wav, win=64600, hop=32300)
                    st = len(win_bank)
                    win_bank.extend(ws[1:])  # reuse window 0!
                    meta_slice.append((int(g_i), float(e1_logit[g_i]), float(unc["e1_comm_std"][g_i]), st, len(win_bank), len(ws)))

                n_ext = len(win_bank)
                if sl_shard_npz.exists():
                    print(f"  [Sliding Shard {idx_b}/3] Cache hit: {sl_shard_npz}", flush=True)
                    sd_sl = np.load(sl_shard_npz)
                    ml_ext = sd_sl["member_logits"]
                else:
                    extra_arr = np.stack(win_bank)
                    ml_ext = np.zeros((n_ext, 25), dtype=np.float32)
                    print(f"  [Sliding Shard {idx_b}/3] {len(sel)} clips, {n_ext} extra windows (skipped {len(sel)} window-0s)", flush=True)
                    sub_w = 256
                    for s0 in range(0, n_ext, sub_w):
                        s1 = min(n_ext, s0 + sub_w)
                        sub_p = cache_dir / f"{args.tag}_sl_b{idx_b}_c{s0}.npz"
                        if sub_p.exists():
                            ml_ext[s0:s1] = np.load(sub_p)["member_logits"]
                            continue
                        if budget_exceeded():
                            print(f"STATUS=CONTINUE phase=sliding shard={idx_b} done={s0}/{n_ext} elapsed={time.time()-t_run_start:.1f}s", flush=True)
                            return
                        _, ml_chunk, _ = run_ort_batches(sess, extra_arr[s0:s1], args.batch_size)
                        ml_ext[s0:s1] = ml_chunk
                        tmp_p = sub_p.with_suffix(".tmp.npz")
                        np.savez(tmp_p, member_logits=ml_chunk)
                        tmp_p.replace(sub_p)
                        if s1 == 256 or s1 % 1024 == 0 or s1 == n_ext:
                            print(f"    [Sliding B{idx_b}/3] {s1}/{n_ext} ({time.time()-t_run_start:.1f}s)", flush=True)
                    tmp_sh = sl_shard_npz.with_suffix(".tmp.npz")
                    np.savez(tmp_sh, member_logits=ml_ext)
                    tmp_sh.replace(sl_shard_npz)
                    for s0 in range(0, n_ext, sub_w):
                        (cache_dir / f"{args.tag}_sl_b{idx_b}_c{s0}.npz").unlink(missing_ok=True)

                bf_ext = committee_bf_logit_f64(ml_ext)
                sl_ext = -bf_ext
                unc_ext = compute_uncertainty_features(ml_ext)["e1_comm_std"]

                for g_i, w0_l, w0_cs, st, ed, n_w in meta_slice:
                    all_l = np.concatenate([[w0_l], sl_ext[st:ed]])
                    all_cs = np.concatenate([[w0_cs], unc_ext[st:ed]])
                    mean_l = float(all_l.mean())
                    top2_l = float(np.sort(all_l)[-2:].mean()) if len(all_l) >= 2 else mean_l
                    sl_rows.append({
                        "global_idx": g_i,
                        "n_windows": int(n_w),
                        "e1_4s_logit": w0_l,
                        "e1_4s_prob": float(expit(np.clip(w0_l, -50.0, 50.0))),
                        "e1_sliding_logit": mean_l,
                        "e1_sliding_prob": float(expit(np.clip(mean_l, -50.0, 50.0))),
                        "e1_sliding_prob_avg": float(expit(np.clip(all_l, -50.0, 50.0)).mean()),
                        "e1_sliding_max_logit": float(all_l.max()),
                        "e1_sliding_min_logit": float(all_l.min()),
                        "e1_sliding_median_logit": float(np.median(all_l)),
                        "e1_sliding_top2_logit": top2_l,
                        "e1_sliding_std_logit": float(all_l.std()),
                        "e1_sliding_comm_std": float(all_cs.mean()),
                    })

            sl_meta = pd.DataFrame(sl_rows).sort_values("global_idx").reset_index(drop=True)
            base_long = out_df.iloc[sl_meta["global_idx"].values].copy().reset_index(drop=True)
            for col in sl_meta.columns:
                if col != "global_idx":
                    base_long[col] = sl_meta[col].values
            base_long.to_csv(sl_csv, index=False)
            y_l = base_long["label"].values
            e4, a4 = compute_eer_auc(y_l, base_long["e1_4s_logit"].values)
            es, as_ = compute_eer_auc(y_l, base_long["e1_sliding_logit"].values)
            print(f"[{args.tag}] Sliding done in {time.time() - t_sl:.1f}s -> {sl_csv}", flush=True)
            print(f"  >6s (N={len(y_l)}): 4s EER={e4:.2f}% (AUC={a4:.2f}%) | Sliding(mean) EER={es:.2f}% (AUC={as_:.2f}%)", flush=True)

    # ---------- 4. ITW External (N=1,500) ----------
    if not args.skip_itw:
        itw_out = out_dir / f"itw_external_1500_with_{args.short_tag}.csv"
        if itw_out.exists():
            print(f"[{args.tag}] ITW CSV already exists: {itw_out}", flush=True)
        else:
            t_itw = time.time()
            itw_prev = pd.read_csv(args.itw_prev_csv)
            itw_clips_cache = cache_dir / "itw_1500_clips.npz"

            if itw_clips_cache.exists():
                print(f"[{args.tag}] Loaded cached ITW 1,500 waveforms: {itw_clips_cache}", flush=True)
                cd = np.load(itw_clips_cache)
                clips_itw = cd["clips"]
                max_itw_dur_diff = float(cd["max_dur_diff"])
            else:
                if budget_exceeded():
                    print(f"STATUS=CONTINUE phase=itw_download elapsed={time.time()-t_run_start:.1f}s", flush=True)
                    return
                print(f"[{args.tag}] Streaming ITW 1,500 via RemoteZip...", flush=True)

                def _norm_spk(s: str) -> str:
                    return re.sub(r"[^a-z0-9]", "", str(s).lower())

                ml_spk_set = {_norm_spk(s) for s in out_df["speaker"].unique()}
                itw_url = "https://huggingface.co/datasets/mueller91/In-The-Wild/resolve/main/release_in_the_wild.zip"

                with RemoteZip(itw_url) as rz:
                    rz_names = set(rz.namelist())
                    meta_key = "release_in_the_wild/meta.csv" if "release_in_the_wild/meta.csv" in rz_names else "meta.csv"
                    meta_itw = pd.read_csv(io.BytesIO(rz.read(meta_key)))
                    meta_itw["norm_spk"] = meta_itw["speaker"].map(_norm_spk)
                    meta_dis = meta_itw[~meta_itw["norm_spk"].isin(ml_spk_set)].copy()
                    meta_dis["y"] = meta_dis["label"].astype(str).str.lower().str.contains("spoof").astype(int)
                    df_r = pd.concat([g.sample(min(len(g), 20), random_state=42) for _, g in meta_dis[meta_dis["y"] == 0].groupby("norm_spk")]).sample(frac=1.0, random_state=42).head(750)
                    df_f = pd.concat([g.sample(min(len(g), 25), random_state=42) for _, g in meta_dis[meta_dis["y"] == 1].groupby("norm_spk")]).sample(frac=1.0, random_state=42).head(750)
                    df_sel = pd.concat([df_r, df_f]).sample(frac=1.0, random_state=42).reset_index(drop=True)

                    assert (df_sel["speaker"].values == itw_prev["speaker"].values).all(), "ITW speaker mismatch!"
                    assert (df_sel["y"].values == itw_prev["label"].values).all(), "ITW label mismatch!"

                    wavs_itw = []
                    durs_itw = []
                    for idx_r, row in df_sel.iterrows():
                        cand = f"release_in_the_wild/{row['file']}"
                        raw_wav = rz.read(cand if cand in rz_names else row["file"])
                        w = decode_audio_bytes(raw_wav)
                        durs_itw.append(len(w) / 16000.0)
                        wavs_itw.append(_pad_waveform(w, 64600))
                        if (idx_r + 1) % 300 == 0:
                            print(f"  [ITW] Downloaded {idx_r + 1}/1500 ({time.time() - t_itw:.1f}s)", flush=True)

                max_itw_dur_diff = float(np.max(np.abs(np.asarray(durs_itw) - itw_prev["duration_s"].values)))
                clips_itw = np.stack(wavs_itw)
                tmp_ic = itw_clips_cache.with_suffix(".tmp.npz")
                np.savez(tmp_ic, clips=clips_itw, max_dur_diff=np.array(max_itw_dur_diff))
                tmp_ic.replace(itw_clips_cache)
                print(f"  [ITW] Cached decoded clips: {itw_clips_cache} (max|dur_diff|={max_itw_dur_diff:.5f}s)", flush=True)

            n_itw = len(clips_itw)
            ml_itw = np.zeros((n_itw, 25), dtype=np.float32)
            sub_i = 256
            for s0 in range(0, n_itw, sub_i):
                s1 = min(n_itw, s0 + sub_i)
                sub_p = cache_dir / f"{args.tag}_itw_c{s0}.npz"
                if sub_p.exists():
                    ml_itw[s0:s1] = np.load(sub_p)["member_logits"]
                    continue
                if budget_exceeded():
                    print(f"STATUS=CONTINUE phase=itw done={s0}/{n_itw} elapsed={time.time()-t_run_start:.1f}s", flush=True)
                    return
                _, ml_chunk, _ = run_ort_batches(sess, clips_itw[s0:s1], args.batch_size)
                ml_itw[s0:s1] = ml_chunk
                tmp_p = sub_p.with_suffix(".tmp.npz")
                np.savez(tmp_p, member_logits=ml_chunk)
                tmp_p.replace(sub_p)
                print(f"  [ITW] Scored {s1}/{n_itw} ({time.time()-t_run_start:.1f}s)", flush=True)

            for s0 in range(0, n_itw, sub_i):
                (cache_dir / f"{args.tag}_itw_c{s0}.npz").unlink(missing_ok=True)

            bf_itw = committee_bf_logit_f64(ml_itw)
            itw_l = -bf_itw
            itw_p = expit(np.clip(itw_l, -50.0, 50.0))
            itw_unc = compute_uncertainty_features(ml_itw)

            itw_df = itw_prev.copy()
            itw_df[f"e1_{args.short_tag}_logit"] = itw_l
            itw_df[f"e1_{args.short_tag}_prob"] = itw_p
            for k, v in itw_unc.items():
                itw_df[k.replace("e1_", f"e1_{args.short_tag}_")] = v
            itw_df.to_csv(itw_out, index=False)
            ee_i, au_i = compute_eer_auc(itw_df["label"].values, itw_l)
            print(
                f"[{args.tag}] ITW done in {time.time() - t_itw:.1f}s | max|dur_diff|={max_itw_dur_diff:.5f}s | "
                f"ITW EER={ee_i:.2f}% AUC={au_i:.2f}% -> {itw_out}",
                flush=True,
            )

    (cache_dir / f"{args.tag}.DONE").write_text(f"DONE in {(time.time() - t_all)/60:.2f} min\n")
    print(f"[{args.tag}] ALL DONE in {(time.time() - t_all)/60:.1f} min!", flush=True)
    print("STATUS=DONE", flush=True)


if __name__ == "__main__":
    main()
