"""Implémentation PyTorch autonome du modèle XLS-R coupé à la couche 8 + comité de 25 MLP.

Charge les checkpoints produits par `analysis/truncated_model.py` (`temoin`, `f5`, `f5eleven`,
`c8_mlp_temoin`) sans dépendre de `fairseq` ni du fichier `xlsr2_300m.pt` (3,5 Go).
Permet aussi l'export ONNX FP32 et l'inférence via ONNX Runtime.

Reprend exactement `Wav2Vec2Model` (config XLS-R 300M) sans LayerNorm sur la forme d'onde
dans `forward()` (conforme à `fairseq/models/wav2vec/wav2vec2.py`), avec 7 blocs Conv1d,
`pos_conv`, 8 couches Transformer pré-norm, pooling moyen temporel (`l8`, 1 024 dims) et
tête comité de 25 MLP (log-espace, logit bona fide).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

UNUSED_FAIRSEQ_KEYS = {
    "ssl_model.model.mask_emb",
    "ssl_model.model.quantizer.vars",
    "ssl_model.model.quantizer.weight_proj.weight",
    "ssl_model.model.quantizer.weight_proj.bias",
    "ssl_model.model.project_q.weight",
    "ssl_model.model.project_q.bias",
    "ssl_model.model.final_proj.weight",
    "ssl_model.model.final_proj.bias",
}


class TransposeLast(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.transpose(-1, -2)


class ConvFeatureExtractor(nn.Module):
    """7-layer wav2vec2/XLS-R Conv1d feature extractor with layer_norm mode."""

    CONV_SPEC = [
        (512, 10, 5),
        (512, 3, 2),
        (512, 3, 2),
        (512, 3, 2),
        (512, 3, 2),
        (512, 2, 2),
        (512, 2, 2),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.conv_layers = nn.ModuleList()
        in_ch = 1
        for out_ch, kernel, stride in self.CONV_SPEC:
            conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel, stride=stride, bias=True)
            norm = nn.Sequential(
                TransposeLast(),
                nn.LayerNorm(out_ch, eps=1e-5, elementwise_affine=True),
                TransposeLast(),
            )
            block = nn.Sequential(conv, nn.Identity(), norm)
            self.conv_layers.append(block)
            in_ch = out_ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T) -> (B, 1, T)
        x = x.unsqueeze(1)
        for block in self.conv_layers:
            x = block[0](x)
            x = block[2](x)
            x = F.gelu(x)
        return x


class PositionalConvEmbedding(nn.Module):
    """Fairseq weight_norm(dim=2) Conv1d positional embedding with SamePad + GELU."""

    def __init__(self, embed_dim: int = 1024, kernel_size: int = 128, groups: int = 16) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2
        self.groups = groups
        self.conv = nn.Conv1d(
            embed_dim, embed_dim, kernel_size=kernel_size, padding=self.padding, groups=groups, bias=True
        )

    def load_from_weight_norm(self, weight_g: torch.Tensor, weight_v: torch.Tensor, bias: torch.Tensor) -> None:
        # Fairseq uses weight_norm(..., dim=2), so weight_g has shape (1, 1, 128)
        with torch.no_grad():
            norm = torch.sqrt(torch.sum(weight_v.float() ** 2, dim=(0, 1), keepdim=True) + 1e-12)
            weight = weight_g.float() * (weight_v.float() / norm)
            self.conv.weight.copy_(weight.to(self.conv.weight.dtype))
            self.conv.bias.copy_(bias.to(self.conv.bias.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C) -> (B, C, T)
        y = self.conv(x.transpose(1, 2))
        if self.kernel_size % 2 == 0:
            y = y[:, :, :-1]
        y = F.gelu(y)
        return y.transpose(1, 2)


class MultiheadSelfAttention(nn.Module):
    """Exact match to fairseq's MultiheadAttention for self-attention (no causal mask)."""

    def __init__(self, embed_dim: int = 1024, num_heads: int = 16) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scaling = self.head_dim ** -0.5

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        attn_weights = torch.matmul(q * self.scaling, k.transpose(-2, -1))
        attn_probs = F.softmax(attn_weights, dim=-1)
        out = torch.matmul(attn_probs, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.out_proj(out)


class TransformerEncoderLayer(nn.Module):
    """Pre-norm (layer_norm_first=True) Transformer layer matching XLS-R 300M."""

    def __init__(self, embed_dim: int = 1024, ffn_dim: int = 4096, num_heads: int = 16) -> None:
        super().__init__()
        self.self_attn = MultiheadSelfAttention(embed_dim, num_heads)
        self.self_attn_layer_norm = nn.LayerNorm(embed_dim, eps=1e-5)
        self.fc1 = nn.Linear(embed_dim, ffn_dim, bias=True)
        self.fc2 = nn.Linear(ffn_dim, embed_dim, bias=True)
        self.final_layer_norm = nn.LayerNorm(embed_dim, eps=1e-5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.self_attn_layer_norm(x)
        h = self.self_attn(h)
        x = residual + h

        residual = x
        h = self.final_layer_norm(x)
        h = F.gelu(self.fc1(h))
        h = self.fc2(h)
        x = residual + h
        return x


class CommitteeHead(nn.Module):
    """Exact replica of CommitteeHead from analysis/truncated_model.py."""

    def __init__(self, input_size: int = 1024, members: int = 25, hidden: int = 256) -> None:
        super().__init__()
        self.members = members
        self.hidden = hidden
        self.first = nn.Linear(input_size, members * hidden)
        self.second_weight = nn.Parameter(torch.zeros(members, hidden))
        self.second_bias = nn.Parameter(torch.zeros(members))

    def member_logits(self, features: torch.Tensor) -> torch.Tensor:
        hidden = torch.relu(self.first(features)).view(-1, self.members, self.hidden)
        return (hidden * self.second_weight).sum(dim=-1) + self.second_bias

    def forward_logits(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        ml = self.member_logits(features).float()
        log_count = math.log(self.members)
        log_bf = torch.logsumexp(F.logsigmoid(ml), dim=1) - log_count
        log_sp = torch.logsumexp(F.logsigmoid(-ml), dim=1) - log_count
        return log_bf - log_sp, ml

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        bf_logit, _ = self.forward_logits(features)
        return bf_logit


class XlsrLayer8Committee(nn.Module):
    """Pure PyTorch XLS-R (8 layers) + 25-MLP CommitteeHead."""

    def __init__(self, num_layers: int = 8, members: int = 25, hidden: int = 256) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.feature_extractor = ConvFeatureExtractor()
        self.layer_norm = nn.LayerNorm(512, eps=1e-5)
        self.post_extract_proj = nn.Linear(512, 1024, bias=True)
        self.pos_conv = PositionalConvEmbedding(1024, kernel_size=128, groups=16)
        self.layers = nn.ModuleList([TransformerEncoderLayer(1024, 4096, 16) for _ in range(num_layers)])
        self.head = CommitteeHead(1024, members=members, hidden=hidden)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T) float32 waveform at 16 kHz
        if x.ndim == 3:
            x = x.squeeze(-1)
        # No waveform LayerNorm inside forward() — faithful to SSL_Anti-spoofing/model.py & Fairseq Wav2Vec2Model
        x = self.feature_extractor(x)        # (B, 512, T')
        x = x.transpose(1, 2)                # (B, T', 512)
        x = self.layer_norm(x)               # (B, T', 512)
        x = self.post_extract_proj(x)        # (B, T', 1024)
        x = x + self.pos_conv(x)             # (B, T', 1024)
        for layer in self.layers:
            x = layer(x)
        # No final encoder layer_norm (replaced by Identity in TruncatedModel)
        return x.mean(dim=1)                 # (B, 1024)

    def forward_full(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        l8 = self.embed(x)
        bf_logit, member_logits = self.head.forward_logits(l8)
        return bf_logit, member_logits, l8

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.forward_full(x)


def load_xlsr_layer8_checkpoint(ckpt_path: str | Path, device: str = "cpu") -> XlsrLayer8Committee:
    """Charge un checkpoint de `truncated_model.py` dans `XlsrLayer8Committee`."""
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    sd = {k.removeprefix("module."): v for k, v in raw.items()}

    # Infer num_layers and committee shape
    prefix = "ssl_model.model.encoder.layers."
    layer_ids = {int(k[len(prefix):].split(".")[0]) for k in sd if k.startswith(prefix)}
    num_layers = max(layer_ids) + 1
    members, hidden = sd["head.second_weight"].shape

    model = XlsrLayer8Committee(num_layers=num_layers, members=members, hidden=hidden)

    mapped: dict[str, torch.Tensor] = {}
    used_keys = set()

    # Feature extractor
    for i in range(7):
        for suffix_src, suffix_dst in [
            (f"ssl_model.model.feature_extractor.conv_layers.{i}.0.weight", f"feature_extractor.conv_layers.{i}.0.weight"),
            (f"ssl_model.model.feature_extractor.conv_layers.{i}.0.bias", f"feature_extractor.conv_layers.{i}.0.bias"),
            (f"ssl_model.model.feature_extractor.conv_layers.{i}.2.1.weight", f"feature_extractor.conv_layers.{i}.2.1.weight"),
            (f"ssl_model.model.feature_extractor.conv_layers.{i}.2.1.bias", f"feature_extractor.conv_layers.{i}.2.1.bias"),
        ]:
            mapped[suffix_dst] = sd[suffix_src]
            used_keys.add(suffix_src)

    # LayerNorm + post_extract_proj
    for k_src, k_dst in [
        ("ssl_model.model.layer_norm.weight", "layer_norm.weight"),
        ("ssl_model.model.layer_norm.bias", "layer_norm.bias"),
        ("ssl_model.model.post_extract_proj.weight", "post_extract_proj.weight"),
        ("ssl_model.model.post_extract_proj.bias", "post_extract_proj.bias"),
    ]:
        mapped[k_dst] = sd[k_src]
        used_keys.add(k_src)

    # Positional conv (folded from weight_norm dim=2)
    model.pos_conv.load_from_weight_norm(
        sd["ssl_model.model.encoder.pos_conv.0.weight_g"],
        sd["ssl_model.model.encoder.pos_conv.0.weight_v"],
        sd["ssl_model.model.encoder.pos_conv.0.bias"],
    )
    used_keys.update({
        "ssl_model.model.encoder.pos_conv.0.weight_g",
        "ssl_model.model.encoder.pos_conv.0.weight_v",
        "ssl_model.model.encoder.pos_conv.0.bias",
    })
    # Keep folded pos_conv weights in mapped dict so strict=True verifies everything
    mapped["pos_conv.conv.weight"] = model.pos_conv.conv.weight.detach().clone()
    mapped["pos_conv.conv.bias"] = model.pos_conv.conv.bias.detach().clone()

    # Transformer layers
    for i in range(num_layers):
        for name in [
            "self_attn.q_proj.weight", "self_attn.q_proj.bias",
            "self_attn.k_proj.weight", "self_attn.k_proj.bias",
            "self_attn.v_proj.weight", "self_attn.v_proj.bias",
            "self_attn.out_proj.weight", "self_attn.out_proj.bias",
            "self_attn_layer_norm.weight", "self_attn_layer_norm.bias",
            "fc1.weight", "fc1.bias",
            "fc2.weight", "fc2.bias",
            "final_layer_norm.weight", "final_layer_norm.bias",
        ]:
            k_src = f"ssl_model.model.encoder.layers.{i}.{name}"
            k_dst = f"layers.{i}.{name}"
            mapped[k_dst] = sd[k_src]
            used_keys.add(k_src)

    # Committee head
    for name in ["first.weight", "first.bias", "second_weight", "second_bias"]:
        k_src = f"head.{name}"
        k_dst = f"head.{name}"
        mapped[k_dst] = sd[k_src]
        used_keys.add(k_src)

    # Verify exact key accounting
    remaining = set(sd.keys()) - used_keys
    if remaining != UNUSED_FAIRSEQ_KEYS:
        extra = remaining - UNUSED_FAIRSEQ_KEYS
        missing = UNUSED_FAIRSEQ_KEYS - remaining
        raise ValueError(f"Unexpected key mismatch! extra={sorted(extra)}, missing_unused={sorted(missing)}")

    # Strict load into PyTorch model (0 missing, 0 unexpected)
    model.load_state_dict(mapped, strict=True)
    return model.to(device).eval()


def export_onnx(model: XlsrLayer8Committee, out_path: str | Path, seq_len: int = 64600) -> Path:
    """Export XlsrLayer8Committee to ONNX FP32 (opset 17) with dynamic batch size."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    dummy = torch.randn(2, seq_len, dtype=torch.float32)
    export_kwargs = dict(
        input_names=["waveform"],
        output_names=["bona_fide_logit", "member_logits", "l8"],
        dynamic_axes={
            "waveform": {0: "batch"},
            "bona_fide_logit": {0: "batch"},
            "member_logits": {0: "batch"},
            "l8": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(model, (dummy,), str(out_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, (dummy,), str(out_path), **export_kwargs)
    return out_path


def build_ort_session(onnx_path: str | Path, intra_threads: int = 4):
    """Create an optimized ONNX Runtime FP32 CPU session."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = intra_threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])


def compute_uncertainty_features(member_logits_bf: np.ndarray) -> dict[str, np.ndarray]:
    """Compute spoof-polarity uncertainty features from (N, 25) bona-fide member logits."""
    ml_spoof = -np.asarray(member_logits_bf, dtype=np.float64)
    p_m = 1.0 / (1.0 + np.exp(-np.clip(ml_spoof, -30.0, 30.0)))
    p_mean = np.clip(p_m.mean(axis=1), 1e-7, 1.0 - 1e-7)
    entropy = -(p_mean * np.log(p_mean) + (1.0 - p_mean) * np.log(1.0 - p_mean))
    q75, q25 = np.percentile(p_m, [75, 25], axis=1)
    return {
        "e1_comm_std": p_m.std(axis=1).astype(np.float32),
        "e1_comm_iqr": (q75 - q25).astype(np.float32),
        "e1_comm_min": p_m.min(axis=1).astype(np.float32),
        "e1_comm_max": p_m.max(axis=1).astype(np.float32),
        "e1_comm_logit_std": ml_spoof.std(axis=1).astype(np.float32),
        "e1_comm_entropy": entropy.astype(np.float32),
    }


def _pad_waveform(x: np.ndarray, max_len: int = 64600) -> np.ndarray:
    if len(x) >= max_len:
        return x[:max_len]
    reps = int(max_len / len(x)) + 1
    return np.tile(x, reps)[:max_len]


if __name__ == "__main__":
    import argparse
    import io
    import time
    import librosa
    import pandas as pd
    import soundfile as sf
    from sklearn.metrics import roc_auc_score, roc_curve

    parser = argparse.ArgumentParser(description="Verify & benchmark pure-PyTorch/ONNX XLS-R Layer-8 Committee.")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--parquet", required=True)
    parser.add_argument("--onnx-out", default="work_meta/cache/f5eleven_s1235.onnx")
    parser.add_argument("--n-sanity", type=int, default=1000)
    parser.add_argument("--n-verify", type=int, default=200)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    t0 = time.time()
    print(f"Chargement du checkpoint : {args.ckpt}")
    model = load_xlsr_layer8_checkpoint(args.ckpt, device="cpu")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded OK in {time.time() - t0:.2f}s | active params: {n_params / 1e6:.2f} M")

    t1 = time.time()
    onnx_path = export_onnx(model, args.onnx_out, seq_len=64600)
    print(f"Exported ONNX to {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB) in {time.time() - t1:.2f}s")

    sess = build_ort_session(onnx_path, intra_threads=args.threads)

    print(f"Reading {args.n_sanity} clips from {args.parquet}...")
    df = pd.read_parquet(args.parquet).iloc[: args.n_sanity]
    wavs = []
    labels = []
    for _, row in df.iterrows():
        raw_b = row["file"]["bytes"] if isinstance(row["file"], dict) else row["file.bytes"]
        w, sr = sf.read(io.BytesIO(raw_b))
        if w.ndim > 1:
            w = np.mean(w, axis=1)
        if sr != 16000:
            w = librosa.resample(w, orig_sr=sr, target_sr=16000)
        wavs.append(_pad_waveform(np.asarray(w, dtype=np.float32), 64600))
        labels.append(1 if "spoof" in str(row["label"]).lower() else 0)
    wavs_arr = np.stack(wavs)
    labels_arr = np.asarray(labels)

    # 1. Numerical verification PyTorch vs ONNX on n_verify clips
    pt_logits, ort_logits = [], []
    with torch.no_grad():
        for i in range(0, args.n_verify, 16):
            batch = wavs_arr[i : i + 16]
            bf_pt, _, _ = model.forward_full(torch.from_numpy(batch))
            bf_ort, _, _ = sess.run(None, {"waveform": batch})
            pt_logits.append(bf_pt.numpy())
            ort_logits.append(bf_ort)
    pt_l = np.concatenate(pt_logits)
    ort_l = np.concatenate(ort_logits)
    max_diff = float(np.max(np.abs(pt_l - ort_l)))
    print(f"PyTorch vs ONNX ({args.n_verify} clips): max_abs_diff = {max_diff:.6e}")

    # 2. Benchmark CPU throughput (32 clips)
    bench_arr = wavs_arr[:32]
    print("\n--- CPU Benchmark (32 clips, FP32, threads=%d) ---" % args.threads)
    best_cps, best_cfg = 0.0, ""
    for engine in ["pytorch", "onnx"]:
        for bs in [8, 16, 32]:
            # Warmup
            if engine == "pytorch":
                with torch.no_grad():
                    _ = model.forward_full(torch.from_numpy(bench_arr[:bs]))
                ts = time.time()
                with torch.no_grad():
                    for i in range(0, 32, bs):
                        _ = model.forward_full(torch.from_numpy(bench_arr[i : i + bs]))
                dt = time.time() - ts
            else:
                _ = sess.run(None, {"waveform": bench_arr[:bs]})
                ts = time.time()
                for i in range(0, 32, bs):
                    _ = sess.run(None, {"waveform": bench_arr[i : i + bs]})
                dt = time.time() - ts
            cps = 32.0 / dt
            eta_h = 24529.0 / cps / 3600.0
            print(f"  {engine:7s} bs={bs:2d}: {dt:6.2f}s | {cps:5.2f} clips/s | ETA 24.5k = {eta_h:.2f} h")
            if cps > best_cps:
                best_cps, best_cfg = cps, f"{engine} bs={bs}"
    print(f"Best throughput: {best_cps:.2f} clips/s ({best_cfg})")

    # 3. Quick EER sanity check on n_sanity clips using fastest engine (ONNX bs=16)
    all_bf = []
    ts = time.time()
    for i in range(0, args.n_sanity, 16):
        bf_ort, _, _ = sess.run(None, {"waveform": wavs_arr[i : i + 16]})
        all_bf.append(bf_ort)
    dt_s = time.time() - ts
    bf_all = np.concatenate(all_bf)
    spoof_logit = -bf_all
    fpr, tpr, _ = roc_curve(labels_arr, spoof_logit, pos_label=1)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[idx] + fnr[idx]) / 2.0 * 100.0
    auc = roc_auc_score(labels_arr, spoof_logit) * 100.0
    print(
        f"\nSanity check ({args.n_sanity} clips, {dt_s:.1f}s = {args.n_sanity/dt_s:.2f} clips/s): "
        f"EER = {eer:.2f}%, AUC = {auc:.2f}% | real={int((labels_arr==0).sum())}, spoof={int((labels_arr==1).sum())}"
    )
    print(f"Mean spoof_logit: real={spoof_logit[labels_arr==0].mean():.3f}, spoof={spoof_logit[labels_arr==1].mean():.3f}")
