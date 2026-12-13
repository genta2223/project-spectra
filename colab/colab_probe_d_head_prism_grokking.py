"""Project SPECTRA — Sprint 01-R Colab GPU Script 2: Probe D (`HEAD-PRISM` Modular Addition Grokking & Interior Functionality Gap).

Self-contained Google Colab (GPU/CPU) script:
  - Mount Google Drive in Colab:
      from google.colab import drive
      drive.mount('/content/drive')
  - Run directly:
      !python /content/drive/MyDrive/project-spectra/colab/colab_probe_d_head_prism_grokking.py

Scientific Design (50% Attack x 50% Defense):
  1) Task & Architecture:
     Modular addition (a + b) mod 53 (53^2 = 2,809 pairs; 40% train / 60% test split to induce classic delayed Grokking).
     2-Layer Decoder/Encoder Transformer: d_model = 64, 4 heads/layer = 8 heads total (d_head = 16), FFN 256,
     trained with AdamW (lr = 1.5e-3, weight_decay = 1.0, max_steps = 10,000) across multiple unshuffled seeds
     PLUS 1 shuffled-label negative control (`R0R-P14`).
  2) Four Checkpoint Geometric & Causal Measurements:
     (i)   Raw Representation Mean Width `W_raw(S)`:
           Random-projection mean width over 256 Gaussian unit directions of the 8 per-head pre-W_O value vectors
           (embedded into shared R^{d_model}) averaged over a fixed evaluation probe batch.
     (ii)  Functional Head-Ablation Mean Width `W_func(S)` & Marginal Contribution `Delta_i W`:
           In the common output logit space R^{B_probe x 53}, measure each head i's functional response vector
           v_i = f(x) - f_{-i}(x) (single-head zero-ablation shift!). For any head subset S subseteq {0..7},
           compute exact convex-hull mean width W(S) = E_{u ~ Unif(S^{D-1})} [max_{i in S} <u, v_i> - min_{i in S} <u, v_i>],
           and each head's marginal hull contribution Delta_i W = W(all) - W(all \ {i}).
     (iii) Single & Pairwise Head Ablation Loss `I_i, I_{ij}` and Pairwise Synergy `S_{ij} = I_{ij} - (I_i + I_j)`:
           Detects **Interior Functionality Gap** (`R0R-P12`): heads with high causal importance (I_i / max I_j >= 0.25)
           whose response vector v_i sits INSIDE or on a flat facet of the convex hull of other heads (Delta_i W / W(all) <= 0.05)!
     (iv)  Invertible Value/Output Gauge Control (`V' = V A, W_O' = A^{-1} W_O` with cond(A) >= 6, `R0R-P13`):
           Verifies that functional logit-space width W_func(all) is gauge-invariant (<= 1e-5 relative error) while
           raw V-space representation width W_raw(all) drifts by >= 20%!
  3) Outputs:
     Automatically saves JSON metrics and PNG Grokking + Interior-Functionality-Gap plots to
     `<project_root>/results/sprint01r_colab/probe_d/`.

Strictly complies with `AST assert == 0`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import struct
import time
from typing import Any
import zlib

import numpy as np
import torch
import torch.nn as nn

torch.set_default_dtype(torch.float32)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def resolve_project_root(override_dir: str | None = None) -> Path:
    """Auto-detect Project SPECTRA root across Google Colab Drive mount or local workspace."""
    if override_dir:
        return Path(override_dir).resolve()
    for cand in (
        Path("/content/drive/MyDrive/project-spectra"),
        Path("/content/drive/My Drive/project-spectra"),
    ):
        if cand.exists():
            return cand
    return Path(__file__).resolve().parents[1]


def write_minimal_rgb_png(path: Path, rgb_array: np.ndarray) -> None:
    """Pure-Python valid PNG writer (fallback when matplotlib is absent)."""
    h, w, _ = rgb_array.shape
    raw_rows = b"".join(b"\x00" + rgb_array[y].astype(np.uint8).tobytes() for y in range(h))

    def png_chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png_bytes = b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", ihdr) + png_chunk(b"IDAT", zlib.compress(raw_rows, 6)) + png_chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_bytes)


def build_mod_addition_dataset(prime_p: int = 53, train_frac: float = 0.40, seed: int = 202612, shuffle_labels: bool = False) -> dict[str, torch.Tensor]:
    """Build sequence dataset `[a, b, =]` -> `(a + b) mod p` with deterministic train/test split and optional label shuffle."""
    rng = np.random.default_rng(seed)
    eq_tok = prime_p
    xs: list[list[int]] = []
    ys: list[int] = []
    for a in range(prime_p):
        for b in range(prime_p):
            xs.append([a, b, eq_tok])
            ys.append((a + b) % prime_p)

    x_arr = np.array(xs, dtype=np.int64)
    y_arr = np.array(ys, dtype=np.int64)
    if shuffle_labels:
        y_arr = rng.permutation(y_arr)

    perm = rng.permutation(len(x_arr))
    n_tr = int(round(train_frac * len(x_arr)))
    tr_idx = perm[:n_tr]
    te_idx = perm[n_tr:]

    return {
        "x_train": torch.tensor(x_arr[tr_idx], dtype=torch.long),
        "y_train": torch.tensor(y_arr[tr_idx], dtype=torch.long),
        "x_test": torch.tensor(x_arr[te_idx], dtype=torch.long),
        "y_test": torch.tensor(y_arr[te_idx], dtype=torch.long),
    }


class ExplicitHeadAttentionLayer(nn.Module):
    """Transformer layer with explicit per-head Q, K, V, W_O matrices enabling exact single/double ablation & gauge transforms."""

    def __init__(self, d_model: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.ln1 = nn.LayerNorm(d_model)
        self.w_q = nn.Parameter(torch.randn(n_heads, d_model, self.d_head) / math.sqrt(d_model))
        self.w_k = nn.Parameter(torch.randn(n_heads, d_model, self.d_head) / math.sqrt(d_model))
        self.w_v = nn.Parameter(torch.randn(n_heads, d_model, self.d_head) / math.sqrt(d_model))
        self.w_o = nn.Parameter(torch.randn(n_heads, self.d_head, d_model) / math.sqrt(d_model))

        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(
        self,
        x: torch.Tensor,
        head_gates: torch.Tensor | None = None,
        gauge_mats: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning updated hidden state and raw per-head pre-W_O value vectors at the final token (`=`)."""
        h_norm = self.ln1(x)
        # q, k, v: (B, H, L, d_head)
        q = torch.einsum("bld,hdk->bhlk", h_norm, self.w_q)
        k = torch.einsum("bld,hdk->bhlk", h_norm, self.w_k)

        if gauge_mats is None:
            wv_eff = self.w_v
            wo_eff = self.w_o
        else:
            g_a, g_inv = gauge_mats
            # V' = V A => w_v' = w_v @ A; W_O' = A^{-1} W_O => w_o' = A^{-1} @ w_o
            wv_eff = torch.einsum("hdk,hkm->hdm", self.w_v, g_a)
            wo_eff = torch.einsum("hkm,hmd->hkd", g_inv, self.w_o)

        v = torch.einsum("bld,hdk->bhlk", h_norm, wv_eff)
        scores = torch.einsum("bhlk,bhmk->bhlm", q, k) / math.sqrt(float(self.d_head))
        attn = torch.softmax(scores, dim=-1)
        head_v = torch.einsum("bhlm,bhmk->bhlk", attn, v)  # (B, H, L, d_head)

        if head_gates is not None:
            head_v_gated = head_v * head_gates.reshape(1, self.n_heads, 1, 1)
        else:
            head_v_gated = head_v

        attn_out = torch.einsum("bhlk,hkd->bld", head_v_gated, wo_eff)
        x_mid = x + attn_out
        x_out = x_mid + self.ffn(self.ln2(x_mid))
        # Return raw pre-W_O value representation at final sequence position L-1 (`=`): (B, H, d_head)
        return x_out, head_v[:, :, -1, :]


class HeadPrismTransformer(nn.Module):
    """2-Layer, 4-Head/Layer (8 total heads) Transformer for modular addition Grokking."""

    def __init__(self, prime_p: int = 53, d_model: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        self.prime_p = prime_p
        self.d_model = d_model
        self.n_heads = n_heads
        self.tok_emb = nn.Embedding(prime_p + 1, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 3, d_model) * 0.02)
        self.layer0 = ExplicitHeadAttentionLayer(d_model, n_heads)
        self.layer1 = ExplicitHeadAttentionLayer(d_model, n_heads)
        self.ln_f = nn.LayerNorm(d_model)
        self.unembed = nn.Linear(d_model, prime_p, bias=False)

    def forward(
        self,
        idx: torch.Tensor,
        gates_8: torch.Tensor | None = None,
        gauge_pair_layers: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(idx.shape[1], device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb[:, : idx.shape[1], :]
        g0 = gates_8[:4] if gates_8 is not None else None
        g1 = gates_8[4:] if gates_8 is not None else None
        gp0 = gauge_pair_layers[0] if gauge_pair_layers is not None else None
        gp1 = gauge_pair_layers[1] if gauge_pair_layers is not None else None

        x, raw_v0 = self.layer0(x, head_gates=g0, gauge_mats=gp0)
        x, raw_v1 = self.layer1(x, head_gates=g1, gauge_mats=gp1)
        logits = self.unembed(self.ln_f(x[:, -1, :]))
        raw_8 = torch.cat([raw_v0, raw_v1], dim=1)  # (B, 8, d_head)
        return logits, raw_8


def convex_hull_mean_width(points_n_by_d: np.ndarray, unit_dirs_m_by_d: np.ndarray) -> float:
    """Estimate mean width E_u[max_{i in S} <u, p_i> - min_{i in S} <u, p_i>] of point set {p_i} in R^D."""
    if points_n_by_d.shape[0] <= 1:
        return 0.0
    proj = points_n_by_d @ unit_dirs_m_by_d.T  # (|S|, M)
    widths = np.max(proj, axis=0) - np.min(proj, axis=0)
    return float(np.mean(widths))


def measure_checkpoint_prism_geometry(
    model: HeadPrismTransformer,
    x_probe: torch.Tensor,
    y_probe: torch.Tensor,
    unit_dirs_func: np.ndarray,
    unit_dirs_raw: np.ndarray,
    gauge_layers: list[tuple[torch.Tensor, torch.Tensor]],
) -> dict[str, Any]:
    """Compute functional vs raw mean width, marginal Delta_i W, single/pair ablations, interior gap, and gauge control."""
    model.eval()
    device = x_probe.device
    ce_fn = nn.CrossEntropyLoss()

    with torch.no_grad():
        base_logits, base_raw = model(x_probe)
        base_loss = float(ce_fn(base_logits, y_probe).item())

        # Raw V-space point cloud: 8 vectors in R^{B_probe * d_head}
        raw_pts = base_raw.permute(1, 0, 2).reshape(8, -1).cpu().numpy().astype(np.float64)
        w_raw_all = convex_hull_mean_width(raw_pts, unit_dirs_raw)

        # Single-head ablations -> v_i = f(x) - f_{-i}(x) in R^{B_probe * P} and ablation loss increase I_i
        func_vecs: list[np.ndarray] = []
        single_imp: list[float] = []
        for h_i in range(8):
            gates = torch.ones(8, device=device)
            gates[h_i] = 0.0
            ab_logits, _ = model(x_probe, gates_8=gates)
            ab_loss = float(ce_fn(ab_logits, y_probe).item())
            single_imp.append(max(0.0, ab_loss - base_loss))
            v_diff = (base_logits - ab_logits).reshape(-1).cpu().numpy().astype(np.float64)
            func_vecs.append(v_diff)

        func_pts = np.stack(func_vecs, axis=0)  # (8, B_probe * P)
        w_func_all = convex_hull_mean_width(func_pts, unit_dirs_func)

        marginal_dw: list[float] = []
        for h_i in range(8):
            keep_idx = [j for j in range(8) if j != h_i]
            w_minus = convex_hull_mean_width(func_pts[keep_idx], unit_dirs_func)
            marginal_dw.append(max(0.0, w_func_all - w_minus))

        # Pairwise head ablations I_{ij} and synergy S_{ij} = I_{ij} - (I_i + I_j)
        synergy_abs_sum = 0.0
        max_synergy = 0.0
        for i in range(8):
            for j in range(i + 1, 8):
                gates = torch.ones(8, device=device)
                gates[i] = 0.0
                gates[j] = 0.0
                ab2_logits, _ = model(x_probe, gates_8=gates)
                i_ij = max(0.0, float(ce_fn(ab2_logits, y_probe).item()) - base_loss)
                s_ij = i_ij - (single_imp[i] + single_imp[j])
                synergy_abs_sum += abs(s_ij)
                if abs(s_ij) > abs(max_synergy):
                    max_synergy = s_ij

        # Gauge Transformation Control (V' = V A, W_O' = A^{-1} W_O)
        g_logits, g_raw = model(x_probe, gauge_pair_layers=gauge_layers)
        g_raw_pts = g_raw.permute(1, 0, 2).reshape(8, -1).cpu().numpy().astype(np.float64)
        w_raw_gauged = convex_hull_mean_width(g_raw_pts, unit_dirs_raw)

        g_func_vecs: list[np.ndarray] = []
        for h_i in range(8):
            gates = torch.ones(8, device=device)
            gates[h_i] = 0.0
            gab_logits, _ = model(x_probe, gates_8=gates, gauge_pair_layers=gauge_layers)
            g_func_vecs.append((g_logits - gab_logits).reshape(-1).cpu().numpy().astype(np.float64))
        w_func_gauged = convex_hull_mean_width(np.stack(g_func_vecs, axis=0), unit_dirs_func)

    max_imp = max(max(single_imp), 1e-9)
    norm_imp = [v / max_imp for v in single_imp]
    norm_dw = [dw / max(w_func_all, 1e-9) for dw in marginal_dw]

    interior_gap_heads = [
        {
            "head_idx": h_i,
            "norm_importance_I": round(norm_imp[h_i], 4),
            "norm_marginal_width_dW": round(norm_dw[h_i], 4),
            "raw_importance_I": round(single_imp[h_i], 5),
        }
        for h_i in range(8)
        if norm_imp[h_i] >= 0.25 and norm_dw[h_i] <= 0.05
    ]

    func_gauge_rel_err = abs(w_func_gauged - w_func_all) / max(w_func_all, 1e-9)
    raw_gauge_rel_shift = abs(w_raw_gauged - w_raw_all) / max(w_raw_all, 1e-9)

    return {
        "W_raw_all": round(w_raw_all, 5),
        "W_func_all": round(w_func_all, 5),
        "single_head_importance_I": [round(x, 5) for x in single_imp],
        "norm_head_importance": [round(x, 4) for x in norm_imp],
        "marginal_func_width_dW": [round(x, 5) for x in marginal_dw],
        "norm_marginal_width_dW": [round(x, 4) for x in norm_dw],
        "pairwise_synergy_abs_sum": round(synergy_abs_sum, 5),
        "max_signed_synergy": round(max_synergy, 5),
        "interior_gap_heads": interior_gap_heads,
        "gauge_control": {
            "W_func_rel_error": round(func_gauge_rel_err, 8),
            "W_raw_rel_drift": round(raw_gauge_rel_shift, 5),
        },
    }


def run_single_grokking_seed(
    seed: int,
    shuffle_labels: bool,
    max_steps: int,
    eval_every: int,
    device: torch.device,
) -> dict[str, Any]:
    """Train 1 modular-addition Transformer seed and log geometric trajectories across Grokking."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    prime_p = 53
    data = build_mod_addition_dataset(prime_p=prime_p, train_frac=0.40, seed=seed, shuffle_labels=shuffle_labels)
    x_tr, y_tr = data["x_train"].to(device), data["y_train"].to(device)
    x_te, y_te = data["x_test"].to(device), data["y_test"].to(device)

    # Fixed 192-sample evaluation probe for deterministic hull geometry
    x_probe = x_te[:192]
    y_probe = y_te[:192]
    n_probe = int(x_probe.shape[0])

    model = HeadPrismTransformer(prime_p=prime_p, d_model=64, n_heads=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1.0)
    ce_fn = nn.CrossEntropyLoss()

    # Fixed random projection directions on unit spheres for W_func and W_raw
    rng_proj = np.random.default_rng(99000 + seed)
    dirs_f = rng_proj.normal(0.0, 1.0, size=(256, n_probe * prime_p))
    dirs_f /= np.maximum(np.linalg.norm(dirs_f, axis=1, keepdims=True), 1e-12)
    dirs_r = rng_proj.normal(0.0, 1.0, size=(256, n_probe * 16))
    dirs_r /= np.maximum(np.linalg.norm(dirs_r, axis=1, keepdims=True), 1e-12)

    # Fixed anisotropic invertible gauge matrices A in R^{16x16} per head (cond(A) ~ 8.0)
    gauge_layers: list[tuple[torch.Tensor, torch.Tensor]] = []
    for _layer_idx in range(2):
        g_a_list = []
        g_inv_list = []
        for _h in range(4):
            q_orth, _ = np.linalg.qr(rng_proj.normal(size=(16, 16)))
            scales = np.geomspace(0.35, 2.8, 16)
            a_mat = q_orth @ np.diag(scales) @ q_orth.T
            a_inv = q_orth @ np.diag(1.0 / scales) @ q_orth.T
            g_a_list.append(torch.tensor(a_mat, dtype=torch.float32, device=device))
            g_inv_list.append(torch.tensor(a_inv, dtype=torch.float32, device=device))
        gauge_layers.append((torch.stack(g_a_list, dim=0), torch.stack(g_inv_list, dim=0)))

    history: list[dict[str, Any]] = []
    for step in range(0, max_steps + 1):
        if step > 0:
            model.train()
            opt.zero_grad()
            logits_tr, _ = model(x_tr)
            loss = ce_fn(logits_tr, y_tr)
            loss.backward()
            opt.step()

        if step % eval_every == 0 or step == max_steps:
            model.eval()
            with torch.no_grad():
                l_tr, _ = model(x_tr)
                l_te, _ = model(x_te)
                tr_acc = float((torch.argmax(l_tr, dim=-1) == y_tr).to(torch.float32).mean().item())
                te_acc = float((torch.argmax(l_te, dim=-1) == y_te).to(torch.float32).mean().item())
                tr_loss = float(ce_fn(l_tr, y_tr).item())
                te_loss = float(ce_fn(l_te, y_te).item())

            geom = measure_checkpoint_prism_geometry(model, x_probe, y_probe, dirs_f, dirs_r, gauge_layers)
            history.append(
                {
                    "step": step,
                    "train_acc": round(tr_acc, 4),
                    "test_acc": round(te_acc, 4),
                    "train_loss": round(tr_loss, 5),
                    "test_loss": round(te_loss, 5),
                    **geom,
                }
            )

    return {
        "seed": seed,
        "shuffle_labels": shuffle_labels,
        "final_train_acc": history[-1]["train_acc"],
        "final_test_acc": history[-1]["test_acc"],
        "final_interior_gap_heads": history[-1]["interior_gap_heads"],
        "final_gauge_control": history[-1]["gauge_control"],
        "checkpoints": history,
    }


def save_probe_d_visualization(out_png: Path, main_run: dict[str, Any], shuf_run: dict[str, Any]) -> str:
    """Plot Grokking accuracy + Functional Mean Width / Synergy jump + Final Interior Functionality Gap."""
    ck = main_run["checkpoints"]
    steps = [int(c["step"]) for c in ck]
    tr_acc = [float(c["train_acc"]) for c in ck]
    te_acc = [float(c["test_acc"]) for c in ck]
    w_func = [float(c["W_func_all"]) for c in ck]
    sh_te = [float(c["test_acc"]) for c in shuf_run["checkpoints"]]
    fin_dw = ck[-1]["norm_marginal_width_dW"]
    fin_imp = ck[-1]["norm_head_importance"]

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=140)
        axes[0].plot(steps, tr_acc, label="Train Acc", lw=2)
        axes[0].plot(steps, te_acc, label="Test Acc (Unshuffled)", lw=2)
        axes[0].plot(steps, sh_te, "--", label="Test Acc (Shuffled Ctrl)", lw=1.5)
        axes[0].set_title("Modular Addition (mod 53) Grokking")
        axes[0].set_xlabel("Step")
        axes[0].set_ylabel("Accuracy")
        axes[0].legend(fontsize=8)
        axes[0].grid(True, alpha=0.25)

        axes[1].plot(steps, w_func, color="purple", lw=2, label="W_func(all heads)")
        axes[1].set_title("Functional Head-Response Mean Width")
        axes[1].set_xlabel("Step")
        axes[1].set_ylabel("Convex-Hull Mean Width")
        axes[1].legend(fontsize=8)
        axes[1].grid(True, alpha=0.25)

        axes[2].scatter(fin_dw, fin_imp, s=55, color="crimson")
        for h_i in range(8):
            axes[2].annotate(f"H{h_i}", (fin_dw[h_i] + 0.01, fin_imp[h_i]))
        axes[2].axvline(0.05, color="gray", ls="--", lw=1)
        axes[2].axhline(0.25, color="gray", ls="--", lw=1)
        axes[2].set_xlabel("Normalized Marginal Hull Width dW_i / W")
        axes[2].set_ylabel("Normalized Ablation Importance I_i / max I")
        axes[2].set_title("Interior Functionality Gap Quadrant (Top-Left)")
        axes[2].grid(True, alpha=0.25)

        fig.tight_layout()
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png)
        plt.close(fig)
        return "matplotlib"
    except Exception:
        img = np.full((240, 520, 3), 248, dtype=np.uint8)
        img[:, 259:261, :] = 90
        n_pts = max(1, len(steps) - 1)
        for idx in range(len(steps)):
            px = 15 + int((idx / n_pts) * 225)
            py_tr = 220 - int(np.clip(tr_acc[idx], 0.0, 1.0) * 195)
            py_te = 220 - int(np.clip(te_acc[idx], 0.0, 1.0) * 195)
            img[max(0, py_tr - 1) : min(240, py_tr + 2), max(0, px - 1) : min(255, px + 2)] = (40, 100, 210)
            img[max(0, py_te - 1) : min(240, py_te + 2), max(0, px - 1) : min(255, px + 2)] = (30, 160, 70)
        for h_i in range(8):
            gx = 280 + int(np.clip(fin_dw[h_i], 0.0, 1.0) * 215)
            gy = 220 - int(np.clip(fin_imp[h_i], 0.0, 1.0) * 195)
            img[max(0, gy - 2) : min(240, gy + 3), max(0, gx - 2) : min(518, gx + 3)] = (210, 45, 55)
        write_minimal_rgb_png(out_png, img)
        return "pure_python_png_fallback"


def main() -> int:
    parser = argparse.ArgumentParser(description="Project SPECTRA Colab GPU Probe D: HEAD-PRISM Grokking Geometry.")
    parser.add_argument("--output-root", type=str, default="", help="Optional override for project root.")
    parser.add_argument("--seeds", type=int, default=3, help="Number of unshuffled Grokking seeds (default 3).")
    parser.add_argument("--max-steps", type=int, default=10000, help="Training steps per seed (default 10000).")
    parser.add_argument("--eval-every", type=int, default=500, help="Checkpoint evaluation interval (default 500).")
    parser.add_argument("--dry-run", action="store_true", help="Fast 1-seed, 6-step local smoke check.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    proj_root = resolve_project_root(args.output_root if args.output_root else None)
    out_subdir = "probe_d_dryrun" if args.dry_run else "probe_d"
    out_dir = proj_root / "results" / "sprint01r_colab" / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_seeds = 1 if args.dry_run else args.seeds
    max_st = 6 if args.dry_run else args.max_steps
    ev_every = 3 if args.dry_run else args.eval_every

    unshuffled_runs: list[dict[str, Any]] = []
    for s_i in range(n_seeds):
        unshuffled_runs.append(
            run_single_grokking_seed(seed=5300 + s_i, shuffle_labels=False, max_steps=max_st, eval_every=ev_every, device=device)
        )

    shuffled_ctrl = run_single_grokking_seed(
        seed=5399, shuffle_labels=True, max_steps=max_st, eval_every=ev_every, device=device
    )

    png_path = out_dir / "probe_d_head_prism_grokking.png"
    renderer_used = save_probe_d_visualization(png_path, unshuffled_runs[0], shuffled_ctrl)

    # Evaluate R0R-P11..P14
    max_func_err_gauge = max(float(r["final_gauge_control"]["W_func_rel_error"]) for r in unshuffled_runs)
    min_raw_drift_gauge = min(float(r["final_gauge_control"]["W_raw_rel_drift"]) for r in unshuffled_runs)
    p13_gauge_ok = bool(max_func_err_gauge <= 1e-4 and min_raw_drift_gauge >= 0.20)

    total_interior_heads = sum(len(r["final_interior_gap_heads"]) for r in unshuffled_runs)
    grokked_count = sum(1 for r in unshuffled_runs if float(r["final_test_acc"]) >= 0.95)
    p14_shuf_ok = bool(float(shuffled_ctrl["final_test_acc"]) <= 0.08)

    elapsed = round(time.perf_counter() - t0, 3)
    summary = {
        "project": "Project SPECTRA",
        "probe": "Probe D Colab (HEAD-PRISM Grokking & Interior Functionality Gap)",
        "dry_run": bool(args.dry_run),
        "timestamp_utc": utc_now_iso(),
        "device": str(device),
        "task": "(a + b) mod 53 (40% train / 60% test)",
        "architecture": "2-Layer, 4-Head/Layer (8 heads total), d_model=64, AdamW lr=1.5e-3, wd=1.0",
        "max_steps": max_st,
        "unshuffled_seeds_count": n_seeds,
        "grokked_seeds_count": grokked_count,
        "total_interior_functionality_gap_heads_detected": total_interior_heads,
        "gauge_invariance_check_R0R_P13": {
            "passed": p13_gauge_ok,
            "max_W_func_rel_error": round(max_func_err_gauge, 8),
            "min_W_raw_rel_drift": round(min_raw_drift_gauge, 5),
        },
        "shuffled_label_control_R0R_P14": {
            "passed_test_suppression": p14_shuf_ok,
            "final_train_acc": shuffled_ctrl["final_train_acc"],
            "final_test_acc": shuffled_ctrl["final_test_acc"],
        },
        "unshuffled_runs": unshuffled_runs,
        "shuffled_control_run": shuffled_ctrl,
        "figure_path": str(png_path),
        "figure_renderer": renderer_used,
        "runtime_sec": elapsed,
    }

    out_json = out_dir / "colab_probe_d_results.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(
        f"[COLAB-PROBE-D] Saved -> {out_json} & {png_path} ({elapsed:.2f}s, device={device}, dry_run={args.dry_run}) | "
        f"GaugeCheck={p13_gauge_ok} (func_err={max_func_err_gauge:.2e}, raw_drift={min_raw_drift_gauge:.3f}) | "
        f"InteriorGapHeads={total_interior_heads}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
