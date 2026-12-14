"""Project SPECTRA — Sprint 12 Colab GPU Experiment (`DECODER-PIVOT`):
Joint 4-Class vs Independent Binary Decoding under Subset Coalition Training (Task R).

1) Trains Task R (2L-4H, d=64, AdamW lr=0.0015, wd=1.0, max_steps=2000) under subset coalition
   training (0.5*L_full + 0.5*L_masked, k in {4, 6}, no inverse-probability scaling) across
   seeds [5313, 5314] for two decoder heads from identical backbone initial weights & mask RNG:
     - joint_four_class:   4-dim output, cross_entropy, argmax decoding
     - independent_binary: 2-dim output (l_0, l_1), BCEWithLogitsLoss, threshold (l > 0) decoding
2) At checkpoints [1000, 2000] (primary = step 2000):
   - All-heads-ablated (k=0) diagnostic: full-256 & test-64 bit-0, bit-1 v_1(empty), both-bits acc,
     and cross-token mixed logit Walsh energy ratio (R11-P03, R11-P06).
   - Edge-case-safe Skeleton-Hole decomposition on test-64 (and auxiliary full-256 & both-bits),
     canonical P_{>=2}^{head}, H_2, Q_fiber, and step 1000 -> 2000 transition diagnostics.
3) Auto-scores R11-P03..P06 and plots `decoder_constrained_coalition_atlas.png`.

Strictly obeys `AST assert == 0`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEEDS = [5313, 5314]
D_MODEL = 64
N_LAYERS = 2
N_HEADS = 4
N_TOTAL_HEADS = N_LAYERS * N_HEADS  # 8
N_MASKS = 1 << N_TOTAL_HEADS  # 256
LR = 0.0015
WD = 1.0
MAX_STEPS = 2000
EVAL_EVERY = 100
ATLAS_CHECKPOINTS = [1000, 2000]
SUSTAINED_ACC = 0.95
SUSTAINED_STREAK = 5
SUFFICIENT_THRESH = 0.95

POPCOUNT_8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)
COMB_8 = [math.comb(8, k) for k in range(9)]
WITHIN_PAIR_MASK = np.array(
    [(POPCOUNT_8[m] == 2) and (((m & 0xF0) == 0) or ((m & 0x0F) == 0)) for m in range(256)],
    dtype=bool,
)
CROSS_PAIR_MASK = np.array(
    [(POPCOUNT_8[m] == 2) and ((m & 0x0F) != 0) and ((m & 0xF0) != 0) for m in range(256)],
    dtype=bool,
)
CROSS_TOKEN_INPUT_MASK = np.array(
    [((x & 0xF0) != 0) and ((x & 0x0F) != 0) for x in range(256)],
    dtype=bool,
)
U1_CONTRAST = np.array([0.5, -0.5, 0.5, -0.5], dtype=np.float64)


def resolve_out_dir(dry_run: bool) -> Path:
    if dry_run:
        return Path("/tmp/spectra_sprint12_dry_run") if os.name != "nt" else Path("results/sprint12_colab/probe_d_dry_run")
    drive_root = Path("/content/drive/MyDrive/project-spectra/results/sprint12_colab/probe_d")
    if Path("/content/drive/MyDrive").exists():
        return drive_root
    return Path("results/sprint12_colab/probe_d")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fwht_axis0(arr: np.ndarray) -> np.ndarray:
    """Normalized 8-bit Walsh-Hadamard transform along axis 0 (length 256)."""
    out = arr.astype(np.float64, copy=True)
    h = 1
    while h < 256:
        out = out.reshape(-1, 2, h, *out.shape[1:])
        a = out[:, 0].copy()
        b = out[:, 1].copy()
        out[:, 0] = a + b
        out[:, 1] = a - b
        out = out.reshape(256, *arr.shape[1:])
        h *= 2
    return out / 16.0


def decompose_skeleton_hole(v_by_mask: np.ndarray, thresh: float = SUFFICIENT_THRESH) -> dict[str, Any]:
    """Edge-case-safe non-monotone Skeleton-Hole decomposition: F = up(M) \\ H."""
    suff = v_by_mask >= thresh
    min_masks: list[int] = []
    min_sets: list[list[int]] = []
    n_cross = 0

    for s in range(256):
        if not suff[s]:
            continue
        is_minimal = True
        if s > 0:
            t = (s - 1) & s
            while True:
                if suff[t]:
                    is_minimal = False
                    break
                if t == 0:
                    break
                t = (t - 1) & s
        if is_minimal:
            min_masks.append(s)
            min_sets.append([h for h in range(8) if (s >> h) & 1])
            if ((s & 0x0F) != 0) and ((s & 0xF0) != 0):
                n_cross += 1

    min_sets.sort(key=lambda h_list: (len(h_list), h_list))
    k_min = min((len(h_list) for h_list in min_sets), default=None)

    up_m = np.zeros(256, dtype=bool)
    for s in range(256):
        for m in min_masks:
            if (s & m) == m:
                up_m[s] = True
                break

    hole = up_m & (~suff)
    up_count = int(np.sum(up_m))
    hole_count = int(np.sum(hole))
    d_hole = float(hole_count / up_count) if up_count > 0 else 0.0

    r_k: list[float] = []
    r_k_skel: list[float] = []
    r_k_hole: list[float] = []
    for k in range(9):
        mk = POPCOUNT_8 == k
        r_k.append(float(np.sum(suff[mk]) / COMB_8[k]))
        r_k_skel.append(float(np.sum(up_m[mk]) / COMB_8[k]))
        r_k_hole.append(float(np.sum(hole[mk]) / COMB_8[k]))

    identity_max_err = max(abs(r_k[k] - (r_k_skel[k] - r_k_hole[k])) for k in range(9))
    if identity_max_err > 1e-12:
        raise RuntimeError(f"Skeleton-Hole identity violated: max_err={identity_max_err}")

    a_mid = float((r_k[4] + r_k[5] + r_k[6]) / 3.0)
    if min_masks:
        core_mask = 255
        for m in min_masks:
            core_mask &= m
        k_core = [h for h in range(8) if (core_mask >> h) & 1]
    else:
        k_core = []

    return {
        "k_min": k_min,
        "N_min": len(min_sets),
        "N_cross": n_cross,
        "up_M_size": up_count,
        "F_size": int(np.sum(suff)),
        "H_size": hole_count,
        "D_hole": d_hole,
        "R_k": r_k,
        "R_k_skeleton": r_k_skel,
        "R_k_hole": r_k_hole,
        "identity_max_err": identity_max_err,
        "A_mid": a_mid,
        "K_core": k_core,
        "n_core": len(k_core),
        "minimal_coalitions": min_sets,
    }


def self_test_skeleton_hole() -> None:
    """Verify Skeleton-Hole decomposition across all boundary & random non-monotone cases."""
    v = np.zeros(256, dtype=np.float64)
    for s in range(256):
        if (s & 3) == 3:
            v[s] = 0.99
    v[7] = 0.50
    r1 = decompose_skeleton_hole(v, thresh=0.95)
    if r1["up_M_size"] != 64 or r1["H_size"] != 1 or r1["K_core"] != [0, 1]:
        raise RuntimeError(f"Self-test Case 1 failed: {r1}")

    r2 = decompose_skeleton_hole(np.zeros(256, dtype=np.float64), thresh=0.95)
    if r2["N_min"] != 0 or r2["up_M_size"] != 0:
        raise RuntimeError(f"Self-test Case 2 failed: {r2}")

    v3 = np.zeros(256, dtype=np.float64)
    v3[0] = 0.99
    v3[255] = 0.99
    r3 = decompose_skeleton_hole(v3, thresh=0.95)
    if r3["minimal_coalitions"] != [[]] or r3["up_M_size"] != 256 or r3["H_size"] != 254:
        raise RuntimeError(f"Self-test Case 3 failed: {r3}")

    v4 = np.zeros(256, dtype=np.float64)
    v4[255] = 0.99
    r4 = decompose_skeleton_hole(v4, thresh=0.95)
    if r4["k_min"] != 8 or r4["up_M_size"] != 1:
        raise RuntimeError(f"Self-test Case 4 failed: {r4}")

    rng = np.random.default_rng(120012)
    for _ in range(20):
        rr = decompose_skeleton_hole(rng.uniform(0.0, 1.0, size=256), thresh=0.95)
        if rr["identity_max_err"] > 1e-12:
            raise RuntimeError(f"Self-test Case 5 failed: {rr['identity_max_err']}")


def build_task_r_dataset() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build 256 (a, b) pairs, explicit 2x4 bit features, Task R 4-class & 2-bit labels, and exact 192/64 split."""
    feats = np.zeros((256, 2, 4), dtype=np.float32)
    y_cls = np.zeros(256, dtype=np.int64)
    y_bits = np.zeros((256, 2), dtype=np.float32)
    strata: dict[tuple[int, int, int], list[int]] = {}

    for idx in range(256):
        a = idx // 16
        b = idx % 16
        a_bits = [(a >> k) & 1 for k in range(4)]
        b_bits = [(b >> k) & 1 for k in range(4)]
        feats[idx, 0, :] = a_bits
        feats[idx, 1, :] = b_bits

        y0 = a_bits[0]
        y1 = b_bits[0] if a_bits[0] == 0 else b_bits[1]
        y_cls[idx] = 2 * y0 + y1
        y_bits[idx, 0] = float(y0)
        y_bits[idx, 1] = float(y1)

        key = (a_bits[0], b_bits[0], b_bits[1])
        strata.setdefault(key, []).append(idx)

    rng = np.random.default_rng(202608)
    train_idx: list[int] = []
    test_idx: list[int] = []
    for key in sorted(strata.keys()):
        bucket = np.array(strata[key], dtype=np.int64)
        rng.shuffle(bucket)
        train_idx.extend(bucket[:24].tolist())
        test_idx.extend(bucket[24:].tolist())

    return (
        torch.from_numpy(feats),
        torch.from_numpy(y_cls),
        torch.from_numpy(y_bits),
        torch.tensor(sorted(train_idx), dtype=torch.long),
        torch.tensor(sorted(test_idx), dtype=torch.long),
    )


class RoutingBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor, head_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(bsz, seqlen, 3, self.n_heads, self.d_head)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        att = F.softmax(att, dim=-1)
        out = att @ v
        if head_mask is not None:
            out = out * head_mask.view(1, self.n_heads, 1, 1)
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, self.d_model)
        x = x + self.proj(out)
        x = x + self.mlp(self.ln2(x))
        return x


class RoutingBackbone(nn.Module):
    def __init__(self, d_model: int = D_MODEL, n_layers: int = N_LAYERS, n_heads: int = N_HEADS) -> None:
        super().__init__()
        self.bit_proj = nn.Linear(4, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 2, d_model) * 0.02)
        self.blocks = nn.ModuleList([RoutingBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)

    def forward(self, x_bits: torch.Tensor, full_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.bit_proj(x_bits) + self.pos_emb
        for li, blk in enumerate(self.blocks):
            hm = None if full_mask is None else full_mask[li * N_HEADS : (li + 1) * N_HEADS]
            h = blk(h, hm)
        return self.ln_f(h).mean(dim=1)


class DecoderModel(nn.Module):
    def __init__(self, decoder_type: str, d_model: int = D_MODEL) -> None:
        super().__init__()
        self.decoder_type = decoder_type
        self.backbone = RoutingBackbone(d_model=d_model)
        out_dim = 4 if decoder_type == "joint_four_class" else 2
        self.head = nn.Linear(d_model, out_dim)

    def forward_with_hidden(self, x_bits: torch.Tensor, full_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        h_pool = self.backbone(x_bits, full_mask)
        return self.head(h_pool), h_pool

    def forward(self, x_bits: torch.Tensor, full_mask: torch.Tensor | None = None) -> torch.Tensor:
        logits, _ = self.forward_with_hidden(x_bits, full_mask)
        return logits


def decode_predictions(logits: np.ndarray, decoder_type: str) -> tuple[np.ndarray, np.ndarray]:
    """Return predicted (y0, y1) arrays from logits (shape (..., 4) or (..., 2))."""
    if decoder_type == "joint_four_class":
        cls = np.argmax(logits, axis=-1)
        return (cls >> 1), (cls & 1)
    y0 = (logits[..., 0] > 0.0).astype(np.int64)
    y1 = (logits[..., 1] > 0.0).astype(np.int64)
    return y0, y1


@torch.no_grad()
def evaluate_checkpoint(
    model: DecoderModel,
    decoder_type: str,
    x_all: torch.Tensor,
    y_cls: torch.Tensor,
    test_idx: torch.Tensor,
) -> dict[str, Any]:
    model.eval()
    device = x_all.device
    masks = torch.tensor(
        [[(m >> h) & 1 for h in range(N_TOTAL_HEADS)] for m in range(N_MASKS)],
        dtype=torch.float32,
        device=device,
    )

    # Canonical Q_fiber at full heads (m=255)
    _, h_pool = model.forward_with_hidden(x_all, masks[255])
    h_np = h_pool.detach().cpu().numpy().astype(np.float64)
    y_np = y_cls.detach().cpu().numpy()
    y0_true = y_np >> 1
    y1_true = y_np & 1

    mu_all = h_np.mean(axis=0, keepdims=True)
    total_var = float(np.sum((h_np - mu_all) ** 2))
    within_var = sum(
        float(np.sum((h_np[y_np == c] - h_np[y_np == c].mean(axis=0, keepdims=True)) ** 2))
        for c in range(4)
        if np.any(y_np == c)
    )
    q_fiber = float(within_var / total_var) if total_var > 1e-15 else 0.0

    # Full 256-mask cube
    out_dim = 4 if decoder_type == "joint_four_class" else 2
    cube = np.zeros((256, 256, out_dim), dtype=np.float64)
    for m_idx in range(256):
        cube[m_idx] = model(x_all, masks[m_idx]).detach().cpu().numpy()

    # k=0 (m=0) diagnostic
    logits_m0 = cube[0]
    if decoder_type == "joint_four_class":
        w_in = logits_m0 - logits_m0.mean(axis=1, keepdims=True)
    else:
        w_in = logits_m0
    w_m0 = fwht_axis0(w_in)
    sq_m0 = np.sum(w_m0 ** 2, axis=1)
    nonconst_m0 = float(np.sum(sq_m0[1:]))
    cross_token_e = float(np.sum(sq_m0[CROSS_TOKEN_INPUT_MASK]))
    cross_token_ratio = float(cross_token_e / nonconst_m0) if nonconst_m0 > 1e-15 else 0.0

    test_idx_np = test_idx.detach().cpu().numpy()
    p0_all, p1_all = decode_predictions(cube, decoder_type)  # (256, 256)
    both_all = ((p0_all == y0_true[None, :]) & (p1_all == y1_true[None, :])).astype(np.float64)
    v1_all = (p1_all == y1_true[None, :]).astype(np.float64)

    v1_all_mean = np.mean(v1_all, axis=1)
    v1_te_mean = np.mean(v1_all[:, test_idx_np], axis=1)
    both_te_mean = np.mean(both_all[:, test_idx_np], axis=1)

    m0_diag = {
        "cross_token_energy_ratio": cross_token_ratio,
        "all256_acc_y0": float(np.mean(p0_all[0] == y0_true)),
        "all256_v1_empty": float(v1_all_mean[0]),
        "all256_both_acc": float(np.mean(both_all[0])),
        "test64_acc_y0": float(np.mean(p0_all[0, test_idx_np] == y0_true[test_idx_np])),
        "test64_v1_empty": float(v1_te_mean[0]),
        "test64_both_acc": float(both_te_mean[0]),
    }

    sh_te_v1 = decompose_skeleton_hole(v1_te_mean, thresh=SUFFICIENT_THRESH)
    sh_all_v1 = decompose_skeleton_hole(v1_all_mean, thresh=SUFFICIENT_THRESH)
    sh_te_both = decompose_skeleton_hole(both_te_mean, thresh=SUFFICIENT_THRESH)

    # Canonical head-mask Walsh spectrum on test-64 u1 score
    if decoder_type == "joint_four_class":
        centered_te = cube[:, test_idx_np, :] - cube[:, test_idx_np, :].mean(axis=2, keepdims=True)
        u1_te = np.einsum("mic,c->mi", centered_te, U1_CONTRAST)
    else:
        u1_te = cube[:, test_idx_np, 1]  # bit-1 logit directly

    w_head = fwht_axis0(u1_te)
    sq_head = np.sum(w_head ** 2, axis=1)
    e_by_q = np.array([float(np.sum(sq_head[POPCOUNT_8 == q])) for q in range(9)], dtype=np.float64)
    nonconst_q = float(np.sum(e_by_q[1:]))
    p_ge2_head = float(np.sum(e_by_q[2:]) / nonconst_q) if nonconst_q > 1e-15 else 0.0

    w_norm = float(np.sum(sq_head[WITHIN_PAIR_MASK])) / 12.0
    c_norm = float(np.sum(sq_head[CROSS_PAIR_MASK])) / 16.0
    h2_canonical = float(w_norm / (w_norm + c_norm)) if (w_norm + c_norm) > 1e-15 else 0.5

    return {
        "full_head_test64_both_acc": float(both_te_mean[255]),
        "full_head_test64_v1": float(v1_te_mean[255]),
        "Q_fiber_canonical": q_fiber,
        "P_ge2_head_te64_u1": p_ge2_head,
        "H2_canonical_te64_u1": h2_canonical,
        "k0_diagnostic": m0_diag,
        "skeleton_hole_test64_v1": sh_te_v1,
        "skeleton_hole_all256_v1": sh_all_v1,
        "skeleton_hole_test64_both": sh_te_both,
    }


def train_decoder_run(
    seed: int,
    decoder_type: str,
    backbone_init_state: dict[str, torch.Tensor],
    x_all: torch.Tensor,
    y_cls: torch.Tensor,
    y_bits: torch.Tensor,
    train_idx: torch.Tensor,
    test_idx: torch.Tensor,
    max_steps: int,
    atlas_steps: list[int],
) -> dict[str, Any]:
    set_seed(seed + (1000 if decoder_type == "independent_binary" else 0))
    device = x_all.device
    model = DecoderModel(decoder_type).to(device)
    model.backbone.load_state_dict(copy.deepcopy(backbone_init_state))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)

    # Identical subset mask RNG stream for both decoders on the same seed
    mask_rng = np.random.default_rng(seed + 100000)

    x_tr = x_all[train_idx]
    y_cls_tr, y_bits_tr = y_cls[train_idx], y_bits[train_idx]
    x_te = x_all[test_idx]
    y_cls_te = y_cls[test_idx].detach().cpu().numpy()
    y0_te = y_cls_te >> 1
    y1_te = y_cls_te & 1

    t0 = time.perf_counter()
    streak = 0
    sustained_step: int | None = None
    checkpoints: dict[str, Any] = {}
    eval_curve: list[dict[str, Any]] = []

    for step in range(1, max_steps + 1):
        model.train()
        opt.zero_grad()

        k_keep = 4 if int(mask_rng.integers(0, 2)) == 0 else 6
        chosen = mask_rng.choice(N_TOTAL_HEADS, size=k_keep, replace=False)
        m_vec = np.zeros(N_TOTAL_HEADS, dtype=np.float32)
        m_vec[chosen] = 1.0
        m_tensor = torch.from_numpy(m_vec).to(device)

        logits_full = model(x_tr)
        logits_sub = model(x_tr, m_tensor)

        if decoder_type == "joint_four_class":
            loss = 0.5 * F.cross_entropy(logits_full, y_cls_tr) + 0.5 * F.cross_entropy(logits_sub, y_cls_tr)
        else:
            loss = (
                0.5 * F.binary_cross_entropy_with_logits(logits_full, y_bits_tr)
                + 0.5 * F.binary_cross_entropy_with_logits(logits_sub, y_bits_tr)
            )
        loss.backward()
        opt.step()

        if step % EVAL_EVERY == 0 or step == max_steps:
            model.eval()
            with torch.no_grad():
                lg_te = model(x_te).detach().cpu().numpy()
            p0, p1 = decode_predictions(lg_te, decoder_type)
            both_acc = float(np.mean((p0 == y0_te) & (p1 == y1_te)))
            eval_curve.append({"step": step, "test_both_acc": both_acc})
            if both_acc >= SUSTAINED_ACC:
                streak += 1
                if streak >= SUSTAINED_STREAK and sustained_step is None:
                    sustained_step = step
            else:
                streak = 0

        if step in atlas_steps:
            checkpoints[f"step_{step}"] = evaluate_checkpoint(model, decoder_type, x_all, y_cls, test_idx)

    k1 = f"step_{atlas_steps[0]}"
    k2 = f"step_{atlas_steps[-1]}"
    c1, c2 = checkpoints[k1], checkpoints[k2]
    transition = {
        "from": k1,
        "to": k2,
        "delta_v1_empty_all256": c2["k0_diagnostic"]["all256_v1_empty"] - c1["k0_diagnostic"]["all256_v1_empty"],
        "k_min_pair": [c1["skeleton_hole_test64_v1"]["k_min"], c2["skeleton_hole_test64_v1"]["k_min"]],
        "delta_Q_fiber": c2["Q_fiber_canonical"] - c1["Q_fiber_canonical"],
        "delta_P_ge2_head": c2["P_ge2_head_te64_u1"] - c1["P_ge2_head_te64_u1"],
    }

    return {
        "seed": seed,
        "decoder_type": decoder_type,
        "sustained_generalization": sustained_step is not None,
        "sustained_step": sustained_step,
        "elapsed_sec": time.perf_counter() - t0,
        "checkpoints": checkpoints,
        "transition": transition,
        "eval_curve": eval_curve,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 12 Probe D (DECODER-PIVOT)")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test")
    args = parser.parse_args()

    self_test_skeleton_hole()
    print("[DECODER-PIVOT] Skeleton-Hole self-test PASS")

    max_steps = 40 if args.dry_run else MAX_STEPS
    atlas_steps = [20, 40] if args.dry_run else ATLAS_CHECKPOINTS
    primary_key = f"step_{atlas_steps[-1]}"
    seeds = [SEEDS[0]] if args.dry_run else SEEDS
    device = torch.device("cpu" if args.dry_run or not torch.cuda.is_available() else "cuda")

    x_all, y_cls, y_bits, train_idx, test_idx = build_task_r_dataset()
    x_all = x_all.to(device)
    y_cls = y_cls.to(device)
    y_bits = y_bits.to(device)
    train_idx = train_idx.to(device)
    test_idx = test_idx.to(device)

    runs: list[dict[str, Any]] = []
    backbone_match_ok = True
    for seed in seeds:
        set_seed(seed)
        bb = RoutingBackbone().to(device)
        bb_init = copy.deepcopy(bb.state_dict())
        norm_before = sum(float(v.detach().cpu().abs().sum().item()) for v in bb_init.values())

        r_joint = train_decoder_run(seed, "joint_four_class", bb_init, x_all, y_cls, y_bits, train_idx, test_idx, max_steps, atlas_steps)
        r_indep = train_decoder_run(seed, "independent_binary", bb_init, x_all, y_cls, y_bits, train_idx, test_idx, max_steps, atlas_steps)

        norm_after = sum(float(v.detach().cpu().abs().sum().item()) for v in bb_init.values())
        if abs(norm_before - norm_after) > 1e-12:
            backbone_match_ok = False
        runs.extend([r_joint, r_indep])

    if not backbone_match_ok:
        raise RuntimeError("Backbone initial state mutated across decoders!")

    # Score R11-P03..P06 at primary checkpoint (step 2000)
    indep_runs = [r for r in runs if r["decoder_type"] == "independent_binary"]
    p03_max_v1 = max(r["checkpoints"][primary_key]["k0_diagnostic"]["all256_v1_empty"] for r in indep_runs)
    p03_max_ratio = max(r["checkpoints"][primary_key]["k0_diagnostic"]["cross_token_energy_ratio"] for r in indep_runs)
    p03_pass = bool(p03_max_v1 <= 0.875 + 1e-12 and p03_max_ratio <= 1e-10)

    indep_high = [
        r for r in indep_runs
        if r["sustained_generalization"] and r["checkpoints"][primary_key]["full_head_test64_both_acc"] >= 0.95
    ]
    p04_hits = [
        r["seed"] for r in indep_high
        if r["checkpoints"][primary_key]["skeleton_hole_test64_v1"]["A_mid"] >= 0.90
    ]
    p04_pass = bool(len(p04_hits) >= 1)

    p05_hits = [
        r["seed"] for r in indep_high
        if (
            r["checkpoints"][primary_key]["skeleton_hole_test64_v1"]["R_k"][2] >= 0.75
            and r["checkpoints"][primary_key]["skeleton_hole_test64_v1"]["n_core"] == 0
        )
    ]
    p05_pass = bool(len(p05_hits) >= 1)

    p06_diffs: list[dict[str, Any]] = []
    for seed in seeds:
        rj = next(r for r in runs if r["seed"] == seed and r["decoder_type"] == "joint_four_class")
        ri = next(r for r in runs if r["seed"] == seed and r["decoder_type"] == "independent_binary")
        if (
            rj["sustained_generalization"]
            and ri["sustained_generalization"]
            and rj["checkpoints"][primary_key]["full_head_test64_both_acc"] >= 0.95
            and ri["checkpoints"][primary_key]["full_head_test64_both_acc"] >= 0.95
        ):
            vj = rj["checkpoints"][primary_key]["k0_diagnostic"]["all256_v1_empty"]
            vi = ri["checkpoints"][primary_key]["k0_diagnostic"]["all256_v1_empty"]
            p06_diffs.append({"seed": seed, "joint_v1_empty": vj, "indep_v1_empty": vi, "diff": vj - vi})
    p06_pass = bool(any(d["diff"] >= 0.10 for d in p06_diffs))

    out_dir = resolve_out_dir(args.dry_run)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "colab_sprint12_d_results.json"
    png_path = out_dir / "decoder_constrained_coalition_atlas.png"

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 11",
        "sprint": "Sprint 12",
        "probe": "Probe D (DECODER-PIVOT)",
        "dry_run": args.dry_run,
        "device": str(device),
        "primary_checkpoint": primary_key,
        "identical_backbone_init_verified": backbone_match_ok,
        "runs": runs,
        "predictions": {
            "R11-P03": {
                "category": "calibration",
                "pass": p03_pass,
                "status": "PASS" if p03_pass else "FAIL",
                "max_all256_v1_empty": p03_max_v1,
                "max_cross_token_ratio": p03_max_ratio,
            },
            "R11-P04": {
                "category": "exploration",
                "pass": p04_pass,
                "status": "CONFIRMED" if p04_pass else "FALSIFIED",
                "matching_seeds": p04_hits,
            },
            "R11-P05": {
                "category": "exploration",
                "pass": p05_pass,
                "status": "CONFIRMED" if p05_pass else "FALSIFIED",
                "matching_seeds": p05_hits,
            },
            "R11-P06": {
                "category": "exploration",
                "pass": p06_pass,
                "status": "CONFIRMED" if p06_pass else "FALSIFIED",
                "paired_diffs": p06_diffs,
            },
        },
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Plot decoder_constrained_coalition_atlas.png
    fig, axes = plt.subplots(1, len(seeds), figsize=(6.3 * len(seeds), 5.0), dpi=150, squeeze=False)
    ks = list(range(9))
    for idx, seed in enumerate(seeds):
        ax = axes[0, idx]
        rj = next(r for r in runs if r["seed"] == seed and r["decoder_type"] == "joint_four_class")
        ri = next(r for r in runs if r["seed"] == seed and r["decoder_type"] == "independent_binary")
        pj = rj["checkpoints"][primary_key]
        pi = ri["checkpoints"][primary_key]
        sj = pj["skeleton_hole_test64_v1"]
        si = pi["skeleton_hole_test64_v1"]

        ax.plot(ks, sj["R_k"], color="#4C78A8", marker="o", linewidth=2.0, label="joint_4class R_k")
        ax.plot(ks, sj["R_k_skeleton"], color="#4C78A8", linestyle="--", linewidth=1.3, label="joint_4class Skeleton")
        ax.fill_between(ks, sj["R_k"], sj["R_k_skeleton"], color="#4C78A8", alpha=0.15)

        ax.plot(ks, si["R_k"], color="#E45756", marker="s", linewidth=2.0, label="indep_binary R_k")
        ax.plot(ks, si["R_k_skeleton"], color="#E45756", linestyle="--", linewidth=1.3, label="indep_binary Skeleton")
        ax.fill_between(ks, si["R_k"], si["R_k_skeleton"], color="#E45756", alpha=0.15)

        note = (
            f"Joint4: v1(0)={pj['k0_diagnostic']['all256_v1_empty']:.3f}, k_min={sj['k_min']}, A_mid={sj['A_mid']:.2f}, D_h={sj['D_hole']:.2f}\n"
            f"Indep2: v1(0)={pi['k0_diagnostic']['all256_v1_empty']:.3f}, k_min={si['k_min']}, A_mid={si['A_mid']:.2f}, D_h={si['D_hole']:.2f}"
        )
        ax.set_title(f"Seed {seed} ({primary_key})\n{note}", fontsize=8.0)
        ax.set_xlabel("Retained Heads k")
        ax.set_ylabel("Sufficient Coalition Fraction R_k (v_1 >= 0.95)")
        ax.set_xticks(ks)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=7.0)

    fig.suptitle("DECODER-PIVOT: Joint 4-Class vs Independent Binary (Coalition Atlas)", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved: {json_path}")
    print(f"Saved: {png_path}")
    print(f"R11-P03={p03_pass} (max_v1_0={p03_max_v1:.4f}, ratio={p03_max_ratio:.3e})")
    print(f"R11-P04={p04_pass}, R11-P05={p05_pass}, R11-P06={p06_pass}")


if __name__ == "__main__":
    main()
