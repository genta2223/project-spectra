"""Project SPECTRA — Sprint 13 Colab GPU Experiment (`MECHANISM-RECONSTRUCTION`):
Cross-Token Mixing Projection, 1st/2nd-Order Mobius Reconstruction & Raw Logit Archival.

1) Trains Task R with `independent_binary` decoding (2-dim output, BCEWithLogitsLoss, threshold decoding)
   under subset coalition training (0.5*L_full + 0.5*L_masked, k in {4, 6}, max_steps=2000) across
   4 seeds: reference [5313, 5314] + new [5315, 5316].
2) Archives raw `(256, 256, 2)` float32 logit cubes for all 4 seeds into `raw_logits.npz`.
3) Verifies guard controls:
   - k=0 cross-token mixed Walsh ratio <= 1e-10 and full-256 v_1(empty) <= 0.875
   - 8th-order (full) Mobius expansion recovers raw logit cube with max abs error < 1e-4.
4) Evaluates full-256 layerwise single/pair sufficiency, cross-token mixing projection Pi_mix z_S
   alignment rho(S)/beta(S) with Y_mix = A*(B_0 - B_1)/2, pairwise cosine similarity of single-head
   mixing vectors M_i, and leakage-free 1st/2nd-order Mobius reconstructions (J_1, J_2, eps_1, eps_2).
5) Auto-scores R12-P03..P06 and plots `coalition_reconstruction_atlas.png`.

Strictly obeys `AST assert == 0`.
"""

from __future__ import annotations

import argparse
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

REF_SEEDS = [5313, 5314]
NEW_SEEDS = [5315, 5316]
ALL_SEEDS = REF_SEEDS + NEW_SEEDS
D_MODEL = 64
N_LAYERS = 2
N_HEADS = 4
N_TOTAL_HEADS = N_LAYERS * N_HEADS  # 8
N_MASKS = 1 << N_TOTAL_HEADS  # 256
LR = 0.0015
WD = 1.0
MAX_STEPS = 2000
EVAL_EVERY = 100
SUSTAINED_ACC = 0.95
SUSTAINED_STREAK = 5
SUFFICIENT_THRESH = 0.95

POPCOUNT_8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)
COMB_8 = [math.comb(8, k) for k in range(9)]
CROSS_TOKEN_INPUT_MASK = np.array(
    [((x & 0xF0) != 0) and ((x & 0x0F) != 0) for x in range(256)],
    dtype=bool,
)


def resolve_out_dir(dry_run: bool) -> Path:
    if dry_run:
        return Path("/tmp/spectra_sprint13_dry_run") if os.name != "nt" else Path("results/sprint13_colab/probe_d_dry_run")
    drive_root = Path("/content/drive/MyDrive/project-spectra/results/sprint13_colab/probe_d")
    if Path("/content/drive/MyDrive").exists():
        return drive_root
    return Path("results/sprint13_colab/probe_d")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fwht_axis0(arr: np.ndarray) -> np.ndarray:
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


def mobius_transform_axis0(arr: np.ndarray) -> np.ndarray:
    """Vectorized Fast Mobius Transform along axis 0 (length 256)."""
    mu = arr.astype(np.float64, copy=True)
    for bit in range(8):
        step = 1 << bit
        mu = mu.reshape(-1, 2, step, *arr.shape[1:])
        mu[:, 1] = mu[:, 1] - mu[:, 0]
        mu = mu.reshape(256, *arr.shape[1:])
    return mu


def mobius_reconstruct_axis0(mu: np.ndarray, max_order: int) -> np.ndarray:
    """Vectorized Fast Zeta Transform of truncated Mobius coefficients (|T| <= max_order)."""
    rec = np.zeros_like(mu, dtype=np.float64)
    keep = POPCOUNT_8 <= max_order
    rec[keep] = mu[keep]
    for bit in range(8):
        step = 1 << bit
        rec = rec.reshape(-1, 2, step, *mu.shape[1:])
        rec[:, 1] = rec[:, 1] + rec[:, 0]
        rec = rec.reshape(256, *mu.shape[1:])
    return rec


def self_test_mobius_8() -> None:
    rng = np.random.default_rng(130013)
    x = rng.normal(size=(256, 16))
    mu = mobius_transform_axis0(x)
    rec8 = mobius_reconstruct_axis0(mu, 8)
    err = float(np.max(np.abs(rec8 - x)))
    if err > 1e-11:
        raise RuntimeError(f"8th-order Mobius self-test failed: max_err={err}")


def project_cross_token_mix(z_256: np.ndarray) -> np.ndarray:
    """Apply Pi_mix z(a,b) = z(a,b) - E_b z - E_a z + E_{a,b} z on axis -1 (length 256 = 16x16)."""
    orig_shape = z_256.shape
    g = z_256.reshape(*orig_shape[:-1], 16, 16)
    g_mix = (
        g
        - g.mean(axis=-1, keepdims=True)
        - g.mean(axis=-2, keepdims=True)
        + g.mean(axis=(-2, -1), keepdims=True)
    )
    return g_mix.reshape(orig_shape)


def decompose_coalitions(v_by_mask: np.ndarray, thresh: float = SUFFICIENT_THRESH) -> dict[str, Any]:
    suff = v_by_mask >= thresh
    min_masks: list[int] = []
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

    up_m = np.zeros(256, dtype=bool)
    for s in range(256):
        for m in min_masks:
            if (s & m) == m:
                up_m[s] = True
                break
    hole = up_m & (~suff)
    up_cnt = int(np.sum(up_m))
    d_hole = float(np.sum(hole) / up_cnt) if up_cnt > 0 else 0.0
    r_k = [float(np.sum(suff[POPCOUNT_8 == k]) / COMB_8[k]) for k in range(9)]
    a_mid = float((r_k[4] + r_k[5] + r_k[6]) / 3.0)
    if min_masks:
        core_mask = 255
        for m in min_masks:
            core_mask &= m
        k_core = [h for h in range(8) if (core_mask >> h) & 1]
    else:
        k_core = []
    return {
        "k_min": min((int(POPCOUNT_8[m]) for m in min_masks), default=None),
        "N_min": len(min_masks),
        "n_core": len(k_core),
        "K_core": k_core,
        "D_hole": d_hole,
        "A_mid": a_mid,
        "R_k": r_k,
        "suff_bool": suff,
    }


def jaccard_on_subset(pred: np.ndarray, truth: np.ndarray, mask_bool: np.ndarray) -> float:
    p = pred[mask_bool]
    t = truth[mask_bool]
    inter = int(np.sum(p & t))
    union = int(np.sum(p | t))
    return float(inter / union) if union > 0 else 1.0


def build_task_r_dataset() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    feats = np.zeros((256, 2, 4), dtype=np.float32)
    y_bits = np.zeros((256, 2), dtype=np.float32)
    y_mix = np.zeros(256, dtype=np.float64)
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
        y_bits[idx, 0] = float(y0)
        y_bits[idx, 1] = float(y1)

        a_pm = 2.0 * a_bits[0] - 1.0
        b0_pm = 2.0 * b_bits[0] - 1.0
        b1_pm = 2.0 * b_bits[1] - 1.0
        y_mix[idx] = 0.5 * a_pm * (b0_pm - b1_pm)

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
        torch.from_numpy(y_bits),
        torch.tensor(sorted(train_idx), dtype=torch.long),
        torch.tensor(sorted(test_idx), dtype=torch.long),
        y_mix,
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


class BinaryRoutingTransformer(nn.Module):
    def __init__(self, d_model: int = D_MODEL, n_layers: int = N_LAYERS, n_heads: int = N_HEADS) -> None:
        super().__init__()
        self.bit_proj = nn.Linear(4, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 2, d_model) * 0.02)
        self.blocks = nn.ModuleList([RoutingBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 2)

    def forward(self, x_bits: torch.Tensor, full_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.bit_proj(x_bits) + self.pos_emb
        for li, blk in enumerate(self.blocks):
            hm = None if full_mask is None else full_mask[li * N_HEADS : (li + 1) * N_HEADS]
            h = blk(h, hm)
        return self.head(self.ln_f(h).mean(dim=1))


@torch.no_grad()
def analyze_seed_model(
    model: BinaryRoutingTransformer,
    x_all: torch.Tensor,
    y_bits: torch.Tensor,
    test_idx: torch.Tensor,
    y_mix: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray]:
    model.eval()
    device = x_all.device
    masks = torch.tensor(
        [[(m >> h) & 1 for h in range(N_TOTAL_HEADS)] for m in range(N_MASKS)],
        dtype=torch.float32,
        device=device,
    )

    cube = np.zeros((256, 256, 2), dtype=np.float32)
    for m_idx in range(256):
        cube[m_idx] = model(x_all, masks[m_idx]).detach().cpu().numpy()

    y_np = y_bits.detach().cpu().numpy().astype(np.int64)
    y0_true = y_np[:, 0]
    y1_true = y_np[:, 1]
    test_idx_np = test_idx.detach().cpu().numpy()

    # Guard 1: k=0 cross-token Walsh ratio & v1(0)
    w_m0 = fwht_axis0(cube[0].astype(np.float64))
    sq_m0 = np.sum(w_m0 ** 2, axis=1)
    nonconst_m0 = float(np.sum(sq_m0[1:]))
    cross_ratio_m0 = float(np.sum(sq_m0[CROSS_TOKEN_INPUT_MASK]) / nonconst_m0) if nonconst_m0 > 1e-15 else 0.0

    # Accuracies & full-256 coalition decomposition
    z1 = cube[:, :, 1].astype(np.float64)  # (256 masks, 256 inputs)
    p0 = (cube[:, :, 0] > 0.0).astype(np.int64)
    p1 = (z1 > 0.0).astype(np.int64)
    v1_all = np.mean(p1 == y1_true[None, :], axis=1)
    both_te = np.mean((p0[:, test_idx_np] == y0_true[None, test_idx_np]) & (p1[:, test_idx_np] == y1_true[None, test_idx_np]), axis=1)

    coal = decompose_coalitions(v1_all, thresh=SUFFICIENT_THRESH)
    suff_true = coal.pop("suff_bool")

    # Layerwise single & pair sufficiency (full-256)
    l0_single = [bool(suff_true[1 << h]) for h in range(4)]
    l1_single = [bool(suff_true[1 << h]) for h in range(4, 8)]
    l0_pairs = [bool(suff_true[(1 << i) | (1 << j)]) for i in range(4) for j in range(i + 1, 4)]
    l1_pairs = [bool(suff_true[(1 << i) | (1 << j)]) for i in range(4, 8) for j in range(i + 1, 8)]
    cross_pairs = [bool(suff_true[(1 << i) | (1 << j)]) for i in range(4) for j in range(4, 8)]
    layerwise = {
        "L0_single_rate": float(np.mean(l0_single)),
        "L1_single_rate": float(np.mean(l1_single)),
        "L0_pair_rate": float(np.mean(l0_pairs)),
        "L1_pair_rate": float(np.mean(l1_pairs)),
        "cross_pair_rate": float(np.mean(cross_pairs)),
        "L0_single_flags": l0_single,
        "L1_single_flags": l1_single,
    }

    # Cross-token mixing projection Pi_mix z_S
    z1_mix = project_cross_token_mix(z1)  # (256 masks, 256 inputs)
    y_mix_norm = float(np.linalg.norm(y_mix))
    y_mix_sq = y_mix_norm * y_mix_norm

    def rho_beta(vec: np.ndarray) -> tuple[float, float]:
        vn = float(np.linalg.norm(vec))
        dot = float(np.dot(vec, y_mix))
        rho = (dot / (vn * y_mix_norm)) if vn > 1e-12 else 0.0
        beta = dot / y_mix_sq
        return rho, beta

    rho_full, beta_full = rho_beta(z1_mix[255])
    single_mix_vecs = np.stack([z1_mix[1 << h] for h in range(8)], axis=0)  # (8, 256)
    single_rho_beta = [rho_beta(single_mix_vecs[h]) for h in range(8)]
    norms = np.linalg.norm(single_mix_vecs, axis=1, keepdims=True)
    cos_mat = (single_mix_vecs @ single_mix_vecs.T) / np.maximum(norms @ norms.T, 1e-12)

    # Guard 2 & Mobius 1st/2nd/8th-order reconstruction on z1
    mu = mobius_transform_axis0(z1)
    rec1 = mobius_reconstruct_axis0(mu, 1)
    rec2 = mobius_reconstruct_axis0(mu, 2)
    rec8 = mobius_reconstruct_axis0(mu, 8)
    mobius8_max_err = float(np.max(np.abs(rec8 - z1)))

    v1_rec1 = np.mean((rec1 > 0.0).astype(np.int64) == y1_true[None, :], axis=1)
    v1_rec2 = np.mean((rec2 > 0.0).astype(np.int64) == y1_true[None, :], axis=1)
    suff_rec1 = v1_rec1 >= SUFFICIENT_THRESH
    suff_rec2 = v1_rec2 >= SUFFICIENT_THRESH

    r_k_rec1 = [float(np.sum(suff_rec1[POPCOUNT_8 == k]) / COMB_8[k]) for k in range(9)]
    r_k_rec2 = [float(np.sum(suff_rec2[POPCOUNT_8 == k]) / COMB_8[k]) for k in range(9)]

    rec1_mix = project_cross_token_mix(rec1)
    rec2_mix = project_cross_token_mix(rec2)

    m_all = np.ones(256, dtype=bool)
    m_ge2 = POPCOUNT_8 >= 2
    m_ge3 = POPCOUNT_8 >= 3

    def mix_rel_err(rec_m: np.ndarray, mask_b: np.ndarray) -> float:
        denom = float(np.linalg.norm(z1_mix[mask_b]))
        if denom < 1e-12:
            return 0.0
        return float(np.linalg.norm(rec_m[mask_b] - z1_mix[mask_b]) / denom)

    recon_metrics = {
        "mobius8_max_abs_err": mobius8_max_err,
        "J1_all": jaccard_on_subset(suff_rec1, suff_true, m_all),
        "J2_all": jaccard_on_subset(suff_rec2, suff_true, m_all),
        "J1_ge2": jaccard_on_subset(suff_rec1, suff_true, m_ge2),
        "eps1_ge2": mix_rel_err(rec1_mix, m_ge2),
        "J1_ge3": jaccard_on_subset(suff_rec1, suff_true, m_ge3),
        "J2_ge3": jaccard_on_subset(suff_rec2, suff_true, m_ge3),
        "eps1_ge3": mix_rel_err(rec1_mix, m_ge3),
        "eps2_ge3": mix_rel_err(rec2_mix, m_ge3),
        "R_k_rec1": r_k_rec1,
        "R_k_rec2": r_k_rec2,
    }

    report = {
        "full_head_test64_both_acc": float(both_te[255]),
        "full_head_all256_v1": float(v1_all[255]),
        "k0_v1_all256": float(v1_all[0]),
        "k0_cross_token_ratio": cross_ratio_m0,
        "coalitions_all256": coal,
        "layerwise_all256": layerwise,
        "mixing_projection": {
            "full_rho": rho_full,
            "full_beta": beta_full,
            "single_head_rho": [rb[0] for rb in single_rho_beta],
            "single_head_beta": [rb[1] for rb in single_rho_beta],
            "single_head_cosine_matrix": cos_mat.tolist(),
        },
        "mobius_reconstruction": recon_metrics,
    }
    return report, cube


def train_seed(
    seed: int,
    x_all: torch.Tensor,
    y_bits: torch.Tensor,
    train_idx: torch.Tensor,
    test_idx: torch.Tensor,
    y_mix: np.ndarray,
    max_steps: int,
) -> tuple[dict[str, Any], np.ndarray]:
    set_seed(seed)
    device = x_all.device
    model = BinaryRoutingTransformer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    mask_rng = np.random.default_rng(seed + 100000)

    x_tr, y_tr = x_all[train_idx], y_bits[train_idx]
    x_te = x_all[test_idx]
    y_te_np = y_bits[test_idx].detach().cpu().numpy().astype(np.int64)

    t0 = time.perf_counter()
    streak = 0
    sustained_step: int | None = None

    for step in range(1, max_steps + 1):
        model.train()
        opt.zero_grad()
        k_keep = 4 if int(mask_rng.integers(0, 2)) == 0 else 6
        chosen = mask_rng.choice(N_TOTAL_HEADS, size=k_keep, replace=False)
        m_vec = np.zeros(N_TOTAL_HEADS, dtype=np.float32)
        m_vec[chosen] = 1.0
        m_tensor = torch.from_numpy(m_vec).to(device)

        loss = (
            0.5 * F.binary_cross_entropy_with_logits(model(x_tr), y_tr)
            + 0.5 * F.binary_cross_entropy_with_logits(model(x_tr, m_tensor), y_tr)
        )
        loss.backward()
        opt.step()

        if step % EVAL_EVERY == 0 or step == max_steps:
            model.eval()
            with torch.no_grad():
                lg = model(x_te).detach().cpu().numpy()
            pred = (lg > 0.0).astype(np.int64)
            both_acc = float(np.mean((pred[:, 0] == y_te_np[:, 0]) & (pred[:, 1] == y_te_np[:, 1])))
            if both_acc >= SUSTAINED_ACC:
                streak += 1
                if streak >= SUSTAINED_STREAK and sustained_step is None:
                    sustained_step = step
            else:
                streak = 0

    report, cube = analyze_seed_model(model, x_all, y_bits, test_idx, y_mix)
    return {
        "seed": seed,
        "seed_group": "ref" if seed in REF_SEEDS else "new",
        "sustained_generalization": sustained_step is not None,
        "sustained_step": sustained_step,
        "elapsed_sec": time.perf_counter() - t0,
        **report,
    }, cube


def main() -> None:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 13 Probe D (MECHANISM-RECONSTRUCTION)")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test")
    args = parser.parse_args()

    self_test_mobius_8()
    print("[MECHANISM-RECONSTRUCTION] 8th-order Mobius self-test PASS")

    max_steps = 40 if args.dry_run else MAX_STEPS
    seeds = [REF_SEEDS[0], NEW_SEEDS[0]] if args.dry_run else ALL_SEEDS
    device = torch.device("cpu" if args.dry_run or not torch.cuda.is_available() else "cuda")

    x_all, y_bits, train_idx, test_idx, y_mix = build_task_r_dataset()
    x_all = x_all.to(device)
    y_bits = y_bits.to(device)
    train_idx = train_idx.to(device)
    test_idx = test_idx.to(device)

    runs: list[dict[str, Any]] = []
    cubes: dict[str, np.ndarray] = {}
    for seed in seeds:
        run_info, cube = train_seed(seed, x_all, y_bits, train_idx, test_idx, y_mix, max_steps)
        runs.append(run_info)
        cubes[f"seed_{seed}"] = cube

    # Verify guard controls across all runs
    max_k0_v1 = max(r["k0_v1_all256"] for r in runs)
    max_k0_ratio = max(r["k0_cross_token_ratio"] for r in runs)
    max_m8_err = max(r["mobius_reconstruction"]["mobius8_max_abs_err"] for r in runs)
    guards_ok = bool(max_k0_v1 <= 0.875 + 1e-12 and max_k0_ratio <= 1e-10 and max_m8_err < 1e-4)

    # Score R12-P03..P06
    eval_runs = [r for r in runs if r["sustained_generalization"] and r["full_head_test64_both_acc"] >= 0.95]
    eval_new = [r for r in eval_runs if r["seed"] in NEW_SEEDS]

    p03_hits = [
        r["seed"] for r in eval_new
        if r["coalitions_all256"]["A_mid"] >= 0.90 and r["coalitions_all256"]["n_core"] == 0
    ]
    p04_hits = [
        r["seed"] for r in eval_new
        if (r["layerwise_all256"]["L1_single_rate"] - r["layerwise_all256"]["L0_single_rate"]) >= 0.25
    ]
    p05_hits = [
        r["seed"] for r in eval_runs
        if r["mobius_reconstruction"]["J1_ge2"] >= 0.85
    ]
    p06_hits = []
    for r in eval_runs:
        mr = r["mobius_reconstruction"]
        dj = mr["J2_ge3"] - mr["J1_ge3"]
        eps_red = (1.0 - mr["eps2_ge3"] / mr["eps1_ge3"]) if mr["eps1_ge3"] > 1e-12 else 0.0
        if dj >= 0.10 and eps_red >= 0.25:
            p06_hits.append({"seed": r["seed"], "delta_J_ge3": dj, "eps_rel_reduction": eps_red})

    out_dir = resolve_out_dir(args.dry_run)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "colab_sprint13_d_results.json"
    png_path = out_dir / "coalition_reconstruction_atlas.png"
    npz_path = out_dir / "raw_logits.npz"

    np.savez_compressed(npz_path, **cubes)

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 12",
        "sprint": "Sprint 13",
        "probe": "Probe D (MECHANISM-RECONSTRUCTION)",
        "dry_run": args.dry_run,
        "device": str(device),
        "guards": {
            "pass": guards_ok,
            "max_k0_v1_all256": max_k0_v1,
            "max_k0_cross_token_ratio": max_k0_ratio,
            "max_mobius8_abs_err": max_m8_err,
        },
        "runs": runs,
        "predictions": {
            "R12-P03": {"category": "exploration", "pass": bool(len(p03_hits) >= 1), "matching_seeds": p03_hits},
            "R12-P04": {"category": "exploration", "pass": bool(len(p04_hits) >= 1), "matching_seeds": p04_hits},
            "R12-P05": {"category": "exploration", "pass": bool(len(p05_hits) >= 1), "matching_seeds": p05_hits},
            "R12-P06": {"category": "exploration", "pass": bool(len(p06_hits) >= 1), "matching_seeds": p06_hits},
        },
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Plot coalition_reconstruction_atlas.png (2x2 or 1x2)
    n_runs = len(runs)
    ncols = 2
    nrows = math.ceil(n_runs / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.0 * ncols, 4.6 * nrows), dpi=150)
    axes_list = np.atleast_1d(axes).ravel().tolist()
    ks = list(range(9))

    for ax, r in zip(axes_list, runs):
        c = r["coalitions_all256"]
        mr = r["mobius_reconstruction"]
        ax.plot(ks, c["R_k"], color="black", marker="o", linewidth=2.2, label="Measured R_k")
        ax.plot(ks, mr["R_k_rec1"], color="#1f77b4", linestyle="--", marker="s", markersize=4, linewidth=1.8, label="1st-order Mobius R_k")
        ax.plot(ks, mr["R_k_rec2"], color="#ff7f0e", linestyle="--", marker="^", markersize=4, linewidth=1.8, label="2nd-order Mobius R_k")
        ax.set_title(
            f"Seed {r['seed']} ({r['seed_group']}, te={r['full_head_test64_both_acc']:.2f})\n"
            f"J1(|S|>=2)={mr['J1_ge2']:.3f}, J1/J2(|S|>=3)={mr['J1_ge3']:.3f}/{mr['J2_ge3']:.3f}, "
            f"eps1/2={mr['eps1_ge3']:.2f}/{mr['eps2_ge3']:.2f}",
            fontsize=8.2,
        )
        ax.set_xlabel("Retained Heads k")
        ax.set_ylabel("Sufficient Fraction R_k (all-256 v1>=0.95)")
        ax.set_xticks(ks)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=7.5)

    fig.suptitle("MECHANISM-RECONSTRUCTION: Measured vs 1st/2nd-Order Mobius Coalition Atlas", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved: {json_path}")
    print(f"Saved: {png_path}")
    print(f"Saved: {npz_path}")
    print(f"Guards PASS={guards_ok} (max_k0_v1={max_k0_v1:.4f}, ratio={max_k0_ratio:.3e}, m8_err={max_m8_err:.3e})")
    print(f"R12-P03={payload['predictions']['R12-P03']['pass']}, R12-P04={payload['predictions']['R12-P04']['pass']}, R12-P05={payload['predictions']['R12-P05']['pass']}, R12-P06={payload['predictions']['R12-P06']['pass']}")


if __name__ == "__main__":
    main()
