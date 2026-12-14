"""Project SPECTRA — Sprint 14 Colab GPU Experiment (`HOMOGENEITY-CONTROL`):
Causal Test of Subset Coalition Training on Functional Homogenization & Amplitude Spread.

1) Trains Task R with `independent_binary` decoding (2-dim output, BCEWithLogitsLoss, threshold decoding)
   on new seeds [5317, 5318] from identical initial weights under 2 conditions (4 runs total, max_steps=2000):
     - baseline:           L = BCE_full
     - coalition_training: L = 0.5 * BCE_full + 0.5 * BCE_masked (k in {4, 6}, no inverse-prob scaling)
2) Tracks sparse 10-mask diagnostics at steps [500, 1000, 2000]:
   valid-norm head count (||d_i^mix|| >= 1e-3 ||M_full||), C_mean over valid pairs, target amplitudes b_i
   (sign convention T_mix = -A*(B_0 - B_1)/2), b_min_rel, N_eff = (sum |b_i|)^2 / sum b_i^2, neg count.
3) At step 2000: archives raw `(256, 256, 2)` float32 cubes into `raw_logits.npz`, computes full-256
   coalition metrics (A_mid, R_k, k_min, N_min, n_core, D_hole), k=0 additive separation check,
   and 1-parameter multiplicative saturation fit (37 masks -> 219 held-out masks).
4) Auto-scores R13-P04..P06 and plots `functional_homogenization_dynamics.png`.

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

SEEDS = [5317, 5318]
D_MODEL = 64
N_LAYERS = 2
N_HEADS = 4
N_TOTAL_HEADS = N_LAYERS * N_HEADS  # 8
N_MASKS = 1 << N_TOTAL_HEADS  # 256
LR = 0.0015
WD = 1.0
MAX_STEPS = 2000
EVAL_EVERY = 100
SPARSE_CHECKPOINTS = [500, 1000, 2000]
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
        return Path("/tmp/spectra_sprint14_dry_run") if os.name != "nt" else Path("results/sprint14_colab/probe_d_dry_run")
    drive_root = Path("/content/drive/MyDrive/project-spectra/results/sprint14_colab/probe_d")
    if Path("/content/drive/MyDrive").exists():
        return drive_root
    return Path("results/sprint14_colab/probe_d")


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


def project_cross_token_mix(z_256: np.ndarray) -> np.ndarray:
    orig_shape = z_256.shape
    g = z_256.reshape(*orig_shape[:-1], 16, 16)
    g_mix = (
        g
        - g.mean(axis=-1, keepdims=True)
        - g.mean(axis=-2, keepdims=True)
        + g.mean(axis=(-2, -1), keepdims=True)
    )
    return g_mix.reshape(orig_shape)


def predict_saturation_all256(b_single: np.ndarray, eta: float) -> np.ndarray:
    out = np.zeros(256, dtype=np.float64)
    for s in range(256):
        if abs(eta) < 1e-14:
            out[s] = sum(b_single[i] for i in range(8) if (s >> i) & 1)
        else:
            prod = 1.0
            for i in range(8):
                if (s >> i) & 1:
                    prod *= (1.0 - eta * b_single[i])
            out[s] = (1.0 - prod) / eta
    return out


def evaluate_saturation_from_cube(z1: np.ndarray, t_mix: np.ndarray) -> dict[str, Any]:
    m_mat = project_cross_token_mix(z1)
    t_sq = float(np.dot(t_mix, t_mix))
    b_all = (m_mat @ t_mix) / t_sq
    b_single = np.array([float(b_all[1 << i]) for i in range(8)], dtype=np.float64)

    num = 0.0
    den = 0.0
    for i in range(8):
        for j in range(i + 1, 8):
            bij = float(b_all[(1 << i) | (1 << j)])
            diff = b_single[i] + b_single[j] - bij
            prod = b_single[i] * b_single[j]
            num += diff * prod
            den += prod * prod
    eta_raw = (num / den) if den > 1e-18 else 0.0
    max_bi = float(np.max(b_single))
    upper = (1.0 / max_bi - 1e-12) if max_bi > 0.0 else 1e6
    eta_hat = float(np.clip(eta_raw, 0.0, max(0.0, upper)))

    b_add = np.array([sum(b_single[i] for i in range(8) if (s >> i) & 1) for s in range(256)], dtype=np.float64)
    b_sat = predict_saturation_all256(b_single, eta_hat)

    m_ge3 = POPCOUNT_8 >= 3
    norm_ge3 = float(np.linalg.norm(b_all[m_ge3]))
    eps_add = float(np.linalg.norm(b_add[m_ge3] - b_all[m_ge3]) / max(norm_ge3, 1e-12))
    eps_sat = float(np.linalg.norm(b_sat[m_ge3] - b_all[m_ge3]) / max(norm_ge3, 1e-12))

    e_mat = m_mat - np.outer(b_all, t_mix)
    d_dir = float(np.sum(e_mat[m_ge3] ** 2) / max(float(np.sum(m_mat[m_ge3] ** 2)), 1e-15))
    svals = np.linalg.svd(m_mat, compute_uv=False)
    svd_r1 = float((svals[0] ** 2) / max(float(np.sum(svals ** 2)), 1e-15))

    return {
        "eta_hat": eta_hat,
        "eps_b_add_ge3": eps_add,
        "eps_b_sat_ge3": eps_sat,
        "sat_rel_reduction_vs_add": float(1.0 - eps_sat / eps_add) if eps_add > 1e-12 else 0.0,
        "D_direction_ge3": d_dir,
        "svd_rank1_share": svd_r1,
    }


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
    }


def build_task_r_dataset() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    feats = np.zeros((256, 2, 4), dtype=np.float32)
    y_bits = np.zeros((256, 2), dtype=np.float32)
    t_mix = np.zeros(256, dtype=np.float64)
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
        t_mix[idx] = -0.5 * a_pm * (b0_pm - b1_pm)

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
        t_mix,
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
def evaluate_sparse_10masks(model: BinaryRoutingTransformer, x_all: torch.Tensor, t_mix: np.ndarray) -> dict[str, Any]:
    """Evaluate 10 masks (empty, 8 singletons, full) for functional homogenization & amplitude spread."""
    model.eval()
    device = x_all.device
    t_sq = float(np.dot(t_mix, t_mix))

    def get_z1(mask_int: int) -> np.ndarray:
        m_vec = torch.tensor([(mask_int >> h) & 1 for h in range(8)], dtype=torch.float32, device=device)
        return model(x_all, m_vec)[:, 1].detach().cpu().numpy().astype(np.float64)

    z0 = get_z1(0)
    z_full = get_z1(255)
    m_full = project_cross_token_mix(z_full)
    m_full_norm = float(np.linalg.norm(m_full))
    b_full = float(np.dot(m_full, t_mix) / t_sq)

    d_vecs = np.zeros((8, 256), dtype=np.float64)
    norms = np.zeros(8, dtype=np.float64)
    b_single = np.zeros(8, dtype=np.float64)
    for h in range(8):
        zh = get_z1(1 << h)
        dh = project_cross_token_mix(zh - z0)
        d_vecs[h] = dh
        norms[h] = float(np.linalg.norm(dh))
        b_single[h] = float(np.dot(dh, t_mix) / t_sq)

    valid_thresh = 1e-3 * m_full_norm
    valid_heads = [h for h in range(8) if norms[h] >= valid_thresh]
    pair_cos: list[float] = []
    for idx_a in range(len(valid_heads)):
        for idx_b in range(idx_a + 1, len(valid_heads)):
            ha, hb = valid_heads[idx_a], valid_heads[idx_b]
            pair_cos.append(float(np.dot(d_vecs[ha], d_vecs[hb]) / (norms[ha] * norms[hb])))
    c_mean = float(np.mean(pair_cos)) if pair_cos else 0.0

    sum_abs = float(np.sum(np.abs(b_single)))
    sum_sq = float(np.sum(b_single ** 2))
    n_eff = float((sum_abs ** 2) / sum_sq) if sum_sq > 1e-18 else 0.0
    b_min_rel = float(np.min(b_single) / b_full) if abs(b_full) > 1e-12 else 0.0
    neg_count = int(np.sum(b_single < 0.0))

    return {
        "valid_head_count": len(valid_heads),
        "all_8_valid": bool(len(valid_heads) == 8),
        "C_mean": c_mean,
        "b_full": b_full,
        "b_single": b_single.tolist(),
        "b_min_rel": b_min_rel,
        "N_eff": n_eff,
        "neg_amplitude_count": neg_count,
    }


@torch.no_grad()
def evaluate_full_256(
    model: BinaryRoutingTransformer,
    x_all: torch.Tensor,
    y_bits: torch.Tensor,
    test_idx: torch.Tensor,
    t_mix: np.ndarray,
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
    test_idx_np = test_idx.detach().cpu().numpy()
    p0 = (cube[:, :, 0] > 0.0).astype(np.int64)
    p1 = (cube[:, :, 1] > 0.0).astype(np.int64)
    v1_all = np.mean(p1 == y_np[None, :, 1], axis=1)
    both_te_full = float(np.mean((p0[255, test_idx_np] == y_np[test_idx_np, 0]) & (p1[255, test_idx_np] == y_np[test_idx_np, 1])))

    w_m0 = fwht_axis0(cube[0].astype(np.float64))
    sq_m0 = np.sum(w_m0 ** 2, axis=1)
    nonconst_m0 = float(np.sum(sq_m0[1:]))
    cross_ratio_m0 = float(np.sum(sq_m0[CROSS_TOKEN_INPUT_MASK]) / max(nonconst_m0, 1e-15))

    coal = decompose_coalitions(v1_all, thresh=SUFFICIENT_THRESH)
    sat = evaluate_saturation_from_cube(cube[:, :, 1].astype(np.float64), t_mix)

    return {
        "full_head_test64_both_acc": both_te_full,
        "k0_v1_all256": float(v1_all[0]),
        "k0_cross_token_ratio": cross_ratio_m0,
        "coalitions_all256": coal,
        "saturation_37_to_219": sat,
    }, cube


def train_condition(
    seed: int,
    condition: str,
    init_state: dict[str, torch.Tensor],
    x_all: torch.Tensor,
    y_bits: torch.Tensor,
    train_idx: torch.Tensor,
    test_idx: torch.Tensor,
    t_mix: np.ndarray,
    max_steps: int,
    sparse_steps: list[int],
) -> tuple[dict[str, Any], np.ndarray]:
    device = x_all.device
    model = BinaryRoutingTransformer().to(device)
    model.load_state_dict(copy.deepcopy(init_state))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    mask_rng = np.random.default_rng(seed + 100000)

    x_tr, y_tr = x_all[train_idx], y_bits[train_idx]
    x_te = x_all[test_idx]
    y_te_np = y_bits[test_idx].detach().cpu().numpy().astype(np.int64)

    t0 = time.perf_counter()
    forward_passes = 0
    streak = 0
    sustained_step: int | None = None
    sparse_history: dict[str, Any] = {}

    for step in range(1, max_steps + 1):
        model.train()
        opt.zero_grad()
        logits_full = model(x_tr)
        forward_passes += 1
        loss_full = F.binary_cross_entropy_with_logits(logits_full, y_tr)

        if condition == "coalition_training":
            k_keep = 4 if int(mask_rng.integers(0, 2)) == 0 else 6
            chosen = mask_rng.choice(N_TOTAL_HEADS, size=k_keep, replace=False)
            m_vec = np.zeros(N_TOTAL_HEADS, dtype=np.float32)
            m_vec[chosen] = 1.0
            m_tensor = torch.from_numpy(m_vec).to(device)
            logits_sub = model(x_tr, m_tensor)
            forward_passes += 1
            loss = 0.5 * loss_full + 0.5 * F.binary_cross_entropy_with_logits(logits_sub, y_tr)
        else:
            loss = loss_full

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

        if step in sparse_steps:
            sparse_history[f"step_{step}"] = evaluate_sparse_10masks(model, x_all, t_mix)

    full_report, cube = evaluate_full_256(model, x_all, y_bits, test_idx, t_mix)
    return {
        "seed": seed,
        "condition": condition,
        "sustained_generalization": sustained_step is not None,
        "sustained_step": sustained_step,
        "elapsed_sec": time.perf_counter() - t0,
        "train_forward_passes": forward_passes,
        "sparse_history": sparse_history,
        "final_full256": full_report,
    }, cube


def main() -> None:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 14 Probe D (HOMOGENEITY-CONTROL)")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test")
    args = parser.parse_args()

    max_steps = 40 if args.dry_run else MAX_STEPS
    sparse_steps = [10, 20, 40] if args.dry_run else SPARSE_CHECKPOINTS
    final_key = f"step_{sparse_steps[-1]}"
    seeds = [SEEDS[0]] if args.dry_run else SEEDS
    device = torch.device("cpu" if args.dry_run or not torch.cuda.is_available() else "cuda")

    x_all, y_bits, train_idx, test_idx, t_mix = build_task_r_dataset()
    x_all = x_all.to(device)
    y_bits = y_bits.to(device)
    train_idx = train_idx.to(device)
    test_idx = test_idx.to(device)

    runs: list[dict[str, Any]] = []
    cubes: dict[str, np.ndarray] = {}
    init_match_ok = True

    for seed in seeds:
        set_seed(seed)
        init_model = BinaryRoutingTransformer().to(device)
        init_state = copy.deepcopy(init_model.state_dict())
        norm_before = sum(float(v.detach().cpu().abs().sum().item()) for v in init_state.values())

        r_base, c_base = train_condition(seed, "baseline", init_state, x_all, y_bits, train_idx, test_idx, t_mix, max_steps, sparse_steps)
        r_coal, c_coal = train_condition(seed, "coalition_training", init_state, x_all, y_bits, train_idx, test_idx, t_mix, max_steps, sparse_steps)

        norm_after = sum(float(v.detach().cpu().abs().sum().item()) for v in init_state.values())
        if abs(norm_before - norm_after) > 1e-12:
            init_match_ok = False
        runs.extend([r_base, r_coal])
        cubes[f"seed_{seed}_baseline"] = c_base
        cubes[f"seed_{seed}_coalition"] = c_coal

    if not init_match_ok:
        raise RuntimeError("Initial state mutated between conditions!")

    # Guard check
    max_k0_v1 = max(r["final_full256"]["k0_v1_all256"] for r in runs)
    max_k0_ratio = max(r["final_full256"]["k0_cross_token_ratio"] for r in runs)
    guards_ok = bool(max_k0_v1 <= 0.875 + 1e-12 and max_k0_ratio <= 1e-10)

    # Score R13-P04..P06
    eligible_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for seed in seeds:
        rb = next(r for r in runs if r["seed"] == seed and r["condition"] == "baseline")
        rc = next(r for r in runs if r["seed"] == seed and r["condition"] == "coalition_training")
        if (
            rb["sustained_generalization"]
            and rc["sustained_generalization"]
            and rb["final_full256"]["full_head_test64_both_acc"] >= 0.95
            and rc["final_full256"]["full_head_test64_both_acc"] >= 0.95
        ):
            eligible_pairs.append((rb, rc))

    p04_deltas = [
        rc["final_full256"]["coalitions_all256"]["A_mid"] - rb["final_full256"]["coalitions_all256"]["A_mid"]
        for rb, rc in eligible_pairs
    ]
    p04_mean = (sum(p04_deltas) / len(p04_deltas)) if p04_deltas else None
    p04_pass = bool(p04_mean is not None and p04_mean >= 0.20)

    p05_hits: list[dict[str, Any]] = []
    for rb, rc in eligible_pairs:
        sb = rb["sparse_history"][final_key]
        sc = rc["sparse_history"][final_key]
        if sb["all_8_valid"] and sc["all_8_valid"]:
            dc = sc["C_mean"] - sb["C_mean"]
            if dc >= 0.10:
                p05_hits.append({"seed": rb["seed"], "base_C_mean": sb["C_mean"], "coal_C_mean": sc["C_mean"], "delta": dc})
    p05_pass = bool(len(p05_hits) >= 1)

    p06_deltas = [
        rc["sparse_history"][final_key]["N_eff"] - rb["sparse_history"][final_key]["N_eff"]
        for rb, rc in eligible_pairs
    ]
    p06_mean = (sum(p06_deltas) / len(p06_deltas)) if p06_deltas else None
    p06_pass = bool(p06_mean is not None and p06_mean >= 1.0)

    out_dir = resolve_out_dir(args.dry_run)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "colab_sprint14_d_results.json"
    png_path = out_dir / "functional_homogenization_dynamics.png"
    npz_path = out_dir / "raw_logits.npz"

    np.savez_compressed(npz_path, **cubes)

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 13",
        "sprint": "Sprint 14",
        "probe": "Probe D (HOMOGENEITY-CONTROL)",
        "dry_run": args.dry_run,
        "device": str(device),
        "identical_init_verified": init_match_ok,
        "guards": {"pass": guards_ok, "max_k0_v1": max_k0_v1, "max_k0_ratio": max_k0_ratio},
        "runs": runs,
        "predictions": {
            "R13-P04": {"category": "exploration", "pass": p04_pass, "per_seed_delta": p04_deltas, "mean_delta": p04_mean},
            "R13-P05": {"category": "exploration", "pass": p05_pass, "matching_seeds": p05_hits},
            "R13-P06": {"category": "exploration", "pass": p06_pass, "per_seed_delta": p06_deltas, "mean_delta": p06_mean},
        },
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Plot functional_homogenization_dynamics.png (2 rows: C_mean & N_eff)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 7.6), dpi=150, sharex=True)
    styles = {
        (seeds[0], "baseline"): ("#4C78A8", "--", "o"),
        (seeds[0], "coalition_training"): ("#4C78A8", "-", "s"),
    }
    if len(seeds) > 1:
        styles[(seeds[1], "baseline")] = ("#E45756", "--", "^")
        styles[(seeds[1], "coalition_training")] = ("#E45756", "-", "D")

    for r in runs:
        col, ls, mk = styles[(r["seed"], r["condition"])]
        c_vals = [r["sparse_history"][f"step_{s}"]["C_mean"] for s in sparse_steps]
        n_vals = [r["sparse_history"][f"step_{s}"]["N_eff"] for s in sparse_steps]
        cf = r["final_full256"]["coalitions_all256"]
        lbl = f"s{r['seed']} {r['condition']} (A_mid={cf['A_mid']:.2f}, core={cf['n_core']})"
        ax1.plot(sparse_steps, c_vals, color=col, linestyle=ls, marker=mk, linewidth=2.0, label=lbl)
        ax2.plot(sparse_steps, n_vals, color=col, linestyle=ls, marker=mk, linewidth=2.0, label=lbl)

    ax1.set_ylabel("Mean Pairwise Cosine C_mean")
    ax1.set_title("HOMOGENEITY-CONTROL: Functional Homogenization (C_mean) & Effective Amplitude Count (N_eff)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.5, loc="best")

    ax2.set_xlabel("Training Step")
    ax2.set_ylabel("Effective Amplitude Count N_eff")
    ax2.set_ylim(0.0, 8.5)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7.5, loc="best")

    fig.tight_layout()
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved: {json_path}")
    print(f"Saved: {png_path}")
    print(f"Saved: {npz_path}")
    print(f"Guards PASS={guards_ok} (max_k0_v1={max_k0_v1:.4f}, ratio={max_k0_ratio:.3e})")
    print(f"R13-P04={p04_pass} (dA={p04_mean}), R13-P05={p05_pass}, R13-P06={p06_pass} (dNeff={p06_mean})")


if __name__ == "__main__":
    main()
