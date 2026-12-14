"""Project SPECTRA — Sprint 11 Colab GPU Experiment (`COALITION-CONTROL`):
Active Control of Neural Coalition Geometry (Skeleton-Hole Decomposition) via Subset Training.

1) Trains Task R (2L-4H, d=64, AdamW lr=0.0015, wd=1.0, max_steps=2000) across new seeds [5313, 5314]
   from identical initial weights under 2 conditions:
     - baseline:           L = CE(z_full, y)
     - coalition_training: L = 0.5 * CE(z_full, y) + 0.5 * CE(z_S, y)
       where S samples k in {4, 6} uniformly per step (no inverse-probability scaling, independent RNG).
2) At checkpoints [1000, 2000] (primary = step 2000), enumerates all 256 head masks on test-64
   (and auxiliary full-256), extracts non-monotone-safe M_{0.95}, computes Skeleton-Hole decomposition
   F_{0.95} = up(M_{0.95}) \\ H_{0.95} with exact identity check R_k = R_k^{skeleton} - R_k^{hole},
   D_hole, A_mid = (R_4+R_5+R_6)/3, common core K_{0.95} & n_core, canonical P_{>=2}^{head}, H_2,
   Q_fiber, and all 28 signed pairwise J_{ij}.
3) Auto-scores R10-P04..P06 and plots `controlled_coalition_skeleton_hole_atlas.png`.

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
U1_CONTRAST = np.array([0.5, -0.5, 0.5, -0.5], dtype=np.float64)


def resolve_out_dir(dry_run: bool) -> Path:
    if dry_run:
        return Path("/tmp/spectra_sprint11_dry_run") if os.name != "nt" else Path("results/sprint11_colab/probe_d_dry_run")
    drive_root = Path("/content/drive/MyDrive/project-spectra/results/sprint11_colab/probe_d")
    if Path("/content/drive/MyDrive").exists():
        return drive_root
    return Path("results/sprint11_colab/probe_d")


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


def decompose_skeleton_hole(v1_by_mask: np.ndarray, thresh: float = SUFFICIENT_THRESH) -> dict[str, Any]:
    """Exact non-monotone Skeleton-Hole decomposition: F = up(M) \\ H, verifying R_k == R_k^skel - R_k^hole."""
    suff = v1_by_mask >= thresh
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

    # Upward closure up(M) and Hole set H = up(M) \ F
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
    # Case 1: Minimal set {0, 1}, upward closure has 64 sets; punch 1 hole at {0, 1, 2}
    v = np.zeros(256, dtype=np.float64)
    for s in range(256):
        if (s & 3) == 3:
            v[s] = 0.99
    v[7] = 0.50
    res = decompose_skeleton_hole(v, thresh=0.95)
    if res["up_M_size"] != 64 or res["H_size"] != 1 or res["F_size"] != 63 or res["K_core"] != [0, 1]:
        raise RuntimeError(f"Skeleton-Hole self-test Case 1 failed: {res}")

    # Case 2: Empty F (no mask sufficient)
    res_empty = decompose_skeleton_hole(np.zeros(256, dtype=np.float64), thresh=0.95)
    if res_empty["N_min"] != 0 or res_empty["up_M_size"] != 0 or res_empty["F_size"] != 0 or res_empty["H_size"] != 0:
        raise RuntimeError(f"Skeleton-Hole self-test Case 2 (empty F) failed: {res_empty}")

    # Case 3: m=0 (empty head set) is in F, with holes at other masks
    v_m0 = np.zeros(256, dtype=np.float64)
    v_m0[0] = 0.99
    v_m0[255] = 0.99
    res_m0 = decompose_skeleton_hole(v_m0, thresh=0.95)
    if res_m0["N_min"] != 1 or res_m0["minimal_coalitions"] != [[]] or res_m0["up_M_size"] != 256 or res_m0["H_size"] != 254:
        raise RuntimeError(f"Skeleton-Hole self-test Case 3 (m=0 in F) failed: {res_m0}")

    # Case 4: Only m=255 (full set) is in F
    v_m255 = np.zeros(256, dtype=np.float64)
    v_m255[255] = 0.99
    res_m255 = decompose_skeleton_hole(v_m255, thresh=0.95)
    if res_m255["N_min"] != 1 or res_m255["k_min"] != 8 or res_m255["up_M_size"] != 1 or res_m255["H_size"] != 0:
        raise RuntimeError(f"Skeleton-Hole self-test Case 4 (only m=255) failed: {res_m255}")

    # Case 5: 20 random non-monotone 256-bit families
    rng = np.random.default_rng(110011)
    for _ in range(20):
        v_rand = rng.uniform(0.0, 1.0, size=256)
        r_rand = decompose_skeleton_hole(v_rand, thresh=0.95)
        if r_rand["identity_max_err"] > 1e-12:
            raise RuntimeError(f"Skeleton-Hole self-test Case 5 (random) failed: {r_rand['identity_max_err']}")


def build_task_r_dataset() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build 256 (a, b) pairs, explicit 2x4 bit features, Task R labels, and exact Sprint 09/10 192/64 split."""
    feats = np.zeros((256, 2, 4), dtype=np.float32)
    y_r = np.zeros(256, dtype=np.int64)
    strata: dict[tuple[int, int, int], list[int]] = {}

    for idx in range(256):
        a = idx // 16
        b = idx % 16
        a_bits = [(a >> k) & 1 for k in range(4)]
        b_bits = [(b >> k) & 1 for k in range(4)]
        feats[idx, 0, :] = a_bits
        feats[idx, 1, :] = b_bits

        y0_r = a_bits[0]
        y1_r = b_bits[0] if a_bits[0] == 0 else b_bits[1]
        y_r[idx] = 2 * y0_r + y1_r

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
        torch.from_numpy(y_r),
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


class RoutingTransformer(nn.Module):
    def __init__(self, d_model: int = D_MODEL, n_layers: int = N_LAYERS, n_heads: int = N_HEADS) -> None:
        super().__init__()
        self.bit_proj = nn.Linear(4, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 2, d_model) * 0.02)
        self.blocks = nn.ModuleList([RoutingBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 4)

    def forward_with_hidden(self, x_bits: torch.Tensor, full_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.bit_proj(x_bits) + self.pos_emb
        for li, blk in enumerate(self.blocks):
            hm = None if full_mask is None else full_mask[li * N_HEADS : (li + 1) * N_HEADS]
            h = blk(h, hm)
        h_pool = self.ln_f(h).mean(dim=1)
        return self.head(h_pool), h_pool

    def forward(self, x_bits: torch.Tensor, full_mask: torch.Tensor | None = None) -> torch.Tensor:
        logits, _ = self.forward_with_hidden(x_bits, full_mask)
        return logits


@torch.no_grad()
def evaluate_checkpoint(
    model: RoutingTransformer,
    x_all: torch.Tensor,
    y_all: torch.Tensor,
    test_idx: torch.Tensor,
) -> dict[str, Any]:
    model.eval()
    device = x_all.device
    masks = torch.tensor(
        [[(m >> h) & 1 for h in range(N_TOTAL_HEADS)] for m in range(N_MASKS)],
        dtype=torch.float32,
        device=device,
    )

    _, h_pool = model.forward_with_hidden(x_all, masks[255])
    h_np = h_pool.detach().cpu().numpy().astype(np.float64)
    y_np = y_all.detach().cpu().numpy()
    mu_all = h_np.mean(axis=0, keepdims=True)
    total_var = float(np.sum((h_np - mu_all) ** 2))
    within_var = sum(
        float(np.sum((h_np[y_np == c] - h_np[y_np == c].mean(axis=0, keepdims=True)) ** 2))
        for c in range(4)
        if np.any(y_np == c)
    )
    q_fiber = float(within_var / total_var) if total_var > 1e-15 else 0.0

    cube = np.zeros((256, 256, 4), dtype=np.float64)
    for m_idx in range(256):
        cube[m_idx] = model(x_all, masks[m_idx]).detach().cpu().numpy()

    test_idx_np = test_idx.detach().cpu().numpy()
    y_te_np = y_np[test_idx_np]
    preds_all = np.argmax(cube, axis=2)
    v1_all = np.mean((preds_all & 1) == (y_np[None, :] & 1), axis=1)
    v1_te = np.mean((preds_all[:, test_idx_np] & 1) == (y_te_np[None, :] & 1), axis=1)
    full_acc_te = float(np.mean(preds_all[255, test_idx_np] == y_te_np))

    sh_te = decompose_skeleton_hole(v1_te, thresh=SUFFICIENT_THRESH)
    sh_all = decompose_skeleton_hole(v1_all, thresh=SUFFICIENT_THRESH)

    centered_te = cube[:, test_idx_np, :] - cube[:, test_idx_np, :].mean(axis=2, keepdims=True)
    u1_te = np.einsum("mic,c->mi", centered_te, U1_CONTRAST)
    w_head = fwht_axis0(u1_te)
    sq_head = np.sum(w_head ** 2, axis=1)
    e_by_q = np.array([float(np.sum(sq_head[POPCOUNT_8 == q])) for q in range(9)], dtype=np.float64)
    nonconst_q = float(np.sum(e_by_q[1:]))
    p_ge2_head = float(np.sum(e_by_q[2:]) / nonconst_q) if nonconst_q > 1e-15 else 0.0

    w_norm = float(np.sum(sq_head[WITHIN_PAIR_MASK])) / 12.0
    c_norm = float(np.sum(sq_head[CROSS_PAIR_MASK])) / 16.0
    h2_canonical = float(w_norm / (w_norm + c_norm)) if (w_norm + c_norm) > 1e-15 else 0.5

    z_full = u1_te[255]
    z_norm_sq = float(np.dot(z_full, z_full))
    j_pairs: dict[str, float] = {}
    for i in range(8):
        for j in range(i + 1, 8):
            k_ij = u1_te[255 ^ (1 << i) ^ (1 << j)] - u1_te[255 ^ (1 << i)] - u1_te[255 ^ (1 << j)] + z_full
            j_pairs[f"{i}-{j}"] = float(np.dot(k_ij, z_full) / z_norm_sq) if z_norm_sq > 1e-15 else 0.0

    return {
        "full_head_test64_acc": full_acc_te,
        "Q_fiber_canonical": q_fiber,
        "P_ge2_head_te64_u1": p_ge2_head,
        "H2_canonical_te64_u1": h2_canonical,
        "skeleton_hole_test64": sh_te,
        "skeleton_hole_all256": sh_all,
        "J_pairs": j_pairs,
    }


def train_condition(
    seed: int,
    condition: str,
    init_state: dict[str, torch.Tensor],
    x_all: torch.Tensor,
    y_r: torch.Tensor,
    train_idx: torch.Tensor,
    test_idx: torch.Tensor,
    max_steps: int,
    atlas_steps: list[int],
) -> dict[str, Any]:
    device = x_all.device
    model = RoutingTransformer().to(device)
    model.load_state_dict(copy.deepcopy(init_state))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)

    # Independent fixed RNG stream for subset head masks
    mask_rng = np.random.default_rng(seed + 100000)

    x_tr, y_tr = x_all[train_idx], y_r[train_idx]
    x_te, y_te = x_all[test_idx], y_r[test_idx]

    t0 = time.perf_counter()
    forward_passes = 0
    streak = 0
    sustained_step: int | None = None
    checkpoints: dict[str, Any] = {}
    eval_curve: list[dict[str, Any]] = []

    for step in range(1, max_steps + 1):
        model.train()
        opt.zero_grad()
        logits_full = model(x_tr)
        forward_passes += 1
        loss_full = F.cross_entropy(logits_full, y_tr)

        if condition == "coalition_training":
            k_keep = 4 if int(mask_rng.integers(0, 2)) == 0 else 6
            chosen = mask_rng.choice(N_TOTAL_HEADS, size=k_keep, replace=False)
            m_vec = np.zeros(N_TOTAL_HEADS, dtype=np.float32)
            m_vec[chosen] = 1.0
            m_tensor = torch.from_numpy(m_vec).to(device)
            logits_sub = model(x_tr, m_tensor)
            forward_passes += 1
            loss = 0.5 * loss_full + 0.5 * F.cross_entropy(logits_sub, y_tr)
        else:
            loss = loss_full

        loss.backward()
        opt.step()

        if step % EVAL_EVERY == 0 or step == max_steps:
            model.eval()
            with torch.no_grad():
                te_acc = float((model(x_te).argmax(dim=-1) == y_te).float().mean().item())
            eval_curve.append({"step": step, "test_acc": te_acc})
            if te_acc >= SUSTAINED_ACC:
                streak += 1
                if streak >= SUSTAINED_STREAK and sustained_step is None:
                    sustained_step = step
            else:
                streak = 0

        if step in atlas_steps:
            checkpoints[f"step_{step}"] = evaluate_checkpoint(model, x_all, y_r, test_idx)

    elapsed = time.perf_counter() - t0
    return {
        "seed": seed,
        "condition": condition,
        "sustained_generalization": sustained_step is not None,
        "sustained_step": sustained_step,
        "elapsed_sec": elapsed,
        "train_forward_passes": forward_passes,
        "checkpoints": checkpoints,
        "eval_curve": eval_curve,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 11 Probe D (COALITION-CONTROL)")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test")
    args = parser.parse_args()

    self_test_skeleton_hole()
    print("[COALITION-CONTROL] Skeleton-Hole self-test PASS")

    max_steps = 40 if args.dry_run else MAX_STEPS
    atlas_steps = [20, 40] if args.dry_run else ATLAS_CHECKPOINTS
    primary_key = f"step_{atlas_steps[-1]}"
    seeds = [SEEDS[0]] if args.dry_run else SEEDS
    device = torch.device("cpu" if args.dry_run or not torch.cuda.is_available() else "cuda")

    x_all, y_r, train_idx, test_idx = build_task_r_dataset()
    x_all = x_all.to(device)
    y_r = y_r.to(device)
    train_idx = train_idx.to(device)
    test_idx = test_idx.to(device)

    runs: list[dict[str, Any]] = []
    init_match_ok = True
    for seed in seeds:
        set_seed(seed)
        init_model = RoutingTransformer().to(device)
        init_state = copy.deepcopy(init_model.state_dict())

        # Verify identical initial weights hash/sum check
        norm_before = sum(float(v.detach().cpu().abs().sum().item()) for v in init_state.values())
        r_base = train_condition(seed, "baseline", init_state, x_all, y_r, train_idx, test_idx, max_steps, atlas_steps)
        r_coal = train_condition(seed, "coalition_training", init_state, x_all, y_r, train_idx, test_idx, max_steps, atlas_steps)
        norm_after = sum(float(v.detach().cpu().abs().sum().item()) for v in init_state.values())
        if abs(norm_before - norm_after) > 1e-12:
            init_match_ok = False
        runs.extend([r_base, r_coal])

    if not init_match_ok:
        raise RuntimeError("Initial state was mutated between baseline and coalition_training!")

    # Score R10-P04..P06 at primary checkpoint (step 2000)
    eligible_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for seed in seeds:
        rb = next(r for r in runs if r["seed"] == seed and r["condition"] == "baseline")
        rc = next(r for r in runs if r["seed"] == seed and r["condition"] == "coalition_training")
        pb = rb["checkpoints"][primary_key]
        pc = rc["checkpoints"][primary_key]
        if (
            rb["sustained_generalization"]
            and rc["sustained_generalization"]
            and pb["full_head_test64_acc"] >= 0.95
            and pc["full_head_test64_acc"] >= 0.95
        ):
            eligible_pairs.append((rb, rc))

    p04_deltas = [
        rc["checkpoints"][primary_key]["skeleton_hole_test64"]["A_mid"]
        - rb["checkpoints"][primary_key]["skeleton_hole_test64"]["A_mid"]
        for rb, rc in eligible_pairs
    ]
    p04_mean = (sum(p04_deltas) / len(p04_deltas)) if p04_deltas else None
    p04_pass = bool(p04_mean is not None and p04_mean >= 0.15)

    p05_tested = [
        (rb, rc)
        for rb, rc in eligible_pairs
        if rb["checkpoints"][primary_key]["skeleton_hole_test64"]["D_hole"] >= 0.10
    ]
    if not p05_tested:
        p05_status = "NOT_TESTED"
        p05_pass = False
        p05_reductions: list[float] = []
    else:
        p05_reductions = [
            1.0 - (
                rc["checkpoints"][primary_key]["skeleton_hole_test64"]["D_hole"]
                / rb["checkpoints"][primary_key]["skeleton_hole_test64"]["D_hole"]
            )
            for rb, rc in p05_tested
        ]
        p05_pass = bool(all(red >= 0.50 for red in p05_reductions))
        p05_status = "CONFIRMED" if p05_pass else "FALSIFIED"

    p06_hits: list[dict[str, Any]] = []
    for rb, rc in eligible_pairs:
        pb = rb["checkpoints"][primary_key]
        pc = rc["checkpoints"][primary_key]
        p_diff = abs(pc["P_ge2_head_te64_u1"] - pb["P_ge2_head_te64_u1"])
        sb = pb["skeleton_hole_test64"]
        sc = pc["skeleton_hole_test64"]
        core_drop = sb["n_core"] - sc["n_core"]
        max_rk_diff = max(abs(sc["R_k"][k] - sb["R_k"][k]) for k in range(1, 8))
        if p_diff <= 0.03 and (core_drop >= 1 or max_rk_diff >= 0.25):
            p06_hits.append({
                "seed": rb["seed"],
                "P_ge2_diff": p_diff,
                "core_drop": core_drop,
                "max_Rk_diff": max_rk_diff,
            })
    p06_pass = bool(len(p06_hits) >= 1)

    out_dir = resolve_out_dir(args.dry_run)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "colab_sprint11_d_results.json"
    png_path = out_dir / "controlled_coalition_skeleton_hole_atlas.png"

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 10",
        "sprint": "Sprint 11",
        "probe": "Probe D (COALITION-CONTROL)",
        "dry_run": args.dry_run,
        "device": str(device),
        "primary_checkpoint": primary_key,
        "identical_init_verified": init_match_ok,
        "runs": runs,
        "predictions": {
            "R10-P04": {
                "category": "exploration",
                "pass": p04_pass,
                "status": "CONFIRMED" if p04_pass else "FALSIFIED",
                "per_seed_delta_A_mid": p04_deltas,
                "mean_delta_A_mid": p04_mean,
            },
            "R10-P05": {
                "category": "exploration",
                "pass": p05_pass,
                "status": p05_status,
                "tested_seeds": [rb["seed"] for rb, _ in p05_tested],
                "rel_reductions": p05_reductions,
            },
            "R10-P06": {
                "category": "exploration",
                "pass": p06_pass,
                "status": "CONFIRMED" if p06_pass else "FALSIFIED",
                "matching_seeds": p06_hits,
            },
        },
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Plot controlled_coalition_skeleton_hole_atlas.png
    fig, axes = plt.subplots(1, len(seeds), figsize=(6.2 * len(seeds), 5.0), dpi=150, squeeze=False)
    ks = list(range(9))
    for idx, seed in enumerate(seeds):
        ax = axes[0, idx]
        rb = next(r for r in runs if r["seed"] == seed and r["condition"] == "baseline")
        rc = next(r for r in runs if r["seed"] == seed and r["condition"] == "coalition_training")
        pb = rb["checkpoints"][primary_key]
        pc = rc["checkpoints"][primary_key]
        sb = pb["skeleton_hole_test64"]
        sc = pc["skeleton_hole_test64"]

        ax.plot(ks, sb["R_k"], color="#4C78A8", marker="o", linewidth=2.0, label="baseline R_k")
        ax.plot(ks, sb["R_k_skeleton"], color="#4C78A8", linestyle="--", linewidth=1.3, label="baseline Skeleton")
        ax.fill_between(ks, sb["R_k"], sb["R_k_skeleton"], color="#4C78A8", alpha=0.18, label="baseline Hole loss")

        ax.plot(ks, sc["R_k"], color="#E45756", marker="s", linewidth=2.0, label="coalition R_k")
        ax.plot(ks, sc["R_k_skeleton"], color="#E45756", linestyle="--", linewidth=1.3, label="coalition Skeleton")
        ax.fill_between(ks, sc["R_k"], sc["R_k_skeleton"], color="#E45756", alpha=0.18, label="coalition Hole loss")

        note = (
            f"Base: P>=2={pb['P_ge2_head_te64_u1']:.3f}, H2={pb['H2_canonical_te64_u1']:.2f}, "
            f"core={sb['n_core']}, D_hole={sb['D_hole']:.2f}, A_mid={sb['A_mid']:.2f}\n"
            f"Coal: P>=2={pc['P_ge2_head_te64_u1']:.3f}, H2={pc['H2_canonical_te64_u1']:.2f}, "
            f"core={sc['n_core']}, D_hole={sc['D_hole']:.2f}, A_mid={sc['A_mid']:.2f}"
        )
        ax.set_title(f"Seed {seed} ({primary_key})\n{note}", fontsize=8.0)
        ax.set_xlabel("Retained Heads k")
        ax.set_ylabel("Sufficient Coalition Fraction R_k")
        ax.set_xticks(ks)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=7.0)

    fig.suptitle("COALITION-CONTROL: Baseline vs Coalition Training (Skeleton-Hole Atlas)", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved: {json_path}")
    print(f"Saved: {png_path}")
    print(f"R10-P04={p04_pass} (mean_dA={p04_mean}), R10-P05={p05_status}, R10-P06={p06_pass}")


if __name__ == "__main__":
    main()
