"""Project SPECTRA — Sprint 16 Colab GPU Experiment (`DECAY-STEP-PRISM`):
2x2 Causal Fork from Archived Step-1000 Checkpoints Decoupling Direct Decay (alpha*lambda) vs Step Size (alpha).

1) Loads `results/sprint15_colab/probe_d/fork_checkpoints.pt` (seeds 5317, 5318) and verifies exact
   step-1000 logit agreement against Sprint 15 `raw_logits.npz`.
2) Reconstructs exact step-1000 mask RNG state by advancing `default_rng(seed + 100000)` 1,000 steps
   with the exact Sprint 15 sampling routine.
3) Runs 4 branches per seed (step 1000 -> 2000, identical mask sequence, reusing optimizer state):
     - A_control:              lr=0.0015,  wd=1.0  (alpha*wd = 0.00150)
     - B_relief:               lr=0.0015,  wd=0.1  (alpha*wd = 0.00015)
     - C_half_lr_strong_decay: lr=0.00075, wd=2.0  (alpha*wd = 0.00150)
     - D_half_lr_weak_decay:   lr=0.00075, wd=0.2  (alpha*wd = 0.00015)
4) Logs 10-mask diagnostics every 25 steps (41 points, computing I_instability), AdamW update &
   local functional amplitude sensitivity decomposition (Delta b_decay, Delta b_adaptive, Delta b_inter)
   every 50 steps (without perturbing training trajectory), and full 256-mask metrics at step 2000.
5) Archives `raw_logits.npz`, RNG-complete `fork_checkpoints.pt`, scores R15-P04..P06, and plots
   `adamw_functional_stability_phase_map.png`.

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
FORK_STEP = 1000
END_STEP = 2000
EVAL_EVERY = 25
SENS_EVERY = 50
SUFFICIENT_THRESH = 0.95

BRANCH_SPECS = [
    ("A_control", 0.0015, 1.0),
    ("B_relief", 0.0015, 0.1),
    ("C_half_lr_strong_decay", 0.00075, 2.0),
    ("D_half_lr_weak_decay", 0.00075, 0.2),
]

POPCOUNT_8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)
COMB_8 = [math.comb(8, k) for k in range(9)]
CROSS_TOKEN_INPUT_MASK = np.array(
    [((x & 0xF0) != 0) and ((x & 0x0F) != 0) for x in range(256)],
    dtype=bool,
)


def resolve_paths(dry_run: bool) -> tuple[Path, Path]:
    drive_base = Path("/content/drive/MyDrive/project-spectra")
    if drive_base.exists():
        in_dir = drive_base / "results/sprint15_colab/probe_d"
        out_dir = Path("/tmp/spectra_sprint16_dry_run") if dry_run else (drive_base / "results/sprint16_colab/probe_d")
        return in_dir, out_dir
    in_dir = Path("results/sprint15_colab/probe_d")
    out_dir = Path("results/sprint16_colab/probe_d_dry_run") if dry_run else Path("results/sprint16_colab/probe_d")
    return in_dir, out_dir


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

    r_k = [float(np.sum(suff[POPCOUNT_8 == k]) / COMB_8[k]) for k in range(9)]
    a_mid = float((r_k[4] + r_k[5] + r_k[6]) / 3.0)
    if not min_masks:
        return {
            "coalition_family_empty": True,
            "k_min": None,
            "N_min": 0,
            "n_core": None,
            "D_hole": None,
            "A_mid": a_mid,
            "R_k": r_k,
        }
    up_m = np.zeros(256, dtype=bool)
    for s in range(256):
        for m in min_masks:
            if (s & m) == m:
                up_m[s] = True
                break
    hole = up_m & (~suff)
    d_hole = float(np.sum(hole) / np.sum(up_m))
    core_mask = 255
    for m in min_masks:
        core_mask &= m
    return {
        "coalition_family_empty": False,
        "k_min": min(int(POPCOUNT_8[m]) for m in min_masks),
        "N_min": len(min_masks),
        "n_core": bin(core_mask).count("1"),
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
        t_mix[idx] = -0.5 * (2.0 * a_bits[0] - 1.0) * ((2.0 * b_bits[0] - 1.0) - (2.0 * b_bits[1] - 1.0))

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
def compute_b_full(model: BinaryRoutingTransformer, x_all: torch.Tensor, t_mix: np.ndarray) -> float:
    model.eval()
    z1 = model(x_all)[:, 1].detach().cpu().numpy().astype(np.float64)
    m_full = project_cross_token_mix(z1)
    return float(np.dot(m_full, t_mix) / np.dot(t_mix, t_mix))


@torch.no_grad()
def eval_10masks(
    model: BinaryRoutingTransformer,
    x_all: torch.Tensor,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te_np: np.ndarray,
    t_mix: np.ndarray,
    b_full_ref: float,
) -> dict[str, Any]:
    model.eval()
    device = x_all.device
    t_sq = float(np.dot(t_mix, t_mix))

    def get_z1(mask_int: int) -> np.ndarray:
        m_vec = torch.tensor([(mask_int >> h) & 1 for h in range(8)], dtype=torch.float32, device=device)
        return model(x_all, m_vec)[:, 1].detach().cpu().numpy().astype(np.float64)

    lg_te = model(x_te).detach().cpu().numpy()
    pred_te = (lg_te > 0.0).astype(np.int64)
    te_both = float(np.mean((pred_te[:, 0] == y_te_np[:, 0]) & (pred_te[:, 1] == y_te_np[:, 1])))
    loss_full = float(F.binary_cross_entropy_with_logits(model(x_tr), y_tr).item())

    z0 = get_z1(0)
    z_full = get_z1(255)
    m_full = project_cross_token_mix(z_full)
    m_full_norm = float(np.linalg.norm(m_full))
    b_full = float(np.dot(m_full, t_mix) / t_sq)

    d_vecs = np.zeros((8, 256), dtype=np.float64)
    norms = np.zeros(8, dtype=np.float64)
    b_single = np.zeros(8, dtype=np.float64)
    for h in range(8):
        dh = project_cross_token_mix(get_z1(1 << h) - z0)
        d_vecs[h] = dh
        norms[h] = float(np.linalg.norm(dh))
        b_single[h] = float(np.dot(dh, t_mix) / t_sq)

    valid_heads = [h for h in range(8) if norms[h] >= 1e-3 * m_full_norm]
    pair_cos = [
        float(np.dot(d_vecs[valid_heads[i]], d_vecs[valid_heads[j]]) / (norms[valid_heads[i]] * norms[valid_heads[j]]))
        for i in range(len(valid_heads))
        for j in range(i + 1, len(valid_heads))
    ]
    c_mean = float(np.mean(pair_cos)) if pair_cos else 0.0
    sum_abs = float(np.sum(np.abs(b_single)))
    sum_sq = float(np.sum(b_single ** 2))
    n_eff = float((sum_abs ** 2) / sum_sq) if sum_sq > 1e-18 else 0.0
    c_sign = float(np.sum(b_single) / sum_abs) if sum_abs > 1e-18 else 0.0
    vb = float(b_full / b_full_ref) if abs(b_full_ref) > 1e-12 else 1.0

    return {
        "test_both_acc": te_both,
        "loss_full": loss_full,
        "b_full": b_full,
        "V_b": vb,
        "B0": float(np.sum(b_single[:4])),
        "B1": float(np.sum(b_single[4:])),
        "C_mean": c_mean,
        "N_eff": n_eff,
        "C_sign": c_sign,
    }


@torch.no_grad()
def eval_update_and_amplitude_sensitivity(
    model: BinaryRoutingTransformer,
    pre_params: dict[str, torch.Tensor],
    post_params: dict[str, torch.Tensor],
    lr: float,
    wd: float,
    x_all: torch.Tensor,
    t_mix: np.ndarray,
    b_pre: float,
) -> dict[str, Any]:
    """Decompose AdamW update into decay vs adaptive and evaluate local amplitude sensitivity; restore post_params."""
    d_decay: dict[str, torch.Tensor] = {}
    d_adapt: dict[str, torch.Tensor] = {}
    for name, p_pre in pre_params.items():
        p_post = post_params[name]
        dd = -(lr * wd) * p_pre
        da = (p_post - p_pre) - dd
        d_decay[name] = dd
        d_adapt[name] = da

    def group_stats(prefix: str | None) -> dict[str, float]:
        vd = torch.cat([v.reshape(-1) for k, v in d_decay.items() if prefix is None or k.startswith(prefix)])
        va = torch.cat([v.reshape(-1) for k, v in d_adapt.items() if prefix is None or k.startswith(prefix)])
        nd = float(torch.linalg.norm(vd).item())
        na = float(torch.linalg.norm(va).item())
        cos = float(torch.dot(vd, va).item() / (nd * na)) if (nd > 1e-12 and na > 1e-12) else 0.0
        q_upd = float(na / nd) if nd > 1e-12 else 0.0
        return {"norm_decay": nd, "norm_adaptive": na, "cos": cos, "Q_update": q_upd}

    b_post = compute_b_full(model, x_all, t_mix)

    # Evaluate theta_t + d_decay
    for name, p in model.named_parameters():
        p.copy_(pre_params[name] + d_decay[name])
    b_only_decay = compute_b_full(model, x_all, t_mix)

    # Evaluate theta_t + d_adapt
    for name, p in model.named_parameters():
        p.copy_(pre_params[name] + d_adapt[name])
    b_only_adapt = compute_b_full(model, x_all, t_mix)

    # Restore exact post_params & verify invariance
    max_restore_err = 0.0
    for name, p in model.named_parameters():
        p.copy_(post_params[name])
        err = float(torch.max(torch.abs(p - post_params[name])).item())
        if err > max_restore_err:
            max_restore_err = err
    if max_restore_err > 0.0:
        raise RuntimeError(f"Parameter restore error: {max_restore_err}")

    db_actual = b_post - b_pre
    db_decay = b_only_decay - b_pre
    db_adapt = b_only_adapt - b_pre
    db_inter = db_actual - db_decay - db_adapt

    return {
        "all": group_stats(None),
        "L0": group_stats("blocks.0."),
        "L1": group_stats("blocks.1."),
        "head": group_stats("head."),
        "db_actual": db_actual,
        "db_decay": db_decay,
        "db_adaptive": db_adapt,
        "db_interaction": db_inter,
    }


@torch.no_grad()
def eval_full_256(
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
    both_te = float(np.mean((p0[255, test_idx_np] == y_np[test_idx_np, 0]) & (p1[255, test_idx_np] == y_np[test_idx_np, 1])))

    w_m0 = fwht_axis0(cube[0].astype(np.float64))
    sq_m0 = np.sum(w_m0 ** 2, axis=1)
    nonconst_m0 = float(np.sum(sq_m0[1:]))
    cross_ratio_m0 = float(np.sum(sq_m0[CROSS_TOKEN_INPUT_MASK]) / max(nonconst_m0, 1e-15))

    z1 = cube[:, :, 1].astype(np.float64)
    m_mat = project_cross_token_mix(z1)
    b_all = (m_mat @ t_mix) / float(np.dot(t_mix, t_mix))
    e_mat = m_mat - np.outer(b_all, t_mix)
    m_ge3 = POPCOUNT_8 >= 3
    d_dir = float(np.sum(e_mat[m_ge3] ** 2) / max(float(np.sum(m_mat[m_ge3] ** 2)), 1e-15))
    svals = np.linalg.svd(m_mat, compute_uv=False)
    svd_r1 = float((svals[0] ** 2) / max(float(np.sum(svals ** 2)), 1e-15))

    return {
        "full_head_test64_both_acc": both_te,
        "k0_v1_all256": float(v1_all[0]),
        "k0_cross_token_ratio": cross_ratio_m0,
        "D_direction_ge3": d_dir,
        "svd_rank1_share": svd_r1,
        "coalitions_all256": decompose_coalitions(v1_all, thresh=SUFFICIENT_THRESH),
    }, cube


def reconstruct_mask_rng_at_step1000(seed: int) -> dict[str, Any]:
    """Advance default_rng(seed + 100000) by exact 1,000 Sprint-15 steps and return bit_generator state."""
    rng = np.random.default_rng(seed + 100000)
    for _ in range(FORK_STEP):
        k_keep = 4 if int(rng.integers(0, 2)) == 0 else 6
        _ = rng.choice(N_TOTAL_HEADS, size=k_keep, replace=False)
    return copy.deepcopy(rng.bit_generator.state)


def main() -> None:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 16 Probe D (DECAY-STEP-PRISM)")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test")
    args = parser.parse_args()

    in_dir, out_dir = resolve_paths(args.dry_run)
    ckpt_in = torch.load(in_dir / "fork_checkpoints.pt", map_location="cpu", weights_only=False)
    npz_in = np.load(in_dir / "raw_logits.npz")

    n_steps = 20 if args.dry_run else (END_STEP - FORK_STEP)
    eval_every = 10 if args.dry_run else EVAL_EVERY
    sens_every = 10 if args.dry_run else SENS_EVERY
    seeds = [SEEDS[0]] if args.dry_run else SEEDS
    device = torch.device("cpu" if args.dry_run or not torch.cuda.is_available() else "cuda")

    x_all, y_bits, train_idx, test_idx, t_mix = build_task_r_dataset()
    x_all = x_all.to(device)
    y_bits = y_bits.to(device)
    train_idx = train_idx.to(device)
    test_idx = test_idx.to(device)
    x_tr, y_tr = x_all[train_idx], y_bits[train_idx]
    x_te = x_all[test_idx]
    y_te_np = y_bits[test_idx].detach().cpu().numpy().astype(np.int64)

    seed_reports: list[dict[str, Any]] = []
    all_cubes: dict[str, np.ndarray] = {}
    new_ckpts: dict[str, Any] = {}

    for seed in seeds:
        ck = ckpt_in[f"seed_{seed}"]
        model_snap = ck["model_state_dict"]
        opt_snap = ck["optimizer_state_dict"]
        mask_rng_state_1000 = reconstruct_mask_rng_at_step1000(seed)

        model = BinaryRoutingTransformer().to(device)
        model.load_state_dict(copy.deepcopy(model_snap))
        opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=1.0)
        opt.load_state_dict(copy.deepcopy(opt_snap))

        # Verify exact step-1000 logit agreement with Sprint 15 raw_logits.npz
        _, cube_1000_check = eval_full_256(model, x_all, y_bits, test_idx, t_mix)
        ref_cube = npz_in[f"seed_{seed}_step1000"]
        step1000_max_diff = float(np.max(np.abs(cube_1000_check - ref_cube)))
        if step1000_max_diff > 1e-3:
            raise RuntimeError(f"Step-1000 checkpoint mismatch on seed {seed}: max_diff={step1000_max_diff}")

        b_full_1000 = compute_b_full(model, x_all, t_mix)
        init_10 = eval_10masks(model, x_all, x_tr, y_tr, x_te, y_te_np, t_mix, b_full_ref=b_full_1000)

        new_ckpts[f"seed_{seed}"] = {
            "model_state_dict": model_snap,
            "optimizer_state_dict": opt_snap,
            "mask_rng_bitgen_state": mask_rng_state_1000,
            "fork_step": FORK_STEP,
        }

        branches: dict[str, Any] = {}
        mask_seqs: dict[str, list[int]] = {}

        for b_name, lr_val, wd_val in BRANCH_SPECS:
            model.load_state_dict(copy.deepcopy(model_snap))
            opt.load_state_dict(copy.deepcopy(opt_snap))
            for pg in opt.param_groups:
                pg["lr"] = lr_val
                pg["weight_decay"] = wd_val

            b_rng = np.random.default_rng()
            b_rng.bit_generator.state = copy.deepcopy(mask_rng_state_1000)

            t0 = time.perf_counter()
            series_25: list[dict[str, Any]] = [{"step": FORK_STEP, **init_10}]
            series_50: list[dict[str, Any]] = []
            seq: list[int] = []

            for offset in range(1, n_steps + 1):
                step = FORK_STEP + offset
                do_sens = (offset % sens_every == 0) or (offset == 1)

                k_keep = 4 if int(b_rng.integers(0, 2)) == 0 else 6
                chosen = b_rng.choice(N_TOTAL_HEADS, size=k_keep, replace=False)
                seq.append(sum(1 << int(h) for h in chosen))

                m_vec = np.zeros(N_TOTAL_HEADS, dtype=np.float32)
                m_vec[chosen] = 1.0
                m_tensor = torch.from_numpy(m_vec).to(device)

                if do_sens:
                    pre_params = {k: v.detach().clone() for k, v in model.named_parameters()}
                    b_pre = compute_b_full(model, x_all, t_mix)

                model.train()
                opt.zero_grad()
                loss = (
                    0.5 * F.binary_cross_entropy_with_logits(model(x_tr), y_tr)
                    + 0.5 * F.binary_cross_entropy_with_logits(model(x_tr, m_tensor), y_tr)
                )
                loss.backward()
                opt.step()

                if do_sens:
                    post_params = {k: v.detach().clone() for k, v in model.named_parameters()}
                    sens = eval_update_and_amplitude_sensitivity(model, pre_params, post_params, lr_val, wd_val, x_all, t_mix, b_pre)
                    series_50.append({"step": step, **sens})

                if offset % eval_every == 0 or offset == n_steps:
                    series_25.append({"step": step, **eval_10masks(model, x_all, x_tr, y_tr, x_te, y_te_np, t_mix, b_full_ref=b_full_1000)})

            end_full256, cube_end = eval_full_256(model, x_all, y_bits, test_idx, t_mix)
            all_cubes[f"seed_{seed}_{b_name}"] = cube_end
            mask_seqs[b_name] = seq

            unstable_cnt = sum(1 for e in series_25 if (e["V_b"] < 0.50 or e["test_both_acc"] < 0.95))
            i_instab = float(unstable_cnt / len(series_25))
            min_vb = min(e["V_b"] for e in series_25)
            min_te = min(e["test_both_acc"] for e in series_25)

            branches[b_name] = {
                "lr": lr_val,
                "weight_decay": wd_val,
                "alpha_lambda": lr_val * wd_val,
                "elapsed_sec": time.perf_counter() - t0,
                "I_instability": i_instab,
                "min_V_b": min_vb,
                "min_test_both_acc": min_te,
                "series_25": series_25,
                "series_50_sensitivity": series_50,
                "final_full256": end_full256,
            }

        ref_seq = mask_seqs["A_control"]
        all_masks_identical = all(seq == ref_seq for seq in mask_seqs.values())
        if not all_masks_identical:
            raise RuntimeError(f"Mask sequences diverged across 2x2 branches on seed {seed}!")

        seed_reports.append({
            "seed": seed,
            "step1000_logit_max_abs_diff": step1000_max_diff,
            "all_4_branches_mask_identical": all_masks_identical,
            "b_full_1000": b_full_1000,
            "branches": branches,
        })

    # Guard checks
    k0_v1s = [b["final_full256"]["k0_v1_all256"] for r in seed_reports for b in r["branches"].values()]
    k0_ratios = [b["final_full256"]["k0_cross_token_ratio"] for r in seed_reports for b in r["branches"].values()]
    guards_ok = bool(max(k0_v1s) <= 0.875 + 1e-12 and max(k0_ratios) <= 1e-10)

    # Strict scoring R15-P04..P06
    r5317 = next((r for r in seed_reports if r["seed"] == 5317), None)
    if r5317 is None:
        p04 = {"category": "exploration", "status": "NOT_TESTED", "pass": False}
        p05 = {"category": "exploration", "status": "NOT_TESTED", "pass": False}
    else:
        ba = r5317["branches"]["A_control"]
        bc = r5317["branches"]["C_half_lr_strong_decay"]
        p04_ok = bool(ba["min_V_b"] <= 0.50)
        p04 = {"category": "exploration", "status": "CONFIRMED" if p04_ok else "FALSIFIED", "pass": p04_ok, "A_min_V_b": ba["min_V_b"], "A_I_instability": ba["I_instability"]}
        if p04_ok:
            rel_red = float(1.0 - bc["I_instability"] / ba["I_instability"]) if ba["I_instability"] > 1e-12 else 0.0
            c_amid = bc["final_full256"]["coalitions_all256"]["A_mid"]
            p05_ok = bool(rel_red >= 0.50 and c_amid >= 0.90)
            p05 = {"category": "exploration", "status": "CONFIRMED" if p05_ok else "FALSIFIED", "pass": p05_ok, "C_I_instability": bc["I_instability"], "rel_instab_reduction": rel_red, "C_A_mid": c_amid}
        else:
            p05 = {"category": "exploration", "status": "NOT_TESTED", "pass": False, "reason": "R15-P04 FALSIFIED"}

    weak_runs = [
        r["branches"][bn]
        for r in seed_reports
        for bn in ("B_relief", "D_half_lr_weak_decay")
    ]
    if len(seed_reports) < 2:
        p06 = {"category": "exploration", "status": "NOT_TESTED", "pass": False, "reason": "dry-run single seed"}
    else:
        p06_ok = bool(all(
            b["min_test_both_acc"] >= 0.95
            and b["min_V_b"] >= 0.80
            and b["final_full256"]["coalitions_all256"]["A_mid"] >= 0.90
            for b in weak_runs
        ))
        p06 = {
            "category": "exploration",
            "status": "CONFIRMED" if p06_ok else "FALSIFIED",
            "pass": p06_ok,
            "weak_min_te": min(b["min_test_both_acc"] for b in weak_runs),
            "weak_min_Vb": min(b["min_V_b"] for b in weak_runs),
            "weak_min_A_mid": min(b["final_full256"]["coalitions_all256"]["A_mid"] for b in weak_runs),
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "colab_sprint16_d_results.json"
    png_path = out_dir / "adamw_functional_stability_phase_map.png"
    npz_path = out_dir / "raw_logits.npz"
    ckpt_path = out_dir / "fork_checkpoints.pt"

    np.savez_compressed(npz_path, **all_cubes)
    torch.save(new_ckpts, ckpt_path)

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 15",
        "sprint": "Sprint 16",
        "probe": "Probe D (DECAY-STEP-PRISM)",
        "dry_run": args.dry_run,
        "device": str(device),
        "guards": {"pass": guards_ok, "max_k0_v1": max(k0_v1s), "max_k0_ratio": max(k0_ratios)},
        "seeds": seed_reports,
        "predictions": {"R15-P04": p04, "R15-P05": p05, "R15-P06": p06},
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Plot adamw_functional_stability_phase_map.png
    fig, axes = plt.subplots(2, len(seed_reports), figsize=(6.6 * len(seed_reports), 8.2), dpi=150, squeeze=False)
    colors = {
        "A_control": "#4C78A8",
        "B_relief": "#54A24B",
        "C_half_lr_strong_decay": "#E45756",
        "D_half_lr_weak_decay": "#F58518",
    }
    for col, rep in enumerate(seed_reports):
        ax_top = axes[0, col]
        ax_bot = axes[1, col]
        for b_name, _, _ in BRANCH_SPECS:
            b = rep["branches"][b_name]
            c = colors[b_name]
            st25 = [e["step"] for e in b["series_25"]]
            vb25 = [e["V_b"] for e in b["series_25"]]
            amid = b["final_full256"]["coalitions_all256"]["A_mid"]
            short = b_name.split("_")[0]
            ax_top.plot(st25, vb25, color=c, linewidth=1.8, label=f"{short}: A_mid={amid:.2f}, I={b['I_instability']:.2f}")

            st50 = [e["step"] for e in b["series_50_sensitivity"]]
            ax_bot.plot(st50, [e["db_decay"] for e in b["series_50_sensitivity"]], color=c, linestyle="--", linewidth=1.2, label=f"{short} db_dec")
            ax_bot.plot(st50, [e["db_adaptive"] for e in b["series_50_sensitivity"]], color=c, linestyle="-", linewidth=1.5, label=f"{short} db_adp")

        ax_top.axhline(0.50, color="crimson", linestyle=":", linewidth=1.0)
        ax_top.set_title(f"Seed {rep['seed']} 2x2 Fork (step1000 diff={rep['step1000_logit_max_abs_diff']:.1e})", fontsize=9.5)
        ax_top.set_ylabel("Amplitude Retention V_b(t)")
        ax_top.grid(True, alpha=0.3)
        ax_top.legend(fontsize=7.2, loc="best")

        ax_bot.axhline(0.0, color="black", linewidth=0.8)
        ax_bot.set_xlabel("Training Step")
        ax_bot.set_ylabel("Local Sensitivity db_decay / db_adaptive")
        ax_bot.grid(True, alpha=0.3)
        ax_bot.legend(fontsize=6.2, ncol=2, loc="best")

    fig.suptitle("DECAY-STEP-PRISM: 2x2 AdamW Stability Phase Map", fontsize=11)
    fig.tight_layout()
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved: {json_path}")
    print(f"Saved: {png_path}")
    print(f"Saved: {npz_path}")
    print(f"Saved: {ckpt_path}")
    print(f"Guards PASS={guards_ok} (max_k0_v1={max(k0_v1s):.4f}, ratio={max(k0_ratios):.3e})")
    print(f"R15-P04={p04['status']}, R15-P05={p05['status']}, R15-P06={p06['status']}")


if __name__ == "__main__":
    main()
