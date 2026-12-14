"""Project SPECTRA — Sprint 17 Colab GPU Experiment (`PURE-MIX-STABILITY`):
Cross-Task Transfer to Pure Cross-Token XOR (`Task_X`: y_0 = a_0, y_1 = a_1 XOR b_0).

1) Task_X has zero target additive component (Pi_add T_X = 0, T_X = -A_1 * B_0) and exact
   all-heads-ablated (k=0) ceiling v_1(empty) <= 0.75.
2) Trains 2L-4H Transformer (`independent_binary`, d=64, AdamW lr=0.0015, subset coalition training
   k in {4, 6}) on new seeds [5319, 5320] for a shared prefix (step 0 -> 1000, wd=1.0).
3) Snapshots exact model/optimizer/RNG state at step 1000 (`fork_checkpoints.pt`) and branches
   into `strong_decay` (wd=1.0) vs `weak_decay` (wd=0.1) over steps 1000 -> 2000 with identical
   mask sequences.
4) Logs 25-step diagnostics (V_X, te, ||a_S||^2, ||r_m||^2, margin min/p10, I_instability),
   50-step AdamW head radial update budget chi_head = -cos_head * Q_update_head, and full 256-mask
   metrics + `raw_logits.npz` (6 states) at step 1000 & 2000.
5) Strictly scores R16-P04..P06 and plots `cross_task_functional_stability_atlas.png`.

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

SEEDS = [5319, 5320]
D_MODEL = 64
N_LAYERS = 2
N_HEADS = 4
N_TOTAL_HEADS = N_LAYERS * N_HEADS  # 8
N_MASKS = 1 << N_TOTAL_HEADS  # 256
LR = 0.0015
FORK_STEP = 1000
END_STEP = 2000
PREFIX_EVAL_EVERY = 100
FORK_EVAL_EVERY = 25
UPD_EVERY = 50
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
        return Path("/tmp/spectra_sprint17_dry_run") if os.name != "nt" else Path("results/sprint17_colab/probe_d_dry_run")
    drive_root = Path("/content/drive/MyDrive/project-spectra/results/sprint17_colab/probe_d")
    if Path("/content/drive/MyDrive").exists():
        return drive_root
    return Path("results/sprint17_colab/probe_d")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_state(mask_rng: np.random.Generator) -> dict[str, Any]:
    state: dict[str, Any] = {
        "py": random.getstate(),
        "np": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "mask_bitgen": copy.deepcopy(mask_rng.bit_generator.state),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> np.random.Generator:
    random.setstate(state["py"])
    np.random.set_state(state["np"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])
    mask_rng = np.random.default_rng()
    mask_rng.bit_generator.state = copy.deepcopy(state["mask_bitgen"])
    return mask_rng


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


def build_task_x_dataset() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    """Task_X: y_0 = a_0, y_1 = a_1 XOR b_0; stratified by (a_0, a_1, b_0) with split_seed=202608."""
    feats = np.zeros((256, 2, 4), dtype=np.float32)
    y_bits = np.zeros((256, 2), dtype=np.float32)
    t_x = np.zeros(256, dtype=np.float64)
    strata: dict[tuple[int, int, int], list[int]] = {}

    for idx in range(256):
        a = idx // 16
        b = idx % 16
        a_bits = [(a >> k) & 1 for k in range(4)]
        b_bits = [(b >> k) & 1 for k in range(4)]
        feats[idx, 0, :] = a_bits
        feats[idx, 1, :] = b_bits

        y0 = a_bits[0]
        y1 = a_bits[1] ^ b_bits[0]
        y_bits[idx, 0] = float(y0)
        y_bits[idx, 1] = float(y1)

        a1_w = 1.0 if a_bits[1] == 0 else -1.0
        b0_w = 1.0 if b_bits[0] == 0 else -1.0
        t_x[idx] = -a1_w * b0_w  # +1 when y1==1, -1 when y1==0

        key = (a_bits[0], a_bits[1], b_bits[0])
        strata.setdefault(key, []).append(idx)

    # Verify Pi_add T_X == 0
    if float(np.linalg.norm(t_x - project_cross_token_mix(t_x))) > 1e-12:
        raise RuntimeError("Task_X template T_X is not purely cross-token!")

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
        t_x,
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
def eval_25step_diag(
    model: BinaryRoutingTransformer,
    x_all: torch.Tensor,
    x_te: torch.Tensor,
    y_te_np: np.ndarray,
    t_x: np.ndarray,
    b_x_ref: float | None = None,
) -> dict[str, Any]:
    model.eval()
    t_sq = float(np.dot(t_x, t_x))
    z1_full = model(x_all)[:, 1].detach().cpu().numpy().astype(np.float64)
    lg_te = model(x_te).detach().cpu().numpy()
    pred_te = (lg_te > 0.0).astype(np.int64)
    te_both = float(np.mean((pred_te[:, 0] == y_te_np[:, 0]) & (pred_te[:, 1] == y_te_np[:, 1])))

    m_full = project_cross_token_mix(z1_full)
    a_full = z1_full - m_full
    b_x = float(np.dot(m_full, t_x) / t_sq)
    r_m = m_full - b_x * t_x
    margins = z1_full * t_x  # since t_x == 2*y1 - 1
    v_x = float(b_x / b_x_ref) if (b_x_ref is not None and abs(b_x_ref) > 1e-12) else 1.0

    return {
        "test_both_acc": te_both,
        "b_X": b_x,
        "V_X": v_x,
        "additive_energy": float(np.sum(a_full ** 2)),
        "mix_residual_energy": float(np.sum(r_m ** 2)),
        "margin_min": float(np.min(margins)),
        "margin_p10": float(np.percentile(margins, 10)),
    }


@torch.no_grad()
def eval_head_radial_budget(
    pre_params: dict[str, torch.Tensor],
    post_params: dict[str, torch.Tensor],
    lr: float,
    wd: float,
) -> dict[str, float]:
    vd_list, va_list = [], []
    vd_all, va_all = [], []
    for name, p_pre in pre_params.items():
        dd = -(lr * wd) * p_pre
        da = (post_params[name] - p_pre) - dd
        vd_all.append(dd.reshape(-1))
        va_all.append(da.reshape(-1))
        if name.startswith("head."):
            vd_list.append(dd.reshape(-1))
            va_list.append(da.reshape(-1))

    vd_h = torch.cat(vd_list)
    va_h = torch.cat(va_list)
    nd_h = float(torch.linalg.norm(vd_h).item())
    na_h = float(torch.linalg.norm(va_h).item())
    cos_h = float(torch.dot(vd_h, va_h).item() / (nd_h * na_h)) if (nd_h > 1e-12 and na_h > 1e-12) else 0.0
    q_h = float(na_h / nd_h) if nd_h > 1e-12 else 0.0
    chi_h = -cos_h * q_h

    vd_a = torch.cat(vd_all)
    va_a = torch.cat(va_all)
    nd_a = float(torch.linalg.norm(vd_a).item())
    na_a = float(torch.linalg.norm(va_a).item())
    cos_a = float(torch.dot(vd_a, va_a).item() / (nd_a * na_a)) if (nd_a > 1e-12 and na_a > 1e-12) else 0.0

    return {
        "head_norm_decay": nd_h,
        "head_norm_adaptive": na_h,
        "head_cos": cos_h,
        "head_Q_update": q_h,
        "chi_head": chi_h,
        "all_cos": cos_a,
    }


@torch.no_grad()
def eval_full_256(
    model: BinaryRoutingTransformer,
    x_all: torch.Tensor,
    y_bits: torch.Tensor,
    test_idx: torch.Tensor,
    t_x: np.ndarray,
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
    b_all = (m_mat @ t_x) / float(np.dot(t_x, t_x))
    e_mat = m_mat - np.outer(b_all, t_x)
    m_ge3 = POPCOUNT_8 >= 3
    d_dir = float(np.sum(e_mat[m_ge3] ** 2) / max(float(np.sum(m_mat[m_ge3] ** 2)), 1e-15))
    svals = np.linalg.svd(m_mat, compute_uv=False)
    svd_r1 = float((svals[0] ** 2) / max(float(np.sum(svals ** 2)), 1e-15))

    return {
        "full_head_test64_both_acc": both_te,
        "k0_v1_all256": float(v1_all[0]),
        "k0_cross_token_ratio": cross_ratio_m0,
        "b_X_full": float(b_all[255]),
        "D_direction_ge3": d_dir,
        "svd_rank1_share": svd_r1,
        "coalitions_all256": decompose_coalitions(v1_all, thresh=SUFFICIENT_THRESH),
    }, cube


def run_seed_task_x(
    seed: int,
    x_all: torch.Tensor,
    y_bits: torch.Tensor,
    train_idx: torch.Tensor,
    test_idx: torch.Tensor,
    t_x: np.ndarray,
    fork_step: int,
    end_step: int,
    prefix_eval_every: int,
    fork_eval_every: int,
    upd_every: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
    set_seed(seed)
    device = x_all.device
    model = BinaryRoutingTransformer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1.0)
    mask_rng = np.random.default_rng(seed + 100000)

    x_tr, y_tr = x_all[train_idx], y_bits[train_idx]
    x_te = x_all[test_idx]
    y_te_np = y_bits[test_idx].detach().cpu().numpy().astype(np.int64)

    # 1. Shared prefix (step 1 -> fork_step)
    streak = 0
    sustained_step: int | None = None
    prefix_curve: list[dict[str, Any]] = []
    for step in range(1, fork_step + 1):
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

        if step % prefix_eval_every == 0 or step == fork_step:
            model.eval()
            with torch.no_grad():
                lg = model(x_te).detach().cpu().numpy()
            pred = (lg > 0.0).astype(np.int64)
            both_acc = float(np.mean((pred[:, 0] == y_te_np[:, 0]) & (pred[:, 1] == y_te_np[:, 1])))
            prefix_curve.append({"step": step, "test_both_acc": both_acc})
            if both_acc >= SUSTAINED_ACC:
                streak += 1
                if streak >= SUSTAINED_STREAK and sustained_step is None:
                    sustained_step = step
            else:
                streak = 0

    rng_snap = capture_rng_state(mask_rng)
    model_snap = copy.deepcopy(model.state_dict())
    opt_snap = copy.deepcopy(opt.state_dict())

    fork_diag = eval_25step_diag(model, x_all, x_te, y_te_np, t_x, b_x_ref=None)
    b_x_1000 = fork_diag["b_X"]
    fork_full256, cube_fork = eval_full_256(model, x_all, y_bits, test_idx, t_x)

    # 2. Two branches: strong_decay (wd=1.0) vs weak_decay (wd=0.1)
    branches: dict[str, Any] = {}
    cubes: dict[str, np.ndarray] = {f"seed_{seed}_step{fork_step}": cube_fork}
    mask_seqs: dict[str, list[int]] = {}

    for b_name, wd_val in [("strong_decay", 1.0), ("weak_decay", 0.1)]:
        model.load_state_dict(copy.deepcopy(model_snap))
        opt.load_state_dict(copy.deepcopy(opt_snap))
        for pg in opt.param_groups:
            pg["lr"] = LR
            pg["weight_decay"] = wd_val
        b_rng = restore_rng_state(rng_snap)

        t0 = time.perf_counter()
        series_25: list[dict[str, Any]] = [{"step": fork_step, **fork_diag}]
        series_50: list[dict[str, Any]] = []
        seq: list[int] = []

        for step in range(fork_step + 1, end_step + 1):
            offset = step - fork_step
            do_upd = (offset % upd_every == 0) or (offset == 1)

            k_keep = 4 if int(b_rng.integers(0, 2)) == 0 else 6
            chosen = b_rng.choice(N_TOTAL_HEADS, size=k_keep, replace=False)
            seq.append(sum(1 << int(h) for h in chosen))

            m_vec = np.zeros(N_TOTAL_HEADS, dtype=np.float32)
            m_vec[chosen] = 1.0
            m_tensor = torch.from_numpy(m_vec).to(device)

            if do_upd:
                pre_p = {k: v.detach().clone() for k, v in model.named_parameters()}

            model.train()
            opt.zero_grad()
            loss = (
                0.5 * F.binary_cross_entropy_with_logits(model(x_tr), y_tr)
                + 0.5 * F.binary_cross_entropy_with_logits(model(x_tr, m_tensor), y_tr)
            )
            loss.backward()
            opt.step()

            if do_upd:
                post_p = {k: v.detach().clone() for k, v in model.named_parameters()}
                series_50.append({"step": step, **eval_head_radial_budget(pre_p, post_p, LR, wd_val)})

            if offset % fork_eval_every == 0 or step == end_step:
                series_25.append({"step": step, **eval_25step_diag(model, x_all, x_te, y_te_np, t_x, b_x_ref=b_x_1000)})

        end_full256, cube_end = eval_full_256(model, x_all, y_bits, test_idx, t_x)
        cubes[f"seed_{seed}_{b_name}"] = cube_end
        mask_seqs[b_name] = seq

        unstable_cnt = sum(1 for e in series_25 if (e["V_X"] < 0.50 or e["test_both_acc"] < 0.95))
        branches[b_name] = {
            "weight_decay": wd_val,
            "elapsed_sec": time.perf_counter() - t0,
            "unstable_count": unstable_cnt,
            "I_instability": float(unstable_cnt / len(series_25)),
            "min_V_X": min(e["V_X"] for e in series_25),
            "min_test_both_acc": min(e["test_both_acc"] for e in series_25),
            "series_25": series_25,
            "series_50_radial": series_50,
            "final_full256": end_full256,
        }

    mask_identical = bool(mask_seqs["strong_decay"] == mask_seqs["weak_decay"])
    if not mask_identical:
        raise RuntimeError(f"Mask sequences diverged on seed {seed}!")

    seed_rep = {
        "seed": seed,
        "sustained_by_fork": sustained_step is not None,
        "sustained_step": sustained_step,
        "prefix_curve": prefix_curve,
        "mask_sequence_identical": mask_identical,
        "fork_step_full256": fork_full256,
        "branches": branches,
    }
    ckpt_payload = {
        "model_state_dict": {k: v.detach().cpu() for k, v in model_snap.items()},
        "optimizer_state_dict": opt_snap,
        "rng_state": rng_snap,
        "fork_step": fork_step,
    }
    return seed_rep, cubes, ckpt_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 17 Probe D (PURE-MIX-STABILITY)")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test")
    args = parser.parse_args()

    fork_step = 20 if args.dry_run else FORK_STEP
    end_step = 40 if args.dry_run else END_STEP
    prefix_eval = 10 if args.dry_run else PREFIX_EVAL_EVERY
    fork_eval = 10 if args.dry_run else FORK_EVAL_EVERY
    upd_every = 10 if args.dry_run else UPD_EVERY
    seeds = [SEEDS[0]] if args.dry_run else SEEDS
    device = torch.device("cpu" if args.dry_run or not torch.cuda.is_available() else "cuda")

    x_all, y_bits, train_idx, test_idx, t_x = build_task_x_dataset()
    x_all = x_all.to(device)
    y_bits = y_bits.to(device)
    train_idx = train_idx.to(device)
    test_idx = test_idx.to(device)

    seed_reports: list[dict[str, Any]] = []
    all_cubes: dict[str, np.ndarray] = {}
    all_ckpts: dict[str, Any] = {}

    for seed in seeds:
        rep, cubes, ckpt = run_seed_task_x(
            seed, x_all, y_bits, train_idx, test_idx, t_x,
            fork_step, end_step, prefix_eval, fork_eval, upd_every,
        )
        seed_reports.append(rep)
        all_cubes.update(cubes)
        all_ckpts[f"seed_{seed}"] = ckpt

    # Guard checks: k=0 v1 <= 0.75 and cross_token ratio <= 1e-10
    k0_v1s = [r["fork_step_full256"]["k0_v1_all256"] for r in seed_reports] + [
        b["final_full256"]["k0_v1_all256"] for r in seed_reports for b in r["branches"].values()
    ]
    k0_ratios = [r["fork_step_full256"]["k0_cross_token_ratio"] for r in seed_reports] + [
        b["final_full256"]["k0_cross_token_ratio"] for r in seed_reports for b in r["branches"].values()
    ]
    guards_ok = bool(max(k0_v1s) <= 0.75 + 1e-12 and max(k0_ratios) <= 1e-10)

    # Strict scoring R16-P04..P06
    p04_seeds = [
        r["seed"] for r in seed_reports
        if (
            r["sustained_by_fork"]
            and r["fork_step_full256"]["full_head_test64_both_acc"] >= 0.95
            and r["fork_step_full256"]["coalitions_all256"]["A_mid"] >= 0.90
            and r["fork_step_full256"]["b_X_full"] > 0.0
        )
    ]
    p04_ok = bool(len(p04_seeds) >= 1)
    p04 = {"category": "exploration", "status": "CONFIRMED" if p04_ok else "FALSIFIED", "pass": p04_ok, "qualifying_seeds": p04_seeds}

    if not p04_ok:
        p05 = {"category": "exploration", "status": "NOT_TESTED", "pass": False, "reason": "R16-P04 FALSIFIED"}
        p06 = {"category": "exploration", "status": "NOT_TESTED", "pass": False, "reason": "R16-P05 NOT_TESTED"}
    else:
        p05_seeds = [
            r["seed"] for r in seed_reports
            if r["seed"] in p04_seeds and r["branches"]["strong_decay"]["unstable_count"] >= 1
        ]
        p05_ok = bool(len(p05_seeds) >= 1)
        p05 = {"category": "exploration", "status": "CONFIRMED" if p05_ok else "FALSIFIED", "pass": p05_ok, "unstable_strong_seeds": p05_seeds}
        if not p05_ok:
            p06 = {"category": "exploration", "status": "NOT_TESTED", "pass": False, "reason": "R16-P05 FALSIFIED"}
        else:
            p06_seeds = [
                r["seed"] for r in seed_reports
                if (
                    r["seed"] in p05_seeds
                    and r["branches"]["weak_decay"]["min_V_X"] >= 0.80
                    and r["branches"]["weak_decay"]["min_test_both_acc"] >= 0.95
                    and r["branches"]["weak_decay"]["final_full256"]["coalitions_all256"]["A_mid"] >= 0.90
                )
            ]
            p06_ok = bool(len(p06_seeds) >= 1)
            p06 = {"category": "exploration", "status": "CONFIRMED" if p06_ok else "FALSIFIED", "pass": p06_ok, "rescued_weak_seeds": p06_seeds}

    out_dir = resolve_out_dir(args.dry_run)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "colab_sprint17_d_results.json"
    png_path = out_dir / "cross_task_functional_stability_atlas.png"
    npz_path = out_dir / "raw_logits.npz"
    ckpt_path = out_dir / "fork_checkpoints.pt"

    np.savez_compressed(npz_path, **all_cubes)
    torch.save(all_ckpts, ckpt_path)

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 16",
        "sprint": "Sprint 17",
        "probe": "Probe D (PURE-MIX-STABILITY / Task_X)",
        "dry_run": args.dry_run,
        "device": str(device),
        "guards": {"pass": guards_ok, "max_k0_v1": max(k0_v1s), "max_k0_ratio": max(k0_ratios)},
        "seeds": seed_reports,
        "predictions": {"R16-P04": p04, "R16-P05": p05, "R16-P06": p06},
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Plot cross_task_functional_stability_atlas.png (3 rows x n_seeds)
    fig, axes = plt.subplots(3, len(seed_reports), figsize=(6.4 * len(seed_reports), 9.6), dpi=150, squeeze=False)
    for col, rep in enumerate(seed_reports):
        st = rep["branches"]["strong_decay"]
        wk = rep["branches"]["weak_decay"]
        steps25 = [e["step"] for e in st["series_25"]]
        steps50 = [e["step"] for e in st["series_50_radial"]]

        ax0 = axes[0, col]
        ax0.plot(steps25, [e["V_X"] for e in st["series_25"]], color="#4C78A8", marker="o", markersize=3, label="strong V_X (wd=1.0)")
        ax0.plot(steps25, [e["V_X"] for e in wk["series_25"]], color="#E45756", marker="s", markersize=3, label="weak V_X (wd=0.1)")
        ax0.plot(steps25, [e["test_both_acc"] for e in st["series_25"]], color="#4C78A8", linestyle="--", label="strong te")
        ax0.plot(steps25, [e["test_both_acc"] for e in wk["series_25"]], color="#E45756", linestyle="--", label="weak te")
        ax0.axhline(0.50, color="gray", linestyle=":", linewidth=0.9)
        ax0.set_title(
            f"Task_X Seed {rep['seed']} | A_mid: str={st['final_full256']['coalitions_all256']['A_mid']:.2f}, "
            f"wk={wk['final_full256']['coalitions_all256']['A_mid']:.2f}",
            fontsize=9.2,
        )
        ax0.set_ylabel("V_X(t) / Test Acc")
        ax0.grid(True, alpha=0.3)
        ax0.legend(fontsize=7)

        ax1 = axes[1, col]
        ax1.plot(steps25, [e["b_X"] for e in st["series_25"]], color="#4C78A8", label="strong b_X")
        ax1.plot(steps25, [e["b_X"] for e in wk["series_25"]], color="#E45756", label="weak b_X")
        ax1.plot(steps25, [e["margin_p10"] for e in st["series_25"]], color="#4C78A8", linestyle="--", label="strong m_p10")
        ax1.plot(steps25, [e["margin_p10"] for e in wk["series_25"]], color="#E45756", linestyle="--", label="weak m_p10")
        ax1.set_ylabel("b_X / Margin p10")
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=7)

        ax2 = axes[2, col]
        ax2.plot(steps50, [e["chi_head"] for e in st["series_50_radial"]], color="#4C78A8", marker="o", markersize=3, label="strong chi_head")
        ax2.plot(steps50, [e["chi_head"] for e in wk["series_50_radial"]], color="#E45756", marker="s", markersize=3, label="weak chi_head")
        ax2.axhline(1.0, color="gray", linestyle=":", linewidth=0.9)
        ax2.set_xlabel("Training Step")
        ax2.set_ylabel(r"Head Radial Budget $\chi_{\mathrm{head}}$")
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=7)

    fig.suptitle("PURE-MIX-STABILITY (Task_X: y_1 = a_1 XOR b_0): Step-1000 Fork", fontsize=11)
    fig.tight_layout()
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved: {json_path}")
    print(f"Saved: {png_path}")
    print(f"Saved: {npz_path}")
    print(f"Saved: {ckpt_path}")
    print(f"Guards PASS={guards_ok} (max_k0_v1={max(k0_v1s):.4f} <= 0.75, ratio={max(k0_ratios):.3e})")
    print(f"R16-P04={p04['status']}, R16-P05={p05['status']}, R16-P06={p06['status']}")


if __name__ == "__main__":
    main()
