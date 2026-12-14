"""Project SPECTRA — Sprint 15 Colab GPU Experiment (`STABILITY-FORK`):
Step-1000 Causal Fork Intervention (wd=1.0 Control vs wd=0.1 Decay Relief).

1) Trains Task R (`independent_binary`, subset coalition training k in {4, 6}, lr=0.0015) on
   seeds [5317, 5318] for a shared prefix (step 0 -> 1000, wd=1.0).
2) At step 1000, evaluates full 256 masks and snapshots exact model state_dict, optimizer state_dict,
   Python/NumPy/PyTorch/CUDA RNG states, and mask RNG state (saved to `fork_checkpoints.pt`).
3) Resumes 2 forks from the exact saved state (reusing the same optimizer instance, modifying ONLY
   `param_group['weight_decay']` and verifying identical mask sequences):
     - control:      wd = 1.0 (step 1000 -> 2000)
     - decay_relief: wd = 0.1 (step 1000 -> 2000)
4) Logs 10-mask diagnostics every 100 steps (1000..2000), fixed-mask loss/weight-norm/gradient-cosine
   every 250 steps (1000..2000), and full 256-mask cubes at step 1000 & 2000 (`raw_logits.npz`).
5) Strictly scores R14-P04..P06 (`CONFIRMED / FALSIFIED / NOT_TESTED`) and plots `functional_stability_fork.png`.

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
FORK_STEP = 1000
END_STEP = 2000
EVAL_EVERY = 100
GRAD_EVERY = 250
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
        return Path("/tmp/spectra_sprint15_dry_run") if os.name != "nt" else Path("results/sprint15_colab/probe_d_dry_run")
    drive_root = Path("/content/drive/MyDrive/project-spectra/results/sprint15_colab/probe_d")
    if Path("/content/drive/MyDrive").exists():
        return drive_root
    return Path("results/sprint15_colab/probe_d")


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
            "K_core": None,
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
    k_core = [h for h in range(8) if (core_mask >> h) & 1]

    return {
        "coalition_family_empty": False,
        "k_min": min(int(POPCOUNT_8[m]) for m in min_masks),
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
def eval_10masks(
    model: BinaryRoutingTransformer,
    x_all: torch.Tensor,
    x_te: torch.Tensor,
    y_te_np: np.ndarray,
    t_mix: np.ndarray,
    b_full_ref: float | None = None,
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
    vb = float(b_full / b_full_ref) if (b_full_ref is not None and abs(b_full_ref) > 1e-12) else 1.0

    return {
        "test_both_acc": te_both,
        "b_full": b_full,
        "V_b": vb,
        "B0": float(np.sum(b_single[:4])),
        "B1": float(np.sum(b_single[4:])),
        "C_mean": c_mean,
        "N_eff": n_eff,
        "C_sign": c_sign,
    }


def eval_grad_and_norms(
    model: BinaryRoutingTransformer,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
) -> dict[str, Any]:
    """Fixed-mask diagnostic (does not touch RNG or optimizer state)."""
    model.eval()
    device = x_tr.device
    fixed_mask = torch.tensor([1, 1, 0, 0, 1, 1, 0, 0], dtype=torch.float32, device=device)

    params = [p for p in model.parameters() if p.requires_grad]
    loss_full = F.binary_cross_entropy_with_logits(model(x_tr), y_tr)
    g_full = torch.autograd.grad(loss_full, params, retain_graph=False)
    loss_sub = F.binary_cross_entropy_with_logits(model(x_tr, fixed_mask), y_tr)
    g_sub = torch.autograd.grad(loss_sub, params, retain_graph=False)

    vf = torch.cat([g.detach().reshape(-1) for g in g_full])
    vs = torch.cat([g.detach().reshape(-1) for g in g_sub])
    denom = float(torch.linalg.norm(vf).item() * torch.linalg.norm(vs).item())
    grad_cos = float(torch.dot(vf, vs).item() / denom) if denom > 1e-12 else 0.0

    def mod_norm(mod: nn.Module) -> float:
        return float(math.sqrt(sum(float(p.detach().pow(2).sum().item()) for p in mod.parameters())))

    return {
        "loss_full": float(loss_full.item()),
        "loss_fixed_sub": float(loss_sub.item()),
        "grad_cos_full_vs_sub": grad_cos,
        "norm_L0": mod_norm(model.blocks[0]),
        "norm_L1": mod_norm(model.blocks[1]),
        "norm_head": mod_norm(model.head),
    }


@torch.no_grad()
def eval_full_256(
    model: BinaryRoutingTransformer,
    x_all: torch.Tensor,
    y_bits: torch.Tensor,
    test_idx: torch.Tensor,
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

    return {
        "full_head_test64_both_acc": both_te,
        "k0_v1_all256": float(v1_all[0]),
        "k0_cross_token_ratio": cross_ratio_m0,
        "coalitions_all256": decompose_coalitions(v1_all, thresh=SUFFICIENT_THRESH),
    }, cube


def run_fork_for_seed(
    seed: int,
    x_all: torch.Tensor,
    y_bits: torch.Tensor,
    train_idx: torch.Tensor,
    test_idx: torch.Tensor,
    t_mix: np.ndarray,
    fork_step: int,
    end_step: int,
    eval_every: int,
    grad_every: int,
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

        if step % eval_every == 0 or step == fork_step:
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

    # Snapshot exact state at fork_step BEFORE any evaluation that might touch RNG
    rng_snap = capture_rng_state(mask_rng)
    model_snap = copy.deepcopy(model.state_dict())
    opt_snap = copy.deepcopy(opt.state_dict())

    fork_10 = eval_10masks(model, x_all, x_te, y_te_np, t_mix, b_full_ref=None)
    b_full_fork = fork_10["b_full"]
    fork_grad = eval_grad_and_norms(model, x_tr, y_tr)
    fork_full256, cube_fork = eval_full_256(model, x_all, y_bits, test_idx)

    # 2. Two forks reusing the exact same model & optimizer instances
    branches: dict[str, Any] = {}
    cubes: dict[str, np.ndarray] = {f"seed_{seed}_step{fork_step}": cube_fork}
    mask_seqs: dict[str, list[int]] = {}

    for b_name, wd_val in [("control", 1.0), ("decay_relief", 0.1)]:
        model.load_state_dict(copy.deepcopy(model_snap))
        opt.load_state_dict(copy.deepcopy(opt_snap))
        for pg in opt.param_groups:
            pg["weight_decay"] = wd_val
        b_mask_rng = restore_rng_state(rng_snap)

        t0 = time.perf_counter()
        series_10: list[dict[str, Any]] = [{"step": fork_step, **fork_10}]
        series_grad: list[dict[str, Any]] = [{"step": fork_step, **fork_grad}]
        seq: list[int] = []

        for step in range(fork_step + 1, end_step + 1):
            model.train()
            opt.zero_grad()
            k_keep = 4 if int(b_mask_rng.integers(0, 2)) == 0 else 6
            chosen = b_mask_rng.choice(N_TOTAL_HEADS, size=k_keep, replace=False)
            mask_int = sum(1 << int(h) for h in chosen)
            seq.append(mask_int)

            m_vec = np.zeros(N_TOTAL_HEADS, dtype=np.float32)
            m_vec[chosen] = 1.0
            m_tensor = torch.from_numpy(m_vec).to(device)
            loss = (
                0.5 * F.binary_cross_entropy_with_logits(model(x_tr), y_tr)
                + 0.5 * F.binary_cross_entropy_with_logits(model(x_tr, m_tensor), y_tr)
            )
            loss.backward()
            opt.step()

            if step % eval_every == 0 or step == end_step:
                series_10.append({"step": step, **eval_10masks(model, x_all, x_te, y_te_np, t_mix, b_full_ref=b_full_fork)})
            if step % grad_every == 0 or step == end_step:
                series_grad.append({"step": step, **eval_grad_and_norms(model, x_tr, y_tr)})

        end_full256, cube_end = eval_full_256(model, x_all, y_bits, test_idx)
        cubes[f"seed_{seed}_{b_name}"] = cube_end
        mask_seqs[b_name] = seq
        branches[b_name] = {
            "weight_decay": wd_val,
            "elapsed_sec": time.perf_counter() - t0,
            "series_10masks": series_10,
            "series_grad_norms": series_grad,
            "final_full256": end_full256,
        }

    mask_identical = bool(mask_seqs["control"] == mask_seqs["decay_relief"])
    if not mask_identical:
        raise RuntimeError(f"Mask sequences diverged between forks on seed {seed}!")

    seed_report = {
        "seed": seed,
        "sustained_by_fork": sustained_step is not None,
        "sustained_step": sustained_step,
        "mask_sequence_identical": mask_identical,
        "fork_step_full256": fork_full256,
        "fork_step_10masks": fork_10,
        "branches": branches,
    }
    ckpt_payload = {
        "model_state_dict": {k: v.detach().cpu() for k, v in model_snap.items()},
        "optimizer_state_dict": opt_snap,
        "fork_step": fork_step,
    }
    return seed_report, cubes, ckpt_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 15 Probe D (STABILITY-FORK)")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test")
    args = parser.parse_args()

    fork_step = 20 if args.dry_run else FORK_STEP
    end_step = 40 if args.dry_run else END_STEP
    eval_every = 10 if args.dry_run else EVAL_EVERY
    grad_every = 10 if args.dry_run else GRAD_EVERY
    seeds = [SEEDS[0]] if args.dry_run else SEEDS
    device = torch.device("cpu" if args.dry_run or not torch.cuda.is_available() else "cuda")

    x_all, y_bits, train_idx, test_idx, t_mix = build_task_r_dataset()
    x_all = x_all.to(device)
    y_bits = y_bits.to(device)
    train_idx = train_idx.to(device)
    test_idx = test_idx.to(device)

    seed_reports: list[dict[str, Any]] = []
    all_cubes: dict[str, np.ndarray] = {}
    all_ckpts: dict[str, Any] = {}

    for seed in seeds:
        rep, cubes, ckpt = run_fork_for_seed(
            seed, x_all, y_bits, train_idx, test_idx, t_mix,
            fork_step, end_step, eval_every, grad_every,
        )
        seed_reports.append(rep)
        all_cubes.update(cubes)
        all_ckpts[f"seed_{seed}"] = ckpt

    # Guard checks
    k0_v1s = [r["fork_step_full256"]["k0_v1_all256"] for r in seed_reports] + [
        b["final_full256"]["k0_v1_all256"] for r in seed_reports for b in r["branches"].values()
    ]
    k0_ratios = [r["fork_step_full256"]["k0_cross_token_ratio"] for r in seed_reports] + [
        b["final_full256"]["k0_cross_token_ratio"] for r in seed_reports for b in r["branches"].values()
    ]
    guards_ok = bool(max(k0_v1s) <= 0.875 + 1e-12 and max(k0_ratios) <= 1e-10)

    # Strict scoring of R14-P04..P06 on seed 5317
    r5317 = next((r for r in seed_reports if r["seed"] == 5317), None)
    if r5317 is None or not r5317["sustained_by_fork"]:
        p04 = {"category": "exploration", "status": "NOT_TESTED", "pass": False, "reason": "seed 5317 not sustained by fork_step"}
        p05 = {"category": "exploration", "status": "NOT_TESTED", "pass": False, "reason": "R14-P04 NOT_TESTED"}
        p06 = {"category": "exploration", "status": "NOT_TESTED", "pass": False, "reason": "R14-P04 NOT_TESTED"}
    else:
        ctrl = r5317["branches"]["control"]
        rel = r5317["branches"]["decay_relief"]
        vb_ctrl = ctrl["series_10masks"][-1]["V_b"]
        vb_rel = rel["series_10masks"][-1]["V_b"]
        te_rel = rel["final_full256"]["full_head_test64_both_acc"]
        a_ctrl = ctrl["final_full256"]["coalitions_all256"]["A_mid"]
        a_rel = rel["final_full256"]["coalitions_all256"]["A_mid"]

        p04_ok = bool(vb_ctrl <= 0.50)
        p04 = {"category": "exploration", "status": "CONFIRMED" if p04_ok else "FALSIFIED", "pass": p04_ok, "V_b_control": vb_ctrl}
        if p04_ok:
            p05_ok = bool(vb_rel >= 0.80 and te_rel >= 0.95)
            p05 = {"category": "exploration", "status": "CONFIRMED" if p05_ok else "FALSIFIED", "pass": p05_ok, "V_b_relief": vb_rel, "te_relief": te_rel}
            p06_ok = bool(a_rel >= 0.90 and (a_rel - a_ctrl) >= 0.40)
            p06 = {"category": "exploration", "status": "CONFIRMED" if p06_ok else "FALSIFIED", "pass": p06_ok, "A_mid_control": a_ctrl, "A_mid_relief": a_rel, "delta_A_mid": a_rel - a_ctrl}
        else:
            p05 = {"category": "exploration", "status": "NOT_TESTED", "pass": False, "reason": "R14-P04 FALSIFIED"}
            p06 = {"category": "exploration", "status": "NOT_TESTED", "pass": False, "reason": "R14-P04 FALSIFIED"}

    out_dir = resolve_out_dir(args.dry_run)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "colab_sprint15_d_results.json"
    png_path = out_dir / "functional_stability_fork.png"
    npz_path = out_dir / "raw_logits.npz"
    ckpt_path = out_dir / "fork_checkpoints.pt"

    np.savez_compressed(npz_path, **all_cubes)
    torch.save(all_ckpts, ckpt_path)

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 14",
        "sprint": "Sprint 15",
        "probe": "Probe D (STABILITY-FORK)",
        "dry_run": args.dry_run,
        "device": str(device),
        "guards": {"pass": guards_ok, "max_k0_v1": max(k0_v1s), "max_k0_ratio": max(k0_ratios)},
        "seeds": seed_reports,
        "predictions": {"R14-P04": p04, "R14-P05": p05, "R14-P06": p06},
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Plot functional_stability_fork.png (rows: V_b & test_acc, B0/B1, C_mean & N_eff; cols: seeds)
    fig, axes = plt.subplots(3, len(seed_reports), figsize=(6.2 * len(seed_reports), 9.2), dpi=150, squeeze=False)
    for col, rep in enumerate(seed_reports):
        ctrl = rep["branches"]["control"]
        rel = rep["branches"]["decay_relief"]
        steps = [e["step"] for e in ctrl["series_10masks"]]

        ax0 = axes[0, col]
        ax0.plot(steps, [e["V_b"] for e in ctrl["series_10masks"]], color="#4C78A8", marker="o", label="ctrl V_b (wd=1.0)")
        ax0.plot(steps, [e["V_b"] for e in rel["series_10masks"]], color="#E45756", marker="s", label="relief V_b (wd=0.1)")
        ax0.plot(steps, [e["test_both_acc"] for e in ctrl["series_10masks"]], color="#4C78A8", linestyle="--", label="ctrl te")
        ax0.plot(steps, [e["test_both_acc"] for e in rel["series_10masks"]], color="#E45756", linestyle="--", label="relief te")
        ac = ctrl["final_full256"]["coalitions_all256"]["A_mid"]
        ar = rel["final_full256"]["coalitions_all256"]["A_mid"]
        ax0.set_title(f"Seed {rep['seed']} Fork | Final A_mid: ctrl={ac:.2f}, relief={ar:.2f}", fontsize=9.5)
        ax0.set_ylabel("V_b(t) / Test Acc")
        ax0.grid(True, alpha=0.3)
        ax0.legend(fontsize=7)

        ax1 = axes[1, col]
        ax1.plot(steps, [e["B0"] for e in ctrl["series_10masks"]], color="#4C78A8", linestyle="-", label="ctrl B0")
        ax1.plot(steps, [e["B1"] for e in ctrl["series_10masks"]], color="#4C78A8", linestyle=":", label="ctrl B1")
        ax1.plot(steps, [e["B0"] for e in rel["series_10masks"]], color="#E45756", linestyle="-", label="relief B0")
        ax1.plot(steps, [e["B1"] for e in rel["series_10masks"]], color="#E45756", linestyle=":", label="relief B1")
        ax1.set_ylabel("Layer Amplitude Sum B0, B1")
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=7)

        ax2 = axes[2, col]
        ax2.plot(steps, [e["C_mean"] for e in ctrl["series_10masks"]], color="#4C78A8", marker="o", label="ctrl C_mean")
        ax2.plot(steps, [e["C_mean"] for e in rel["series_10masks"]], color="#E45756", marker="s", label="relief C_mean")
        ax2.plot(steps, [e["N_eff"] / 8.0 for e in ctrl["series_10masks"]], color="#4C78A8", linestyle="--", label="ctrl N_eff/8")
        ax2.plot(steps, [e["N_eff"] / 8.0 for e in rel["series_10masks"]], color="#E45756", linestyle="--", label="relief N_eff/8")
        ax2.set_xlabel("Training Step")
        ax2.set_ylabel("C_mean / (N_eff / 8)")
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=7)

    fig.suptitle("STABILITY-FORK: Step-1000 Causal Fork (wd=1.0 vs wd=0.1)", fontsize=11)
    fig.tight_layout()
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved: {json_path}")
    print(f"Saved: {png_path}")
    print(f"Saved: {npz_path}")
    print(f"Saved: {ckpt_path}")
    print(f"Guards PASS={guards_ok} (max_k0_v1={max(k0_v1s):.4f}, ratio={max(k0_ratios):.3e})")
    print(f"R14-P04={p04['status']}, R14-P05={p05['status']}, R14-P06={p06['status']}")


if __name__ == "__main__":
    main()
