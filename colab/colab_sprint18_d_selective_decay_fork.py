"""Project SPECTRA — Sprint 18 Colab GPU Experiment (`SELECTIVE-DECAY-FORK`):
2x2 Selective Weight-Decay Surgery (Head vs Backbone) from Archived Sprint 17 Step-1000 Checkpoints.

1) Loads `results/sprint17_colab/probe_d/fork_checkpoints.pt` (seeds 5319, 5320) with exact
   model, optimizer, and RNG states, verifying step-1000 logit agreement against Sprint 17 `raw_logits.npz`.
2) Splits model parameters into `head` (`name.startswith("head.")`) vs `backbone` (all other params),
   verifying zero overlap & zero omission, and transplants exact AdamW moment states (`exp_avg`,
   `exp_avg_sq`, `step`) by parameter name into a 2-group AdamW optimizer.
3) Runs 4 selective-WD branches per seed (step 1000 -> 2000, identical mask sequence):
     - A_strong_all:      backbone_wd=1.0, head_wd=1.0
     - B_head_relief:     backbone_wd=1.0, head_wd=0.1
     - C_backbone_relief: backbone_wd=0.1, head_wd=1.0
     - D_weak_all:        backbone_wd=0.1, head_wd=0.1
4) Verifies head instant-scaling invariance, k=0 ceiling <= 0.75 & cross-token ratio <= 1e-10,
   logs 25-step FSNR/margin/stability diagnostics, 50-step group radial budgets chi_head/chi_backbone,
   and step-2000 full 256-mask coalition preservation + `raw_logits.npz`.
5) Strictly scores R17-P04..P06 and plots `localized_decay_stability_atlas.png`.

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
EVAL_EVERY = 25
UPD_EVERY = 50
SUFFICIENT_THRESH = 0.95

BRANCH_SPECS = [
    ("A_strong_all", 1.0, 1.0),
    ("B_head_relief", 1.0, 0.1),
    ("C_backbone_relief", 0.1, 1.0),
    ("D_weak_all", 0.1, 0.1),
]

POPCOUNT_8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)
COMB_8 = [math.comb(8, k) for k in range(9)]
PAIR_MASKS = [m for m in range(256) if POPCOUNT_8[m] == 2]
CROSS_TOKEN_INPUT_MASK = np.array(
    [((x & 0xF0) != 0) and ((x & 0x0F) != 0) for x in range(256)],
    dtype=bool,
)


def resolve_paths(dry_run: bool) -> tuple[Path, Path]:
    drive_base = Path("/content/drive/MyDrive/project-spectra")
    if drive_base.exists():
        in_dir = drive_base / "results/sprint17_colab/probe_d"
        out_dir = Path("/tmp/spectra_sprint18_dry_run") if dry_run else (drive_base / "results/sprint18_colab/probe_d")
        return in_dir, out_dir
    in_dir = Path("results/sprint17_colab/probe_d")
    out_dir = Path("results/sprint18_colab/probe_d_dry_run") if dry_run else Path("results/sprint18_colab/probe_d")
    return in_dir, out_dir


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
            "suff_bool": suff,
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
        "suff_bool": suff,
    }


def build_task_x_dataset() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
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
        t_x[idx] = -(1.0 if a_bits[1] == 0 else -1.0) * (1.0 if b_bits[0] == 0 else -1.0)

        key = (a_bits[0], a_bits[1], b_bits[0])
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


def build_transplanted_2group_adamw(
    model: BinaryRoutingTransformer,
    old_opt_snap: dict[str, Any],
    backbone_wd: float,
    head_wd: float,
    device: torch.device,
) -> tuple[torch.optim.AdamW, dict[str, int]]:
    """Split params into backbone vs head, verify partition, and transplant exact AdamW moments."""
    named = list(model.named_parameters())
    head_named = [(n, p) for n, p in named if n.startswith("head.")]
    bb_named = [(n, p) for n, p in named if not n.startswith("head.")]

    head_ids = {id(p) for _, p in head_named}
    bb_ids = {id(p) for _, p in bb_named}
    if (head_ids & bb_ids) or (len(head_named) + len(bb_named) != len(named)):
        raise RuntimeError("Parameter partition overlap or omission detected!")

    old_pg = old_opt_snap["param_groups"][0]
    old_states = old_opt_snap["state"]
    state_by_name: dict[str, dict[str, Any]] = {}
    for idx, (n, _) in enumerate(named):
        if idx not in old_states:
            raise RuntimeError(f"Missing optimizer state for param idx={idx} ({n})")
        state_by_name[n] = old_states[idx]

    opt = torch.optim.AdamW(
        [
            {"params": [p for _, p in bb_named], "weight_decay": backbone_wd},
            {"params": [p for _, p in head_named], "weight_decay": head_wd},
        ],
        lr=LR,
        betas=old_pg.get("betas", (0.9, 0.999)),
        eps=old_pg.get("eps", 1e-8),
    )

    transplanted = 0
    for n, p in bb_named + head_named:
        st_old = state_by_name[n]
        st_new: dict[str, Any] = {}
        for k, v in st_old.items():
            if isinstance(v, torch.Tensor):
                st_new[k] = v.detach().clone().to(device if k != "step" else v.device)
            else:
                st_new[k] = copy.deepcopy(v)
        opt.state[p] = st_new
        transplanted += 1

    if transplanted != len(named):
        raise RuntimeError(f"Transplanted {transplanted} != {len(named)}")
    return opt, {"backbone_tensors": len(bb_named), "head_tensors": len(head_named)}


@torch.no_grad()
def verify_head_instant_scaling(model: BinaryRoutingTransformer, x_all: torch.Tensor, alpha_lambda: float) -> dict[str, Any]:
    """Check that multiplying head.* by (1 - alpha_lambda) scales all logits proportionally with 0 label flips."""
    model.eval()
    logits_orig = model(x_all).detach().cpu().numpy().astype(np.float64)
    tmp = copy.deepcopy(model)
    scale = 1.0 - alpha_lambda
    for n, p in tmp.named_parameters():
        if n.startswith("head."):
            p.mul_(scale)
    logits_scaled = tmp(x_all).detach().cpu().numpy().astype(np.float64)
    max_prop_err = float(np.max(np.abs(logits_scaled - scale * logits_orig)))
    flips = int(np.sum((logits_orig > 0.0) != (logits_scaled > 0.0)))
    return {"max_prop_err": max_prop_err, "label_flips": flips, "pass": bool(max_prop_err < 1e-5 and flips == 0)}


@torch.no_grad()
def eval_25step_diag(
    model: BinaryRoutingTransformer,
    x_all: torch.Tensor,
    x_te: torch.Tensor,
    y_te_np: np.ndarray,
    t_x: np.ndarray,
    b_x_ref: float,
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
    add_e = float(np.sum(a_full ** 2))
    res_e = float(np.sum(r_m ** 2))
    res_var = (add_e + res_e) / 256.0
    fsnr = float((b_x ** 2) / res_var) if res_var > 1e-18 else 1e18

    margins = np.sort(z1_full * t_x)
    v_x = float(b_x / b_x_ref) if abs(b_x_ref) > 1e-12 else 1.0

    return {
        "test_both_acc": te_both,
        "b_X": b_x,
        "V_X": v_x,
        "additive_energy": add_e,
        "mix_residual_energy": res_e,
        "FSNR": fsnr,
        "margin_min": float(margins[0]),
        "margin_13th": float(margins[12]),
    }


@torch.no_grad()
def eval_group_radial_budgets(
    pre_params: dict[str, torch.Tensor],
    post_params: dict[str, torch.Tensor],
    bb_wd: float,
    hd_wd: float,
) -> dict[str, Any]:
    def group_calc(pred_fn, wd_val: float) -> dict[str, float]:
        vd_l, va_l = [], []
        for n, p_pre in pre_params.items():
            if not pred_fn(n):
                continue
            dd = -(LR * wd_val) * p_pre
            da = (post_params[n] - p_pre) - dd
            vd_l.append(dd.reshape(-1))
            va_l.append(da.reshape(-1))
        vd = torch.cat(vd_l)
        va = torch.cat(va_l)
        nd = float(torch.linalg.norm(vd).item())
        na = float(torch.linalg.norm(va).item())
        cos = float(torch.dot(vd, va).item() / (nd * na)) if (nd > 1e-12 and na > 1e-12) else 0.0
        q_u = float(na / nd) if nd > 1e-12 else 0.0
        return {"norm_decay": nd, "norm_adaptive": na, "cos": cos, "Q_update": q_u, "chi": -cos * q_u}

    return {
        "head": group_calc(lambda n: n.startswith("head."), hd_wd),
        "backbone": group_calc(lambda n: not n.startswith("head."), bb_wd),
        "L0": group_calc(lambda n: n.startswith("blocks.0."), bb_wd),
        "L1": group_calc(lambda n: n.startswith("blocks.1."), bb_wd),
    }


@torch.no_grad()
def eval_full_256(
    model: BinaryRoutingTransformer,
    x_all: torch.Tensor,
    y_bits: torch.Tensor,
    test_idx: torch.Tensor,
    t_x: np.ndarray,
    ref_pair_set: set[int] | None = None,
) -> tuple[dict[str, Any], np.ndarray, set[int]]:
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

    coal = decompose_coalitions(v1_all, thresh=SUFFICIENT_THRESH)
    suff_bool = coal.pop("suff_bool")
    cur_pairs = {m for m in PAIR_MASKS if suff_bool[m]}

    pair_stats: dict[str, Any] = {}
    if ref_pair_set is not None:
        preserved = len(ref_pair_set & cur_pairs)
        lost = len(ref_pair_set - cur_pairs)
        gained = len(cur_pairs - ref_pair_set)
        pair_stats = {
            "ref_pairs_count": len(ref_pair_set),
            "preserved_pairs": preserved,
            "lost_pairs": lost,
            "gained_pairs": gained,
            "pair_preservation_rate": float(preserved / len(ref_pair_set)) if ref_pair_set else 1.0,
            "delta_R2": float(coal["R_k"][2] - len(ref_pair_set) / 28.0),
        }

    return {
        "full_head_test64_both_acc": both_te,
        "k0_v1_all256": float(v1_all[0]),
        "k0_cross_token_ratio": cross_ratio_m0,
        "coalitions_all256": coal,
        "pair_preservation": pair_stats,
    }, cube, cur_pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 18 Probe D (SELECTIVE-DECAY-FORK)")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test")
    args = parser.parse_args()

    in_dir, out_dir = resolve_paths(args.dry_run)
    ckpt_in = torch.load(in_dir / "fork_checkpoints.pt", map_location="cpu", weights_only=False)
    npz_in = np.load(in_dir / "raw_logits.npz")

    n_steps = 20 if args.dry_run else (END_STEP - FORK_STEP)
    eval_every = 10 if args.dry_run else EVAL_EVERY
    upd_every = 10 if args.dry_run else UPD_EVERY
    seeds = [SEEDS[0]] if args.dry_run else SEEDS
    device = torch.device("cpu" if args.dry_run or not torch.cuda.is_available() else "cuda")

    x_all, y_bits, train_idx, test_idx, t_x = build_task_x_dataset()
    x_all = x_all.to(device)
    y_bits = y_bits.to(device)
    train_idx = train_idx.to(device)
    test_idx = test_idx.to(device)
    x_tr, y_tr = x_all[train_idx], y_bits[train_idx]
    x_te = x_all[test_idx]
    y_te_np = y_bits[test_idx].detach().cpu().numpy().astype(np.int64)

    seed_reports: list[dict[str, Any]] = []
    all_cubes: dict[str, np.ndarray] = {}

    for seed in seeds:
        ck = ckpt_in[f"seed_{seed}"]
        model_snap = ck["model_state_dict"]
        opt_snap = ck["optimizer_state_dict"]
        rng_snap = ck["rng_state"]

        model = BinaryRoutingTransformer().to(device)
        model.load_state_dict(copy.deepcopy(model_snap))

        # Verify step-1000 logit agreement & head instant scaling check
        fork_256, cube_1000, ref_pairs = eval_full_256(model, x_all, y_bits, test_idx, t_x, ref_pair_set=None)
        ref_cube = npz_in[f"seed_{seed}_step1000"]
        step1000_diff = float(np.max(np.abs(cube_1000 - ref_cube)))
        if step1000_diff > 1e-3:
            raise RuntimeError(f"Step-1000 mismatch on seed {seed}: {step1000_diff}")

        head_scale_check = verify_head_instant_scaling(model, x_all, LR * 1.0)
        if not head_scale_check["pass"]:
            raise RuntimeError(f"Head instant scaling check failed: {head_scale_check}")

        z1_1000 = cube_1000[:, :, 1].astype(np.float64)
        b_x_1000 = float(np.dot(project_cross_token_mix(z1_1000[255]), t_x) / np.dot(t_x, t_x))
        init_25 = eval_25step_diag(model, x_all, x_te, y_te_np, t_x, b_x_ref=b_x_1000)

        branches: dict[str, Any] = {}
        mask_seqs: dict[str, list[int]] = {}
        part_info: dict[str, int] = {}

        for b_name, bb_wd, hd_wd in BRANCH_SPECS:
            model.load_state_dict(copy.deepcopy(model_snap))
            opt, part_info = build_transplanted_2group_adamw(model, opt_snap, bb_wd, hd_wd, device)
            b_rng = restore_rng_state(rng_snap)

            t0 = time.perf_counter()
            series_25: list[dict[str, Any]] = [{"step": FORK_STEP, **init_25}]
            series_50: list[dict[str, Any]] = []
            seq: list[int] = []

            for offset in range(1, n_steps + 1):
                step = FORK_STEP + offset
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
                    series_50.append({"step": step, **eval_group_radial_budgets(pre_p, post_p, bb_wd, hd_wd)})

                if offset % eval_every == 0 or offset == n_steps:
                    series_25.append({"step": step, **eval_25step_diag(model, x_all, x_te, y_te_np, t_x, b_x_ref=b_x_1000)})

            end_256, cube_end, _ = eval_full_256(model, x_all, y_bits, test_idx, t_x, ref_pair_set=ref_pairs)
            all_cubes[f"seed_{seed}_{b_name}"] = cube_end
            mask_seqs[b_name] = seq

            unstable_cnt = sum(1 for e in series_25 if (e["V_X"] < 0.50 or e["test_both_acc"] < 0.95))
            branches[b_name] = {
                "backbone_wd": bb_wd,
                "head_wd": hd_wd,
                "elapsed_sec": time.perf_counter() - t0,
                "unstable_count": unstable_cnt,
                "I_instability": float(unstable_cnt / len(series_25)),
                "min_V_X": min(e["V_X"] for e in series_25),
                "min_test_both_acc": min(e["test_both_acc"] for e in series_25),
                "max_additive_energy": max(e["additive_energy"] for e in series_25),
                "series_25": series_25,
                "series_50_radial": series_50,
                "final_full256": end_256,
            }

        ref_seq = mask_seqs["A_strong_all"]
        all_masks_id = all(seq == ref_seq for seq in mask_seqs.values())
        if not all_masks_id:
            raise RuntimeError(f"Mask sequence diverged on seed {seed}!")

        seed_reports.append({
            "seed": seed,
            "step1000_logit_max_abs_diff": step1000_diff,
            "head_instant_scaling_check": head_scale_check,
            "param_partition": part_info,
            "all_4_branches_mask_identical": all_masks_id,
            "b_X_1000": b_x_1000,
            "fork_step_R_k": fork_256["coalitions_all256"]["R_k"],
            "fork_step_R_2": fork_256["coalitions_all256"]["R_k"][2],
            "branches": branches,
        })

    # Guard checks
    k0_v1s = [b["final_full256"]["k0_v1_all256"] for r in seed_reports for b in r["branches"].values()]
    k0_ratios = [b["final_full256"]["k0_cross_token_ratio"] for r in seed_reports for b in r["branches"].values()]
    guards_ok = bool(max(k0_v1s) <= 0.75 + 1e-12 and max(k0_ratios) <= 1e-10)

    # Strict scoring R17-P04..P06
    qual_seeds: list[dict[str, Any]] = []
    for r in seed_reports:
        ba = r["branches"]["A_strong_all"]
        bd = r["branches"]["D_weak_all"]
        if (
            ba["unstable_count"] >= 1
            and bd["min_V_X"] >= 0.80
            and bd["min_test_both_acc"] >= 0.95
            and bd["final_full256"]["coalitions_all256"]["A_mid"] >= 0.90
        ):
            qual_seeds.append(r)

    if not qual_seeds:
        p04 = {"category": "exploration", "status": "NOT_TESTED", "pass": False, "reason": "No seed passed reference A/D check"}
        p05 = {"category": "exploration", "status": "NOT_TESTED", "pass": False, "reason": "Reference A/D check not met"}
        p06 = {"category": "exploration", "status": "NOT_TESTED", "pass": False, "reason": "Reference A/D check not met"}
    else:
        p04_hits = []
        for r in qual_seeds:
            ia = r["branches"]["A_strong_all"]["I_instability"]
            ib = r["branches"]["B_head_relief"]["I_instability"]
            ab = r["branches"]["B_head_relief"]["final_full256"]["coalitions_all256"]["A_mid"]
            red = float(1.0 - ib / ia) if ia > 1e-12 else 0.0
            if red >= 0.75 and ab >= 0.90:
                p04_hits.append({"seed": r["seed"], "rel_reduction": red, "B_A_mid": ab})
        p04 = {"category": "exploration", "status": "CONFIRMED" if p04_hits else "FALSIFIED", "pass": bool(p04_hits), "matching_seeds": p04_hits}

        if len(qual_seeds) == 2:
            diffs = [r["branches"]["C_backbone_relief"]["I_instability"] - r["branches"]["B_head_relief"]["I_instability"] for r in qual_seeds]
            mean_diff = float(sum(diffs) / 2.0)
            p05 = {"category": "exploration", "status": "CONFIRMED" if mean_diff >= 0.025 else "FALSIFIED", "pass": bool(mean_diff >= 0.025), "per_seed_IC_minus_IB": diffs, "mean_diff": mean_diff}
        else:
            p05 = {"category": "exploration", "status": "NOT_TESTED", "pass": False, "reason": "Requires both paired seeds"}

        p06_hits = []
        for r in qual_seeds:
            r2_1000 = r["fork_step_R_2"]
            for bn in ("B_head_relief", "C_backbone_relief"):
                b = r["branches"][bn]
                r2_2000 = b["final_full256"]["coalitions_all256"]["R_k"][2]
                if b["min_test_both_acc"] >= 0.95 and b["min_V_X"] >= 0.80 and r2_2000 >= r2_1000 - 0.10:
                    p06_hits.append({"seed": r["seed"], "branch": bn, "R2_1000": r2_1000, "R2_2000": r2_2000})
        p06 = {"category": "exploration", "status": "CONFIRMED" if p06_hits else "FALSIFIED", "pass": bool(p06_hits), "matching_branches": p06_hits}

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "colab_sprint18_d_results.json"
    png_path = out_dir / "localized_decay_stability_atlas.png"
    npz_path = out_dir / "raw_logits.npz"

    np.savez_compressed(npz_path, **all_cubes)

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 17",
        "sprint": "Sprint 18",
        "probe": "Probe D (SELECTIVE-DECAY-FORK)",
        "dry_run": args.dry_run,
        "device": str(device),
        "guards": {"pass": guards_ok, "max_k0_v1": max(k0_v1s), "max_k0_ratio": max(k0_ratios)},
        "seeds": seed_reports,
        "predictions": {"R17-P04": p04, "R17-P05": p05, "R17-P06": p06},
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Plot localized_decay_stability_atlas.png
    fig, axes = plt.subplots(3, len(seed_reports), figsize=(6.5 * len(seed_reports), 10.0), dpi=150, squeeze=False)
    colors = {
        "A_strong_all": "#4C78A8",
        "B_head_relief": "#E45756",
        "C_backbone_relief": "#F58518",
        "D_weak_all": "#54A24B",
    }
    ks = list(range(9))
    for col, rep in enumerate(seed_reports):
        ax0, ax1, ax2 = axes[0, col], axes[1, col], axes[2, col]
        ax2.plot(ks, rep["fork_step_R_k"], color="black", linestyle=":", linewidth=2.0, label=f"step1000 (R2={rep['fork_step_R_2']:.2f})")
        for b_name, _, _ in BRANCH_SPECS:
            b = rep["branches"][b_name]
            c = colors[b_name]
            short = b_name.split("_")[0]
            st25 = [e["step"] for e in b["series_25"]]
            ax0.plot(st25, [e["V_X"] for e in b["series_25"]], color=c, linewidth=1.8, label=f"{short}: I={b['I_instability']:.2f}, minV={b['min_V_X']:.2f}")
            ax1.plot(st25, [e["additive_energy"] for e in b["series_25"]], color=c, linewidth=1.6, label=f"{short} add_E (max={b['max_additive_energy']:.0f})")
            co = b["final_full256"]["coalitions_all256"]
            pp = b["final_full256"]["pair_preservation"]
            ax2.plot(ks, co["R_k"], color=c, marker="o", markersize=3.5, linewidth=1.8, label=f"{short}: R2={co['R_k'][2]:.2f} (pres={pp['pair_preservation_rate']*100:.0f}%)")

        ax0.axhline(0.50, color="gray", linestyle=":", linewidth=0.9)
        ax0.set_title(f"Seed {rep['seed']} Selective-WD Fork (step1000 diff={rep['step1000_logit_max_abs_diff']:.1e})", fontsize=9.2)
        ax0.set_ylabel("Amplitude Retention V_X(t)")
        ax0.grid(True, alpha=0.3)
        ax0.legend(fontsize=7)

        ax1.set_ylabel("Unwanted Additive Energy ||a_S||^2")
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=7)

        ax2.set_xlabel("Retained Heads k")
        ax2.set_ylabel("Final Sufficient Fraction R_k")
        ax2.set_xticks(ks)
        ax2.set_ylim(-0.05, 1.05)
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=7, loc="lower right")

    fig.suptitle("SELECTIVE-DECAY-FORK (Task_X): Head vs Backbone Weight Decay Surgery", fontsize=11)
    fig.tight_layout()
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved: {json_path}")
    print(f"Saved: {png_path}")
    print(f"Saved: {npz_path}")
    print(f"Guards PASS={guards_ok} (max_k0_v1={max(k0_v1s):.4f} <= 0.75, ratio={max(k0_ratios):.3e})")
    print(f"R17-P04={p04['status']}, R17-P05={p05['status']}, R17-P06={p06['status']}")


if __name__ == "__main__":
    main()
