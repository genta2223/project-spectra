"""Project SPECTRA — Sprint 19 Colab GPU Experiment (`NORMALIZATION-CONTENT-FORK`):
2x2 Selective Weight-Decay Surgery Inside Backbone (LayerNorm vs Content, Head WD=1.0 Fixed)
from Archived Sprint 17 Step-1000 Checkpoints.

1) Loads `results/sprint17_colab/probe_d/fork_checkpoints.pt` (seeds 5319, 5320) with exact
   model, optimizer, and RNG states, verifying step-1000 logit agreement against Sprint 17 `raw_logits.npz`.
2) Splits model parameters into 3 disjoint & exhaustive groups:
     - `head`:          `name.startswith("head.")`
     - `normalization`: parameters belonging to `isinstance(m, nn.LayerNorm)` modules
     - `content`:       all remaining backbone parameters
   transplanting exact AdamW moments (`exp_avg`, `exp_avg_sq`, `step`) by parameter name.
3) Runs 4 branches per seed (step 1000 -> 2000, identical mask sequence, head_wd=1.0 fixed):
     - A_strong_all:      norm_wd=1.0, content_wd=1.0, head_wd=1.0
     - B_norm_relief:     norm_wd=0.1, content_wd=1.0, head_wd=1.0
     - C_content_relief:  norm_wd=1.0, content_wd=0.1, head_wd=1.0
     - D_backbone_relief: norm_wd=0.1, content_wd=0.1, head_wd=1.0
4) Computes instant shape sensitivity delta_shape_g on copied step-1000 state, logs 25-step
   5-component additive energies & FSNR/margins, 50-step LayerNorm gamma/beta norms & 3-group
   radial budgets, and step-2000 full 256-mask coalition preservation + `raw_logits.npz`.
5) Strictly scores R18-P04..P06 and renders 3-row `normalization_content_stability_atlas.png`.

Strictly obeys `AST assert == 0`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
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
HEAD_WD_FIXED = 1.0
FORK_STEP = 1000
END_STEP = 2000
EVAL_EVERY = 25
UPD_EVERY = 50
SUFFICIENT_THRESH = 0.95

# (branch_name, norm_wd, content_wd, head_wd)
BRANCH_SPECS = [
    ("A_strong_all", 1.0, 1.0, HEAD_WD_FIXED),
    ("B_norm_relief", 0.1, 1.0, HEAD_WD_FIXED),
    ("C_content_relief", 1.0, 0.1, HEAD_WD_FIXED),
    ("D_backbone_relief", 0.1, 0.1, HEAD_WD_FIXED),
]

POPCOUNT_8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)
COMB_8 = [math.comb(8, k) for k in range(9)]
PAIR_MASKS = [m for m in range(256) if POPCOUNT_8[m] == 2]
CROSS_TOKEN_INPUT_MASK = np.array(
    [((x & 0xF0) != 0) and ((x & 0x0F) != 0) for x in range(256)],
    dtype=bool,
)
H4_NORM = np.array(
    [[1.0 if (bin(u & x).count("1") % 2 == 0) else -1.0 for x in range(16)] for u in range(16)],
    dtype=np.float64,
) / 4.0


def resolve_paths(dry_run: bool) -> tuple[Path, Path]:
    drive_base = Path("/content/drive/MyDrive/project-spectra")
    if drive_base.exists():
        in_dir = drive_base / "results/sprint17_colab/probe_d"
        out_dir = Path("/tmp/spectra_sprint19_dry_run") if dry_run else (drive_base / "results/sprint19_colab/probe_d")
        return in_dir, out_dir
    in_dir = Path("results/sprint17_colab/probe_d")
    out_dir = Path("results/sprint19_colab/probe_d_dry_run") if dry_run else Path("results/sprint19_colab/probe_d")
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


def decompose_5comp_single(z1_256: np.ndarray, t_x: np.ndarray) -> dict[str, float]:
    """5-component orthogonal decomposition on a single (256,) bit-1 logit vector."""
    z_grid = z1_256.reshape(16, 16)
    c_s = float(z_grid.mean())
    g_s = z_grid.mean(axis=1) - c_s  # (16,)
    h_s = z_grid.mean(axis=0) - c_s  # (16,)
    add_vec = (c_s + g_s[:, None] + h_s[None, :]).reshape(256)
    m_vec = z1_256 - add_vec
    b_x = float(np.dot(m_vec, t_x) / float(np.dot(t_x, t_x)))
    r_m = m_vec - b_x * t_x

    g_hat = g_s @ H4_NORM
    h_hat = h_s @ H4_NORM

    e_dc = float(256.0 * (c_s ** 2))
    e_a = float(16.0 * np.sum(g_s ** 2))
    e_b = float(16.0 * np.sum(h_s ** 2))
    e_add = e_dc + e_a + e_b
    e_mix_res = float(np.sum(r_m ** 2))
    e_task_bits = float(16.0 * (g_hat[1] ** 2 + g_hat[2] ** 2 + h_hat[1] ** 2))

    res_var = (e_add + e_mix_res) / 256.0
    fsnr = float((b_x ** 2) / res_var) if res_var > 1e-18 else 1e18

    return {
        "b_X": b_x,
        "E_DC": e_dc,
        "E_A": e_a,
        "E_B": e_b,
        "E_add": e_add,
        "E_mix_res": e_mix_res,
        "E_task_bits": e_task_bits,
        "FSNR": fsnr,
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


def partition_3groups(model: BinaryRoutingTransformer) -> tuple[dict[str, list[tuple[str, nn.Parameter]]], dict[str, Any]]:
    """Disjoint & exhaustive partition into head, normalization (nn.LayerNorm), and content."""
    norm_param_names: set[str] = set()
    for mod_name, mod in model.named_modules():
        if isinstance(mod, nn.LayerNorm):
            for pname, _ in mod.named_parameters(recurse=False):
                full_name = f"{mod_name}.{pname}" if mod_name else pname
                norm_param_names.add(full_name)

    named = list(model.named_parameters())
    head_named: list[tuple[str, nn.Parameter]] = []
    norm_named: list[tuple[str, nn.Parameter]] = []
    content_named: list[tuple[str, nn.Parameter]] = []

    for n, p in named:
        if n.startswith("head."):
            head_named.append((n, p))
        elif n in norm_param_names:
            norm_named.append((n, p))
        else:
            content_named.append((n, p))

    id_h = {id(p) for _, p in head_named}
    id_n = {id(p) for _, p in norm_named}
    id_c = {id(p) for _, p in content_named}
    if (id_h & id_n) or (id_h & id_c) or (id_n & id_c):
        raise RuntimeError("Parameter 3-group partition overlap detected!")
    if len(head_named) + len(norm_named) + len(content_named) != len(named):
        raise RuntimeError("Parameter 3-group partition omission detected!")

    groups = {"head": head_named, "normalization": norm_named, "content": content_named}
    summary = {
        "head_tensors": len(head_named),
        "head_params": sum(p.numel() for _, p in head_named),
        "normalization_tensors": len(norm_named),
        "normalization_params": sum(p.numel() for _, p in norm_named),
        "content_tensors": len(content_named),
        "content_params": sum(p.numel() for _, p in content_named),
        "total_tensors": len(named),
        "total_params": sum(p.numel() for _, p in named),
        "normalization_param_names": [n for n, _ in norm_named],
    }
    return groups, summary


def build_transplanted_3group_adamw(
    model: BinaryRoutingTransformer,
    old_opt_snap: dict[str, Any],
    norm_wd: float,
    content_wd: float,
    head_wd: float,
    device: torch.device,
) -> tuple[torch.optim.AdamW, dict[str, list[tuple[str, nn.Parameter]]], dict[str, Any]]:
    groups, summary = partition_3groups(model)
    named = list(model.named_parameters())

    old_pg = old_opt_snap["param_groups"][0]
    old_states = old_opt_snap["state"]
    state_by_name: dict[str, dict[str, Any]] = {}
    for idx, (n, _) in enumerate(named):
        if idx not in old_states:
            raise RuntimeError(f"Missing optimizer state for param idx={idx} ({n})")
        state_by_name[n] = old_states[idx]

    opt = torch.optim.AdamW(
        [
            {"params": [p for _, p in groups["normalization"]], "weight_decay": norm_wd},
            {"params": [p for _, p in groups["content"]], "weight_decay": content_wd},
            {"params": [p for _, p in groups["head"]], "weight_decay": head_wd},
        ],
        lr=LR,
        betas=old_pg.get("betas", (0.9, 0.999)),
        eps=old_pg.get("eps", 1e-8),
    )

    transplanted = 0
    for grp in ("normalization", "content", "head"):
        for n, p in groups[grp]:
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
    return opt, groups, summary


@torch.no_grad()
def eval_instant_shape_sensitivity(
    model: BinaryRoutingTransformer,
    x_all: torch.Tensor,
    alpha_lambda: float,
) -> dict[str, Any]:
    """Compute delta_shape_g = min_{q>=0} ||z'_g - q*z||_2 / ||z||_2 for head, normalization, content."""
    model.eval()
    z_orig = model(x_all).detach().cpu().numpy().astype(np.float64)
    z_vec = z_orig.reshape(-1)
    z_norm = float(np.linalg.norm(z_vec))

    groups, _ = partition_3groups(model)
    group_names = {g: {n for n, _ in plist} for g, plist in groups.items()}
    scale = 1.0 - alpha_lambda
    out: dict[str, Any] = {}

    for g in ("head", "normalization", "content"):
        tmp = copy.deepcopy(model)
        for n, p in tmp.named_parameters():
            if n in group_names[g]:
                p.mul_(scale)
        z_new = tmp(x_all).detach().cpu().numpy().astype(np.float64)
        zp_vec = z_new.reshape(-1)
        q_star = max(0.0, float(np.dot(zp_vec, z_vec) / max(z_norm ** 2, 1e-18)))
        delta_shape = float(np.linalg.norm(zp_vec - q_star * z_vec) / max(z_norm, 1e-18))
        flips = int(np.sum((z_orig > 0.0) != (z_new > 0.0)))
        out[g] = {"q_star": q_star, "delta_shape": delta_shape, "label_flips": flips}

    out["head_proportional_pass"] = bool(out["head"]["delta_shape"] < 1e-5 and out["head"]["label_flips"] == 0)
    return out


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
    z1_full = model(x_all)[:, 1].detach().cpu().numpy().astype(np.float64)
    lg_te = model(x_te).detach().cpu().numpy()
    pred_te = (lg_te > 0.0).astype(np.int64)
    te_both = float(np.mean((pred_te[:, 0] == y_te_np[:, 0]) & (pred_te[:, 1] == y_te_np[:, 1])))

    dc = decompose_5comp_single(z1_full, t_x)
    margins = np.sort(z1_full * t_x)
    v_x = float(dc["b_X"] / b_x_ref) if abs(b_x_ref) > 1e-12 else 1.0

    return {
        "test_both_acc": te_both,
        "V_X": v_x,
        **dc,
        "margin_min": float(margins[0]),
        "margin_13th": float(margins[12]),
    }


@torch.no_grad()
def eval_50step_diag(
    model: BinaryRoutingTransformer,
    pre_params: dict[str, torch.Tensor],
    post_params: dict[str, torch.Tensor],
    group_param_sets: dict[str, set[str]],
    norm_wd: float,
    content_wd: float,
    head_wd: float,
) -> dict[str, Any]:
    def group_calc(name_set: set[str], wd_val: float) -> dict[str, float]:
        vd_l, va_l = [], []
        for n in sorted(name_set):
            p_pre = pre_params[n]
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

    # LayerNorm gamma / beta norms (block vs final + per-module)
    ln_per_mod: dict[str, dict[str, float]] = {}
    block_g, block_b = [], []
    final_g, final_b = [], []
    for mod_name, mod in model.named_modules():
        if isinstance(mod, nn.LayerNorm):
            g = mod.weight.detach()
            b = mod.bias.detach()
            g_l2 = float(torch.linalg.norm(g).item())
            g_rms = float(torch.sqrt(torch.mean(g ** 2)).item())
            b_l2 = float(torch.linalg.norm(b).item())
            ln_per_mod[mod_name] = {"gamma_l2": g_l2, "gamma_rms": g_rms, "beta_l2": b_l2}
            if mod_name == "ln_f":
                final_g.append(g)
                final_b.append(b)
            else:
                block_g.append(g)
                block_b.append(b)

    bg_cat = torch.cat(block_g)
    bb_cat = torch.cat(block_b)
    fg_cat = torch.cat(final_g)
    fb_cat = torch.cat(final_b)

    return {
        "radial": {
            "head": group_calc(group_param_sets["head"], head_wd),
            "normalization": group_calc(group_param_sets["normalization"], norm_wd),
            "content": group_calc(group_param_sets["content"], content_wd),
        },
        "layernorm_stats": {
            "block_ln_gamma_l2": float(torch.linalg.norm(bg_cat).item()),
            "block_ln_gamma_rms": float(torch.sqrt(torch.mean(bg_cat ** 2)).item()),
            "block_ln_beta_l2": float(torch.linalg.norm(bb_cat).item()),
            "final_ln_gamma_l2": float(torch.linalg.norm(fg_cat).item()),
            "final_ln_gamma_rms": float(torch.sqrt(torch.mean(fg_cat ** 2)).item()),
            "final_ln_beta_l2": float(torch.linalg.norm(fb_cat).item()),
            "per_module": ln_per_mod,
        },
    }


@torch.no_grad()
def eval_full_256(
    model: BinaryRoutingTransformer,
    x_all: torch.Tensor,
    y_bits: torch.Tensor,
    test_idx: torch.Tensor,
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
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 19 Probe D (NORMALIZATION-CONTENT-FORK)")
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

        # Verify step-1000 logit agreement & instant shape sensitivity
        fork_256, cube_1000, ref_pairs = eval_full_256(model, x_all, y_bits, test_idx, ref_pair_set=None)
        ref_cube = npz_in[f"seed_{seed}_step1000"]
        step1000_diff = float(np.max(np.abs(cube_1000 - ref_cube)))
        if step1000_diff > 1e-3:
            raise RuntimeError(f"Step-1000 mismatch on seed {seed}: {step1000_diff}")

        shape_sens = eval_instant_shape_sensitivity(model, x_all, LR * 1.0)
        if not shape_sens["head_proportional_pass"]:
            raise RuntimeError(f"Head instant proportional check failed: {shape_sens}")

        z1_1000 = cube_1000[:, :, 1].astype(np.float64)
        b_x_1000 = decompose_5comp_single(z1_1000[255], t_x)["b_X"]
        init_25 = eval_25step_diag(model, x_all, x_te, y_te_np, t_x, b_x_ref=b_x_1000)

        branches: dict[str, Any] = {}
        mask_seqs: dict[str, list[int]] = {}
        part_summary: dict[str, Any] = {}

        for b_name, norm_wd, content_wd, hd_wd in BRANCH_SPECS:
            model.load_state_dict(copy.deepcopy(model_snap))
            opt, groups, part_summary = build_transplanted_3group_adamw(
                model, opt_snap, norm_wd, content_wd, hd_wd, device
            )
            group_param_sets = {g: {n for n, _ in plist} for g, plist in groups.items()}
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
                    series_50.append({
                        "step": step,
                        **eval_50step_diag(model, pre_p, post_p, group_param_sets, norm_wd, content_wd, hd_wd),
                    })

                if offset % eval_every == 0 or offset == n_steps:
                    series_25.append({"step": step, **eval_25step_diag(model, x_all, x_te, y_te_np, t_x, b_x_ref=b_x_1000)})

            end_256, cube_end, _ = eval_full_256(model, x_all, y_bits, test_idx, ref_pair_set=ref_pairs)
            all_cubes[f"seed_{seed}_{b_name}"] = cube_end
            mask_seqs[b_name] = seq

            unstable_cnt = sum(1 for e in series_25 if (e["V_X"] < 0.50 or e["test_both_acc"] < 0.95))
            branches[b_name] = {
                "norm_wd": norm_wd,
                "content_wd": content_wd,
                "head_wd": hd_wd,
                "elapsed_sec": time.perf_counter() - t0,
                "unstable_count": unstable_cnt,
                "I_instability": float(unstable_cnt / len(series_25)),
                "min_V_X": min(e["V_X"] for e in series_25),
                "min_test_both_acc": min(e["test_both_acc"] for e in series_25),
                "max_E_add": max(e["E_add"] for e in series_25),
                "max_E_DC": max(e["E_DC"] for e in series_25),
                "max_E_task_bits": max(e["E_task_bits"] for e in series_25),
                "final_FSNR": float(series_25[-1]["FSNR"]),
                "series_25": series_25,
                "series_50": series_50,
                "final_full256": end_256,
            }

        ref_seq = mask_seqs["A_strong_all"]
        mask_identical = all(mask_seqs[b] == ref_seq for b in mask_seqs)
        if not mask_identical:
            raise RuntimeError(f"Mask sequences diverged across branches on seed {seed}!")

        seed_reports.append({
            "seed": seed,
            "step1000_logit_max_abs_diff": step1000_diff,
            "partition_summary": part_summary,
            "instant_shape_sensitivity": shape_sens,
            "mask_seq_identical": mask_identical,
            "fork_step_b_X": b_x_1000,
            "fork_step_full256": fork_256,
            "branches": branches,
        })

    # Guards
    max_k0_v1 = max(
        max(rep["fork_step_full256"]["k0_v1_all256"], *(b["final_full256"]["k0_v1_all256"] for b in rep["branches"].values()))
        for rep in seed_reports
    )
    max_k0_ratio = max(
        max(rep["fork_step_full256"]["k0_cross_token_ratio"], *(b["final_full256"]["k0_cross_token_ratio"] for b in rep["branches"].values()))
        for rep in seed_reports
    )
    guards_pass = bool(max_k0_v1 <= 0.75 + 1e-9 and max_k0_ratio <= 1e-10)

    # Strict scoring: R18-P04, R18-P05, R18-P06
    valid_seeds: list[dict[str, Any]] = []
    for rep in seed_reports:
        br_a = rep["branches"]["A_strong_all"]
        br_d = rep["branches"]["D_backbone_relief"]
        ref_ok = (
            br_a["unstable_count"] >= 1
            and br_d["min_test_both_acc"] >= 0.95
            and br_d["min_V_X"] >= 0.80
            and br_d["final_full256"]["coalitions_all256"]["A_mid"] >= 0.90
        )
        rep["reference_valid"] = bool(ref_ok)
        if ref_ok:
            valid_seeds.append(rep)

    # R18-P04: >= 1 valid seed where B_norm_relief reduces I by >= 75% vs A AND final A_mid >= 0.90
    if not valid_seeds:
        p04_status = "NOT_TESTED"
        p04_hits: list[int] = []
    else:
        p04_hits = []
        for rep in valid_seeds:
            i_a = rep["branches"]["A_strong_all"]["I_instability"]
            br_b = rep["branches"]["B_norm_relief"]
            rel_red = 1.0 - (br_b["I_instability"] / i_a) if i_a > 0 else 0.0
            if rel_red >= 0.75 and br_b["final_full256"]["coalitions_all256"]["A_mid"] >= 0.90:
                p04_hits.append(rep["seed"])
        p04_status = "CONFIRMED" if len(p04_hits) >= 1 else "FALSIFIED"

    # R18-P05: both paired seeds valid AND mean(I_C) - mean(I_B) >= 0.025
    if len(valid_seeds) < 2:
        p05_status = "NOT_TESTED"
        p05_diff = None
    else:
        mean_ib = float(np.mean([r["branches"]["B_norm_relief"]["I_instability"] for r in valid_seeds]))
        mean_ic = float(np.mean([r["branches"]["C_content_relief"]["I_instability"] for r in valid_seeds]))
        p05_diff = float(mean_ic - mean_ib)
        p05_status = "CONFIRMED" if p05_diff >= 0.025 else "FALSIFIED"

    # R18-P06: >= 1 selective-relief branch (B or C ONLY, excluding D) maintains te>=0.95, V_X>=0.80
    # across all 41 points AND pair_preservation_rate >= 0.80
    if not valid_seeds:
        p06_status = "NOT_TESTED"
        p06_hits: list[str] = []
    else:
        p06_hits = []
        for rep in valid_seeds:
            for b_name in ("B_norm_relief", "C_content_relief"):
                br = rep["branches"][b_name]
                pr = br["final_full256"]["pair_preservation"]["pair_preservation_rate"]
                if br["min_test_both_acc"] >= 0.95 and br["min_V_X"] >= 0.80 and pr >= 0.80:
                    p06_hits.append(f"{rep['seed']}:{b_name}")
        p06_status = "CONFIRMED" if len(p06_hits) >= 1 else "FALSIFIED"

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "colab_sprint19_d_results.json"
    png_path = out_dir / "normalization_content_stability_atlas.png"
    npz_path = out_dir / "raw_logits.npz"

    np.savez_compressed(npz_path, **all_cubes)

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 18",
        "sprint": "Sprint 19",
        "probe": "Probe D (NORMALIZATION-CONTENT-FORK)",
        "dry_run": args.dry_run,
        "device": str(device),
        "guards": {
            "pass": guards_pass,
            "max_k0_v1_all256": max_k0_v1,
            "max_k0_cross_token_ratio": max_k0_ratio,
        },
        "seeds": seed_reports,
        "predictions": {
            "R18-P04": {
                "category": "exploration",
                "status": p04_status,
                "pass": bool(p04_status == "CONFIRMED"),
                "matching_seeds": p04_hits,
                "valid_seed_count": len(valid_seeds),
            },
            "R18-P05": {
                "category": "exploration",
                "status": p05_status,
                "pass": bool(p05_status == "CONFIRMED"),
                "mean_I_C_minus_I_B": p05_diff,
                "valid_seed_count": len(valid_seeds),
            },
            "R18-P06": {
                "category": "exploration",
                "status": p06_status,
                "pass": bool(p06_status == "CONFIRMED"),
                "matching_runs": p06_hits,
                "valid_seed_count": len(valid_seeds),
            },
        },
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 3-row visualization: normalization_content_stability_atlas.png
    n_cols = len(seed_reports)
    fig, axes = plt.subplots(3, n_cols, figsize=(6.8 * n_cols, 11.2), dpi=160, squeeze=False)
    colors = {
        "A_strong_all": "#d62728",
        "B_norm_relief": "#ff7f0e",
        "C_content_relief": "#2ca02c",
        "D_backbone_relief": "#1f77b4",
    }

    for col, rep in enumerate(seed_reports):
        seed = rep["seed"]
        # Row 0: V_X trajectory
        ax0 = axes[0, col]
        for b_name, _, _, _ in BRANCH_SPECS:
            s25 = rep["branches"][b_name]["series_25"]
            steps = [e["step"] for e in s25]
            vx = [e["V_X"] for e in s25]
            ax0.plot(steps, vx, marker="o", markersize=2.5, linewidth=1.6, color=colors[b_name], label=b_name)
        ax0.axhline(0.80, color="gray", linestyle="--", linewidth=0.9)
        ax0.axhline(0.50, color="red", linestyle=":", linewidth=0.9)
        ax0.set_title(f"Seed {seed} — Amplitude Retention V_X")
        ax0.set_ylabel("V_X = b_X(t) / b_X(1000)")
        ax0.legend(fontsize=7.5, loc="best")
        ax0.grid(alpha=0.3)

        # Row 1: Additive leakage energy E_add (log scale)
        ax1 = axes[1, col]
        for b_name, _, _, _ in BRANCH_SPECS:
            s25 = rep["branches"][b_name]["series_25"]
            steps = [e["step"] for e in s25]
            e_add = [max(e["E_add"], 1e-4) for e in s25]
            ax1.semilogy(steps, e_add, linewidth=1.6, color=colors[b_name], label=b_name)
        ax1.set_title(f"Seed {seed} — Full-Head Additive Leakage E_add")
        ax1.set_ylabel("E_add (log scale)")
        ax1.grid(alpha=0.3)

        # Row 2: Final step-2000 R_k curves + step-1000 reference
        ax2 = axes[2, col]
        ks = list(range(9))
        ax2.plot(ks, rep["fork_step_full256"]["coalitions_all256"]["R_k"], linestyle="--", color="black", linewidth=1.5, label="step1000")
        for b_name, _, _, _ in BRANCH_SPECS:
            rk = rep["branches"][b_name]["final_full256"]["coalitions_all256"]["R_k"]
            pr = rep["branches"][b_name]["final_full256"]["pair_preservation"]["pair_preservation_rate"]
            ax2.plot(ks, rk, marker="s", markersize=3.5, linewidth=1.6, color=colors[b_name], label=f"{b_name} (P={pr:.2f})")
        ax2.set_title(f"Seed {seed} — Step-2000 Coalition Reliability R_k")
        ax2.set_xlabel("Kept Heads k")
        ax2.set_ylabel("Sufficiency Rate R_k")
        ax2.set_ylim(-0.05, 1.05)
        ax2.legend(fontsize=7.2, loc="lower right")
        ax2.grid(alpha=0.3)

    fig.suptitle("Project SPECTRA Sprint 19 — NORMALIZATION-CONTENT-FORK (Head WD=1.0 Fixed)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved JSON: {json_path}")
    print(f"Saved PNG:  {png_path}")
    print(f"Saved NPZ:  {npz_path}")
    print(f"Guards PASS={guards_pass} (max_k0_v1={max_k0_v1:.4f}, ratio={max_k0_ratio:.3e})")
    print(f"R18-P04={p04_status} ({p04_hits}), R18-P05={p05_status} ({p05_diff}), R18-P06={p06_status} ({p06_hits})")
    for rep in seed_reports:
        ps = rep["partition_summary"]
        ss = rep["instant_shape_sensitivity"]
        print(
            f"  Seed {rep['seed']} (diff={rep['step1000_logit_max_abs_diff']:.2e}, "
            f"norm={ps['normalization_tensors']}t/{ps['normalization_params']}p, "
            f"content={ps['content_tensors']}t/{ps['content_params']}p, "
            f"head={ps['head_tensors']}t/{ps['head_params']}p, "
            f"d_shape={ss['head']['delta_shape']:.2e}/{ss['normalization']['delta_shape']:.2e}/{ss['content']['delta_shape']:.2e})"
        )
        for b_name, _, _, _ in BRANCH_SPECS:
            br = rep["branches"][b_name]
            pr = br["final_full256"]["pair_preservation"]["pair_preservation_rate"]
            r2 = br["final_full256"]["coalitions_all256"]["R_k"][2]
            amid = br["final_full256"]["coalitions_all256"]["A_mid"]
            print(
                f"    {b_name:18s}: I={br['I_instability']:.4f} min_VX={br['min_V_X']:.4f} "
                f"min_te={br['min_test_both_acc']:.4f} A_mid={amid:.4f} R2={r2:.4f} pair_pres={pr:.4f} FSNR={br['final_FSNR']:.1f}"
            )


if __name__ == "__main__":
    main()
