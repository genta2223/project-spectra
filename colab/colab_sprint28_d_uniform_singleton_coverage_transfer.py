"""Project SPECTRA — Sprint 28 Colab GPU Experiment (`UNIFORM-SINGLETON-COVERAGE-TRANSFER`):
Prospective External Transfer of Fixed 10% Uniform Singleton Coverage on Brand-New Independent
Seeds `[5329, 5330]` (6,000 Total Updates) + 3-Layer Pairwise Synthesis (`ORIG / RI / ADD`, M11 & M14).

1) Pre-trains 2 brand-new independent seeds [5329, 5330] (Step 0 -> 1000, exact Sprint 20/25/26
   protocol), verifies formation eligibility, records Step-1000 Formation Reserve (`Q_reserve`,
   `F_reserve`, fixed threshold 10.0 `HIGH/LOW`), and saves `fork_checkpoints.pt`.
2) Pre-generates the full 1,000-step original mask sequence FIRST from `rng_snap["mask_bitgen"]`
   so replacements never shift RNG consumption, and runs 2 branches (Step 1000 -> 2000,
   `AdamW(lr=0.0015, backbone_wd=0.1, head_wd=1.0)`, `masks_per_update=1`, `0.5/0.5` loss,
   `actual_caps=0` strictly enforced):
   - `A_original`: untouched original mask sequence (also checks Formation Reserve prediction).
   - `C_uniform_singleton`: at steps 1010, 1020, ..., 2000 (100 steps, 10%), replaces mask with
     deterministic cyclic order of all 8 heads `[0, 1, 2, 3, 4, 5, 6, 7]`.
3) Logs all 1,001-step `test64` accuracy (`N_bad_all`), shadow `N_shock` / `U_max`, 25-step series,
   12-step atlas (`R_1, R_2, P_1, P_2, L_1, G_1, L_2, G_2`, `min_t P_1/P_2`, first `R_1=1` step,
   all 8 single-head train192/test64/all256 bit1 & both-bit acc + decompositions), Step 1000/2000
   full 256-mask geometry, and 3-layer pairwise synthesis (`ORIG`, `RI`, `ADD`, `K_ij = b_K t_X + r_K`,
   exact float64 checks for `SPECTRA-D-M11` and `SPECTRA-D-M14` <= 1e-10).
4) Scores `R27-P04..P06` and saves `colab_sprint28_d_results.json`,
   `functional_autonomy_transfer_atlas.png`, `raw_logits.npz`, `fork_checkpoints.pt`,
   `final_model_states.pt`.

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

SEEDS = [5329, 5330]
D_MODEL = 64
N_LAYERS = 2
N_HEADS = 4
N_TOTAL_HEADS = N_LAYERS * N_HEADS  # 8
N_MASKS = 1 << N_TOTAL_HEADS  # 256
LR = 0.0015
INIT_WD = 1.0
BACKBONE_WD = 0.1
HEAD_WD = 1.0
SHADOW_TAU = 0.05
RESERVE_FSNR_THRESH = 10.0
FORK_STEP = 1000
END_STEP = 2000
PRE_EVAL_EVERY = 100
EVAL_EVERY = 25
REPLACE_EVERY = 10
ATLAS_STEPS = [1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 1975, 2000]
SINGLE_HEAD_MASKS = [1 << h for h in range(8)]
SUFFICIENT_THRESH = 0.95

POPCOUNT_8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)
COMB_8 = [math.comb(8, k) for k in range(9)]
PAIR_MASKS = [m for m in range(256) if POPCOUNT_8[m] == 2]
PAIR_HEADS = [(i, j, (1 << i) | (1 << j)) for i in range(8) for j in range(i + 1, 8)]
CROSS_TOKEN_INPUT_MASK = np.array(
    [((x & 0xF0) != 0) and ((x & 0x0F) != 0) for x in range(256)],
    dtype=bool,
)


def resolve_out_dir(dry_run: bool) -> Path:
    drive_base = Path("/content/drive/MyDrive/project-spectra")
    if drive_base.exists():
        return Path("/tmp/spectra_sprint28_dry_run") if dry_run else (drive_base / "results/sprint28_colab/probe_d")
    return Path("results/sprint28_colab/probe_d_dry_run") if dry_run else Path("results/sprint28_colab/probe_d")


def set_all_seeds(seed: int) -> np.random.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return np.random.default_rng(seed + 10000)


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
    mr = np.random.default_rng()
    mr.bit_generator.state = copy.deepcopy(state["mask_bitgen"])
    return mr


def mask_id_to_tensor(mask_id: int, device: torch.device) -> torch.Tensor:
    return torch.tensor([(mask_id >> h) & 1 for h in range(N_TOTAL_HEADS)], dtype=torch.float32, device=device)


def fwht_axis0(arr: np.ndarray) -> np.ndarray:
    out = arr.astype(np.float64, copy=True)
    h = 1
    while h < 256:
        out = out.reshape(-1, 2, h, *out.shape[1:])
        a, b = out[:, 0].copy(), out[:, 1].copy()
        out[:, 0], out[:, 1] = a + b, a - b
        out = out.reshape(256, *arr.shape[1:])
        h *= 2
    return out / 16.0


def decompose_single(z1_256: np.ndarray, t_x: np.ndarray) -> dict[str, float]:
    zg = z1_256.reshape(16, 16)
    c = float(zg.mean())
    add = (c + (zg.mean(axis=1) - c)[:, None] + (zg.mean(axis=0) - c)[None, :]).reshape(256)
    m = z1_256 - add
    b_x = float(np.dot(m, t_x) / float(np.dot(t_x, t_x)))
    r = m - b_x * t_x
    e_add = float(np.sum(add ** 2))
    e_mix = float(np.sum(r ** 2))
    rv = (e_add + e_mix) / 256.0
    fsnr = float((b_x ** 2) / rv) if rv > 1e-18 else 1e18
    margins = np.sort(z1_256 * t_x)
    g13 = float(margins[12] / b_x) if b_x > 1e-10 else 0.0
    return {"b_X": b_x, "E_add": e_add, "E_mix_res": e_mix, "FSNR": fsnr, "g13": g13}


def decompose_coalitions(v_by_mask: np.ndarray, thresh: float = SUFFICIENT_THRESH) -> dict[str, Any]:
    suff = v_by_mask >= thresh
    min_masks: list[int] = []
    for s in range(256):
        if not suff[s]:
            continue
        is_min = True
        if s > 0:
            t = (s - 1) & s
            while True:
                if suff[t]:
                    is_min = False
                    break
                if t == 0:
                    break
                t = (t - 1) & s
        if is_min:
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
    d_hole = float(np.sum(up_m & (~suff)) / np.sum(up_m))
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


def compute_3layer_pairwise_synthesis(
    cube: np.ndarray,
    y_np: np.ndarray,
    t_x: np.ndarray,
) -> dict[str, Any]:
    """3-layer pairwise synthesis (ORIG, RI, ADD) + exact float64 checks for M11 & M14."""
    y0_np, y1_np = y_np[:, 0], y_np[:, 1]
    z0 = cube[0, :, 1].astype(np.float64)
    b0 = float(np.dot(z0, t_x) / 256.0)
    r0 = z0 - b0 * t_x
    m0 = z0 * t_x

    z_single = [cube[1 << h, :, 1].astype(np.float64) for h in range(8)]
    b_single = [float(np.dot(z_single[h], t_x) / 256.0) for h in range(8)]
    r_single = [z_single[h] - b_single[h] * t_x for h in range(8)]
    m_single = [z_single[h] * t_x for h in range(8)]

    max_m11_err = 0.0
    max_m14_err = 0.0
    pairs_out: dict[str, Any] = {}
    cnt_orig = cnt_ri = cnt_add = cnt_m11_crit = 0

    for i, j, m_ij in PAIR_HEADS:
        p0_true = (cube[m_ij, :, 0] > 0.0).astype(np.int64)
        bit0_ok = (p0_true == y0_np)

        z_ij = cube[m_ij, :, 1].astype(np.float64)
        b_ij = float(np.dot(z_ij, t_x) / 256.0)
        r_ij = z_ij - b_ij * t_x
        m_ij_vec = z_ij * t_x

        k_ij = z_ij - z_single[i] - z_single[j] + z0
        b_k = float(np.dot(k_ij, t_x) / 256.0)
        r_tilde = r_single[i] + r_single[j] - r0
        r_k = r_ij - r_tilde

        # M11 exact check
        norm_rij_sq = float(np.dot(r_ij, r_ij))
        norm_rtilde_sq = float(np.dot(r_tilde, r_tilde))
        norm_rk_sq = float(np.dot(r_k, r_k))
        cross_term = float(2.0 * np.dot(r_tilde, r_k))
        m11_err = abs((norm_rij_sq - norm_rtilde_sq) - (cross_term + norm_rk_sq))
        max_m11_err = max(max_m11_err, m11_err)
        c_ij = norm_rtilde_sq - norm_rij_sq

        # 3-layer predictions
        z_ri = b_ij * t_x + r_tilde
        z_add = z_single[i] + z_single[j] - z0

        # M14 exact check
        m_add = z_add * t_x
        m14_err1 = float(np.max(np.abs(m_add - (m_single[i] + m_single[j] - m0))))
        m14_err2 = float(np.max(np.abs((m_ij_vec - m_add) - (t_x * k_ij))))
        m14_err = max(m14_err1, m14_err2)
        max_m14_err = max(max_m14_err, m14_err)

        b1_orig_ok = ((z_ij > 0.0).astype(np.int64) == y1_np)
        b1_ri_ok = ((z_ri > 0.0).astype(np.int64) == y1_np)
        b1_add_ok = ((z_add > 0.0).astype(np.int64) == y1_np)

        acc1_orig = float(np.mean(b1_orig_ok))
        acc1_ri = float(np.mean(b1_ri_ok))
        acc1_add = float(np.mean(b1_add_ok))
        acc_both_orig = float(np.mean(bit0_ok & b1_orig_ok))
        acc_both_ri = float(np.mean(bit0_ok & b1_ri_ok))
        acc_both_add = float(np.mean(bit0_ok & b1_add_ok))

        is_m11_crit = bool(acc1_orig >= SUFFICIENT_THRESH and c_ij > 0.0 and acc1_ri < SUFFICIENT_THRESH)
        if acc1_orig >= SUFFICIENT_THRESH:
            cnt_orig += 1
        if acc1_ri >= SUFFICIENT_THRESH:
            cnt_ri += 1
        if acc1_add >= SUFFICIENT_THRESH:
            cnt_add += 1
        if is_m11_crit:
            cnt_m11_crit += 1

        k_rel_norm = float(np.linalg.norm(k_ij) / max(float(np.linalg.norm(z_ij)), 1e-12))
        pairs_out[f"h{i}_h{j}_m{m_ij}"] = {
            "heads": [i, j],
            "mask": m_ij,
            "b_ij": b_ij,
            "b_K": b_k,
            "norm_r_K": math.sqrt(max(norm_rk_sq, 0.0)),
            "C_ij": c_ij,
            "K_rel_norm": k_rel_norm,
            "acc_bit1_orig": acc1_orig,
            "acc_bit1_RI": acc1_ri,
            "acc_bit1_ADD": acc1_add,
            "acc_both_orig": acc_both_orig,
            "acc_both_RI": acc_both_ri,
            "acc_both_ADD": acc_both_add,
            "m11_critical": is_m11_crit,
            "m11_err": m11_err,
            "m14_err": m14_err,
        }

    return {
        "max_m11_identity_err": max_m11_err,
        "max_m14_identity_err": max_m14_err,
        "R_2_orig": float(cnt_orig / 28.0),
        "R_2_RI": float(cnt_ri / 28.0),
        "R_2_ADD": float(cnt_add / 28.0),
        "suff_count_orig": cnt_orig,
        "suff_count_RI": cnt_ri,
        "suff_count_ADD": cnt_add,
        "m11_critical_count": cnt_m11_crit,
        "pairs": pairs_out,
    }


def build_task_x_dataset() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    feats = np.zeros((256, 2, 4), dtype=np.float32)
    y_bits = np.zeros((256, 2), dtype=np.float32)
    t_x = np.zeros(256, dtype=np.float64)
    strata: dict[tuple[int, int, int], list[int]] = {}
    for idx in range(256):
        a, b = idx // 16, idx % 16
        a_bits = [(a >> k) & 1 for k in range(4)]
        b_bits = [(b >> k) & 1 for k in range(4)]
        feats[idx, 0, :] = a_bits
        feats[idx, 1, :] = b_bits
        y_bits[idx, 0] = float(a_bits[0])
        y_bits[idx, 1] = float(a_bits[1] ^ b_bits[0])
        t_x[idx] = -(1.0 if a_bits[1] == 0 else -1.0) * (1.0 if b_bits[0] == 0 else -1.0)
        strata.setdefault((a_bits[0], a_bits[1], b_bits[0]), []).append(idx)

    rng = np.random.default_rng(202608)
    train_idx, test_idx = [], []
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
        self.d_model, self.n_heads, self.d_head = d_model, n_heads, d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))

    def forward(self, x: torch.Tensor, head_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        qkv = self.qkv(self.ln1(x)).view(bsz, seqlen, 3, self.n_heads, self.d_head)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        out = F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(self.d_head), dim=-1) @ v
        if head_mask is not None:
            out = out * head_mask.view(1, self.n_heads, 1, 1)
        x = x + self.proj(out.transpose(1, 2).contiguous().view(bsz, seqlen, self.d_model))
        return x + self.mlp(self.ln2(x))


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
) -> torch.optim.AdamW:
    named = list(model.named_parameters())
    head_named = [(n, p) for n, p in named if n.startswith("head.")]
    bb_named = [(n, p) for n, p in named if not n.startswith("head.")]
    old_pg = old_opt_snap["param_groups"][0]
    old_states = old_opt_snap["state"]
    state_by_name = {n: old_states[idx] for idx, (n, _) in enumerate(named)}

    opt = torch.optim.AdamW(
        [
            {"params": [p for _, p in bb_named], "weight_decay": backbone_wd},
            {"params": [p for _, p in head_named], "weight_decay": head_wd},
        ],
        lr=LR,
        betas=old_pg.get("betas", (0.9, 0.999)),
        eps=old_pg.get("eps", 1e-8),
    )
    for n, p in bb_named + head_named:
        st_old = state_by_name[n]
        opt.state[p] = {
            k: (v.detach().clone().to(device if k != "step" else v.device) if isinstance(v, torch.Tensor) else copy.deepcopy(v))
            for k, v in st_old.items()
        }
    return opt


def run_single_unintervened_step(
    model: BinaryRoutingTransformer,
    opt: torch.optim.AdamW,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    mask_t: torch.Tensor,
) -> dict[str, float]:
    bb_named = [(n, p) for n, p in model.named_parameters() if not n.startswith("head.")]
    theta_before = {n: p.detach().clone() for n, p in bb_named}

    model.train()
    opt.zero_grad()
    l_full = F.binary_cross_entropy_with_logits(model(x_tr), y_tr)
    l_mask = F.binary_cross_entropy_with_logits(model(x_tr, mask_t), y_tr)
    (0.5 * l_full + 0.5 * l_mask).backward()
    opt.step()

    with torch.no_grad():
        adapt_sq = 0.0
        for n, p in bb_named:
            tb = theta_before[n]
            d_dec = -(LR * BACKBONE_WD) * tb
            d_adp = (p.detach() - tb) - d_dec
            adapt_sq += float(torch.sum(d_adp * d_adp).item())

    return {
        "pre_loss_full": float(l_full.item()),
        "pre_loss_masked": float(l_mask.item()),
        "u_norm": math.sqrt(adapt_sq),
    }


@torch.no_grad()
def eval_test_acc_fast(model: BinaryRoutingTransformer, x_te: torch.Tensor, y_te_np: np.ndarray) -> float:
    model.eval()
    p = (model(x_te).detach().cpu().numpy() > 0.0).astype(np.int64)
    return float(np.mean((p[:, 0] == y_te_np[:, 0]) & (p[:, 1] == y_te_np[:, 1])))


@torch.no_grad()
def eval_point_diag(
    model: BinaryRoutingTransformer,
    x_all: torch.Tensor,
    x_te: torch.Tensor,
    y_te_np: np.ndarray,
    t_x: np.ndarray,
    b_x_ref: float,
) -> dict[str, float]:
    model.eval()
    z1_full = model(x_all)[:, 1].detach().cpu().numpy().astype(np.float64)
    te_both = eval_test_acc_fast(model, x_te, y_te_np)
    dc = decompose_single(z1_full, t_x)
    v_x = float(dc["b_X"] / b_x_ref) if abs(b_x_ref) > 1e-12 else 1.0
    return {"test_both_acc": te_both, "V_X": v_x, **dc}


@torch.no_grad()
def eval_12step_atlas_point(
    model: BinaryRoutingTransformer,
    x_all: torch.Tensor,
    y_bits: torch.Tensor,
    train_idx_np: np.ndarray,
    test_idx_np: np.ndarray,
    t_x: np.ndarray,
    ref_single_set: set[int],
    ref_pair_set: set[int],
) -> dict[str, Any]:
    model.eval()
    device = x_all.device
    y_np = y_bits.detach().cpu().numpy().astype(np.int64)
    y0, y1 = y_np[:, 0], y_np[:, 1]

    cur_singles: set[int] = set()
    single_details: dict[str, Any] = {}
    for h, m in enumerate(SINGLE_HEAD_MASKS):
        logits = model(x_all, mask_id_to_tensor(m, device)).detach().cpu().numpy().astype(np.float64)
        p0 = (logits[:, 0] > 0.0).astype(np.int64)
        p1 = (logits[:, 1] > 0.0).astype(np.int64)
        ok0 = (p0 == y0)
        ok1 = (p1 == y1)
        okb = ok0 & ok1
        v1_all = float(np.mean(ok1))
        dc = decompose_single(logits[:, 1], t_x)
        if v1_all >= SUFFICIENT_THRESH:
            cur_singles.add(m)
        single_details[f"h{h}_m{m}"] = {
            "v1_train192": float(np.mean(ok1[train_idx_np])),
            "v1_test64": float(np.mean(ok1[test_idx_np])),
            "v1_all256": v1_all,
            "both_train192": float(np.mean(okb[train_idx_np])),
            "both_test64": float(np.mean(okb[test_idx_np])),
            "both_all256": float(np.mean(okb)),
            **dc,
        }

    cur_pairs: set[int] = set()
    for m in PAIR_MASKS:
        z1_m = model(x_all, mask_id_to_tensor(m, device))[:, 1].detach().cpu().numpy().astype(np.float64)
        if float(np.mean(((z1_m > 0.0).astype(np.int64)) == y1)) >= SUFFICIENT_THRESH:
            cur_pairs.add(m)

    p1_rate = float(len(ref_single_set & cur_singles) / len(ref_single_set)) if ref_single_set else 1.0
    p2_rate = float(len(ref_pair_set & cur_pairs) / len(ref_pair_set)) if ref_pair_set else 1.0
    return {
        "R_1": float(len(cur_singles) / 8.0),
        "R_2": float(len(cur_pairs) / 28.0),
        "P_1": p1_rate,
        "P_2": p2_rate,
        "L_1": len(ref_single_set - cur_singles),
        "G_1": len(cur_singles - ref_single_set),
        "L_2": len(ref_pair_set - cur_pairs),
        "G_2": len(cur_pairs - ref_pair_set),
        "sufficient_single_masks": sorted(cur_singles),
        "single_heads": single_details,
    }


@torch.no_grad()
def eval_full_256(
    model: BinaryRoutingTransformer,
    x_all: torch.Tensor,
    y_bits: torch.Tensor,
    test_idx: torch.Tensor,
    t_x: np.ndarray,
    ref_single_set: set[int] | None = None,
    ref_pair_set: set[int] | None = None,
) -> tuple[dict[str, Any], np.ndarray, set[int], set[int]]:
    model.eval()
    device = x_all.device
    masks = torch.tensor([[(m >> h) & 1 for h in range(N_TOTAL_HEADS)] for m in range(N_MASKS)], dtype=torch.float32, device=device)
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
    cross_ratio_m0 = float(np.sum(sq_m0[CROSS_TOKEN_INPUT_MASK]) / max(float(np.sum(sq_m0[1:])), 1e-15))

    coal = decompose_coalitions(v1_all, thresh=SUFFICIENT_THRESH)
    suff_bool = coal.pop("suff_bool")
    cur_singles = {m for m in SINGLE_HEAD_MASKS if suff_bool[m]}
    cur_pairs = {m for m in PAIR_MASKS if suff_bool[m]}
    min_single_acc256 = float(min(v1_all[m] for m in SINGLE_HEAD_MASKS))

    pres_stats: dict[str, Any] = {}
    if ref_single_set is not None and ref_pair_set is not None:
        p1_cnt = len(ref_single_set & cur_singles)
        p2_cnt = len(ref_pair_set & cur_pairs)
        pres_stats = {
            "ref_single_count": len(ref_single_set),
            "preserved_single_count": p1_cnt,
            "P_1": float(p1_cnt / len(ref_single_set)) if ref_single_set else 1.0,
            "L_1": len(ref_single_set - cur_singles),
            "G_1": len(cur_singles - ref_single_set),
            "ref_pair_count": len(ref_pair_set),
            "preserved_pair_count": p2_cnt,
            "P_2": float(p2_cnt / len(ref_pair_set)) if ref_pair_set else 1.0,
            "L_2": len(ref_pair_set - cur_pairs),
            "G_2": len(cur_pairs - ref_pair_set),
            "J_pair": float(p2_cnt / len(ref_pair_set | cur_pairs)) if (ref_pair_set | cur_pairs) else 1.0,
        }

    excl_eval = {}
    for em in (15, 240):
        dc_em = decompose_single(cube[em, :, 1].astype(np.float64), t_x)
        excl_eval[f"mask_{em}"] = {
            "acc_all256": float(v1_all[em]),
            "b_S": dc_em["b_X"],
            "g13": dc_em["g13"],
            "FSNR": dc_em["FSNR"],
        }

    synth_3layer = compute_3layer_pairwise_synthesis(cube, y_np, t_x)

    return {
        "full_head_test64_both_acc": both_te,
        "k0_v1_all256": float(v1_all[0]),
        "k0_cross_token_ratio": cross_ratio_m0,
        "min_singleton_all256_acc": min_single_acc256,
        "sufficient_single_count": len(cur_singles),
        "sufficient_single_masks": sorted(cur_singles),
        "coalitions_all256": coal,
        "preservation": pres_stats,
        "excluded_masks_eval": excl_eval,
        "pairwise_3layer_synthesis": synth_3layer,
    }, cube, cur_singles, cur_pairs


def max_consecutive_ge(vals: list[float], thresh: float) -> int:
    best = cur = 0
    for v in vals:
        if v >= thresh:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def plot_transfer_atlas(seed_reports: list[dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    colors = {"A_original": "#d62728", "C_uniform_singleton": "#1f77b4"}
    labels = {"A_original": "A: Original", "C_uniform_singleton": "C: Uniform 10% Singleton"}

    for idx, sr in enumerate(seed_reports[:2]):
        ax = axes[0, idx]
        for bname in ("A_original", "C_uniform_singleton"):
            atl = sr["branches"][bname]["atlas_12"]
            steps = [e["step"] for e in atl]
            r1s = [e["R_1"] for e in atl]
            r2s = [e["R_2"] for e in atl]
            ax.plot(steps, r1s, "-o", color=colors[bname], lw=2.0, ms=4, label=f"{labels[bname]} (R_1)")
            ax.plot(steps, r2s, "--s", color=colors[bname], lw=1.3, ms=3, alpha=0.7, label=f"{labels[bname]} (R_2)")
        ax.set_title(f"Seed {sr['seed']} [{sr['step1000_reserve']['risk_label']}]: R_1 (solid) & R_2 (dashed)")
        ax.set_xlabel("Step")
        ax.set_ylabel("Sufficiency Rate")
        ax.set_ylim(-0.05, 1.08)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5)

    for idx, sr in enumerate(seed_reports[:2]):
        ax = axes[1, idx]
        metrics = ["R_1", "min_s_acc", "R_2_orig", "R_2_RI", "R_2_ADD", "A_mid"]
        xp = np.arange(len(metrics))
        w = 0.35
        for bi, bname in enumerate(("A_original", "C_uniform_singleton")):
            f256 = sr["branches"][bname]["final_full256"]
            p3 = f256["pairwise_3layer_synthesis"]
            vals = [
                f256["coalitions_all256"]["R_k"][1],
                f256["min_singleton_all256_acc"],
                p3["R_2_orig"],
                p3["R_2_RI"],
                p3["R_2_ADD"],
                f256["coalitions_all256"]["A_mid"],
            ]
            ax.bar(xp + (bi - 0.5) * w, vals, w, color=colors[bname], label=labels[bname])
        ax.set_xticks(xp)
        ax.set_xticklabels(metrics, fontsize=8.5)
        ax.set_ylim(0, 1.12)
        ax.set_title(f"Seed {sr['seed']} Final Autonomy & 3-Layer Synthesis (ORIG / RI / ADD)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Project SPECTRA Sprint 28 — UNIFORM-SINGLETON-COVERAGE-TRANSFER Atlas", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 28 Probe D (UNIFORM-SINGLETON-COVERAGE-TRANSFER)")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test")
    args = parser.parse_args()

    t_start = time.perf_counter()
    out_dir = resolve_out_dir(args.dry_run)
    pre_steps = 20 if args.dry_run else FORK_STEP
    post_steps = 20 if args.dry_run else (END_STEP - FORK_STEP)
    pre_eval_every = 10 if args.dry_run else PRE_EVAL_EVERY
    eval_every = 10 if args.dry_run else EVAL_EVERY
    replace_every = 5 if args.dry_run else REPLACE_EVERY
    atlas_steps = {pre_steps, pre_steps + post_steps} if args.dry_run else set(ATLAS_STEPS)
    seeds = [SEEDS[0]] if args.dry_run else SEEDS
    device = torch.device("cpu" if args.dry_run or not torch.cuda.is_available() else "cuda")

    x_all, y_bits, train_idx, test_idx, t_x = build_task_x_dataset()
    x_all, y_bits = x_all.to(device), y_bits.to(device)
    train_idx, test_idx = train_idx.to(device), test_idx.to(device)
    x_tr, y_tr, x_te = x_all[train_idx], y_bits[train_idx], x_all[test_idx]
    train_idx_np = train_idx.detach().cpu().numpy()
    test_idx_np = test_idx.detach().cpu().numpy()
    y_te_np = y_bits[test_idx].detach().cpu().numpy().astype(np.int64)

    seed_reports: list[dict[str, Any]] = []
    all_cubes: dict[str, np.ndarray] = {}
    fork_ckpts: dict[str, Any] = {}
    final_models: dict[str, Any] = {}
    max_m11_err = 0.0
    max_m14_err = 0.0
    total_actual_caps = 0

    for seed in seeds:
        mask_rng = set_all_seeds(seed)
        model = BinaryRoutingTransformer().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=INIT_WD)

        # Stage 1: Step 0 -> pre_steps
        t0_pre = time.perf_counter()
        pre_series: list[dict[str, Any]] = []
        for step in range(1, pre_steps + 1):
            k_keep = 4 if int(mask_rng.integers(0, 2)) == 0 else 6
            chosen = mask_rng.choice(N_TOTAL_HEADS, size=k_keep, replace=False)
            m_t = mask_id_to_tensor(sum(1 << int(h) for h in chosen), device)
            model.train()
            opt.zero_grad()
            loss = (
                0.5 * F.binary_cross_entropy_with_logits(model(x_tr), y_tr)
                + 0.5 * F.binary_cross_entropy_with_logits(model(x_tr, m_t), y_tr)
            )
            loss.backward()
            opt.step()
            if step % pre_eval_every == 0 or step == pre_steps:
                pre_series.append({"step": step, "test_both_acc": eval_test_acc_fast(model, x_te, y_te_np)})

        model_snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        opt_snap = copy.deepcopy(opt.state_dict())
        rng_snap = capture_rng_state(mask_rng)
        fork_ckpts[f"seed_{seed}"] = {
            "seed": seed,
            "fork_step": pre_steps,
            "model_state_dict": model_snap,
            "optimizer_state_dict": opt_snap,
            "rng_state": rng_snap,
        }

        fork_256, cube_1000, ref_singles, ref_pairs = eval_full_256(model, x_all, y_bits, test_idx, t_x)
        all_cubes[f"seed_{seed}_step1000"] = cube_1000
        max_m11_err = max(max_m11_err, fork_256["pairwise_3layer_synthesis"]["max_m11_identity_err"])
        max_m14_err = max(max_m14_err, fork_256["pairwise_3layer_synthesis"]["max_m14_identity_err"])

        b_x_1000 = decompose_single(cube_1000[255, :, 1].astype(np.float64), t_x)["b_X"]
        init_pt = eval_point_diag(model, x_all, x_te, y_te_np, t_x, b_x_ref=b_x_1000)
        init_atlas = eval_12step_atlas_point(model, x_all, y_bits, train_idx_np, test_idx_np, t_x, ref_singles, ref_pairs)

        max_consec = max_consecutive_ge([e["test_both_acc"] for e in pre_series], 0.95)
        formation_passed = bool(
            max_consec >= 5
            and fork_256["full_head_test64_both_acc"] >= 0.95
            and fork_256["coalitions_all256"]["A_mid"] >= 0.90
            and b_x_1000 > 1e-6
            and len(ref_pairs) > 0
        )

        # Fixed Step-1000 Formation Reserve
        m15, m240 = fork_256["excluded_masks_eval"]["mask_15"], fork_256["excluded_masks_eval"]["mask_240"]
        q_reserve = min(m15["FSNR"], m240["FSNR"])
        f_reserve = min(m15["g13"], m240["g13"])
        is_high_risk = bool(
            m15["acc_all256"] < 0.95
            or m240["acc_all256"] < 0.95
            or q_reserve < RESERVE_FSNR_THRESH
            or m15["b_S"] <= 0.0
            or m240["b_S"] <= 0.0
        )
        risk_label = "HIGH" if is_high_risk else "LOW"

        # Pre-generate original 1,000-step mask sequence FIRST so replacements never shift RNG
        seq_rng = restore_rng_state(rng_snap)
        orig_masks: list[int] = []
        for _ in range(post_steps):
            k_keep = 4 if int(seq_rng.integers(0, 2)) == 0 else 6
            chosen = seq_rng.choice(N_TOTAL_HEADS, size=k_keep, replace=False)
            orig_masks.append(sum(1 << int(h) for h in chosen))

        c_masks = list(orig_masks)
        rep_count = 0
        for offset in range(1, post_steps + 1):
            if offset % replace_every == 0:
                c_masks[offset - 1] = 1 << (rep_count % 8)
                rep_count += 1

        branch_results: dict[str, Any] = {}
        for bname, mask_seq in (("A_original", orig_masks), ("C_uniform_singleton", c_masks)):
            t0_b = time.perf_counter()
            b_model = BinaryRoutingTransformer().to(device)
            b_model.load_state_dict(copy.deepcopy(model_snap))
            b_opt = build_transplanted_2group_adamw(b_model, opt_snap, BACKBONE_WD, HEAD_WD, device)
            _ = restore_rng_state(rng_snap)

            series_25: list[dict[str, Any]] = [{"step": pre_steps, **init_pt}]
            atlas_12: list[dict[str, Any]] = [{"step": pre_steps, **init_atlas}]
            n_bad_all = 1 if init_pt["test_both_acc"] < 0.95 else 0
            n_shock = 0
            u_max = 0.0

            for offset in range(1, post_steps + 1):
                step = pre_steps + offset
                mid = mask_seq[offset - 1]
                upd = run_single_unintervened_step(b_model, b_opt, x_tr, y_tr, mask_id_to_tensor(mid, device))
                u_norm = upd["u_norm"]
                u_max = max(u_max, u_norm)
                if u_norm > SHADOW_TAU:
                    n_shock += 1

                if (offset % eval_every == 0) or (offset == post_steps):
                    pt = eval_point_diag(b_model, x_all, x_te, y_te_np, t_x, b_x_ref=b_x_1000)
                    series_25.append({"step": step, **pt})
                    te_now = pt["test_both_acc"]
                else:
                    te_now = eval_test_acc_fast(b_model, x_te, y_te_np)
                if te_now < 0.95:
                    n_bad_all += 1

                if step in atlas_steps and step != pre_steps:
                    atlas_12.append(
                        {"step": step, **eval_12step_atlas_point(b_model, x_all, y_bits, train_idx_np, test_idx_np, t_x, ref_singles, ref_pairs)}
                    )

            end_256, cube_end, _, _ = eval_full_256(
                b_model, x_all, y_bits, test_idx, t_x, ref_single_set=ref_singles, ref_pair_set=ref_pairs
            )
            max_m11_err = max(max_m11_err, end_256["pairwise_3layer_synthesis"]["max_m11_identity_err"])
            max_m14_err = max(max_m14_err, end_256["pairwise_3layer_synthesis"]["max_m14_identity_err"])
            all_cubes[f"seed_{seed}_{bname}"] = cube_end
            final_models[f"seed_{seed}_{bname}"] = {k: v.detach().cpu().clone() for k, v in b_model.state_dict().items()}

            r1_eq_1_steps = [e["step"] for e in atlas_12 if e["R_1"] >= 1.0 - 1e-12]
            r1_lt_1_steps = [e["step"] for e in atlas_12 if e["R_1"] < 1.0 - 1e-12]
            branch_results[bname] = {
                "elapsed_sec": time.perf_counter() - t0_b,
                "actual_caps_applied": 0,
                "replacement_steps_count": 0 if bname == "A_original" else rep_count,
                "N_shock": n_shock,
                "U_max": u_max,
                "N_bad_all": n_bad_all,
                "min_t_P_1": min(e["P_1"] for e in atlas_12),
                "min_t_P_2": min(e["P_2"] for e in atlas_12),
                "first_step_R1_eq_1": r1_eq_1_steps[0] if r1_eq_1_steps else None,
                "last_step_R1_lt_1": r1_lt_1_steps[-1] if r1_lt_1_steps else None,
                "reserve_rule_matched": ((n_shock > 0) if risk_label == "HIGH" else (n_shock == 0)) if bname == "A_original" else None,
                "series_25": series_25,
                "atlas_12": atlas_12,
                "final_full256": end_256,
            }

        seed_reports.append({
            "seed": seed,
            "pre_fork_elapsed_sec": time.perf_counter() - t0_pre,
            "pre_fork_max_consec_ge95": max_consec,
            "formation_passed": formation_passed,
            "step1000_reserve": {
                "Q_reserve": q_reserve,
                "F_reserve": f_reserve,
                "risk_label": risk_label,
                "mask_15": m15,
                "mask_240": m240,
            },
            "step1000_full256": fork_256,
            "branches": branch_results,
        })

    # Score R27-P04, R27-P05, R27-P06 over formation-eligible fresh seeds
    eligible = [sr for sr in seed_reports if sr["formation_passed"]]
    if not eligible:
        p04_status = p05_status = p06_status = "NOT_TESTED"
        p04_seeds: list[int] = []
        p05_seeds: list[int] = []
        p06_seeds: list[int] = []
    else:
        p04_seeds = []
        p05_seeds = []
        p06_seeds = []
        for sr in eligible:
            ba = sr["branches"]["A_original"]
            bc = sr["branches"]["C_uniform_singleton"]
            fa = ba["final_full256"]
            fc = bc["final_full256"]
            p3c = fc["pairwise_3layer_synthesis"]

            if fc["min_singleton_all256_acc"] >= 1.0 - 1e-12 and fc["coalitions_all256"]["R_k"][2] >= 1.0 - 1e-12:
                p04_seeds.append(sr["seed"])
            if (
                (fc["sufficient_single_count"] - fa["sufficient_single_count"]) >= 2
                and fc["preservation"]["P_2"] >= 1.0 - 1e-12
                and bc["N_bad_all"] == 0
            ):
                p05_seeds.append(sr["seed"])
            if (
                fc["coalitions_all256"]["R_k"][2] >= 1.0 - 1e-12
                and p3c["m11_critical_count"] == 0
                and p3c["R_2_RI"] >= 1.0 - 1e-12
                and p3c["suff_count_ADD"] >= 26
            ):
                p06_seeds.append(sr["seed"])
        p04_status = "CONFIRMED" if p04_seeds else "FALSIFIED"
        p05_status = "CONFIRMED" if p05_seeds else "FALSIFIED"
        p06_status = "CONFIRMED" if p06_seeds else "FALSIFIED"

    max_k0_v1 = max(
        max(sr["step1000_full256"]["k0_v1_all256"], *(b["final_full256"]["k0_v1_all256"] for b in sr["branches"].values()))
        for sr in seed_reports
    )
    max_k0_ratio = max(
        max(sr["step1000_full256"]["k0_cross_token_ratio"], *(b["final_full256"]["k0_cross_token_ratio"] for b in sr["branches"].values()))
        for sr in seed_reports
    )
    guards_pass = bool(
        max_k0_v1 <= 0.75 + 1e-12
        and max_k0_ratio <= 1e-10
        and max_m11_err <= 1e-10
        and max_m14_err <= 1e-10
        and total_actual_caps == 0
    )

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 27",
        "sprint": "Sprint 28",
        "probe": "Probe D (UNIFORM-SINGLETON-COVERAGE-TRANSFER)",
        "dry_run": args.dry_run,
        "elapsed_sec": time.perf_counter() - t_start,
        "device": str(device),
        "eligible_seeds": [sr["seed"] for sr in eligible],
        "guards": {
            "pass": guards_pass,
            "max_k0_v1": max_k0_v1,
            "max_k0_cross_token_ratio": max_k0_ratio,
            "max_m11_identity_err": max_m11_err,
            "max_m14_identity_err": max_m14_err,
            "total_actual_caps": total_actual_caps,
        },
        "predictions": {
            "R27-P04": {"category": "exploration", "status": p04_status, "pass": p04_status == "CONFIRMED", "passing_seeds": p04_seeds},
            "R27-P05": {"category": "exploration", "status": p05_status, "pass": p05_status == "CONFIRMED", "passing_seeds": p05_seeds},
            "R27-P06": {"category": "exploration", "status": p06_status, "pass": p06_status == "CONFIRMED", "passing_seeds": p06_seeds},
        },
        "seeds": seed_reports,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "colab_sprint28_d_results.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    np.savez_compressed(out_dir / "raw_logits.npz", **all_cubes)
    torch.save(fork_ckpts, out_dir / "fork_checkpoints.pt")
    torch.save(final_models, out_dir / "final_model_states.pt")
    plot_transfer_atlas(seed_reports, out_dir / "functional_autonomy_transfer_atlas.png")

    print(
        f"Guards PASS={guards_pass} (max_k0_v1={max_k0_v1:.4f}, ratio={max_k0_ratio:.3e}, "
        f"m11_err={max_m11_err:.3e}, m14_err={max_m14_err:.3e}, caps={total_actual_caps})"
    )
    print(f"Eligible seeds: {payload['eligible_seeds']} | R27-P04={p04_status}, R27-P05={p05_status}, R27-P06={p06_status}")
    for sr in seed_reports:
        ba = sr["branches"]["A_original"]
        bc = sr["branches"]["C_uniform_singleton"]
        print(
            f"  seed {sr['seed']} [{sr['step1000_reserve']['risk_label']} Q={sr['step1000_reserve']['Q_reserve']:.2f}]: "
            f"A(bad={ba['N_bad_all']},shk={ba['N_shock']},S1={ba['final_full256']['sufficient_single_count']}/8,R2={ba['final_full256']['coalitions_all256']['R_k'][2]:.3f}) | "
            f"C(bad={bc['N_bad_all']},shk={bc['N_shock']},S1={bc['final_full256']['sufficient_single_count']}/8,minS={bc['final_full256']['min_singleton_all256_acc']:.4f},"
            f"R2={bc['final_full256']['coalitions_all256']['R_k'][2]:.3f},RI={bc['final_full256']['pairwise_3layer_synthesis']['R_2_RI']:.3f},"
            f"ADD={bc['final_full256']['pairwise_3layer_synthesis']['suff_count_ADD']}/28,M11c={bc['final_full256']['pairwise_3layer_synthesis']['m11_critical_count']})"
        )
    print(f"Saved outputs to {out_dir} in {payload['elapsed_sec']:.1f}s")
    if not guards_pass:
        raise RuntimeError("One or more hard guards failed!")


if __name__ == "__main__":
    main()
