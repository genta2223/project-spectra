"""Project SPECTRA — Sprint 27 Colab GPU Experiment (`SINGLETON-PRESERVATION-FORK`):
Cross-Order Coalition Function Preservation & Residual Compensation Counterfactual
from Archived Sprint 26 Step-1000 Checkpoints (`seeds = [5325, 5328]`, 6,000 Updates).

1) Loads Sprint 26 `fork_checkpoints.pt` (`seed_5325`, `seed_5328`) and verifies exact
   Step-1000 logit agreement against Sprint 26 `raw_logits.npz` (`<= 1e-3`).
2) Pre-generates the full 1,000-step original mask sequence FIRST from `rng_snap["mask_bitgen"]`
   so branch replacements never shift RNG consumption:
   - `A_original`: untouched original mask sequence (reproduces Sprint 26 trajectory).
   - `B_preserve_singleton`: at steps 1010, 1020, ..., 2000 (100 steps), replaces mask with
     deterministic cyclic order (ascending head ID) of singletons sufficient on `train192` ONLY
     at Step 1000 (`acc_192({h}) >= 0.95`, zero `test64` leakage).
   - `C_matched_singleton`: at the exact same 100 steps, replaces mask with deterministic
     cyclic order of all 8 heads `h0..h7`.
   All 3 branches use identical `AdamW(lr=0.0015, backbone_wd=0.1, head_wd=1.0)`, `masks_per_update=1`,
   `0.5/0.5` loss, and strictly `actual_caps = 0` (shadow-only `N_shock`).
3) Logs 1,001-step `test64` accuracy (`N_bad_all`), shadow `N_shock` / `U_max`, 25-step series,
   12-step atlas (`R_1, R_2, P_1, P_2, L_1, G_1, L_2, G_2` + all 8 single-head decompositions),
   and Step 1000/2000 full 256-mask geometry + `SPECTRA-D-M11` pairwise residual compensation
   (`K_ij, r_tilde_ij, r_K, C_ij`, exact identity check `<= 1e-10`) and amplitude-fixed
   counterfactual (`z_ij = b_ij * t_X + r_tilde_ij`) across all 28 pairs.
4) Scores `R26-P04..P06` and saves `colab_sprint27_d_results.json`,
   `cross_order_preservation_atlas.png`, `raw_logits.npz`, `final_model_states.pt`.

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

SEEDS = [5325, 5328]
D_MODEL = 64
N_LAYERS = 2
N_HEADS = 4
N_TOTAL_HEADS = N_LAYERS * N_HEADS  # 8
N_MASKS = 1 << N_TOTAL_HEADS  # 256
LR = 0.0015
BACKBONE_WD = 0.1
HEAD_WD = 1.0
SHADOW_TAU = 0.05
FORK_STEP = 1000
END_STEP = 2000
EVAL_EVERY = 25
REPLACE_EVERY = 10
ATLAS_STEPS = [1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 1975, 2000]
SINGLE_HEAD_MASKS = [1 << h for h in range(8)]
SUFFICIENT_THRESH = 0.95
ERODED_5325_HEADS = {3, 6}  # h3, h6 eroded in Sprint 26 seed 5325 (13 distinct pairs)

POPCOUNT_8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)
COMB_8 = [math.comb(8, k) for k in range(9)]
PAIR_MASKS = [m for m in range(256) if POPCOUNT_8[m] == 2]
PAIR_HEADS = [(i, j, (1 << i) | (1 << j)) for i in range(8) for j in range(i + 1, 8)]
CROSS_TOKEN_INPUT_MASK = np.array(
    [((x & 0xF0) != 0) and ((x & 0x0F) != 0) for x in range(256)],
    dtype=bool,
)


def resolve_base_dir() -> Path:
    drive_base = Path("/content/drive/MyDrive/project-spectra")
    if drive_base.exists():
        return drive_base
    return Path(".")


def resolve_out_dir(dry_run: bool) -> Path:
    drive_base = Path("/content/drive/MyDrive/project-spectra")
    if drive_base.exists():
        return Path("/tmp/spectra_sprint27_dry_run") if dry_run else (drive_base / "results/sprint27_colab/probe_d")
    return Path("results/sprint27_colab/probe_d_dry_run") if dry_run else Path("results/sprint27_colab/probe_d")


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


def compute_m11_pairwise_compensation(
    cube: np.ndarray,
    y1_np: np.ndarray,
    t_x: np.ndarray,
) -> dict[str, Any]:
    """Compute SPECTRA-D-M11 pairwise residual compensation & amplitude-fixed counterfactual."""
    z0 = cube[0, :, 1].astype(np.float64)
    b0 = float(np.dot(z0, t_x) / 256.0)
    r0 = z0 - b0 * t_x

    z_single = [cube[1 << h, :, 1].astype(np.float64) for h in range(8)]
    b_single = [float(np.dot(z_single[h], t_x) / 256.0) for h in range(8)]
    r_single = [z_single[h] - b_single[h] * t_x for h in range(8)]

    max_identity_err = 0.0
    pairs_out: dict[str, Any] = {}
    for i, j, m_ij in PAIR_HEADS:
        z_ij = cube[m_ij, :, 1].astype(np.float64)
        b_ij = float(np.dot(z_ij, t_x) / 256.0)
        r_ij = z_ij - b_ij * t_x

        k_ij = z_ij - z_single[i] - z_single[j] + z0
        r_tilde = r_single[i] + r_single[j] - r0
        r_k = r_ij - r_tilde

        norm_rij_sq = float(np.dot(r_ij, r_ij))
        norm_rtilde_sq = float(np.dot(r_tilde, r_tilde))
        norm_rk_sq = float(np.dot(r_k, r_k))
        cross_term = float(2.0 * np.dot(r_tilde, r_k))

        lhs = norm_rij_sq - norm_rtilde_sq
        rhs = cross_term + norm_rk_sq
        id_err = abs(lhs - rhs)
        max_identity_err = max(max_identity_err, id_err)

        c_ij = norm_rtilde_sq - norm_rij_sq
        acc_orig = float(np.mean(((z_ij > 0.0).astype(np.int64)) == y1_np))
        z_cf = b_ij * t_x + r_tilde
        acc_cf = float(np.mean(((z_cf > 0.0).astype(np.int64)) == y1_np))
        contains_h3_or_h6 = (i in ERODED_5325_HEADS) or (j in ERODED_5325_HEADS)

        pairs_out[f"h{i}_h{j}_m{m_ij}"] = {
            "heads": [i, j],
            "mask": m_ij,
            "contains_h3_or_h6": contains_h3_or_h6,
            "b_ij": b_ij,
            "norm_K_ij": float(np.linalg.norm(k_ij)),
            "norm_r_ij_sq": norm_rij_sq,
            "norm_r_tilde_sq": norm_rtilde_sq,
            "norm_r_K_sq": norm_rk_sq,
            "cross_2_rtilde_rK": cross_term,
            "C_ij": c_ij,
            "identity_err": id_err,
            "acc_orig": acc_orig,
            "acc_cf_no_res_int": acc_cf,
            "delta_acc_cf": acc_cf - acc_orig,
            "compensating_and_critical": bool(acc_orig >= SUFFICIENT_THRESH and c_ij > 0.0 and acc_cf < SUFFICIENT_THRESH),
        }

    h36_pairs = [v for v in pairs_out.values() if v["contains_h3_or_h6"]]
    h36_suff = [v for v in h36_pairs if v["acc_orig"] >= SUFFICIENT_THRESH]
    h36_comp_crit = [v for v in h36_suff if v["compensating_and_critical"]]
    all_comp_crit = [v for v in pairs_out.values() if v["compensating_and_critical"]]
    return {
        "max_m11_identity_err": max_identity_err,
        "h3_or_h6_total_pairs": len(h36_pairs),
        "h3_or_h6_sufficient_pairs": len(h36_suff),
        "h3_or_h6_compensating_critical_count": len(h36_comp_crit),
        "all_28_compensating_critical_count": len(all_comp_crit),
        "pairs": pairs_out,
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
    """Run 1 strictly unintervened AdamW step (actual_caps = 0) and measure shadow u_norm."""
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
    t_x: np.ndarray,
    ref_single_set: set[int],
    ref_pair_set: set[int],
) -> dict[str, Any]:
    model.eval()
    device = x_all.device
    y1 = y_bits[:, 1].detach().cpu().numpy().astype(np.int64)

    cur_singles: set[int] = set()
    single_details: dict[str, Any] = {}
    for h, m in enumerate(SINGLE_HEAD_MASKS):
        z1_m = model(x_all, mask_id_to_tensor(m, device))[:, 1].detach().cpu().numpy().astype(np.float64)
        v1 = float(np.mean(((z1_m > 0.0).astype(np.int64)) == y1))
        dc = decompose_single(z1_m, t_x)
        if v1 >= SUFFICIENT_THRESH:
            cur_singles.add(m)
        single_details[f"h{h}_m{m}"] = {"v1_all256": v1, **dc}

    cur_pairs: set[int] = set()
    for m in PAIR_MASKS:
        z1_m = model(x_all, mask_id_to_tensor(m, device))[:, 1].detach().cpu().numpy().astype(np.float64)
        if float(np.mean(((z1_m > 0.0).astype(np.int64)) == y1)) >= SUFFICIENT_THRESH:
            cur_pairs.add(m)

    p1 = float(len(ref_single_set & cur_singles) / len(ref_single_set)) if ref_single_set else 1.0
    p2 = float(len(ref_pair_set & cur_pairs) / len(ref_pair_set)) if ref_pair_set else 1.0
    return {
        "R_1": float(len(cur_singles) / 8.0),
        "R_2": float(len(cur_pairs) / 28.0),
        "P_1": p1,
        "P_2": p2,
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
    train_idx: torch.Tensor,
    test_idx: torch.Tensor,
    t_x: np.ndarray,
    ref_single_set: set[int] | None = None,
    ref_pair_set: set[int] | None = None,
) -> tuple[dict[str, Any], np.ndarray, set[int], set[int], list[int]]:
    model.eval()
    device = x_all.device
    masks = torch.tensor([[(m >> h) & 1 for h in range(N_TOTAL_HEADS)] for m in range(N_MASKS)], dtype=torch.float32, device=device)
    cube = np.zeros((256, 256, 2), dtype=np.float32)
    for m_idx in range(256):
        cube[m_idx] = model(x_all, masks[m_idx]).detach().cpu().numpy()

    y_np = y_bits.detach().cpu().numpy().astype(np.int64)
    train_idx_np = train_idx.detach().cpu().numpy()
    test_idx_np = test_idx.detach().cpu().numpy()
    p0 = (cube[:, :, 0] > 0.0).astype(np.int64)
    p1 = (cube[:, :, 1] > 0.0).astype(np.int64)
    v1_all = np.mean(p1 == y_np[None, :, 1], axis=1)
    v1_tr = np.mean(p1[:, train_idx_np] == y_np[None, train_idx_np, 1], axis=1)
    both_te = float(np.mean((p0[255, test_idx_np] == y_np[test_idx_np, 0]) & (p1[255, test_idx_np] == y_np[test_idx_np, 1])))

    w_m0 = fwht_axis0(cube[0].astype(np.float64))
    sq_m0 = np.sum(w_m0 ** 2, axis=1)
    cross_ratio_m0 = float(np.sum(sq_m0[CROSS_TOKEN_INPUT_MASK]) / max(float(np.sum(sq_m0[1:])), 1e-15))

    coal = decompose_coalitions(v1_all, thresh=SUFFICIENT_THRESH)
    suff_bool = coal.pop("suff_bool")
    cur_singles = {m for m in SINGLE_HEAD_MASKS if suff_bool[m]}
    cur_pairs = {m for m in PAIR_MASKS if suff_bool[m]}
    train_suff_heads = [h for h in range(8) if float(v1_tr[1 << h]) >= SUFFICIENT_THRESH]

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

    m11 = compute_m11_pairwise_compensation(cube, y_np[:, 1], t_x)

    return {
        "full_head_test64_both_acc": both_te,
        "k0_v1_all256": float(v1_all[0]),
        "k0_cross_token_ratio": cross_ratio_m0,
        "train192_sufficient_single_heads": train_suff_heads,
        "all256_sufficient_single_masks": sorted(cur_singles),
        "coalitions_all256": coal,
        "preservation": pres_stats,
        "excluded_masks_eval": excl_eval,
        "m11_pairwise_compensation": m11,
    }, cube, cur_singles, cur_pairs, train_suff_heads


def plot_preservation_atlas(seed_reports: list[dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    colors = {"A_original": "#d62728", "B_preserve_singleton": "#2ca02c", "C_matched_singleton": "#1f77b4"}
    labels = {"A_original": "A: Original", "B_preserve_singleton": "B: Preserve train192 S", "C_matched_singleton": "C: Matched all-8"}

    # Panel (a) & (b): P_1 & R_1 trajectories for each seed
    for idx, sr in enumerate(seed_reports[:2]):
        ax = axes[0, idx]
        for bname in ("A_original", "B_preserve_singleton", "C_matched_singleton"):
            atl = sr["branches"][bname]["atlas_12"]
            steps = [e["step"] for e in atl]
            p1s = [e["P_1"] for e in atl]
            r1s = [e["R_1"] for e in atl]
            ax.plot(steps, p1s, "-o", color=colors[bname], lw=2.0, ms=4, label=f"{labels[bname]} (P1)")
            ax.plot(steps, r1s, "--", color=colors[bname], lw=1.2, alpha=0.65)
        ax.set_title(f"Seed {sr['seed']}: Singleton Preservation P1 (solid) & R1 (dashed)")
        ax.set_xlabel("Step")
        ax.set_ylabel("Rate")
        ax.set_ylim(-0.05, 1.08)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    # Panel (c): Seed 5325 A_original M11 Compensation C_ij vs Counterfactual Acc Drop
    ax_c = axes[1, 0]
    s5325 = next((sr for sr in seed_reports if sr["seed"] == 5325), seed_reports[0])
    m11_pairs = s5325["branches"]["A_original"]["final_full256"]["m11_pairwise_compensation"]["pairs"]
    xs_h36, ys_h36, xs_oth, ys_oth = [], [], [], []
    for pinfo in m11_pairs.values():
        if pinfo["contains_h3_or_h6"]:
            xs_h36.append(pinfo["C_ij"])
            ys_h36.append(pinfo["acc_cf_no_res_int"])
        else:
            xs_oth.append(pinfo["C_ij"])
            ys_oth.append(pinfo["acc_cf_no_res_int"])
    ax_c.scatter(xs_oth, ys_oth, color="#7f7f7f", alpha=0.65, s=40, label="Other 15 pairs")
    ax_c.scatter(xs_h36, ys_h36, color="#d62728", edgecolor="black", s=65, label="h3/h6 13 pairs")
    ax_c.axvline(0.0, color="black", ls=":", lw=1.0)
    ax_c.axhline(0.95, color="#1f77b4", ls="--", lw=1.1, label="Sufficiency 0.95")
    ax_c.set_title(f"Seed {s5325['seed']} A_original: M11 C_ij vs Amplitude-Fixed CF Acc")
    ax_c.set_xlabel("Residual Compensation C_ij = ||r_tilde||^2 - ||r_ij||^2")
    ax_c.set_ylabel("Counterfactual Acc (z_ij = b_ij t_X + r_tilde_ij)")
    ax_c.grid(alpha=0.3)
    ax_c.legend(fontsize=8)

    # Panel (d): Final Metrics Summary Bar Chart (Seed 5325)
    ax_d = axes[1, 1]
    metrics = ["P_1", "R_1", "R_2", "P_2", "A_mid"]
    x_pos = np.arange(len(metrics))
    width = 0.25
    for bi, bname in enumerate(("A_original", "B_preserve_singleton", "C_matched_singleton")):
        f256 = s5325["branches"][bname]["final_full256"]
        vals = [
            f256["preservation"]["P_1"],
            f256["coalitions_all256"]["R_k"][1],
            f256["coalitions_all256"]["R_k"][2],
            f256["preservation"]["P_2"],
            f256["coalitions_all256"]["A_mid"],
        ]
        ax_d.bar(x_pos + (bi - 1) * width, vals, width, color=colors[bname], label=labels[bname])
    ax_d.set_xticks(x_pos)
    ax_d.set_xticklabels(metrics)
    ax_d.set_ylim(0, 1.12)
    ax_d.set_title(f"Seed {s5325['seed']} Final Geometry Comparison (A vs B vs C)")
    ax_d.grid(axis="y", alpha=0.3)
    ax_d.legend(fontsize=8)

    fig.suptitle("Project SPECTRA Sprint 27 — SINGLETON-PRESERVATION-FORK Atlas", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 27 Probe D (SINGLETON-PRESERVATION-FORK)")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test")
    args = parser.parse_args()

    t_start = time.perf_counter()
    base_dir = resolve_base_dir()
    out_dir = resolve_out_dir(args.dry_run)
    s26_dir = base_dir / "results/sprint26_colab/probe_d"
    ckpt_path = s26_dir / "fork_checkpoints.pt"
    logits_path = s26_dir / "raw_logits.npz"
    if not ckpt_path.exists() or not logits_path.exists():
        raise RuntimeError(f"Missing Sprint 26 artifacts: {ckpt_path} or {logits_path}")

    fork_ckpts = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    s26_logits = np.load(logits_path)

    post_steps = 20 if args.dry_run else (END_STEP - FORK_STEP)
    eval_every = 10 if args.dry_run else EVAL_EVERY
    replace_every = 5 if args.dry_run else REPLACE_EVERY
    atlas_steps = {FORK_STEP, FORK_STEP + post_steps} if args.dry_run else set(ATLAS_STEPS)
    seeds = [SEEDS[0]] if args.dry_run else SEEDS
    device = torch.device("cpu" if args.dry_run or not torch.cuda.is_available() else "cuda")

    x_all, y_bits, train_idx, test_idx, t_x = build_task_x_dataset()
    x_all, y_bits = x_all.to(device), y_bits.to(device)
    train_idx, test_idx = train_idx.to(device), test_idx.to(device)
    x_tr, y_tr, x_te = x_all[train_idx], y_bits[train_idx], x_all[test_idx]
    y_te_np = y_bits[test_idx].detach().cpu().numpy().astype(np.int64)

    seed_reports: list[dict[str, Any]] = []
    all_cubes: dict[str, np.ndarray] = {}
    final_models: dict[str, Any] = {}
    max_step1000_diff = 0.0
    max_m11_err = 0.0
    total_actual_caps = 0

    for seed in seeds:
        ck = fork_ckpts[f"seed_{seed}"]
        model_snap = ck["model_state_dict"]
        opt_snap = ck["optimizer_state_dict"]
        rng_snap = ck["rng_state"]

        # Verify exact Step 1000 restoration
        init_model = BinaryRoutingTransformer().to(device)
        init_model.load_state_dict(copy.deepcopy(model_snap))
        fork_256, cube_1000, ref_singles, ref_pairs, train_suff_heads = eval_full_256(
            init_model, x_all, y_bits, train_idx, test_idx, t_x
        )
        ref_s26_1000 = s26_logits[f"seed_{seed}_step1000"]
        diff_1000 = float(np.max(np.abs(cube_1000 - ref_s26_1000)))
        max_step1000_diff = max(max_step1000_diff, diff_1000)
        max_m11_err = max(max_m11_err, fork_256["m11_pairwise_compensation"]["max_m11_identity_err"])
        all_cubes[f"seed_{seed}_step1000"] = cube_1000

        b_x_1000 = decompose_single(cube_1000[255, :, 1].astype(np.float64), t_x)["b_X"]
        init_pt = eval_point_diag(init_model, x_all, x_te, y_te_np, t_x, b_x_ref=b_x_1000)
        init_atlas = eval_12step_atlas_point(init_model, x_all, y_bits, t_x, ref_singles, ref_pairs)

        # Pre-generate original 1,000-step mask sequence FIRST so replacements never shift RNG
        seq_rng = restore_rng_state(rng_snap)
        orig_masks: list[int] = []
        for _ in range(post_steps):
            k_keep = 4 if int(seq_rng.integers(0, 2)) == 0 else 6
            chosen = seq_rng.choice(N_TOTAL_HEADS, size=k_keep, replace=False)
            orig_masks.append(sum(1 << int(h) for h in chosen))

        preserve_pool = train_suff_heads if train_suff_heads else list(range(8))
        matched_pool = list(range(8))

        b_masks = list(orig_masks)
        c_masks = list(orig_masks)
        rep_count = 0
        for offset in range(1, post_steps + 1):
            if offset % replace_every == 0:
                b_masks[offset - 1] = 1 << preserve_pool[rep_count % len(preserve_pool)]
                c_masks[offset - 1] = 1 << matched_pool[rep_count % len(matched_pool)]
                rep_count += 1

        branch_specs = [
            ("A_original", orig_masks),
            ("B_preserve_singleton", b_masks),
            ("C_matched_singleton", c_masks),
        ]
        branch_results: dict[str, Any] = {}

        for bname, mask_seq in branch_specs:
            t0_b = time.perf_counter()
            b_model = BinaryRoutingTransformer().to(device)
            b_model.load_state_dict(copy.deepcopy(model_snap))
            b_opt = build_transplanted_2group_adamw(b_model, opt_snap, BACKBONE_WD, HEAD_WD, device)
            _ = restore_rng_state(rng_snap)

            series_25: list[dict[str, Any]] = [{"step": FORK_STEP, **init_pt}]
            atlas_12: list[dict[str, Any]] = [{"step": FORK_STEP, **init_atlas}]
            n_bad_all = 1 if init_pt["test_both_acc"] < 0.95 else 0
            n_shock = 0
            u_max = 0.0

            for offset in range(1, post_steps + 1):
                step = FORK_STEP + offset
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

                if step in atlas_steps and step != FORK_STEP:
                    atlas_12.append({"step": step, **eval_12step_atlas_point(b_model, x_all, y_bits, t_x, ref_singles, ref_pairs)})

            end_256, cube_end, _, _, _ = eval_full_256(
                b_model, x_all, y_bits, train_idx, test_idx, t_x, ref_single_set=ref_singles, ref_pair_set=ref_pairs
            )
            max_m11_err = max(max_m11_err, end_256["m11_pairwise_compensation"]["max_m11_identity_err"])
            all_cubes[f"seed_{seed}_{bname}"] = cube_end
            final_models[f"seed_{seed}_{bname}"] = {k: v.detach().cpu().clone() for k, v in b_model.state_dict().items()}

            repro_diff = None
            if bname == "A_original" and not args.dry_run:
                repro_diff = float(np.max(np.abs(cube_end - s26_logits[f"seed_{seed}_unintervened"])))

            branch_results[bname] = {
                "elapsed_sec": time.perf_counter() - t0_b,
                "actual_caps_applied": 0,
                "replacement_steps_count": 0 if bname == "A_original" else rep_count,
                "N_shock": n_shock,
                "U_max": u_max,
                "N_bad_all": n_bad_all,
                "repro_s26_final_max_abs_diff": repro_diff,
                "series_25": series_25,
                "atlas_12": atlas_12,
                "final_full256": end_256,
            }

        seed_reports.append({
            "seed": seed,
            "step1000_logit_max_abs_diff": diff_1000,
            "train192_sufficient_single_heads": train_suff_heads,
            "all256_initial_single_masks": sorted(ref_singles),
            "all256_initial_pair_count": len(ref_pairs),
            "step1000_full256": fork_256,
            "branches": branch_results,
        })

    # Score R26-P04, R26-P05, R26-P06 strictly on seed 5325
    s5325 = next((sr for sr in seed_reports if sr["seed"] == 5325), seed_reports[0])
    br_a = s5325["branches"]["A_original"]
    br_b = s5325["branches"]["B_preserve_singleton"]
    br_c = s5325["branches"]["C_matched_singleton"]

    m11_a = br_a["final_full256"]["m11_pairwise_compensation"]
    p04_ok = bool(m11_a["h3_or_h6_compensating_critical_count"] >= 1)

    pres_a = br_a["final_full256"]["preservation"]["preserved_single_count"]
    pres_b = br_b["final_full256"]["preservation"]["preserved_single_count"]
    pres_c = br_c["final_full256"]["preservation"]["preserved_single_count"]
    p05_ok = bool((pres_b >= pres_a + 2) and (pres_b >= pres_c + 1))

    b_p1 = br_b["final_full256"]["preservation"]["P_1"]
    b_p2 = br_b["final_full256"]["preservation"]["P_2"]
    b_r2 = br_b["final_full256"]["coalitions_all256"]["R_k"][2]
    b_amid = br_b["final_full256"]["coalitions_all256"]["A_mid"]
    p06_ok = bool(
        br_b["N_bad_all"] == 0
        and br_b["N_shock"] == 0
        and b_p1 >= 1.0 - 1e-12
        and b_r2 >= (27.0 / 28.0) - 1e-12
        and b_p2 >= 1.0 - 1e-12
        and b_amid >= 0.95
    )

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
        and max_step1000_diff <= 1e-3
        and max_m11_err <= 1e-10
        and total_actual_caps == 0
    )

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 26",
        "sprint": "Sprint 27",
        "probe": "Probe D (SINGLETON-PRESERVATION-FORK)",
        "dry_run": args.dry_run,
        "elapsed_sec": time.perf_counter() - t_start,
        "device": str(device),
        "guards": {
            "pass": guards_pass,
            "max_k0_v1": max_k0_v1,
            "max_k0_cross_token_ratio": max_k0_ratio,
            "max_step1000_logit_abs_diff": max_step1000_diff,
            "max_m11_identity_err": max_m11_err,
            "total_actual_caps": total_actual_caps,
        },
        "predictions": {
            "R26-P04": {
                "category": "exploration",
                "status": "CONFIRMED" if p04_ok else "FALSIFIED",
                "pass": p04_ok,
                "h3_or_h6_compensating_critical_count": m11_a["h3_or_h6_compensating_critical_count"],
                "h3_or_h6_sufficient_pairs": m11_a["h3_or_h6_sufficient_pairs"],
            },
            "R26-P05": {
                "category": "exploration",
                "status": "CONFIRMED" if p05_ok else "FALSIFIED",
                "pass": p05_ok,
                "preserved_single_A": pres_a,
                "preserved_single_B": pres_b,
                "preserved_single_C": pres_c,
            },
            "R26-P06": {
                "category": "exploration",
                "status": "CONFIRMED" if p06_ok else "FALSIFIED",
                "pass": p06_ok,
                "B_N_bad_all": br_b["N_bad_all"],
                "B_N_shock": br_b["N_shock"],
                "B_P_1": b_p1,
                "B_R_2": b_r2,
                "B_P_2": b_p2,
                "B_A_mid": b_amid,
            },
        },
        "seeds": seed_reports,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "colab_sprint27_d_results.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    np.savez_compressed(out_dir / "raw_logits.npz", **all_cubes)
    torch.save(final_models, out_dir / "final_model_states.pt")
    plot_preservation_atlas(seed_reports, out_dir / "cross_order_preservation_atlas.png")

    print(
        f"Guards PASS={guards_pass} (max_k0_v1={max_k0_v1:.4f}, ratio={max_k0_ratio:.3e}, "
        f"s1000_diff={max_step1000_diff:.3e}, m11_err={max_m11_err:.3e}, caps={total_actual_caps})"
    )
    print(
        f"R26-P04={payload['predictions']['R26-P04']['status']} "
        f"(h36_crit={m11_a['h3_or_h6_compensating_critical_count']}/{m11_a['h3_or_h6_sufficient_pairs']}), "
        f"R26-P05={payload['predictions']['R26-P05']['status']} (A={pres_a}, B={pres_b}, C={pres_c}), "
        f"R26-P06={payload['predictions']['R26-P06']['status']} "
        f"(bad={br_b['N_bad_all']}, shk={br_b['N_shock']}, P1={b_p1:.3f}, R2={b_r2:.4f}, P2={b_p2:.3f}, Amid={b_amid:.4f})"
    )
    print(f"Saved outputs to {out_dir} in {payload['elapsed_sec']:.1f}s")
    if not guards_pass:
        raise RuntimeError("One or more hard guards failed!")


if __name__ == "__main__":
    main()
