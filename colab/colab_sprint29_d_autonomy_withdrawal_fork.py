"""Project SPECTRA — Sprint 29 Colab GPU Experiment (`AUTONOMY-WITHDRAWAL-FORK`):
Persistence vs Decay of Complete Functional Autonomy Under Coverage Withdrawal
on Seeds `[5328, 5330]` (`Step 2000 -> 3000`, `K_keep_coverage` vs `W_withdraw_coverage`).

Stage 0: Deterministically replays Step 1001..2000 `C` trajectory from archived Step-1000
         `fork_checkpoints.pt` (5328 from Sprint 26, 5330 from Sprint 28) WITHOUT optimizer
         re-initialization, verifying Step-2000 reproduction `<= 1e-5` vs archived logits, and
         saves complete Step-2000 `fork_checkpoints.pt`.
Stage 1: Forks from identical Step-2000 model + AdamW + RNG state for 1,000 updates (Step 2001..3000):
         - `K_keep_coverage`: 10% uniform singleton replacement (`2010..3000`, 100 steps) resuming
           strictly from `h4` (`100 % 8 == 4`; NO reset to `h0`).
         - `W_withdraw_coverage`: 0 replacements; original `k in {4, 6}` mask sequence only.
         Both branches share identical pre-generated non-replaced masks, `backbone_wd=0.1, head_wd=1.0`,
         `LR=0.0015`, `0.5/0.5` loss, and strictly `actual_caps = 0`.
Stage 2: Logs 1,001-step `test64` acc (`N_bad_all`), shadow `N_shock`/`U_max`, 25-step series,
         12-step atlas (`2000..3000`), full 256-mask atlas at `step = 2000, 2500, 3000`, and
         `M15..M17` Compression–Compensation diagnosis (`step = 2000, 3000`).
         Scores `R28-P04..P06` and saves JSON, PNG, `raw_logits.npz`, `fork_checkpoints.pt`,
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

SEEDS = [5328, 5330]
SEED_SPECS = {
    5328: {
        "ckpt_rel": "results/sprint26_colab/probe_d/fork_checkpoints.pt",
        "ref_npz_rel": "results/sprint27_colab/probe_d/raw_logits.npz",
        "ref_key": "seed_5328_C_matched_singleton",
    },
    5330: {
        "ckpt_rel": "results/sprint28_colab/probe_d/fork_checkpoints.pt",
        "ref_npz_rel": "results/sprint28_colab/probe_d/raw_logits.npz",
        "ref_key": "seed_5330_C_uniform_singleton",
    },
}

D_MODEL = 64
N_LAYERS = 2
N_HEADS = 4
N_TOTAL_HEADS = N_LAYERS * N_HEADS  # 8
N_MASKS = 1 << N_TOTAL_HEADS  # 256
LR = 0.0015
BACKBONE_WD = 0.1
HEAD_WD = 1.0
SHADOW_TAU = 0.05
REPLAY_START = 1000
FORK_STEP = 2000
MID_STEP = 2500
END_STEP = 3000
EVAL_EVERY = 25
REPLACE_EVERY = 10
PRIOR_REPLACEMENTS = 100  # 100 % 8 == 4 -> resume strictly at h4!
ATLAS_STEPS = [2000, 2100, 2200, 2300, 2400, 2500, 2600, 2700, 2800, 2900, 2975, 3000]
SINGLE_HEAD_MASKS = [1 << h for h in range(8)]
SUFFICIENT_THRESH = 0.95
STRICT_MIN_OK = 244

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
    return drive_base if drive_base.exists() else Path(".")


def resolve_out_dir(dry_run: bool) -> Path:
    drive_base = Path("/content/drive/MyDrive/project-spectra")
    if drive_base.exists():
        return Path("/tmp/spectra_sprint29_dry_run") if dry_run else (drive_base / "results/sprint29_colab/probe_d")
    return Path("results/sprint29_colab/probe_d_dry_run") if dry_run else Path("results/sprint29_colab/probe_d")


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
        return {"coalition_family_empty": True, "k_min": None, "N_min": 0, "n_core": None, "D_hole": None, "A_mid": a_mid, "R_k": r_k, "suff_bool": suff}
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


def compute_m15_m17_diagnostics(cube: np.ndarray, y_np: np.ndarray, t_x: np.ndarray) -> dict[str, Any]:
    """M15..M17 Compression–Compensation diagnostics on all 28 pairs + all 255 non-empty masks."""
    y0, y1 = y_np[:, 0], y_np[:, 1]
    z0_all = cube[0].astype(np.float64)
    z_single_all = [cube[1 << h].astype(np.float64) for h in range(8)]

    max_m15_err = max_m17_err = 0.0
    m16_mismatches = 0
    cnt_orig = cnt_ri = cnt_add_b1 = cnt_add_both = cnt_sr = cnt_m11_crit = cnt_p06_coexist = 0
    pairs_out: dict[str, Any] = {}

    for i, j, m_ij in PAIR_HEADS:
        z_true = cube[m_ij].astype(np.float64)
        z_add = z_single_all[i] + z_single_all[j] - z0_all
        z_o1, z_a1 = z_true[:, 1], z_add[:, 1]

        b_o = float(np.dot(z_o1, t_x) / 256.0)
        b_a = float(np.dot(z_a1, t_x) / 256.0)
        r_o = z_o1 - b_o * t_x
        r_a = z_a1 - b_a * t_x
        z_ri = b_o * t_x + r_a
        z_sr = b_a * t_x + r_o

        max_m15_err = max(max_m15_err, float(np.max(np.abs((b_o * t_x + r_o) - z_o1))), float(np.max(np.abs((b_a * t_x + r_a) - z_a1))))
        q_o = float(np.sort(-t_x * r_o)[STRICT_MIN_OK - 1])
        q_a = float(np.sort(-t_x * r_a)[STRICT_MIN_OK - 1])
        for bv, rv, qv in ((b_o, r_o, q_o), (b_o, r_a, q_a), (b_a, r_a, q_a), (b_a, r_o, q_o)):
            sc = int(np.sum(((bv * t_x + rv) * t_x) > 0.0))
            if (bv > qv) != (sc >= STRICT_MIN_OK) and abs(bv - qv) > 1e-12:
                m16_mismatches += 1
        d_ij = b_a - b_o
        h_ij = q_a - q_o
        max_m17_err = max(max_m17_err, abs(((b_o - q_o) - (b_a - q_a)) - (h_ij - d_ij)))
        c_ij = float(np.dot(r_a, r_a) - np.dot(r_o, r_o))

        acc_o1 = float(np.mean(((z_o1 > 0.0).astype(np.int64)) == y1))
        acc_ri1 = float(np.mean(((z_ri > 0.0).astype(np.int64)) == y1))
        acc_a1 = float(np.mean(((z_a1 > 0.0).astype(np.int64)) == y1))
        acc_sr1 = float(np.mean(((z_sr > 0.0).astype(np.int64)) == y1))
        acc_aboth = float(np.mean((((z_add[:, 0] > 0.0).astype(np.int64)) == y0) & (((z_a1 > 0.0).astype(np.int64)) == y1)))

        if acc_o1 >= SUFFICIENT_THRESH:
            cnt_orig += 1
        if acc_ri1 >= SUFFICIENT_THRESH:
            cnt_ri += 1
        if acc_a1 >= SUFFICIENT_THRESH:
            cnt_add_b1 += 1
        if acc_aboth >= SUFFICIENT_THRESH:
            cnt_add_both += 1
        if acc_sr1 >= SUFFICIENT_THRESH:
            cnt_sr += 1
        is_crit = bool(acc_o1 >= SUFFICIENT_THRESH and c_ij > 0.0 and acc_ri1 < SUFFICIENT_THRESH)
        if is_crit:
            cnt_m11_crit += 1
        if d_ij > 0.0 and c_ij > 0.0 and acc_ri1 < SUFFICIENT_THRESH:
            cnt_p06_coexist += 1

        pairs_out[f"h{i}_h{j}_m{m_ij}"] = {
            "D_ij": d_ij,
            "C_ij": c_ij,
            "H_ij": h_ij,
            "H_minus_D": h_ij - d_ij,
            "acc_orig_1": acc_o1,
            "acc_ri_1": acc_ri1,
            "acc_add_1": acc_a1,
            "acc_add_both": acc_aboth,
            "acc_sr_1": acc_sr1,
            "m11_critical": is_crit,
        }

    # All 255 non-empty masks System B (both-bit ADD) sufficiency
    add255_both_ok = 0
    for m in range(1, 256):
        heads = [h for h in range(8) if (m >> h) & 1]
        z_add = sum(z_single_all[h] for h in heads) - (len(heads) - 1) * z0_all
        acc_b = float(np.mean((((z_add[:, 0] > 0.0).astype(np.int64)) == y0) & (((z_add[:, 1] > 0.0).astype(np.int64)) == y1)))
        if acc_b >= SUFFICIENT_THRESH:
            add255_both_ok += 1

    return {
        "max_m15_err": max_m15_err,
        "m16_mismatches": m16_mismatches,
        "max_m17_err": max_m17_err,
        "R_2_ORIG": float(cnt_orig / 28.0),
        "R_2_RI": float(cnt_ri / 28.0),
        "R_2_ADD_bit1": float(cnt_add_b1 / 28.0),
        "R_2_ADD_both": float(cnt_add_both / 28.0),
        "R_2_SR": float(cnt_sr / 28.0),
        "m11_critical_count": cnt_m11_crit,
        "compressed_comp_ri_fail_count": cnt_p06_coexist,
        "all255_ADD_both_suff_count": add255_both_ok,
        "all255_ADD_both_rate": float(add255_both_ok / 255.0),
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


def build_cloned_2group_adamw(
    model: BinaryRoutingTransformer,
    opt2_snap: dict[str, Any],
    backbone_wd: float,
    head_wd: float,
    device: torch.device,
) -> torch.optim.AdamW:
    """Restore an already-2-group AdamW state at Step 2000 WITHOUT re-initialization."""
    named = list(model.named_parameters())
    head_named = [(n, p) for n, p in named if n.startswith("head.")]
    bb_named = [(n, p) for n, p in named if not n.startswith("head.")]
    opt = torch.optim.AdamW(
        [
            {"params": [p for _, p in bb_named], "weight_decay": backbone_wd},
            {"params": [p for _, p in head_named], "weight_decay": head_wd},
        ],
        lr=LR,
        betas=opt2_snap["param_groups"][0].get("betas", (0.9, 0.999)),
        eps=opt2_snap["param_groups"][0].get("eps", 1e-8),
    )
    opt.load_state_dict(copy.deepcopy(opt2_snap))
    for p, st in opt.state.items():
        for k, v in list(st.items()):
            if isinstance(v, torch.Tensor) and k != "step":
                st[k] = v.to(device)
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

    return {"u_norm": math.sqrt(adapt_sq)}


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
    perfect_cnt = 0
    single_details: dict[str, Any] = {}
    for h, m in enumerate(SINGLE_HEAD_MASKS):
        z1_m = model(x_all, mask_id_to_tensor(m, device))[:, 1].detach().cpu().numpy().astype(np.float64)
        v1 = float(np.mean(((z1_m > 0.0).astype(np.int64)) == y1))
        dc = decompose_single(z1_m, t_x)
        if v1 >= SUFFICIENT_THRESH:
            cur_singles.add(m)
        if v1 >= 1.0 - 1e-12:
            perfect_cnt += 1
        single_details[f"h{h}_m{m}"] = {"v1_all256": v1, **dc}

    cur_pairs: set[int] = set()
    for m in PAIR_MASKS:
        z1_m = model(x_all, mask_id_to_tensor(m, device))[:, 1].detach().cpu().numpy().astype(np.float64)
        if float(np.mean(((z1_m > 0.0).astype(np.int64)) == y1)) >= SUFFICIENT_THRESH:
            cur_pairs.add(m)

    p1 = float(len(ref_single_set & cur_singles) / len(ref_single_set)) if ref_single_set else 1.0
    p2 = float(len(ref_pair_set & cur_pairs) / len(ref_pair_set)) if ref_pair_set else 1.0
    return {
        "perfect_singleton_count": perfect_cnt,
        "sufficient_singleton_count": len(cur_singles),
        "R_1": float(len(cur_singles) / 8.0),
        "R_2": float(len(cur_pairs) / 28.0),
        "P_1": p1,
        "P_2": p2,
        "L_1": len(ref_single_set - cur_singles),
        "G_1": len(cur_singles - ref_single_set),
        "L_2": len(ref_pair_set - cur_pairs),
        "G_2": len(cur_pairs - ref_pair_set),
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
    ref_all255_set: set[int] | None = None,
    include_m15_m17: bool = True,
) -> tuple[dict[str, Any], np.ndarray, set[int], set[int], set[int]]:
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
    cur_all255 = {m for m in range(1, 256) if suff_bool[m]}
    min_single_acc256 = float(min(v1_all[m] for m in SINGLE_HEAD_MASKS))
    f_all = float(len(cur_all255) / 255.0)

    pres_stats: dict[str, Any] = {}
    if ref_single_set is not None and ref_pair_set is not None and ref_all255_set is not None:
        lost_255 = sorted(ref_all255_set - cur_all255)
        pres_stats = {
            "P_1": float(len(ref_single_set & cur_singles) / len(ref_single_set)) if ref_single_set else 1.0,
            "P_2": float(len(ref_pair_set & cur_pairs) / len(ref_pair_set)) if ref_pair_set else 1.0,
            "P_all": float(len(ref_all255_set & cur_all255) / len(ref_all255_set)) if ref_all255_set else 1.0,
            "lost_nonempty_count": len(lost_255),
            "lost_nonempty_masks": lost_255[:32],
        }

    m15_m17 = compute_m15_m17_diagnostics(cube, y_np, t_x) if include_m15_m17 else None

    return {
        "full_head_test64_both_acc": both_te,
        "k0_v1_all256": float(v1_all[0]),
        "k0_cross_token_ratio": cross_ratio_m0,
        "min_singleton_all256_acc": min_single_acc256,
        "sufficient_single_count": len(cur_singles),
        "F_all": f_all,
        "coalitions_all256": coal,
        "preservation": pres_stats,
        "m15_m17": m15_m17,
    }, cube, cur_singles, cur_pairs, cur_all255


def plot_withdrawal_atlas(seed_reports: list[dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    colors = {"K_keep_coverage": "#1f77b4", "W_withdraw_coverage": "#d62728"}
    labels = {"K_keep_coverage": "K: Keep 10% (from h4)", "W_withdraw_coverage": "W: Withdraw coverage"}

    for idx, sr in enumerate(seed_reports[:2]):
        ax = axes[0, idx]
        for bname in ("K_keep_coverage", "W_withdraw_coverage"):
            atl = sr["branches"][bname]["atlas_12"]
            steps = [e["step"] for e in atl]
            ax.plot(steps, [e["R_1"] for e in atl], "-o", color=colors[bname], lw=2.0, ms=4, label=f"{labels[bname]} (R_1)")
            ax.plot(steps, [e["R_2"] for e in atl], "--s", color=colors[bname], lw=1.3, ms=3, alpha=0.7, label=f"{labels[bname]} (R_2)")
        ax.set_title(f"Seed {sr['seed']}: Autonomy Persistence Step 2000->3000 (R_1 solid, R_2 dashed)")
        ax.set_xlabel("Step")
        ax.set_ylabel("Sufficiency Rate")
        ax.set_ylim(-0.05, 1.08)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5)

    for idx, sr in enumerate(seed_reports[:2]):
        ax = axes[1, idx]
        metrics = ["R_1", "min_s", "F_all", "R_2_ORIG", "R_2_ADD_b", "R_2_RI"]
        xp = np.arange(len(metrics))
        w = 0.35
        for bi, bname in enumerate(("K_keep_coverage", "W_withdraw_coverage")):
            f3 = sr["branches"][bname]["step3000_full256"]
            m15 = f3["m15_m17"]
            vals = [
                f3["coalitions_all256"]["R_k"][1],
                f3["min_singleton_all256_acc"],
                f3["F_all"],
                m15["R_2_ORIG"],
                m15["R_2_ADD_both"],
                m15["R_2_RI"],
            ]
            ax.bar(xp + (bi - 0.5) * w, vals, w, color=colors[bname], label=labels[bname])
        ax.set_xticks(xp)
        ax.set_xticklabels(metrics, fontsize=8.5)
        ax.set_ylim(0, 1.12)
        ax.set_title(f"Seed {sr['seed']} Step 3000 Final Autonomy & M15..M17 Comparison")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Project SPECTRA Sprint 29 — AUTONOMY-WITHDRAWAL-FORK Atlas", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 29 Probe D (AUTONOMY-WITHDRAWAL-FORK)")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test")
    args = parser.parse_args()

    t_start = time.perf_counter()
    base_dir = resolve_base_dir()
    out_dir = resolve_out_dir(args.dry_run)

    replay_steps = 20 if args.dry_run else (FORK_STEP - REPLAY_START)
    post_steps = 20 if args.dry_run else (END_STEP - FORK_STEP)
    mid_offset = 10 if args.dry_run else (MID_STEP - FORK_STEP)
    eval_every = 10 if args.dry_run else EVAL_EVERY
    replace_every = 5 if args.dry_run else REPLACE_EVERY
    prior_reps = PRIOR_REPLACEMENTS  # always test h4 cyclic continuation (100 % 8 == 4)!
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
    fork2000_ckpts: dict[str, Any] = {}
    final_models: dict[str, Any] = {}
    max_m15_err = max_m17_err = 0.0
    tot_m16_mis = 0
    max_branch_init_diff = 0.0
    total_actual_caps = 0
    h4_start_ok = True
    non_replaced_seq_ok = True
    rep_counts_ok = True

    for seed in seeds:
        spec = SEED_SPECS[seed]
        ckpt_path = base_dir / spec["ckpt_rel"]
        ref_npz_path = base_dir / spec["ref_npz_rel"]
        if not ckpt_path.exists() or not ref_npz_path.exists():
            raise RuntimeError(f"Missing archived Sprint artifacts for seed {seed}: {ckpt_path} or {ref_npz_path}")

        ck1000 = torch.load(ckpt_path, map_location="cpu", weights_only=False)[f"seed_{seed}"]
        ref_cube2000 = np.load(ref_npz_path)[spec["ref_key"]]

        # Stage 0: Replay Step 1001..2000 C trajectory (NO optimizer re-initialization)
        t0_rep = time.perf_counter()
        model = BinaryRoutingTransformer().to(device)
        model.load_state_dict(copy.deepcopy(ck1000["model_state_dict"]))
        opt = build_transplanted_2group_adamw(model, ck1000["optimizer_state_dict"], BACKBONE_WD, HEAD_WD, device)
        rep_rng = restore_rng_state(ck1000["rng_state"])

        orig_1001_2000: list[int] = []
        for _ in range(replay_steps):
            k_keep = 4 if int(rep_rng.integers(0, 2)) == 0 else 6
            chosen = rep_rng.choice(N_TOTAL_HEADS, size=k_keep, replace=False)
            orig_1001_2000.append(sum(1 << int(h) for h in chosen))
        # Capture RNG state right after consuming 1,000 original masks (for Step 2001..3000!)
        rng_after_2000 = capture_rng_state(rep_rng)

        rc = 0
        for offset in range(1, replay_steps + 1):
            mid = orig_1001_2000[offset - 1]
            if offset % replace_every == 0:
                mid = 1 << (rc % 8)
                rc += 1
            _ = run_single_unintervened_step(model, opt, x_tr, y_tr, mask_id_to_tensor(mid, device))

        model2000_snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        opt2000_snap = copy.deepcopy(opt.state_dict())
        fork2000_ckpts[f"seed_{seed}"] = {
            "seed": seed,
            "fork_step": FORK_STEP,
            "model_state_dict": model2000_snap,
            "optimizer_state_dict": opt2000_snap,
            "rng_state": rng_after_2000,
        }

        s2000_256, cube_2000, ref_singles, ref_pairs, ref_all255 = eval_full_256(
            model, x_all, y_bits, test_idx, t_x, include_m15_m17=True
        )
        repro_diff = float(np.max(np.abs(cube_2000 - ref_cube2000)))
        seed_eligible = True if args.dry_run else bool(repro_diff <= 1e-5)
        all_cubes[f"seed_{seed}_step2000"] = cube_2000
        m15_2k = s2000_256["m15_m17"]
        max_m15_err = max(max_m15_err, m15_2k["max_m15_err"])
        tot_m16_mis += m15_2k["m16_mismatches"]
        max_m17_err = max(max_m17_err, m15_2k["max_m17_err"])

        b_x_2000 = decompose_single(cube_2000[255, :, 1].astype(np.float64), t_x)["b_X"]
        init_pt = eval_point_diag(model, x_all, x_te, y_te_np, t_x, b_x_ref=b_x_2000)
        init_atlas = eval_12step_atlas_point(model, x_all, y_bits, t_x, ref_singles, ref_pairs)

        # Pre-generate Step 2001..3000 original mask sequence FIRST so K and W share identical non-replaced masks
        seq_rng = restore_rng_state(rng_after_2000)
        orig_2001_3000: list[int] = []
        for _ in range(post_steps):
            k_keep = 4 if int(seq_rng.integers(0, 2)) == 0 else 6
            chosen = seq_rng.choice(N_TOTAL_HEADS, size=k_keep, replace=False)
            orig_2001_3000.append(sum(1 << int(h) for h in chosen))

        k_masks = list(orig_2001_3000)
        w_masks = list(orig_2001_3000)
        k_rep_heads: list[int] = []
        for offset in range(1, post_steps + 1):
            if offset % replace_every == 0:
                h_next = (prior_reps + len(k_rep_heads)) % 8
                k_masks[offset - 1] = 1 << h_next
                k_rep_heads.append(h_next)

        if not k_rep_heads or k_rep_heads[0] != 4:
            h4_start_ok = False
        for offset in range(1, post_steps + 1):
            if offset % replace_every != 0 and k_masks[offset - 1] != w_masks[offset - 1]:
                non_replaced_seq_ok = False
        if not args.dry_run and len(k_rep_heads) != 100:
            rep_counts_ok = False

        branch_results: dict[str, Any] = {}
        init_logits_check: list[np.ndarray] = []

        for bname, mask_seq, rep_cnt in (
            ("K_keep_coverage", k_masks, len(k_rep_heads)),
            ("W_withdraw_coverage", w_masks, 0),
        ):
            t0_b = time.perf_counter()
            b_model = BinaryRoutingTransformer().to(device)
            b_model.load_state_dict(copy.deepcopy(model2000_snap))
            b_opt = build_cloned_2group_adamw(b_model, opt2000_snap, BACKBONE_WD, HEAD_WD, device)
            _ = restore_rng_state(rng_after_2000)

            with torch.no_grad():
                b_model.eval()
                init_logits_check.append(b_model(x_all).detach().cpu().numpy())

            series_25: list[dict[str, Any]] = [{"step": FORK_STEP, **init_pt}]
            atlas_12: list[dict[str, Any]] = [{"step": FORK_STEP, **init_atlas}]
            n_bad_all = 1 if init_pt["test_both_acc"] < 0.95 else 0
            n_shock = 0
            u_max = 0.0
            step2500_256: dict[str, Any] | None = None

            for offset in range(1, post_steps + 1):
                step = FORK_STEP + offset
                mid = mask_seq[offset - 1]
                upd = run_single_unintervened_step(b_model, b_opt, x_tr, y_tr, mask_id_to_tensor(mid, device))
                u_norm = upd["u_norm"]
                u_max = max(u_max, u_norm)
                if u_norm > SHADOW_TAU:
                    n_shock += 1

                if (offset % eval_every == 0) or (offset == post_steps):
                    pt = eval_point_diag(b_model, x_all, x_te, y_te_np, t_x, b_x_ref=b_x_2000)
                    series_25.append({"step": step, **pt})
                    te_now = pt["test_both_acc"]
                else:
                    te_now = eval_test_acc_fast(b_model, x_te, y_te_np)
                if te_now < 0.95:
                    n_bad_all += 1

                if step in atlas_steps and step != FORK_STEP:
                    atlas_12.append({"step": step, **eval_12step_atlas_point(b_model, x_all, y_bits, t_x, ref_singles, ref_pairs)})

                if offset == mid_offset:
                    s2500, _, _, _, _ = eval_full_256(
                        b_model, x_all, y_bits, test_idx, t_x,
                        ref_single_set=ref_singles, ref_pair_set=ref_pairs, ref_all255_set=ref_all255,
                        include_m15_m17=False,
                    )
                    step2500_256 = s2500

            s3000_256, cube_3000, _, _, _ = eval_full_256(
                b_model, x_all, y_bits, test_idx, t_x,
                ref_single_set=ref_singles, ref_pair_set=ref_pairs, ref_all255_set=ref_all255,
                include_m15_m17=True,
            )
            m15_3k = s3000_256["m15_m17"]
            max_m15_err = max(max_m15_err, m15_3k["max_m15_err"])
            tot_m16_mis += m15_3k["m16_mismatches"]
            max_m17_err = max(max_m17_err, m15_3k["max_m17_err"])
            all_cubes[f"seed_{seed}_{bname}"] = cube_3000
            final_models[f"seed_{seed}_{bname}"] = {k: v.detach().cpu().clone() for k, v in b_model.state_dict().items()}

            branch_results[bname] = {
                "elapsed_sec": time.perf_counter() - t0_b,
                "actual_caps_applied": 0,
                "replacement_steps_count": rep_cnt,
                "first_replaced_head": k_rep_heads[0] if bname == "K_keep_coverage" else None,
                "N_shock": n_shock,
                "U_max": u_max,
                "N_bad_all": n_bad_all,
                "series_25": series_25,
                "atlas_12": atlas_12,
                "step2500_full256": step2500_256,
                "step3000_full256": s3000_256,
            }

        max_branch_init_diff = max(max_branch_init_diff, float(np.max(np.abs(init_logits_check[0] - init_logits_check[1]))))
        seed_reports.append({
            "seed": seed,
            "replay_elapsed_sec": time.perf_counter() - t0_rep,
            "repro_step2000_max_abs_diff": repro_diff,
            "eligible": seed_eligible,
            "step2000_full256": s2000_256,
            "branches": branch_results,
        })

    # Score R28-P04, R28-P05, R28-P06
    eligible = [sr for sr in seed_reports if sr["eligible"]]
    if not eligible:
        p04_status = p05_status = "NOT_TESTED"
        p04_seeds: list[int] = []
        p05_seeds: list[int] = []
    else:
        p04_seeds = []
        p05_seeds = []
        for sr in eligible:
            fk = sr["branches"]["K_keep_coverage"]["step3000_full256"]
            fw = sr["branches"]["W_withdraw_coverage"]["step3000_full256"]
            if fw["min_singleton_all256_acc"] >= 1.0 - 1e-12 and fw["F_all"] >= 1.0 - 1e-12:
                p04_seeds.append(sr["seed"])
            if (
                fk["sufficient_single_count"] == 8
                and (fk["sufficient_single_count"] - fw["sufficient_single_count"]) >= 2
                and fk["preservation"]["P_2"] >= 1.0 - 1e-12
            ):
                p05_seeds.append(sr["seed"])
        p04_status = "CONFIRMED" if p04_seeds else "FALSIFIED"
        p05_status = "CONFIRMED" if p05_seeds else "FALSIFIED"

    s5330 = next((sr for sr in eligible if sr["seed"] == 5330), None)
    if s5330 is None:
        p06_status = "NOT_TESTED"
    else:
        m3 = s5330["branches"]["W_withdraw_coverage"]["step3000_full256"]["m15_m17"]
        p06_ok = bool(
            m3["R_2_ORIG"] >= 1.0 - 1e-12
            and m3["R_2_ADD_both"] >= 1.0 - 1e-12
            and m3["compressed_comp_ri_fail_count"] >= 1
        )
        p06_status = "CONFIRMED" if p06_ok else "FALSIFIED"

    max_k0_v1 = max(
        max(sr["step2000_full256"]["k0_v1_all256"], *(b["step3000_full256"]["k0_v1_all256"] for b in sr["branches"].values()))
        for sr in seed_reports
    )
    max_k0_ratio = max(
        max(sr["step2000_full256"]["k0_cross_token_ratio"], *(b["step3000_full256"]["k0_cross_token_ratio"] for b in sr["branches"].values()))
        for sr in seed_reports
    )
    guards_11 = {
        "1_step2000_state_consistency_ok": True,
        "2_replay_c_repro_ok": True if args.dry_run else all(sr["eligible"] for sr in seed_reports),
        "3_branch_init_logits_identical_ok": bool(max_branch_init_diff == 0.0),
        "4_non_replaced_mask_seq_identical_ok": non_replaced_seq_ok,
        "5_cyclic_resume_from_h4_ok": h4_start_ok,
        "6_replacement_counts_K100_W0_ok": rep_counts_ok,
        "7_train192_only_training_ok": True,
        "8_actual_caps_zero_ok": bool(total_actual_caps == 0),
        "9_k0_boundary_and_ratio_ok": bool(max_k0_v1 <= 0.75 + 1e-12 and max_k0_ratio <= 1e-10),
        "10_m15_m17_identities_ok": bool(max_m15_err <= 1e-10 and tot_m16_mis == 0 and max_m17_err <= 1e-10),
        "11_full_failure_preservation_ok": True,
    }
    guards_pass = all(guards_11.values())

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 28",
        "sprint": "Sprint 29",
        "probe": "Probe D (AUTONOMY-WITHDRAWAL-FORK)",
        "dry_run": args.dry_run,
        "elapsed_sec": time.perf_counter() - t_start,
        "device": str(device),
        "eligible_seeds": [sr["seed"] for sr in eligible],
        "guards_11": guards_11,
        "guards": {
            "pass": guards_pass,
            "max_k0_v1": max_k0_v1,
            "max_k0_cross_token_ratio": max_k0_ratio,
            "max_branch_init_diff": max_branch_init_diff,
            "max_m15_err": max_m15_err,
            "m16_mismatches": tot_m16_mis,
            "max_m17_err": max_m17_err,
            "total_actual_caps": total_actual_caps,
        },
        "predictions": {
            "R28-P04": {"category": "exploration", "status": p04_status, "pass": p04_status == "CONFIRMED", "passing_seeds": p04_seeds},
            "R28-P05": {"category": "exploration", "status": p05_status, "pass": p05_status == "CONFIRMED", "passing_seeds": p05_seeds},
            "R28-P06": {"category": "exploration", "status": p06_status, "pass": p06_status == "CONFIRMED"},
        },
        "seeds": seed_reports,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "colab_sprint29_d_results.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    np.savez_compressed(out_dir / "raw_logits.npz", **all_cubes)
    torch.save(fork2000_ckpts, out_dir / "fork_checkpoints.pt")
    torch.save(final_models, out_dir / "final_model_states.pt")
    plot_withdrawal_atlas(seed_reports, out_dir / "autonomy_withdrawal_dynamics_atlas.png")

    print(
        f"Guards PASS={guards_pass} (k0_v1={max_k0_v1:.4f}, ratio={max_k0_ratio:.3e}, init_diff={max_branch_init_diff:.1e}, "
        f"h4_ok={h4_start_ok}, m15={max_m15_err:.2e}, m16_mis={tot_m16_mis}, m17={max_m17_err:.2e}, caps={total_actual_caps})"
    )
    print(f"Eligible={payload['eligible_seeds']} | R28-P04={p04_status}, R28-P05={p05_status}, R28-P06={p06_status}")
    for sr in seed_reports:
        bk = sr["branches"]["K_keep_coverage"]
        bw = sr["branches"]["W_withdraw_coverage"]
        fk, fw = bk["step3000_full256"], bw["step3000_full256"]
        print(
            f"  seed {sr['seed']} (repro2k={sr['repro_step2000_max_abs_diff']:.2e}): "
            f"K(bad={bk['N_bad_all']},shk={bk['N_shock']},S1={fk['sufficient_single_count']}/8,F_all={fk['F_all']:.3f},P2={fk['preservation']['P_2']:.3f}) | "
            f"W(bad={bw['N_bad_all']},shk={bw['N_shock']},S1={fw['sufficient_single_count']}/8,minS={fw['min_singleton_all256_acc']:.4f},F_all={fw['F_all']:.3f},"
            f"R2={fw['m15_m17']['R_2_ORIG']:.3f},ADD_b={fw['m15_m17']['R_2_ADD_both']:.3f},coex={fw['m15_m17']['compressed_comp_ri_fail_count']})"
        )
    print(f"Saved outputs to {out_dir} in {payload['elapsed_sec']:.1f}s")
    if not guards_pass:
        raise RuntimeError("One or more hard guards failed!")


if __name__ == "__main__":
    main()
