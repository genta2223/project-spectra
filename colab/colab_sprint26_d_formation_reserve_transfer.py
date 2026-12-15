"""Project SPECTRA — Sprint 26 Colab GPU Experiment (`FORMATION-RESERVE-TRANSFER`):
Prospective Test of Step-1000 Formation Reserve Risk Rule & Cross-Order Robustness Separation
on Four Brand-New Independent Seeds [5325, 5326, 5327, 5328] (8,000 Total Updates, Unintervened).

1) Pre-trains 4 brand-new seeds [5325, 5326, 5327, 5328] (Step 0 -> 1000, exact Sprint 20/25 protocol),
   checking formation eligibility and saving `fork_checkpoints.pt`.
2) At Step 1000 (strictly non-intrusive, exact state preservation verified), computes:
   - Formation Reserve: Q_reserve = min(FSNR_15, FSNR_240), F_reserve = min(g13_15, g13_240)
     and pre-fixed risk label HIGH (acc<0.95 or Q_reserve<10.0 or b_S<=0) vs LOW.
   - 4-mask local update sensitivity on masks [15, 240, 51, 204] -> S_excl, S_bal, Q_shock = S_excl / S_bal.
3) Runs 1 completely unintervened post-fork trajectory per seed (Step 1000 -> 2000, backbone_wd=0.1,
   head_wd=1.0, actual_caps=0), logging shadow-only N_shock = count(||u_t||_2 > 0.05), U_max, N_bad_all,
   12-step atlas [1000..2000] (R_1, R_2, P_1, P_pres + all 8 single-head masks), and Step 1000/2000 full 256-mask geometry.
4) Scores R25-P04..P06 and saves JSON, PNG, `raw_logits.npz`, `fork_checkpoints.pt`, `final_model_states.pt`.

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

SEEDS = [5325, 5326, 5327, 5328]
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
ATLAS_STEPS = [1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 1975, 2000]
LOCAL_SENS_MASKS = [15, 240, 51, 204]
SINGLE_HEAD_MASKS = [1 << h for h in range(8)]
SUFFICIENT_THRESH = 0.95

POPCOUNT_8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)
COMB_8 = [math.comb(8, k) for k in range(9)]
PAIR_MASKS = [m for m in range(256) if POPCOUNT_8[m] == 2]
CROSS_TOKEN_INPUT_MASK = np.array(
    [((x & 0xF0) != 0) and ((x & 0x0F) != 0) for x in range(256)],
    dtype=bool,
)


def resolve_out_dir(dry_run: bool) -> Path:
    drive_base = Path("/content/drive/MyDrive/project-spectra")
    if drive_base.exists():
        return Path("/tmp/spectra_sprint26_dry_run") if dry_run else (drive_base / "results/sprint26_colab/probe_d")
    return Path("results/sprint26_colab/probe_d_dry_run") if dry_run else Path("results/sprint26_colab/probe_d")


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
    compute_decomp: bool = False,
) -> dict[str, float]:
    """Run 1 strictly unintervened AdamW step and observe Backbone adaptive update norm."""
    bb_named = [(n, p) for n, p in model.named_parameters() if not n.startswith("head.")]
    theta_before = {n: p.detach().clone() for n, p in bb_named}
    m_before = {n: opt.state[p]["exp_avg"].detach().clone() for n, p in bb_named} if compute_decomp else {}

    model.train()
    opt.zero_grad()
    l_full = F.binary_cross_entropy_with_logits(model(x_tr), y_tr)
    l_mask = F.binary_cross_entropy_with_logits(model(x_tr, mask_t), y_tr)
    (0.5 * l_full + 0.5 * l_mask).backward()
    g_map = {n: p.grad.detach().clone() for n, p in bb_named} if compute_decomp else {}
    opt.step()

    with torch.no_grad():
        beta1, beta2 = opt.param_groups[0]["betas"]
        eps = opt.param_groups[0]["eps"]
        adapt_sq = hist_sq = curr_sq = 0.0
        for n, p in bb_named:
            tb = theta_before[n]
            d_dec = -(LR * BACKBONE_WD) * tb
            d_adp = (p.detach() - tb) - d_dec
            adapt_sq += float(torch.sum(d_adp * d_adp).item())
            if compute_decomp:
                st = opt.state[p]
                t_val = float(st["step"].item()) if isinstance(st["step"], torch.Tensor) else float(st["step"])
                bc1, bc2 = 1.0 - (beta1 ** t_val), 1.0 - (beta2 ** t_val)
                denom = torch.sqrt(st["exp_avg_sq"] / bc2) + eps
                uh = -LR * ((beta1 * m_before[n]) / bc1) / denom
                uc = -LR * (((1.0 - beta1) * g_map[n]) / bc1) / denom
                hist_sq += float(torch.sum(uh * uh).item())
                curr_sq += float(torch.sum(uc * uc).item())

    out = {"pre_loss_full": float(l_full.item()), "pre_loss_masked": float(l_mask.item()), "u_norm": math.sqrt(adapt_sq)}
    if compute_decomp:
        out["u_history_norm"] = math.sqrt(hist_sq)
        out["u_current_norm"] = math.sqrt(curr_sq)
    return out


@torch.no_grad()
def eval_test_acc_fast(model: BinaryRoutingTransformer, x_te: torch.Tensor, y_te_np: np.ndarray) -> float:
    model.eval()
    p = (model(x_te).detach().cpu().numpy() > 0.0).astype(np.int64)
    return float(np.mean((p[:, 0] == y_te_np[:, 0]) & (p[:, 1] == y_te_np[:, 1])))


@torch.no_grad()
def eval_point_diag(model: BinaryRoutingTransformer, x_all: torch.Tensor, x_te: torch.Tensor, y_te_np: np.ndarray, t_x: np.ndarray, b_x_ref: float) -> dict[str, float]:
    model.eval()
    z1_full = model(x_all)[:, 1].detach().cpu().numpy().astype(np.float64)
    te_both = eval_test_acc_fast(model, x_te, y_te_np)
    dc = decompose_single(z1_full, t_x)
    v_x = float(dc["b_X"] / b_x_ref) if abs(b_x_ref) > 1e-12 else 1.0
    return {"test_both_acc": te_both, "V_X": v_x, **dc}


def run_step1000_local_sensitivity(
    model_snap: dict[str, torch.Tensor],
    opt_snap: dict[str, Any],
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_all: torch.Tensor,
    x_te: torch.Tensor,
    y_te_np: np.ndarray,
    t_x: np.ndarray,
    b_x_ref: float,
    device: torch.device,
) -> dict[str, Any]:
    """Strictly non-intrusive 4-mask local sensitivity diagnostic at Step 1000."""
    per_mask: dict[str, Any] = {}
    for mid in LOCAL_SENS_MASKS:
        m_c = BinaryRoutingTransformer().to(device)
        m_c.load_state_dict(copy.deepcopy(model_snap))
        opt_c = build_transplanted_2group_adamw(m_c, opt_snap, BACKBONE_WD, HEAD_WD, device)
        pre_pt = eval_point_diag(m_c, x_all, x_te, y_te_np, t_x, b_x_ref)
        upd = run_single_unintervened_step(m_c, opt_c, x_tr, y_tr, mask_id_to_tensor(mid, device), compute_decomp=True)
        post_pt = eval_point_diag(m_c, x_all, x_te, y_te_np, t_x, b_x_ref)
        per_mask[f"mask_{mid}"] = {
            **upd,
            "delta_E_add": float(post_pt["E_add"] - pre_pt["E_add"]),
            "delta_V_X": float(post_pt["V_X"] - pre_pt["V_X"]),
            "delta_g13": float(post_pt["g13"] - pre_pt["g13"]),
        }
    s_excl = max(per_mask["mask_15"]["u_norm"], per_mask["mask_240"]["u_norm"])
    s_bal = max(per_mask["mask_51"]["u_norm"], per_mask["mask_204"]["u_norm"])
    return {
        "S_excl": s_excl,
        "S_bal": s_bal,
        "Q_shock": float(s_excl / max(s_bal, 1e-12)),
        "per_mask": per_mask,
    }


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
    pp = float(len(ref_pair_set & cur_pairs) / len(ref_pair_set)) if ref_pair_set else 1.0
    return {
        "R_1": float(len(cur_singles) / 8.0),
        "R_2": float(len(cur_pairs) / 28.0),
        "P_1": p1,
        "P_pres": pp,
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

    pair_stats: dict[str, Any] = {}
    if ref_pair_set is not None:
        pres = len(ref_pair_set & cur_pairs)
        union = len(ref_pair_set | cur_pairs)
        pair_stats = {
            "ref_pairs_count": len(ref_pair_set),
            "preserved_pairs": pres,
            "pair_preservation_rate": float(pres / len(ref_pair_set)) if ref_pair_set else 1.0,
            "J_pair": float(pres / union) if union > 0 else 1.0,
        }

    excl_eval = {}
    for em in (15, 240):
        dc_em = decompose_single(cube[em, :, 1].astype(np.float64), t_x)
        excl_eval[f"mask_{em}"] = {
            "acc_all256": float(v1_all[em]),
            "acc_test64": float(np.mean(p1[em, test_idx_np] == y_np[test_idx_np, 1])),
            "b_S": dc_em["b_X"],
            "g13": dc_em["g13"],
            "FSNR": dc_em["FSNR"],
        }

    return {
        "full_head_test64_both_acc": both_te,
        "k0_v1_all256": float(v1_all[0]),
        "k0_cross_token_ratio": cross_ratio_m0,
        "coalitions_all256": coal,
        "pair_preservation": pair_stats,
        "excluded_masks_eval": excl_eval,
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 26 Probe D (FORMATION-RESERVE-TRANSFER)")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test")
    args = parser.parse_args()

    out_dir = resolve_out_dir(args.dry_run)
    pre_steps = 20 if args.dry_run else FORK_STEP
    post_steps = 20 if args.dry_run else (END_STEP - FORK_STEP)
    pre_eval_every = 10 if args.dry_run else PRE_EVAL_EVERY
    eval_every = 10 if args.dry_run else EVAL_EVERY
    atlas_steps = {pre_steps, pre_steps + post_steps} if args.dry_run else set(ATLAS_STEPS)
    seeds = [SEEDS[0]] if args.dry_run else SEEDS
    device = torch.device("cpu" if args.dry_run or not torch.cuda.is_available() else "cuda")

    x_all, y_bits, train_idx, test_idx, t_x = build_task_x_dataset()
    x_all, y_bits = x_all.to(device), y_bits.to(device)
    train_idx, test_idx = train_idx.to(device), test_idx.to(device)
    x_tr, y_tr, x_te = x_all[train_idx], y_bits[train_idx], x_all[test_idx]
    y_te_np = y_bits[test_idx].detach().cpu().numpy().astype(np.int64)

    seed_reports: list[dict[str, Any]] = []
    all_cubes: dict[str, np.ndarray] = {}
    fork_ckpts: dict[str, Any] = {}
    final_models: dict[str, Any] = {}
    max_diag_state_diff = 0.0
    total_actual_caps = 0  # Guard: must stay strictly 0!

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
            "seed": seed, "fork_step": pre_steps,
            "model_state_dict": model_snap, "optimizer_state_dict": opt_snap, "rng_state": rng_snap,
        }

        fork_256, cube_1000, ref_singles, ref_pairs = eval_full_256(model, x_all, y_bits, test_idx, t_x)
        all_cubes[f"seed_{seed}_step1000"] = cube_1000
        b_x_1000 = decompose_single(cube_1000[255, :, 1].astype(np.float64), t_x)["b_X"]
        init_pt = eval_point_diag(model, x_all, x_te, y_te_np, t_x, b_x_ref=b_x_1000)

        max_consec = max_consecutive_ge([e["test_both_acc"] for e in pre_series], 0.95)
        formation_passed = bool(
            max_consec >= 5
            and fork_256["full_head_test64_both_acc"] >= 0.95
            and fork_256["coalitions_all256"]["A_mid"] >= 0.90
            and b_x_1000 > 1e-6
            and len(ref_pairs) > 0
        )

        # Step 1000 Formation Reserve + 4-Mask Local Sensitivity (strictly non-intrusive)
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
        local_sens = run_step1000_local_sensitivity(model_snap, opt_snap, x_tr, y_tr, x_all, x_te, y_te_np, t_x, b_x_1000, device)

        # Stage 2: Unintervened post-fork training (Step 1000 -> 2000)
        b_model = BinaryRoutingTransformer().to(device)
        b_model.load_state_dict(copy.deepcopy(model_snap))
        diag_diff = max(float(torch.max(torch.abs(b_model.state_dict()[k].cpu() - model_snap[k])).item()) for k in model_snap)
        max_diag_state_diff = max(max_diag_state_diff, diag_diff)

        b_opt = build_transplanted_2group_adamw(b_model, opt_snap, BACKBONE_WD, HEAD_WD, device)
        b_rng = restore_rng_state(rng_snap)

        t0_post = time.perf_counter()
        series_25: list[dict[str, Any]] = [{"step": pre_steps, **init_pt}]
        atlas_12: list[dict[str, Any]] = [{"step": pre_steps, **eval_12step_atlas_point(b_model, x_all, y_bits, t_x, ref_singles, ref_pairs)}]
        n_bad_all = 1 if init_pt["test_both_acc"] < 0.95 else 0
        n_shock = 0
        u_max = 0.0

        for offset in range(1, post_steps + 1):
            step = pre_steps + offset
            k_keep = 4 if int(b_rng.integers(0, 2)) == 0 else 6
            chosen = b_rng.choice(N_TOTAL_HEADS, size=k_keep, replace=False)
            mid = sum(1 << int(h) for h in chosen)

            upd = run_single_unintervened_step(b_model, b_opt, x_tr, y_tr, mask_id_to_tensor(mid, device), compute_decomp=False)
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
                atlas_12.append({"step": step, **eval_12step_atlas_point(b_model, x_all, y_bits, t_x, ref_singles, ref_pairs)})

        end_256, cube_end, _, _ = eval_full_256(b_model, x_all, y_bits, test_idx, t_x, ref_single_set=ref_singles, ref_pair_set=ref_pairs)
        all_cubes[f"seed_{seed}_unintervened"] = cube_end
        final_models[f"seed_{seed}_unintervened"] = {k: v.detach().cpu().clone() for k, v in b_model.state_dict().items()}

        rule_matched = (n_shock > 0) if risk_label == "HIGH" else (n_shock == 0)
        seed_reports.append({
            "seed": seed,
            "pre_fork_elapsed_sec": time.perf_counter() - t0_pre,
            "post_fork_elapsed_sec": time.perf_counter() - t0_post,
            "pre_fork_max_consec_ge95": max_consec,
            "formation_passed": formation_passed,
            "step1000_reserve": {
                "Q_reserve": q_reserve,
                "F_reserve": f_reserve,
                "risk_label": risk_label,
                "mask_15": m15,
                "mask_240": m240,
            },
            "step1000_local_sensitivity": local_sens,
            "unintervened_summary": {
                "actual_caps_applied": 0,
                "N_shock": n_shock,
                "U_max": u_max,
                "N_bad_all": n_bad_all,
                "risk_rule_matched": rule_matched,
                "final_FSNR": float(series_25[-1]["FSNR"]),
            },
            "series_25": series_25,
            "atlas_12": atlas_12,
            "fork_step_full256": fork_256,
            "final_full256": end_256,
        })

    # Guards
    max_k0_v1 = max(max(r["fork_step_full256"]["k0_v1_all256"], r["final_full256"]["k0_v1_all256"]) for r in seed_reports)
    max_k0_ratio = max(max(r["fork_step_full256"]["k0_cross_token_ratio"], r["final_full256"]["k0_cross_token_ratio"]) for r in seed_reports)
    guards_pass = bool(max_k0_v1 <= 0.75 + 1e-9 and max_k0_ratio <= 1e-10 and max_diag_state_diff == 0.0 and total_actual_caps == 0)

    # Strict scoring: R25-P04, R25-P05, R25-P06
    formed = [r for r in seed_reports if r["formation_passed"]]
    high_seeds = [r for r in formed if r["step1000_reserve"]["risk_label"] == "HIGH"]
    low_seeds = [r for r in formed if r["step1000_reserve"]["risk_label"] == "LOW"]

    # R25-P04
    if not high_seeds:
        p04_status = "NOT_TESTED"
        p04_hits: list[int] = []
    else:
        p04_hits = [r["seed"] for r in high_seeds if r["step1000_local_sensitivity"]["Q_shock"] >= 3.0]
        p04_status = "CONFIRMED" if p04_hits else "FALSIFIED"

    # R25-P05
    p05_counterexamples = [r["seed"] for r in formed if not r["unintervened_summary"]["risk_rule_matched"]]
    if not high_seeds or not low_seeds:
        p05_status = "NOT_TESTED"
    else:
        p05_status = "CONFIRMED" if len(p05_counterexamples) == 0 else "FALSIFIED"

    # R25-P06
    r1_pos_seeds = [r for r in formed if r["fork_step_full256"]["coalitions_all256"]["R_k"][1] > 0.0]
    if not r1_pos_seeds:
        p06_status = "NOT_TESTED"
        p06_hits: list[int] = []
    else:
        p06_hits = []
        for r in r1_pos_seeds:
            u = r["unintervened_summary"]
            r1_0, r2_0 = r["fork_step_full256"]["coalitions_all256"]["R_k"][1], r["fork_step_full256"]["coalitions_all256"]["R_k"][2]
            r1_1, r2_1 = r["final_full256"]["coalitions_all256"]["R_k"][1], r["final_full256"]["coalitions_all256"]["R_k"][2]
            pp_1 = r["final_full256"]["pair_preservation"]["pair_preservation_rate"]
            if u["N_shock"] == 0 and u["N_bad_all"] == 0 and pp_1 >= 1.0 - 1e-12 and r2_1 > r2_0 and r1_1 < r1_0:
                p06_hits.append(r["seed"])
        p06_status = "CONFIRMED" if p06_hits else "FALSIFIED"

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "colab_sprint26_d_results.json"
    png_path = out_dir / "formation_reserve_transfer_atlas.png"
    npz_path = out_dir / "raw_logits.npz"
    fork_path = out_dir / "fork_checkpoints.pt"
    final_path = out_dir / "final_model_states.pt"

    np.savez_compressed(npz_path, **all_cubes)
    torch.save(fork_ckpts, fork_path)
    torch.save(final_models, final_path)

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 25",
        "sprint": "Sprint 26",
        "probe": "Probe D (FORMATION-RESERVE-TRANSFER)",
        "dry_run": args.dry_run,
        "device": str(device),
        "config": {"lr": LR, "init_wd": INIT_WD, "backbone_wd": BACKBONE_WD, "head_wd": HEAD_WD, "shadow_tau": SHADOW_TAU, "reserve_fsnr_thresh": RESERVE_FSNR_THRESH},
        "guards": {
            "pass": guards_pass,
            "max_k0_v1_all256": max_k0_v1,
            "max_k0_cross_token_ratio": max_k0_ratio,
            "max_diag_state_diff": max_diag_state_diff,
            "total_actual_caps": total_actual_caps,
        },
        "seeds": seed_reports,
        "predictions": {
            "R25-P04": {"category": "exploration", "status": p04_status, "pass": bool(p04_status == "CONFIRMED"), "matching_seeds": p04_hits},
            "R25-P05": {"category": "exploration", "status": p05_status, "pass": bool(p05_status == "CONFIRMED"), "high_seeds": [r["seed"] for r in high_seeds], "low_seeds": [r["seed"] for r in low_seeds], "counterexamples": p05_counterexamples},
            "R25-P06": {"category": "exploration", "status": p06_status, "pass": bool(p06_status == "CONFIRMED"), "matching_seeds": p06_hits},
        },
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 2x2 atlas across seeds
    n_cols = len(seed_reports)
    fig, axes = plt.subplots(2, n_cols, figsize=(5.2 * n_cols, 8.2), dpi=160, squeeze=False)
    for col, rep in enumerate(seed_reports):
        seed = rep["seed"]
        rl = rep["step1000_reserve"]["risk_label"]
        u = rep["unintervened_summary"]
        ax0 = axes[0, col]
        s25 = rep["series_25"]
        ax0.plot([e["step"] for e in s25], [e["V_X"] for e in s25], linewidth=1.6, color="#1f77b4", label="V_X")
        ax0.plot([e["step"] for e in s25], [e["test_both_acc"] for e in s25], linewidth=1.3, linestyle="--", color="#2ca02c", label="test_acc")
        ax0.set_title(f"Seed {seed} [{rl}] | Q_shk={rep['step1000_local_sensitivity']['Q_shock']:.2f}\nN_shk={u['N_shock']}, bad={u['N_bad_all']}, U_max={u['U_max']:.3f}", fontsize=8.5)
        ax0.legend(fontsize=7.2)
        ax0.grid(alpha=0.3)

        ax1 = axes[1, col]
        a12 = rep["atlas_12"]
        steps = [e["step"] for e in a12]
        ax1.plot(steps, [e["R_1"] for e in a12], marker="o", markersize=3, linewidth=1.6, color="#d62728", label="R_1")
        ax1.plot(steps, [e["R_2"] for e in a12], marker="s", markersize=3, linewidth=1.6, color="#1f77b4", label="R_2")
        ax1.plot(steps, [e["P_pres"] for e in a12], marker="^", markersize=3, linewidth=1.4, linestyle="--", color="#2ca02c", label="P_pres")
        ax1.set_ylim(-0.05, 1.05)
        ax1.set_xlabel("Step")
        ax1.set_ylabel("Rate")
        ax1.legend(fontsize=7.2)
        ax1.grid(alpha=0.3)

    fig.suptitle("Project SPECTRA Sprint 26 — FORMATION-RESERVE-TRANSFER (Seeds 5325..5328)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved JSON: {json_path}")
    print(f"Saved PNG:  {png_path}")
    print(f"Guards PASS={guards_pass} (max_k0_v1={max_k0_v1:.4f}, ratio={max_k0_ratio:.3e}, diag_diff={max_diag_state_diff:.2e}, caps={total_actual_caps})")
    print(f"R25-P04={p04_status} ({p04_hits}), R25-P05={p05_status} (ce={p05_counterexamples}), R25-P06={p06_status} ({p06_hits})")
    for r in seed_reports:
        resv = r["step1000_reserve"]
        ls = r["step1000_local_sensitivity"]
        u = r["unintervened_summary"]
        r1_0, r2_0 = r["fork_step_full256"]["coalitions_all256"]["R_k"][1], r["fork_step_full256"]["coalitions_all256"]["R_k"][2]
        r1_1, r2_1 = r["final_full256"]["coalitions_all256"]["R_k"][1], r["final_full256"]["coalitions_all256"]["R_k"][2]
        pp_1 = r["final_full256"]["pair_preservation"]["pair_preservation_rate"]
        print(
            f"  Seed {r['seed']} (formed={r['formation_passed']}, risk={resv['risk_label']:4s}, Q_res={resv['Q_reserve']:5.2f}, "
            f"Q_shk={ls['Q_shock']:.2f}): N_shk={u['N_shock']:3d}, U_max={u['U_max']:.4f}, bad={u['N_bad_all']:2d}, "
            f"R1={r1_0:.3f}->{r1_1:.3f}, R2={r2_0:.4f}->{r2_1:.4f}, P={pp_1:.4f}"
        )


if __name__ == "__main__":
    main()
