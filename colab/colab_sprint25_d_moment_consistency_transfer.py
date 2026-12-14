"""Project SPECTRA — Sprint 25 Colab GPU Experiment (`MOMENT-CONSISTENCY-TRANSFER`):
External Transfer of Moment-Consistent Backbone Update Capping on Brand-New Independent Seeds [5323, 5324].

1) Pre-trains brand-new seeds [5323, 5324] from scratch (Step 0 -> 1000, Task_X, AdamW lr=0.0015, wd=1.0),
   evaluating formation criteria every 100 steps and saving `fork_checkpoints.pt`.
2) Forks exact model, 2-group AdamW moments (backbone_wd=0.1, head_wd=1.0), and full RNG state at Step 1000
   into 3 branches over Step 1000 -> 2000 (100% identical original mask sequence, tau=0.05 fixed):
     - A_exclusive_cap:         cap mask in {15, 240}, scale_first_moment=False
     - B_moment_consistent_cap: cap mask in {15, 240}, scale_first_moment=True
     - C_global_cap:            cap all updates,       scale_first_moment=False
3) Auto-detects the first eligible event per seed in A_exclusive_cap (capped mask 15/240 followed by
   non-exclusive mask) for same-param counterfactual MEMORY_KEPT vs MEMORY_SCALED + verifies SPECTRA-D-M06
   identity u_kept - u_scaled == (1 - s) * h.
4) Tracks all 1,001-step test accuracy (N_bad_all), 25-step 41-pt I_instability, intervention ratio Q_cap,
   12-step pair atlas [1000..2000] & max coalition loss D_pair_max, and Step 1000/2000 full 256-mask geometry.
5) Scores R24-P04..P06 and saves JSON, PNG, `raw_logits.npz`, `fork_checkpoints.pt`, `final_model_states.pt`.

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

SEEDS = [5323, 5324]
D_MODEL = 64
N_LAYERS = 2
N_HEADS = 4
N_TOTAL_HEADS = N_LAYERS * N_HEADS  # 8
N_MASKS = 1 << N_TOTAL_HEADS  # 256
LR = 0.0015
INIT_WD = 1.0
BACKBONE_WD = 0.1
HEAD_WD = 1.0
TAU_CAP = 0.05
FORK_STEP = 1000
END_STEP = 2000
PRE_EVAL_EVERY = 100
EVAL_EVERY = 25
PAIR_ATLAS_STEPS = [1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 1975, 2000]
EXCLUSIVE_MASKS = {15, 240}
SUFFICIENT_THRESH = 0.95

BRANCH_SPECS = [
    ("A_exclusive_cap", "exclusive", False),
    ("B_moment_consistent_cap", "exclusive", True),
    ("C_global_cap", "global", False),
]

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
        return Path("/tmp/spectra_sprint25_dry_run") if dry_run else (drive_base / "results/sprint25_colab/probe_d")
    return Path("results/sprint25_colab/probe_d_dry_run") if dry_run else Path("results/sprint25_colab/probe_d")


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


def restore_torch_rng(state: dict[str, Any]) -> None:
    random.setstate(state["py"])
    np.random.set_state(state["np"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def pregenerate_orig_seq(rng_state: dict[str, Any], n_steps: int) -> list[int]:
    mask_rng = np.random.default_rng()
    mask_rng.bit_generator.state = copy.deepcopy(rng_state["mask_bitgen"])
    seq: list[int] = []
    for _ in range(n_steps):
        k_keep = 4 if int(mask_rng.integers(0, 2)) == 0 else 6
        chosen = mask_rng.choice(N_TOTAL_HEADS, size=k_keep, replace=False)
        seq.append(sum(1 << int(h) for h in chosen))
    return seq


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


def apply_update_with_memory_control(
    model: BinaryRoutingTransformer,
    opt: torch.optim.AdamW,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    mask_t: torch.Tensor,
    apply_cap: bool,
    scale_first_moment: bool,
    return_vectors: bool = False,
    tau: float = TAU_CAP,
) -> tuple[dict[str, Any], dict[str, torch.Tensor] | None]:
    bb_named = [(n, p) for n, p in model.named_parameters() if not n.startswith("head.")]
    theta_before = {n: p.detach().clone() for n, p in bb_named}
    m_before = {n: opt.state[p]["exp_avg"].detach().clone() for n, p in bb_named} if return_vectors else {}

    model.train()
    opt.zero_grad()
    l_full = F.binary_cross_entropy_with_logits(model(x_tr), y_tr)
    l_mask = F.binary_cross_entropy_with_logits(model(x_tr, mask_t), y_tr)
    (0.5 * l_full + 0.5 * l_mask).backward()
    g_map = {n: p.grad.detach().clone() for n, p in bb_named} if return_vectors else {}
    opt.step()

    vecs: dict[str, torch.Tensor] | None = None
    with torch.no_grad():
        beta1, beta2 = opt.param_groups[0]["betas"]
        eps = opt.param_groups[0]["eps"]
        decay_sq = adapt_sq = 0.0
        decomp_err = 0.0
        deltas: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        u_list, h_list, c_list = [], [], []

        for n, p in bb_named:
            tb = theta_before[n]
            d_act = p.detach() - tb
            d_dec = -(LR * BACKBONE_WD) * tb
            d_adp = d_act - d_dec
            deltas[n] = (d_dec, d_adp)
            decay_sq += float(torch.sum(d_dec * d_dec).item())
            adapt_sq += float(torch.sum(d_adp * d_adp).item())

            if return_vectors:
                st = opt.state[p]
                t_val = float(st["step"].item()) if isinstance(st["step"], torch.Tensor) else float(st["step"])
                bc1, bc2 = 1.0 - (beta1 ** t_val), 1.0 - (beta2 ** t_val)
                denom = torch.sqrt(st["exp_avg_sq"] / bc2) + eps
                uh = -LR * ((beta1 * m_before[n]) / bc1) / denom
                uc = -LR * (((1.0 - beta1) * g_map[n]) / bc1) / denom
                decomp_err = max(decomp_err, float(torch.max(torch.abs(d_adp - (uh + uc))).item()))
                u_list.append(d_adp.reshape(-1))
                h_list.append(uh.reshape(-1))
                c_list.append(uc.reshape(-1))

        u_raw_norm = math.sqrt(adapt_sq)
        if apply_cap and u_raw_norm > tau:
            scale = tau / (u_raw_norm + 1e-12)
            actual_adp_sq = 0.0
            for n, p in bb_named:
                d_dec, d_adp = deltas[n]
                p.copy_(theta_before[n] + d_dec + scale * d_adp)
                if scale_first_moment:
                    opt.state[p]["exp_avg"].mul_(scale)
                actual_adp_sq += float(torch.sum((scale * d_adp) ** 2).item())
            u_actual_norm = math.sqrt(actual_adp_sq)
            capped_flag = True
        else:
            scale = 1.0
            u_actual_norm = u_raw_norm
            capped_flag = False

        if return_vectors:
            vecs = {"u": torch.cat(u_list), "h": torch.cat(h_list), "c": torch.cat(c_list)}

    info = {
        "pre_loss_full": float(l_full.item()),
        "pre_loss_masked": float(l_mask.item()),
        "u_raw_norm": u_raw_norm,
        "u_actual_norm": u_actual_norm,
        "decay_norm": math.sqrt(decay_sq),
        "scale": scale,
        "capped_flag": capped_flag,
        "adamw_decomp_err": decomp_err,
    }
    return info, vecs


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


def run_first_event_counterfactual(
    model: BinaryRoutingTransformer,
    opt: torch.optim.AdamW,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_all: torch.Tensor,
    x_te: torch.Tensor,
    y_te_np: np.ndarray,
    t_x: np.ndarray,
    b_x_ref: float,
    trigger_step: int,
    trigger_mask: int,
    next_mask: int,
    scale_s: float,
    device: torch.device,
) -> dict[str, Any]:
    pre_pt = eval_point_diag(model, x_all, x_te, y_te_np, t_x, b_x_ref)
    out: dict[str, Any] = {
        "trigger_step": trigger_step,
        "trigger_mask": trigger_mask,
        "next_step": trigger_step + 1,
        "next_mask": next_mask,
        "scale_s": scale_s,
        "pre": pre_pt,
    }
    vec_store: dict[str, dict[str, torch.Tensor]] = {}

    for tag, do_scale_m in [("MEMORY_KEPT", False), ("MEMORY_SCALED", True)]:
        m_clone = copy.deepcopy(model)
        opt_clone = torch.optim.AdamW(
            [
                {"params": [p for n, p in m_clone.named_parameters() if not n.startswith("head.")], "weight_decay": BACKBONE_WD},
                {"params": [p for n, p in m_clone.named_parameters() if n.startswith("head.")], "weight_decay": HEAD_WD},
            ],
            lr=LR,
            betas=opt.param_groups[0]["betas"],
            eps=opt.param_groups[0]["eps"],
        )
        for (n, po), pn in zip(list(model.named_parameters()), list(m_clone.parameters())):
            if po in opt.state:
                st_c = {k: (v.detach().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)) for k, v in opt.state[po].items()}
                if do_scale_m and (not n.startswith("head.")):
                    st_c["exp_avg"].mul_(scale_s)
                opt_clone.state[pn] = st_c

        upd, vecs = apply_update_with_memory_control(
            m_clone, opt_clone, x_tr, y_tr, mask_id_to_tensor(next_mask, device),
            apply_cap=False, scale_first_moment=False, return_vectors=True,
        )
        post_pt = eval_point_diag(m_clone, x_all, x_te, y_te_np, t_x, b_x_ref)
        out[tag] = {
            **upd,
            "delta_V_X": float(post_pt["V_X"] - pre_pt["V_X"]),
            "delta_E_add": float(post_pt["E_add"] - pre_pt["E_add"]),
            "delta_g13": float(post_pt["g13"] - pre_pt["g13"]),
            "post_test_both_acc": post_pt["test_both_acc"],
        }
        if vecs is not None:
            vec_store[tag] = vecs

    # Verify SPECTRA-D-M06 identity: u_kept - u_scaled == (1 - s) * h_kept
    u_diff = vec_store["MEMORY_KEPT"]["u"] - vec_store["MEMORY_SCALED"]["u"]
    pred_diff = (1.0 - scale_s) * vec_store["MEMORY_KEPT"]["h"]
    out["m06_identity_check"] = {
        "max_abs_err": float(torch.max(torch.abs(u_diff - pred_diff)).item()),
        "l2_err": float(torch.linalg.norm(u_diff - pred_diff).item()),
        "pred_diff_norm": float(torch.linalg.norm(pred_diff).item()),
        "actual_diff_norm": float(torch.linalg.norm(u_diff).item()),
    }
    return out


@torch.no_grad()
def eval_pair_atlas_point(model: BinaryRoutingTransformer, x_all: torch.Tensor, y_bits: torch.Tensor, ref_pair_set: set[int]) -> dict[str, float]:
    model.eval()
    device = x_all.device
    y1 = y_bits[:, 1].detach().cpu().numpy().astype(np.int64)
    cur_pairs: set[int] = set()
    for m in PAIR_MASKS:
        z1_m = model(x_all, mask_id_to_tensor(m, device))[:, 1].detach().cpu().numpy().astype(np.float64)
        if float(np.mean(((z1_m > 0.0).astype(np.int64)) == y1)) >= SUFFICIENT_THRESH:
            cur_pairs.add(m)
    pres = len(ref_pair_set & cur_pairs)
    union = len(ref_pair_set | cur_pairs)
    return {
        "R_2": float(len(cur_pairs) / 28.0),
        "P_pres": float(pres / len(ref_pair_set)) if ref_pair_set else 1.0,
        "J_pair": float(pres / union) if union > 0 else 1.0,
    }


@torch.no_grad()
def eval_full_256(model: BinaryRoutingTransformer, x_all: torch.Tensor, y_bits: torch.Tensor, test_idx: torch.Tensor, t_x: np.ndarray, ref_pair_set: set[int] | None = None) -> tuple[dict[str, Any], np.ndarray, set[int]]:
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
    cur_pairs = {m for m in PAIR_MASKS if suff_bool[m]}

    pair_stats: dict[str, Any] = {}
    if ref_pair_set is not None:
        pres = len(ref_pair_set & cur_pairs)
        union = len(ref_pair_set | cur_pairs)
        pair_stats = {
            "ref_pairs_count": len(ref_pair_set),
            "preserved_pairs": pres,
            "lost_pairs": len(ref_pair_set - cur_pairs),
            "gained_pairs": len(cur_pairs - ref_pair_set),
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
    }, cube, cur_pairs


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
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 25 Probe D (MOMENT-CONSISTENCY-TRANSFER)")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test")
    args = parser.parse_args()

    out_dir = resolve_out_dir(args.dry_run)
    pre_steps = 20 if args.dry_run else FORK_STEP
    post_steps = 20 if args.dry_run else (END_STEP - FORK_STEP)
    pre_eval_every = 10 if args.dry_run else PRE_EVAL_EVERY
    eval_every = 10 if args.dry_run else EVAL_EVERY
    atlas_steps = {pre_steps, pre_steps + post_steps} if args.dry_run else set(PAIR_ATLAS_STEPS)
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
    max_cap_viol = 0.0
    max_m06_err = 0.0

    for seed in seeds:
        mask_rng = set_all_seeds(seed)
        model = BinaryRoutingTransformer().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=INIT_WD)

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

        fork_256, cube_1000, ref_pairs = eval_full_256(model, x_all, y_bits, test_idx, t_x, ref_pair_set=None)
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

        orig_seq = pregenerate_orig_seq(rng_snap, post_steps)
        branches: dict[str, Any] = {}
        first_cf: dict[str, Any] | None = None

        for b_name, cap_mode, scale_m in BRANCH_SPECS:
            b_model = BinaryRoutingTransformer().to(device)
            b_model.load_state_dict(copy.deepcopy(model_snap))
            b_opt = build_transplanted_2group_adamw(b_model, opt_snap, BACKBONE_WD, HEAD_WD, device)
            restore_torch_rng(rng_snap)

            t0_b = time.perf_counter()
            series_25: list[dict[str, Any]] = [{"step": pre_steps, **init_pt}]
            pair_atlas: list[dict[str, Any]] = [{"step": pre_steps, "R_2": fork_256["coalitions_all256"]["R_k"][2], "P_pres": 1.0, "J_pair": 1.0}]
            n_bad_all = 1 if init_pt["test_both_acc"] < 0.95 else 0
            capped_cnt = 0

            for offset in range(1, post_steps + 1):
                step = pre_steps + offset
                mid = orig_seq[offset - 1]
                do_cap = (cap_mode == "global") or (cap_mode == "exclusive" and mid in EXCLUSIVE_MASKS)

                upd, _ = apply_update_with_memory_control(
                    b_model, b_opt, x_tr, y_tr, mask_id_to_tensor(mid, device),
                    apply_cap=do_cap, scale_first_moment=scale_m, return_vectors=False,
                )
                if upd["capped_flag"]:
                    capped_cnt += 1
                    max_cap_viol = max(max_cap_viol, max(0.0, upd["u_actual_norm"] - TAU_CAP))

                # Auto-detect first eligible event on A_exclusive_cap
                if (
                    b_name == "A_exclusive_cap"
                    and first_cf is None
                    and mid in EXCLUSIVE_MASKS
                    and upd["capped_flag"]
                    and offset < post_steps
                    and orig_seq[offset] not in EXCLUSIVE_MASKS
                ):
                    first_cf = run_first_event_counterfactual(
                        b_model, b_opt, x_tr, y_tr, x_all, x_te, y_te_np, t_x, b_x_1000,
                        trigger_step=step, trigger_mask=mid, next_mask=orig_seq[offset],
                        scale_s=upd["scale"], device=device,
                    )
                    max_m06_err = max(max_m06_err, first_cf["m06_identity_check"]["max_abs_err"])

                if (offset % eval_every == 0) or (offset == post_steps):
                    pt = eval_point_diag(b_model, x_all, x_te, y_te_np, t_x, b_x_ref=b_x_1000)
                    series_25.append({"step": step, **pt})
                    te_now = pt["test_both_acc"]
                else:
                    te_now = eval_test_acc_fast(b_model, x_te, y_te_np)
                if te_now < 0.95:
                    n_bad_all += 1

                if step in atlas_steps and step != pre_steps:
                    pair_atlas.append({"step": step, **eval_pair_atlas_point(b_model, x_all, y_bits, ref_pairs)})

            end_256, cube_end, _ = eval_full_256(b_model, x_all, y_bits, test_idx, t_x, ref_pair_set=ref_pairs)
            all_cubes[f"seed_{seed}_{b_name}"] = cube_end
            final_models[f"seed_{seed}_{b_name}"] = {k: v.detach().cpu().clone() for k, v in b_model.state_dict().items()}

            min_p_pres = min(e["P_pres"] for e in pair_atlas)
            unstable_25 = sum(1 for e in series_25 if (e["V_X"] < 0.50 or e["test_both_acc"] < 0.95))
            branches[b_name] = {
                "cap_mode": cap_mode,
                "scale_first_moment": scale_m,
                "elapsed_sec": time.perf_counter() - t0_b,
                "capped_steps_count": capped_cnt,
                "N_bad_all": n_bad_all,
                "unstable_count_25step": unstable_25,
                "I_instability": float(unstable_25 / len(series_25)),
                "min_P_pres_atlas": min_p_pres,
                "D_pair_max": float(1.0 - min_p_pres),
                "final_FSNR": float(series_25[-1]["FSNR"]),
                "series_25": series_25,
                "pair_atlas": pair_atlas,
                "final_full256": end_256,
            }

        nc_b = branches["B_moment_consistent_cap"]["capped_steps_count"]
        nc_c = branches["C_global_cap"]["capped_steps_count"]
        q_cap = float(nc_b / nc_c) if nc_c > 0 else None

        seed_reports.append({
            "seed": seed,
            "pre_fork_elapsed_sec": time.perf_counter() - t0_pre,
            "pre_fork_100step_series": pre_series,
            "pre_fork_max_consec_ge95": max_consec,
            "formation_passed": formation_passed,
            "Q_cap_B_over_C": q_cap,
            "first_eligible_event_cf": first_cf,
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
    guards_pass = bool(max_k0_v1 <= 0.75 + 1e-9 and max_k0_ratio <= 1e-10 and max_cap_viol <= 1e-5 and max_m06_err <= 1e-4)

    # Strict scoring: R24-P04, R24-P05, R24-P06
    formed = [r for r in seed_reports if r["formation_passed"]]

    # R24-P04
    cf_seeds = [r for r in formed if r["first_eligible_event_cf"] is not None]
    if not cf_seeds:
        p04_status = "NOT_TESTED"
        p04_hits: list[int] = []
    else:
        p04_hits = []
        for r in cf_seeds:
            cf = r["first_eligible_event_cf"]
            uk, us = cf["MEMORY_KEPT"]["u_actual_norm"], cf["MEMORY_SCALED"]["u_actual_norm"]
            ek, es = cf["MEMORY_KEPT"]["delta_E_add"], cf["MEMORY_SCALED"]["delta_E_add"]
            if ek > 0.0 and (1.0 - us / max(uk, 1e-12)) >= 0.50 and (1.0 - es / ek) >= 0.50:
                p04_hits.append(r["seed"])
        p04_status = "CONFIRMED" if p04_hits else "FALSIFIED"

    # R24-P05
    a_unstable_seeds = [r for r in formed if r["branches"]["A_exclusive_cap"]["N_bad_all"] > 0]
    if not a_unstable_seeds:
        p05_status = "NOT_TESTED"
        p05_hits: list[int] = []
    else:
        p05_hits = [
            r["seed"] for r in a_unstable_seeds
            if r["branches"]["B_moment_consistent_cap"]["N_bad_all"] == 0
            and r["branches"]["C_global_cap"]["capped_steps_count"] > 0
            and r["branches"]["B_moment_consistent_cap"]["capped_steps_count"] <= 0.25 * r["branches"]["C_global_cap"]["capped_steps_count"]
        ]
        p05_status = "CONFIRMED" if p05_hits else "FALSIFIED"

    # R24-P06
    if not formed:
        p06_status = "NOT_TESTED"
        p06_hits: list[int] = []
    else:
        p06_hits = []
        for r in formed:
            br_b = r["branches"]["B_moment_consistent_cap"]
            coal_b = br_b["final_full256"]["coalitions_all256"]
            pp_b = br_b["final_full256"]["pair_preservation"]
            r1_fork = r["fork_step_full256"]["coalitions_all256"]["R_k"][1]
            if (
                br_b["N_bad_all"] == 0
                and coal_b["A_mid"] >= 0.95
                and pp_b["pair_preservation_rate"] >= 0.90
                and br_b["min_P_pres_atlas"] >= 0.80
                and coal_b["R_k"][1] >= r1_fork - 1e-12
            ):
                p06_hits.append(r["seed"])
        p06_status = "CONFIRMED" if p06_hits else "FALSIFIED"

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "colab_sprint25_d_results.json"
    png_path = out_dir / "moment_consistency_external_transfer_atlas.png"
    npz_path = out_dir / "raw_logits.npz"
    fork_path = out_dir / "fork_checkpoints.pt"
    final_path = out_dir / "final_model_states.pt"

    np.savez_compressed(npz_path, **all_cubes)
    torch.save(fork_ckpts, fork_path)
    torch.save(final_models, final_path)

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 24",
        "sprint": "Sprint 25",
        "probe": "Probe D (MOMENT-CONSISTENCY-TRANSFER)",
        "dry_run": args.dry_run,
        "device": str(device),
        "config": {"lr": LR, "init_wd": INIT_WD, "backbone_wd": BACKBONE_WD, "head_wd": HEAD_WD, "tau_cap": TAU_CAP},
        "guards": {
            "pass": guards_pass,
            "max_k0_v1_all256": max_k0_v1,
            "max_k0_cross_token_ratio": max_k0_ratio,
            "max_cap_violation": max_cap_viol,
            "max_m06_identity_err": max_m06_err,
        },
        "seeds": seed_reports,
        "predictions": {
            "R24-P04": {"category": "exploration", "status": p04_status, "pass": bool(p04_status == "CONFIRMED"), "matching_seeds": p04_hits},
            "R24-P05": {"category": "exploration", "status": p05_status, "pass": bool(p05_status == "CONFIRMED"), "matching_seeds": p05_hits},
            "R24-P06": {"category": "exploration", "status": p06_status, "pass": bool(p06_status == "CONFIRMED"), "matching_seeds": p06_hits},
        },
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 3-row x N_seeds external transfer atlas
    n_cols = len(seed_reports)
    fig, axes = plt.subplots(3, n_cols, figsize=(7.0 * n_cols, 11.4), dpi=160, squeeze=False)
    colors = {"A_exclusive_cap": "#d62728", "B_moment_consistent_cap": "#2ca02c", "C_global_cap": "#1f77b4"}

    for col, rep in enumerate(seed_reports):
        seed = rep["seed"]
        ax0 = axes[0, col]
        for b_name, _, _ in BRANCH_SPECS:
            s25 = rep["branches"][b_name]["series_25"]
            ax0.plot([e["step"] for e in s25], [e["V_X"] for e in s25], linewidth=1.6, color=colors[b_name],
                     label=f"{b_name} (bad={rep['branches'][b_name]['N_bad_all']}, cap={rep['branches'][b_name]['capped_steps_count']})")
        ax0.set_title(f"Seed {seed} — V_X Trajectory (formed={rep['formation_passed']})")
        ax0.set_ylabel("V_X")
        ax0.legend(fontsize=7.0, loc="best")
        ax0.grid(alpha=0.3)

        ax1 = axes[1, col]
        for b_name, _, _ in BRANCH_SPECS:
            pa = rep["branches"][b_name]["pair_atlas"]
            ax1.plot([e["step"] for e in pa], [e["P_pres"] for e in pa], marker="o", markersize=3.2, linewidth=1.6, color=colors[b_name],
                     label=f"{b_name} (minP={rep['branches'][b_name]['min_P_pres_atlas']:.2f})")
        ax1.axhline(0.80, color="gray", linestyle="--", linewidth=0.9)
        ax1.set_title(f"Seed {seed} — 12-Step Pair Preservation Trajectory P_pres(t)")
        ax1.set_ylabel("P_pres(t)")
        ax1.set_ylim(-0.05, 1.05)
        ax1.legend(fontsize=7.0, loc="lower left")
        ax1.grid(alpha=0.3)

        ax2 = axes[2, col]
        ks = list(range(9))
        ax2.plot(ks, rep["fork_step_full256"]["coalitions_all256"]["R_k"], linestyle="--", color="black", linewidth=1.5, label="step1000")
        for b_name, _, _ in BRANCH_SPECS:
            br = rep["branches"][b_name]
            rk = br["final_full256"]["coalitions_all256"]["R_k"]
            pp = br["final_full256"]["pair_preservation"]
            ax2.plot(ks, rk, marker="s", markersize=3.5, linewidth=1.6, color=colors[b_name],
                     label=f"{b_name} (R1={rk[1]:.2f}, P={pp['pair_preservation_rate']:.2f})")
        ax2.set_title(f"Seed {seed} — Final R_k & Autonomy R_1")
        ax2.set_xlabel("Kept Heads k")
        ax2.set_ylabel("R_k")
        ax2.set_ylim(-0.05, 1.05)
        ax2.legend(fontsize=7.0, loc="lower right")
        ax2.grid(alpha=0.3)

    fig.suptitle("Project SPECTRA Sprint 25 — MOMENT-CONSISTENCY-TRANSFER (New Seeds 5323, 5324)", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved JSON: {json_path}")
    print(f"Saved PNG:  {png_path}")
    print(f"Saved NPZ:  {npz_path} & PT: {fork_path}, {final_path}")
    print(f"Guards PASS={guards_pass} (max_k0_v1={max_k0_v1:.4f}, ratio={max_k0_ratio:.3e}, cap_viol={max_cap_viol:.2e}, m06_err={max_m06_err:.2e})")
    print(f"R24-P04={p04_status} ({p04_hits}), R24-P05={p05_status} ({p05_hits}), R24-P06={p06_status} ({p06_hits})")
    for rep in seed_reports:
        print(f"  Seed {rep['seed']} (formed={rep['formation_passed']}, Q_cap={rep['Q_cap_B_over_C']}, cf={bool(rep['first_eligible_event_cf'])})")
        for b_name, _, _ in BRANCH_SPECS:
            br = rep["branches"][b_name]
            pp = br["final_full256"]["pair_preservation"]
            coal = br["final_full256"]["coalitions_all256"]
            print(
                f"    {b_name:24s}: cap={br['capped_steps_count']:3d} bad_all={br['N_bad_all']:3d} "
                f"minP={br['min_P_pres_atlas']:.3f} R1={coal['R_k'][1]:.3f} R2={coal['R_k'][2]:.4f} "
                f"A_mid={coal['A_mid']:.4f} P={pp['pair_preservation_rate']:.4f}"
            )


if __name__ == "__main__":
    main()
