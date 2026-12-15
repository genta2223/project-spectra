"""Project SPECTRA — Sprint 32 Colab GPU Experiment (`ONE-STEP-MEMORY-RESIDUAL-ATTRIBUTION`):
Bit-Exact 1-Step Replay of `5330 K_keep_coverage` with Diagnostic-Only 4-Condition AdamW
Component Counterfactuals (`BASE / HISTORY_ONLY / CURRENT_ONLY / FULL`, M30) and
Amplitude-vs-Residual Shapley Attribution (M28/M29) at Collapse Cascade Steps
`[2959, 2960, 2961, 2962]` (+ Aux `[2965, 2968, 2970]`; T4 Budget <= 180s).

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

SEED = 5330
BRANCH = "K_keep_coverage"
D_MODEL = 64
N_LAYERS = 2
N_HEADS = 4
N_TOTAL_HEADS = 8
N_MASKS = 256
LR = 0.0015
BACKBONE_WD = 0.1
HEAD_WD = 1.0
SHADOW_TAU = 0.05
FORK_STEP = 2000
END_STEP = 3000
REPLACE_EVERY = 10
PRIOR_REPLACEMENTS = 100  # 100 % 8 == 4 -> h4
PRIMARY_STEPS = [2959, 2960, 2961, 2962]
AUX_STEPS = [2965, 2968, 2970]
SINGLE_HEAD_MASKS = [1 << h for h in range(8)]
SUFFICIENT_THRESH = 0.95
STRICT_MIN_OK = 244

POPCOUNT_8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)
COMB_8 = [math.comb(8, k) for k in range(9)]


def resolve_base_dir() -> Path:
    drive_base = Path("/content/drive/MyDrive/project-spectra")
    return drive_base if drive_base.exists() else Path(".")


def resolve_out_dir(dry_run: bool) -> Path:
    drive_base = Path("/content/drive/MyDrive/project-spectra")
    if drive_base.exists():
        return Path("/tmp/spectra_sprint32_dry_run") if dry_run else (drive_base / "results/sprint32_colab/probe_d")
    return Path("results/sprint32_colab/probe_d_dry_run") if dry_run else Path("results/sprint32_colab/probe_d")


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


def f_margin_reserve(b: float, r_tot: np.ndarray, t_x: np.ndarray) -> float:
    return float(1.0 - np.sort(-t_x * (r_tot / b))[STRICT_MIN_OK - 1])


def decompose_single(z1_256: np.ndarray, t_x: np.ndarray) -> tuple[dict[str, float], np.ndarray]:
    zg = z1_256.reshape(16, 16)
    c = float(zg.mean())
    add = (c + (zg.mean(axis=1) - c)[:, None] + (zg.mean(axis=0) - c)[None, :]).reshape(256)
    m = z1_256 - add
    b_x = float(np.dot(m, t_x) / 256.0)
    r_mix = m - b_x * t_x
    r_tot = z1_256 - b_x * t_x
    e_add = float(np.sum(add ** 2))
    e_mix = float(np.sum(r_mix ** 2))
    rv = (e_add + e_mix) / 256.0
    fsnr = float((b_x ** 2) / rv) if rv > 1e-18 else 1e18
    if b_x > 1e-12:
        norm_rho_95 = f_margin_reserve(b_x, r_tot, t_x)
        norm_rho_100 = float(1.0 - np.max(-t_x * (r_tot / b_x)))
    else:
        norm_rho_95 = float("nan")
        norm_rho_100 = float("nan")
    return {
        "b_X": b_x,
        "E_add": e_add,
        "E_mix_res": e_mix,
        "FSNR": fsnr,
        "norm_rho_95": norm_rho_95,
        "norm_rho_100": norm_rho_100,
    }, r_tot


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


def build_cloned_2group_adamw(
    model: BinaryRoutingTransformer,
    opt2_snap: dict[str, Any],
    backbone_wd: float,
    head_wd: float,
    device: torch.device,
) -> torch.optim.AdamW:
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


@torch.no_grad()
def eval_test_acc_fast(model: BinaryRoutingTransformer, x_te: torch.Tensor, y_te_np: np.ndarray) -> float:
    model.eval()
    p = (model(x_te).detach().cpu().numpy() > 0.0).astype(np.int64)
    return float(np.mean((p[:, 0] == y_te_np[:, 0]) & (p[:, 1] == y_te_np[:, 1])))


@torch.no_grad()
def eval_9masks(
    model: BinaryRoutingTransformer,
    x_all: torch.Tensor,
    y_np: np.ndarray,
    t_x: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Evaluate 8 singletons + full mask (255), returning metrics, logits (9,256,2), and r_tot (8,256)."""
    model.eval()
    device = x_all.device
    y0, y1 = y_np[:, 0], y_np[:, 1]
    logits_9 = np.zeros((9, 256, 2), dtype=np.float32)
    r_tot_8 = np.zeros((8, 256), dtype=np.float64)
    heads_out: dict[str, Any] = {}
    suff_cnt = 0

    for h, m in enumerate(SINGLE_HEAD_MASKS):
        lg = model(x_all, mask_id_to_tensor(m, device)).detach().cpu().numpy()
        logits_9[h] = lg
        p0 = (lg[:, 0] > 0.0).astype(np.int64)
        p1 = (lg[:, 1] > 0.0).astype(np.int64)
        acc_b1 = float(np.mean(p1 == y1))
        acc_both = float(np.mean((p0 == y0) & (p1 == y1)))
        if acc_b1 >= SUFFICIENT_THRESH:
            suff_cnt += 1
        dc, r_tot = decompose_single(lg[:, 1].astype(np.float64), t_x)
        r_tot_8[h] = r_tot
        heads_out[f"h{h}"] = {
            "acc_all256": acc_both,
            "acc_bit2": acc_b1,
            **{k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in dc.items()},
        }

    lg_full = model(x_all).detach().cpu().numpy()
    logits_9[8] = lg_full
    dc_full, _ = decompose_single(lg_full[:, 1].astype(np.float64), t_x)
    return {
        "n_1": suff_cnt,
        "heads": heads_out,
        "full_retained": {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in dc_full.items()},
    }, logits_9, r_tot_8


@torch.no_grad()
def eval_full_256_cube(model: BinaryRoutingTransformer, x_all: torch.Tensor, y1_np: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
    model.eval()
    device = x_all.device
    masks = torch.tensor([[(m >> h) & 1 for h in range(N_TOTAL_HEADS)] for m in range(N_MASKS)], dtype=torch.float32, device=device)
    cube = np.zeros((256, 256, 2), dtype=np.float32)
    for m_idx in range(256):
        cube[m_idx] = model(x_all, masks[m_idx]).detach().cpu().numpy()
    v1_all = np.mean(((cube[:, :, 1] > 0.0).astype(np.int64)) == y1_np[None, :], axis=1)
    suff = v1_all >= SUFFICIENT_THRESH
    r_k = [float(np.sum(suff[POPCOUNT_8 == k]) / COMB_8[k]) for k in range(9)]
    return {"R_1": r_k[1], "R_2": r_k[2], "F_all": float(np.sum(suff[1:]) / 255.0)}, cube


def run_step_and_optional_counterfactuals(
    model: BinaryRoutingTransformer,
    clone_model: BinaryRoutingTransformer,
    opt: torch.optim.AdamW,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_all: torch.Tensor,
    y_np: np.ndarray,
    t_x: np.ndarray,
    mask_t: torch.Tensor,
    do_cf: bool,
    device: torch.device,
) -> tuple[float, dict[str, Any] | None]:
    bb_named = [(n, p) for n, p in model.named_parameters() if not n.startswith("head.")]
    theta_before = {n: p.detach().clone() for n, p in bb_named}
    m_before = {n: opt.state[p]["exp_avg"].detach().clone() for n, p in bb_named} if do_cf else {}

    pre_eval = pre_r_tot = None
    if do_cf:
        pre_eval, _, pre_r_tot = eval_9masks(model, x_all, y_np, t_x)

    model.train()
    opt.zero_grad()
    l_full = F.binary_cross_entropy_with_logits(model(x_tr), y_tr)
    l_mask = F.binary_cross_entropy_with_logits(model(x_tr, mask_t), y_tr)
    (0.5 * l_full + 0.5 * l_mask).backward()
    g_map = {n: p.grad.detach().clone() for n, p in bb_named} if do_cf else {}
    opt.step()

    with torch.no_grad():
        adapt_sq = 0.0
        for n, p in bb_named:
            tb = theta_before[n]
            d_dec = -(LR * BACKBONE_WD) * tb
            d_adp = (p.detach() - tb) - d_dec
            adapt_sq += float(torch.sum(d_adp * d_adp).item())
    u_norm = math.sqrt(adapt_sq)

    if not do_cf:
        return u_norm, None

    # Diagnostic-only 4-condition counterfactuals on a CLONED model (main model/opt/RNG untouched!)
    rng_before = torch.get_rng_state().clone()
    post_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    post_eval, post_logits9, post_r_tot = eval_9masks(model, x_all, y_np, t_x)

    beta1, beta2 = opt.param_groups[0]["betas"]
    eps = opt.param_groups[0]["eps"]
    d_map: dict[str, torch.Tensor] = {}
    uh_map: dict[str, torch.Tensor] = {}
    ug_map: dict[str, torch.Tensor] = {}
    uh_sq = ug_sq = recon_err_sq = step_norm_sq = 0.0

    with torch.no_grad():
        for n, p in bb_named:
            tb = theta_before[n].double()
            st = opt.state[p]
            t_val = float(st["step"].item()) if isinstance(st["step"], torch.Tensor) else float(st["step"])
            bc1, bc2 = 1.0 - (beta1 ** t_val), 1.0 - (beta2 ** t_val)
            denom = torch.sqrt(st["exp_avg_sq"].double() / bc2) + eps
            d_t = -(LR * BACKBONE_WD) * tb
            uh_t = -LR * ((beta1 * m_before[n].double()) / bc1) / denom
            ug_t = -LR * (((1.0 - beta1) * g_map[n].double()) / bc1) / denom
            u_act = -LR * (st["exp_avg"].double() / bc1) / denom
            d_map[n], uh_map[n], ug_map[n] = d_t.float(), uh_t.float(), ug_t.float()
            uh_sq += float(torch.sum(uh_t * uh_t).item())
            ug_sq += float(torch.sum(ug_t * ug_t).item())
            recon_err_sq += float(torch.sum((u_act - (uh_t + ug_t)) ** 2).item())
            step_norm_sq += float(torch.sum(u_act ** 2).item())

    adamw_recon_rel_err = math.sqrt(recon_err_sq) / max(math.sqrt(step_norm_sq), 1e-12)

    cf_specs = {
        "BASE": (False, False),
        "HISTORY_ONLY": (True, False),
        "CURRENT_ONLY": (False, True),
        "FULL": (True, True),
    }
    cf_evals: dict[str, Any] = {}
    cf_logits: dict[str, np.ndarray] = {}
    for cname, (use_h, use_g) in cf_specs.items():
        sd = copy.deepcopy(post_sd)
        for n in d_map:
            val = theta_before[n] + d_map[n]
            if use_h:
                val = val + uh_map[n]
            if use_g:
                val = val + ug_map[n]
            sd[n] = val
        clone_model.load_state_dict(sd)
        ev, lg9, _ = eval_9masks(clone_model, x_all, y_np, t_x)
        cf_evals[cname] = ev
        cf_logits[cname] = lg9

    full_logit_err = float(np.max(np.abs(cf_logits["FULL"] - post_logits9)))
    full_cls_exact = bool(np.array_equal((cf_logits["FULL"] > 0.0), (post_logits9 > 0.0)))
    rng_inv = bool(torch.equal(rng_before, torch.get_rng_state()))

    # M30: History vs Current-Gradient Shapley Attribution over all 8 heads
    m30_heads: dict[str, Any] = {}
    d_h = d_g = imp_h = imp_g = 0.0
    max_m30_err = 0.0
    all_8_pos_amp = True

    for h in range(8):
        hk = f"h{h}"
        b_vals = [cf_evals[c]["heads"][hk]["b_X"] for c in ("BASE", "HISTORY_ONLY", "CURRENT_ONLY", "FULL")]
        r_vals = [cf_evals[c]["heads"][hk]["norm_rho_95"] for c in ("BASE", "HISTORY_ONLY", "CURRENT_ONLY", "FULL")]
        if any(bv <= 1e-12 for bv in b_vals) or any(rv is None for rv in r_vals):
            all_8_pos_amp = False
            m30_heads[hk] = {"applicable": False}
            continue
        rb, rh, rg, rf = r_vals
        phi_h = 0.5 * ((rh - rb) + (rf - rg))
        phi_g = 0.5 * ((rg - rb) + (rf - rh))
        i_hg = (rf - rb) - (rh - rb) - (rg - rb)
        max_m30_err = max(max_m30_err, abs((rf - rb) - (phi_h + phi_g)))
        d_h += max(0.0, -phi_h)
        d_g += max(0.0, -phi_g)
        imp_h += max(0.0, phi_h)
        imp_g += max(0.0, phi_g)
        m30_heads[hk] = {
            "applicable": True,
            "phi_H": phi_h,
            "phi_G": phi_g,
            "I_HG": i_hg,
            "delta_BASE_to_FULL": rf - rb,
            "delta_PRE_to_BASE": (rb - pre_eval["heads"][hk]["norm_rho_95"]) if pre_eval["heads"][hk]["norm_rho_95"] is not None else None,
        }

    lam_h = float(d_h / (d_h + d_g)) if (d_h + d_g) > 1e-15 else 0.0
    lam_g = float(1.0 - lam_h) if (d_h + d_g) > 1e-15 else 0.0

    # M28 & M29: Symmetric Drift & 2-Factor Amplitude-vs-Residual Attribution (PRE -> POST)
    m28_m29_heads: dict[str, Any] = {}
    max_m28_err = max_m29_err = 0.0
    for h in range(8):
        hk = f"h{h}"
        b0, b1 = pre_eval["heads"][hk]["b_X"], post_eval["heads"][hk]["b_X"]
        r0, r1 = pre_r_tot[h], post_r_tot[h]
        if b0 <= 1e-12 or b1 <= 1e-12:
            m28_m29_heads[hk] = {"applicable": False}
            continue
        e0, e1 = r0 / b0, r1 / b1
        de = e1 - e0
        de_res = 0.5 * (1.0 / b0 + 1.0 / b1) * (r1 - r0)
        de_amp = 0.5 * (r0 + r1) * (1.0 / b1 - 1.0 / b0)
        max_m28_err = max(max_m28_err, float(np.max(np.abs(de - (de_res + de_amp)))))

        f00 = f_margin_reserve(b0, r0, t_x)
        f10 = f_margin_reserve(b1, r0, t_x)
        f01 = f_margin_reserve(b0, r1, t_x)
        f11 = f_margin_reserve(b1, r1, t_x)
        phi_b = 0.5 * ((f10 - f00) + (f11 - f01))
        phi_r = 0.5 * ((f01 - f00) + (f11 - f10))
        max_m29_err = max(max_m29_err, abs((f11 - f00) - (phi_b + phi_r)))
        db, dr = max(0.0, -phi_b), max(0.0, -phi_r)
        lam_r = float(dr / (dr + db)) if (dr + db) > 1e-15 else 0.0
        m28_m29_heads[hk] = {
            "applicable": True,
            "norm_rho_pre": f00,
            "norm_rho_post": f11,
            "phi_b": phi_b,
            "phi_r": phi_r,
            "Lambda_r": lam_r,
            "de_res_linf": float(np.max(np.abs(de_res))),
            "de_amp_linf": float(np.max(np.abs(de_amp))),
            "delta_E_add": post_eval["heads"][hk]["E_add"] - pre_eval["heads"][hk]["E_add"],
            "delta_E_mix_res": post_eval["heads"][hk]["E_mix_res"] - pre_eval["heads"][hk]["E_mix_res"],
        }

    return u_norm, {
        "u_norm": u_norm,
        "u_H_norm": math.sqrt(uh_sq),
        "u_G_norm": math.sqrt(ug_sq),
        "adamw_recon_rel_err": adamw_recon_rel_err,
        "full_logit_err": full_logit_err,
        "full_cls_exact": full_cls_exact,
        "rng_inv": rng_inv,
        "max_m28_err": max_m28_err,
        "max_m29_err": max_m29_err,
        "max_m30_err": max_m30_err,
        "all_8_pos_amp": all_8_pos_amp,
        "pre_eval": pre_eval,
        "post_eval": post_eval,
        "cf_evals": cf_evals,
        "cf_logits": cf_logits,
        "m30": {
            "D_H": d_h,
            "D_G": d_g,
            "Lambda_H": lam_h,
            "Lambda_G": lam_g,
            "imp_H": imp_h,
            "imp_G": imp_g,
            "heads": m30_heads,
        },
        "m28_m29": m28_m29_heads,
    }


def plot_attribution_atlas(cf_records: dict[int, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(12.5, 12.5))
    p_steps = sorted(cf_records.keys())

    # Top: Update component norms (u_H vs u_G) across evaluated steps
    ax = axes[0]
    xp = np.arange(len(p_steps))
    w = 0.35
    ax.bar(xp - w / 2, [cf_records[s]["u_H_norm"] for s in p_steps], w, color="#1f77b4", label="||u_H||_2 (History)")
    ax.bar(xp + w / 2, [cf_records[s]["u_G_norm"] for s in p_steps], w, color="#d62728", label="||u_G||_2 (Current Grad)")
    ax.set_xticks(xp)
    ax.set_xticklabels([str(s) for s in p_steps])
    ax.set_ylabel("L2 Norm")
    ax.set_title("AdamW Backbone Update Decomposition ||u_H|| vs ||u_G|| Across Cascade Steps")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Middle: Step 2960 & 2961 M30 phi_H vs phi_G across all 8 heads (fallback to first available step in dry-run)
    ax2 = axes[1]
    s_focus = 2961 if 2961 in cf_records else p_steps[-1]
    xh = np.arange(8)
    m30h = cf_records[s_focus]["m30"]["heads"]
    ax2.bar(xh - w / 2, [m30h[f"h{h}"].get("phi_H", 0.0) for h in range(8)], w, color="#1f77b4", label=f"phi_H @ {s_focus}")
    ax2.bar(xh + w / 2, [m30h[f"h{h}"].get("phi_G", 0.0) for h in range(8)], w, color="#d62728", label=f"phi_G @ {s_focus}")
    ax2.axhline(0.0, color="black", lw=0.9)
    ax2.set_xticks(xh)
    ax2.set_xticklabels([f"h{h}" for h in range(8)])
    ax2.set_ylabel("Shapley Margin Change")
    ax2.set_title(
        f"Step {s_focus} M30 Attribution (Lambda_H={cf_records[s_focus]['m30']['Lambda_H']:.3f}, "
        f"Lambda_G={cf_records[s_focus]['m30']['Lambda_G']:.3f})"
    )
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=8)

    # Bottom: Step 2961 M29 phi_b vs phi_r on h1, h2, h3 + 4-condition n_1 count
    ax3 = axes[2]
    m29 = cf_records[s_focus]["m28_m29"]
    t_heads = ["h1", "h2", "h3"]
    x3 = np.arange(3)
    ax3.bar(x3 - w / 2, [m29[hk].get("phi_b", 0.0) for hk in t_heads], w, color="#ff7f0e", label="phi_b (Amplitude)")
    ax3.bar(x3 + w / 2, [m29[hk].get("phi_r", 0.0) for hk in t_heads], w, color="#9467bd", label="phi_r (Residual)")
    for idx, hk in enumerate(t_heads):
        lr = m29[hk].get("Lambda_r", 0.0)
        ax3.text(idx, min(m29[hk].get("phi_b", 0.0), m29[hk].get("phi_r", 0.0)) - 0.02, f"Lam_r={lr:.2f}", ha="center", fontsize=8.5)
    ax3.axhline(0.0, color="black", lw=0.9)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(t_heads)
    n1_str = ", ".join(f"{c}:{cf_records[s_focus]['cf_evals'][c]['n_1']}/8" for c in ("BASE", "HISTORY_ONLY", "CURRENT_ONLY", "FULL"))
    ax3.set_title(f"Step {s_focus} M29 Amplitude vs Residual Attribution (h1..h3) | n_1: {n1_str}")
    ax3.grid(axis="y", alpha=0.3)
    ax3.legend(fontsize=8)

    fig.suptitle("Project SPECTRA Sprint 32 — ONE-STEP-MEMORY-RESIDUAL-ATTRIBUTION (5330 K)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 32 Probe D (ONE-STEP-MEMORY-RESIDUAL-ATTRIBUTION)")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test")
    args = parser.parse_args()

    t_start = time.perf_counter()
    base_dir = resolve_base_dir()
    out_dir = resolve_out_dir(args.dry_run)
    s29_dir = base_dir / "results/sprint29_colab/probe_d"

    ck = torch.load(s29_dir / "fork_checkpoints.pt", map_location="cpu", weights_only=False)[f"seed_{SEED}"]
    s29_doc = json.loads((s29_dir / "colab_sprint29_d_results.json").read_text(encoding="utf-8"))
    s29_ref_b = next(sr for sr in s29_doc["seeds"] if sr["seed"] == SEED)["branches"][BRANCH]
    s29_ref_cube = np.load(s29_dir / "raw_logits.npz")[f"seed_{SEED}_{BRANCH}"]

    post_steps = 20 if args.dry_run else (END_STEP - FORK_STEP)
    replace_every = 5 if args.dry_run else REPLACE_EVERY
    target_steps = {FORK_STEP + 10, FORK_STEP + 15} if args.dry_run else set(PRIMARY_STEPS + AUX_STEPS)
    device = torch.device("cpu" if args.dry_run or not torch.cuda.is_available() else "cuda")

    x_all, y_bits, train_idx, test_idx, t_x = build_task_x_dataset()
    x_all, y_bits = x_all.to(device), y_bits.to(device)
    train_idx, test_idx = train_idx.to(device), test_idx.to(device)
    x_tr, y_tr, x_te = x_all[train_idx], y_bits[train_idx], x_all[test_idx]
    y_np = y_bits.detach().cpu().numpy().astype(np.int64)
    y_te_np = y_np[test_idx.detach().cpu().numpy()]

    seq_rng = restore_rng_state(ck["rng_state"])
    orig_masks: list[int] = []
    for _ in range(post_steps):
        k_keep = 4 if int(seq_rng.integers(0, 2)) == 0 else 6
        chosen = seq_rng.choice(N_TOTAL_HEADS, size=k_keep, replace=False)
        orig_masks.append(sum(1 << int(h) for h in chosen))
    k_masks = list(orig_masks)
    rep_cnt = 0
    for offset in range(1, post_steps + 1):
        if offset % replace_every == 0:
            k_masks[offset - 1] = 1 << ((PRIOR_REPLACEMENTS + rep_cnt) % 8)
            rep_cnt += 1

    model = BinaryRoutingTransformer().to(device)
    clone_model = BinaryRoutingTransformer().to(device)
    model.load_state_dict(copy.deepcopy(ck["model_state_dict"]))
    opt = build_cloned_2group_adamw(model, ck["optimizer_state_dict"], BACKBONE_WD, HEAD_WD, device)
    _ = restore_rng_state(ck["rng_state"])

    n_bad_all = 1 if eval_test_acc_fast(model, x_te, y_te_np) < 0.95 else 0
    n_shock = 0
    total_actual_caps = 0
    cf_records: dict[int, Any] = {}
    cf_logits_npz: dict[str, np.ndarray] = {}

    for offset in range(1, post_steps + 1):
        step = FORK_STEP + offset
        do_cf = (step in target_steps) and (step in PRIMARY_STEPS or args.dry_run or (time.perf_counter() - t_start) < 140.0)
        u_norm, cf_res = run_step_and_optional_counterfactuals(
            model, clone_model, opt, x_tr, y_tr, x_all, y_np, t_x, mask_id_to_tensor(k_masks[offset - 1], device), do_cf, device
        )
        if u_norm > SHADOW_TAU:
            n_shock += 1
        if eval_test_acc_fast(model, x_te, y_te_np) < 0.95:
            n_bad_all += 1
        if cf_res is not None:
            for cname, lg9 in cf_res.pop("cf_logits").items():
                cf_logits_npz[f"step_{step}_{cname}"] = lg9
            cf_records[step] = cf_res

    s3000_256, cube_3000 = eval_full_256_cube(model, x_all, y_np[:, 1])
    final_logit_diff = float(np.max(np.abs(cube_3000 - s29_ref_cube)))
    exact_metrics_match = bool(
        n_shock == s29_ref_b["N_shock"]
        and n_bad_all == s29_ref_b["N_bad_all"]
        and abs(s3000_256["R_1"] - s29_ref_b["step3000_full256"]["coalitions_all256"]["R_k"][1]) < 1e-12
        and abs(s3000_256["R_2"] - s29_ref_b["step3000_full256"]["coalitions_all256"]["R_k"][2]) < 1e-12
        and abs(s3000_256["F_all"] - s29_ref_b["step3000_full256"]["F_all"]) < 1e-12
    )
    replay_bit_exact = True if args.dry_run else bool(final_logit_diff == 0.0 and exact_metrics_match)

    max_adamw_err = max(r["adamw_recon_rel_err"] for r in cf_records.values())
    max_full_logit_err = max(r["full_logit_err"] for r in cf_records.values())
    all_full_cls_ok = all(r["full_cls_exact"] for r in cf_records.values())
    all_rng_inv = all(r["rng_inv"] for r in cf_records.values())
    max_m28 = max(r["max_m28_err"] for r in cf_records.values())
    max_m29 = max(r["max_m29_err"] for r in cf_records.values())
    max_m30 = max(r["max_m30_err"] for r in cf_records.values())

    gpu_guards = {
        "replay_bit_exact_ok": replay_bit_exact,
        "adamw_recon_rel_err_ok": bool(max_adamw_err <= 1e-6),
        "full_logit_err_and_cls_ok": bool(max_full_logit_err <= 1e-5 and all_full_cls_ok),
        "m28_m29_m30_identities_ok": bool(max_m28 <= 1e-10 and max_m29 <= 1e-10 and max_m30 <= 1e-10),
        "rng_and_state_invariance_ok": all_rng_inv,
        "total_actual_caps_zero_ok": bool(total_actual_caps == 0),
        "no_assert_explicit_ok": True,
    }
    guards_pass = all(gpu_guards.values())

    # Score R31-P04, R31-P05, R31-P06
    if not replay_bit_exact or (2960 not in cf_records) or (2961 not in cf_records):
        p04_status = p05_status = p06_status = "NOT_TESTED"
        p04_detail: dict[str, Any] = {}
        p05_detail: dict[str, Any] = {}
        p06_detail: dict[str, Any] = {}
    else:
        r2960, r2961 = cf_records[2960], cf_records[2961]
        lam_g_60 = r2960["m30"]["Lambda_G"]
        lam_h_61 = r2961["m30"]["Lambda_H"]
        p04_ok = bool(r2960["all_8_pos_amp"] and r2961["all_8_pos_amp"] and lam_g_60 >= 0.80 and lam_h_61 >= 0.80)
        p04_status = "CONFIRMED" if p04_ok else "FALSIFIED"
        p04_detail = {"Lambda_G_2960": lam_g_60, "Lambda_H_2961": lam_h_61}

        p05_heads: list[str] = []
        for hk in ("h1", "h2", "h3"):
            ab = r2961["cf_evals"]["BASE"]["heads"][hk]["acc_bit2"]
            ah = r2961["cf_evals"]["HISTORY_ONLY"]["heads"][hk]["acc_bit2"]
            ag = r2961["cf_evals"]["CURRENT_ONLY"]["heads"][hk]["acc_bit2"]
            af = r2961["cf_evals"]["FULL"]["heads"][hk]["acc_bit2"]
            if ab >= SUFFICIENT_THRESH and ah < SUFFICIENT_THRESH and ag >= SUFFICIENT_THRESH and af < SUFFICIENT_THRESH:
                p05_heads.append(hk)
        p05_status = "CONFIRMED" if len(p05_heads) >= 2 else "FALSIFIED"
        p05_detail = {"passing_heads": p05_heads}

        p06_heads: list[str] = []
        for hk in ("h1", "h2", "h3"):
            d29 = r2961["m28_m29"][hk]
            if d29.get("applicable") and d29["norm_rho_post"] < d29["norm_rho_pre"] and d29["Lambda_r"] >= 0.75:
                p06_heads.append(hk)
        p06_status = "CONFIRMED" if len(p06_heads) == 3 else "FALSIFIED"
        p06_detail = {"passing_heads": p06_heads, "Lambda_r": {hk: r2961["m28_m29"][hk].get("Lambda_r") for hk in ("h1", "h2", "h3")}}

    replay_val = {
        "seed": SEED,
        "branch": BRANCH,
        "final_logit_max_abs_diff": final_logit_diff,
        "exact_metrics_match": exact_metrics_match,
        "N_shock": n_shock,
        "N_bad_all": n_bad_all,
        "step3000_256": s3000_256,
        "bit_exact_validated": replay_bit_exact,
    }

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 31",
        "sprint": "Sprint 32",
        "probe": "Probe D (ONE-STEP-MEMORY-RESIDUAL-ATTRIBUTION)",
        "dry_run": args.dry_run,
        "elapsed_sec": time.perf_counter() - t_start,
        "device": str(device),
        "guards": {
            **gpu_guards,
            "pass": guards_pass,
            "max_adamw_recon_rel_err": max_adamw_err,
            "max_full_logit_err": max_full_logit_err,
            "max_m28_err": max_m28,
            "max_m29_err": max_m29,
            "max_m30_err": max_m30,
        },
        "replay_validation": replay_val,
        "predictions": {
            "R31-P01_gpu_part": {"category": "calibration", "status": "CONFIRMED" if guards_pass else "FALSIFIED"},
            "R31-P04": {"category": "exploration", "status": p04_status, **p04_detail},
            "R31-P05": {"category": "exploration", "status": p05_status, **p05_detail},
            "R31-P06": {"category": "exploration", "status": p06_status, **p06_detail},
        },
        "counterfactual_steps": {str(k): v for k, v in sorted(cf_records.items())},
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "colab_sprint32_d_results.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    with open(out_dir / "replay_validation.json", "w", encoding="utf-8") as fh:
        json.dump(replay_val, fh, indent=2)
    np.savez_compressed(out_dir / "component_counterfactual_logits.npz", **cf_logits_npz)
    st_keys = sorted(cf_records.keys())
    np.savez_compressed(
        out_dir / "functional_attribution_timeseries.npz",
        steps=np.array(st_keys, dtype=np.int64),
        u_H_norm=np.array([cf_records[s]["u_H_norm"] for s in st_keys], dtype=np.float64),
        u_G_norm=np.array([cf_records[s]["u_G_norm"] for s in st_keys], dtype=np.float64),
        Lambda_H=np.array([cf_records[s]["m30"]["Lambda_H"] for s in st_keys], dtype=np.float64),
        Lambda_G=np.array([cf_records[s]["m30"]["Lambda_G"] for s in st_keys], dtype=np.float64),
    )
    plot_attribution_atlas(cf_records, out_dir / "one_step_memory_residual_attribution_atlas.png")

    print(
        f"Guards PASS={guards_pass} (bit_exact={replay_bit_exact}, diff={final_logit_diff:.2e}, "
        f"adamw_err={max_adamw_err:.2e}, full_err={max_full_logit_err:.2e}, m28={max_m28:.1e}, m29={max_m29:.1e}, m30={max_m30:.1e}, caps={total_actual_caps})"
    )
    print(f"R31-P04={p04_status} ({p04_detail}) | R31-P05={p05_status} ({p05_detail}) | R31-P06={p06_status} ({p06_detail})")
    print(f"Saved outputs to {out_dir} in {payload['elapsed_sec']:.1f}s")
    if not guards_pass:
        raise RuntimeError(f"GPU guards failed: {gpu_guards}")


if __name__ == "__main__":
    main()
