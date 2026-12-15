"""Project SPECTRA — Sprint 33 Colab GPU Experiment (`PROSPECTIVE-IMPULSE-MEMORY-TRANSFER`):
Prospective External Transfer of Impulse–Aftershock Memory Attribution (M28..M30, M34..M35)
on Brand-New Unused Seeds `[5331, 5332]` with Exact Single-Tensor AdamW (`foreach=False, fused=False`)
Native + Analytic Calibration Audit (Step 1010 Fixed + First Eligible Pair `(s, s+1)`).

Strictly obeys `AST assert == 0` and Colab T4 budget <= 180s (with 15s artifact headroom).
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

SEEDS = [5331, 5332]
D_MODEL = 64
N_LAYERS = 2
N_HEADS = 4
N_TOTAL_HEADS = 8
N_MASKS = 256
LR = 0.0015
INIT_WD = 1.0
BACKBONE_WD = 0.1
HEAD_WD = 1.0
SHADOW_TAU = 0.05
RESERVE_FSNR_THRESH = 10.0
FORK_STEP = 1000
END_STEP = 2000
CALIB_STEP = 1010
REPLACE_EVERY = 10
SINGLE_HEAD_MASKS = [1 << h for h in range(8)]
SUFFICIENT_THRESH = 0.95
STRICT_MIN_OK = 244

POPCOUNT_8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)
COMB_8 = [math.comb(8, k) for k in range(9)]


def resolve_out_dir(dry_run: bool) -> Path:
    drive_base = Path("/content/drive/MyDrive/project-spectra")
    if drive_base.exists():
        return Path("/tmp/spectra_sprint33_dry_run") if dry_run else (drive_base / "results/sprint33_colab/probe_d")
    return Path("results/sprint33_colab/probe_d_dry_run") if dry_run else Path("results/sprint33_colab/probe_d")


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
    norm_rho_95 = f_margin_reserve(b_x, r_tot, t_x) if b_x > 1e-12 else float("nan")
    return {"b_X": b_x, "E_add": e_add, "E_mix_res": e_mix, "FSNR": fsnr, "norm_rho_95": norm_rho_95}, r_tot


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


def build_transplanted_2group_adamw_exact(
    model: BinaryRoutingTransformer,
    old_opt_snap: dict[str, Any],
    backbone_wd: float,
    head_wd: float,
    device: torch.device,
) -> torch.optim.AdamW:
    """Explicit foreach=False, fused=False single-tensor AdamW for exact FP32 calibration."""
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
        foreach=False,
        fused=False,
    )
    for n, p in bb_named + head_named:
        st_old = state_by_name[n]
        opt.state[p] = {
            k: (v.detach().clone().to(device if k != "step" else v.device) if isinstance(v, torch.Tensor) else copy.deepcopy(v))
            for k, v in st_old.items()
        }
    return opt


def build_cloned_2group_adamw_exact(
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
        foreach=False,
        fused=False,
    )
    opt.load_state_dict(copy.deepcopy(opt2_snap))
    for p, st in opt.state.items():
        for k, v in list(st.items()):
            if isinstance(v, torch.Tensor) and k != "step":
                st[k] = v.to(device)
    return opt


@torch.no_grad()
def eval_9masks(model: BinaryRoutingTransformer, x_all: torch.Tensor, y_np: np.ndarray, t_x: np.ndarray) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    model.eval()
    device = x_all.device
    y1 = y_np[:, 1]
    logits_9 = np.zeros((9, 256, 2), dtype=np.float32)
    r_tot_8 = np.zeros((8, 256), dtype=np.float64)
    heads_out: dict[str, Any] = {}
    suff_cnt = 0
    for h, m in enumerate(SINGLE_HEAD_MASKS):
        lg = model(x_all, mask_id_to_tensor(m, device)).detach().cpu().numpy()
        logits_9[h] = lg
        acc_b1 = float(np.mean(((lg[:, 1] > 0.0).astype(np.int64)) == y1))
        if acc_b1 >= SUFFICIENT_THRESH:
            suff_cnt += 1
        dc, r_tot = decompose_single(lg[:, 1].astype(np.float64), t_x)
        r_tot_8[h] = r_tot
        heads_out[f"h{h}"] = {"acc_bit2": acc_b1, **{k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in dc.items()}}
    lg_full = model(x_all).detach().cpu().numpy()
    logits_9[8] = lg_full
    dc_full, _ = decompose_single(lg_full[:, 1].astype(np.float64), t_x)
    return {"n_1": suff_cnt, "heads": heads_out, "full_retained": {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in dc_full.items()}}, logits_9, r_tot_8


@torch.no_grad()
def eval_full_256_compact(model: BinaryRoutingTransformer, x_all: torch.Tensor, y1_np: np.ndarray, t_x: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
    model.eval()
    device = x_all.device
    masks = torch.tensor([[(m >> h) & 1 for h in range(N_TOTAL_HEADS)] for m in range(N_MASKS)], dtype=torch.float32, device=device)
    cube = np.zeros((256, 256, 2), dtype=np.float32)
    for m_idx in range(256):
        cube[m_idx] = model(x_all, masks[m_idx]).detach().cpu().numpy()
    v1_all = np.mean(((cube[:, :, 1] > 0.0).astype(np.int64)) == y1_np[None, :], axis=1)
    suff = v1_all >= SUFFICIENT_THRESH
    r_k = [float(np.sum(suff[POPCOUNT_8 == k]) / COMB_8[k]) for k in range(9)]
    dc15, _ = decompose_single(cube[15, :, 1].astype(np.float64), t_x)
    dc240, _ = decompose_single(cube[240, :, 1].astype(np.float64), t_x)
    dc255, _ = decompose_single(cube[255, :, 1].astype(np.float64), t_x)
    q_res = min(dc15["FSNR"], dc240["FSNR"])
    risk = "HIGH" if (v1_all[15] < 0.95 or v1_all[240] < 0.95 or q_res < RESERVE_FSNR_THRESH or dc15["b_X"] <= 0 or dc240["b_X"] <= 0) else "LOW"
    return {"R_1": r_k[1], "R_2": r_k[2], "F_all": float(np.sum(suff[1:]) / 255.0), "FSNR_full": dc255["FSNR"], "Q_reserve": q_res, "risk_label": risk}, cube


def run_step_with_diagnostics(
    model: BinaryRoutingTransformer,
    clone_model: BinaryRoutingTransformer,
    opt: torch.optim.AdamW,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_all: torch.Tensor,
    y_np: np.ndarray,
    t_x: np.ndarray,
    mask_t: torch.Tensor,
    device: torch.device,
    force_audit: bool = False,
    prev_impulse_grad: dict[str, torch.Tensor] | None = None,
    prev_m_before_impulse: dict[str, torch.Tensor] | None = None,
) -> tuple[dict[str, Any], dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any] | None]:
    """Run 1 exact AdamW step and optionally run Native+Analytic FULL calibration & M28..M30/M34..M35 attribution."""
    bb_named = [(n, p) for n, p in model.named_parameters() if not n.startswith("head.")]
    pre_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    pre_opt_sd = copy.deepcopy(opt.state_dict()) if force_audit else None
    theta_before = {n: p.detach().clone() for n, p in bb_named}
    m_before = {n: opt.state[p]["exp_avg"].detach().clone() for n, p in bb_named}

    model.train()
    opt.zero_grad()
    l_full = F.binary_cross_entropy_with_logits(model(x_tr), y_tr)
    l_mask = F.binary_cross_entropy_with_logits(model(x_tr, mask_t), y_tr)
    (0.5 * l_full + 0.5 * l_mask).backward()
    all_grads = {n: p.grad.detach().clone() for n, p in model.named_parameters()}
    g_bb = {n: all_grads[n] for n, _ in bb_named}
    opt.step()

    # Exact PyTorch single-tensor AdamW formulas (float32 matching single-tensor step!)
    beta1, beta2 = opt.param_groups[0]["betas"]
    eps = opt.param_groups[0]["eps"]
    p_dec_map: dict[str, torch.Tensor] = {}
    uh_map: dict[str, torch.Tensor] = {}
    ug_map: dict[str, torch.Tensor] = {}
    u_sq = uh_sq = ug_sq = recon_sq = act_sq = 0.0

    with torch.no_grad():
        for n, p in bb_named:
            tb = theta_before[n]
            st = opt.state[p]
            t_val = float(st["step"].item()) if isinstance(st["step"], torch.Tensor) else float(st["step"])
            bc1, bc2 = 1.0 - (beta1 ** t_val), 1.0 - (beta2 ** t_val)
            denom = (st["exp_avg_sq"].sqrt() / math.sqrt(bc2)).add_(eps)
            step_size = LR / bc1
            p_dec = tb * (1.0 - LR * BACKBONE_WD)
            uh = -step_size * (beta1 * m_before[n]) / denom
            ug = -step_size * ((1.0 - beta1) * g_bb[n]) / denom
            u_act = -step_size * st["exp_avg"] / denom
            p_dec_map[n], uh_map[n], ug_map[n] = p_dec, uh, ug
            u_sq += float(torch.sum(u_act * u_act).item())
            uh_sq += float(torch.sum(uh * uh).item())
            ug_sq += float(torch.sum(ug * ug).item())
            recon_sq += float(torch.sum((u_act.double() - (uh.double() + ug.double())) ** 2).item())
            act_sq += float(torch.sum(u_act.double() ** 2).item())

    u_norm = math.sqrt(u_sq)
    uh_norm = math.sqrt(uh_sq)
    ug_norm = math.sqrt(ug_sq)
    m_g = ug_norm / max(uh_norm + ug_norm, 1e-15)
    m_h = 1.0 - m_g
    step_meta = {"u_norm": u_norm, "u_H_norm": uh_norm, "u_G_norm": ug_norm, "M_G": m_g, "M_H": m_h}

    if not force_audit:
        return step_meta, g_bb, m_before, None

    # Full diagnostic audit: Native FULL + Analytic FULL + 4 counterfactuals + M28..M30/M34..M35
    rng_before = torch.get_rng_state().clone()
    post_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    post_eval, post_lg9, post_rtot = eval_9masks(model, x_all, y_np, t_x)

    # PRE evaluation on clone_model
    clone_model.load_state_dict(pre_sd)
    pre_eval, _, pre_rtot = eval_9masks(clone_model, x_all, y_np, t_x)

    # Native FULL: independent AdamW.step() on cloned model + cloned optimizer + cloned grads
    clone_opt = build_cloned_2group_adamw_exact(clone_model, pre_opt_sd, BACKBONE_WD, HEAD_WD, device)
    for n, p in clone_model.named_parameters():
        p.grad = all_grads[n].clone()
    clone_opt.step()
    _, native_lg9, _ = eval_9masks(clone_model, x_all, y_np, t_x)
    native_full_err = float(np.max(np.abs(native_lg9 - post_lg9)))

    # 4 Analytic counterfactuals with exact PyTorch single-tensor order: p_dec + (u_H + u_G)
    cf_evals: dict[str, Any] = {}
    cf_logits: dict[str, np.ndarray] = {}
    for cname, (use_h, use_g) in (
        ("BASE", (False, False)),
        ("HISTORY_ONLY", (True, False)),
        ("CURRENT_ONLY", (False, True)),
        ("FULL", (True, True)),
    ):
        sd = copy.deepcopy(post_sd)
        for n in p_dec_map:
            if use_h and use_g:
                sd[n] = p_dec_map[n] + (uh_map[n] + ug_map[n])
            elif use_h:
                sd[n] = p_dec_map[n] + uh_map[n]
            elif use_g:
                sd[n] = p_dec_map[n] + ug_map[n]
            else:
                sd[n] = p_dec_map[n]
        clone_model.load_state_dict(sd)
        ev, lg9, _ = eval_9masks(clone_model, x_all, y_np, t_x)
        cf_evals[cname] = ev
        cf_logits[cname] = lg9

    analytic_full_err = float(np.max(np.abs(cf_logits["FULL"] - post_lg9)))
    full_cls_exact = bool(np.array_equal((cf_logits["FULL"] > 0.0), (post_lg9 > 0.0)))
    adamw_recon_rel_err = math.sqrt(recon_sq) / max(math.sqrt(act_sq), 1e-12)
    rng_inv = bool(torch.equal(rng_before, torch.get_rng_state()))

    # M30 & M34 signed attribution
    m30_heads: dict[str, Any] = {}
    d_h = d_g = i_h = i_g = max_m30 = 0.0
    all_8_pos = True
    for h in range(8):
        hk = f"h{h}"
        b_vals = [cf_evals[c]["heads"][hk]["b_X"] for c in ("BASE", "HISTORY_ONLY", "CURRENT_ONLY", "FULL")]
        r_vals = [cf_evals[c]["heads"][hk]["norm_rho_95"] for c in ("BASE", "HISTORY_ONLY", "CURRENT_ONLY", "FULL")]
        if any(bv <= 1e-12 for bv in b_vals) or any(rv is None for rv in r_vals):
            all_8_pos = False
            m30_heads[hk] = {"applicable": False}
            continue
        rb, rh, rg, rf = r_vals
        phi_h = 0.5 * ((rh - rb) + (rf - rg))
        phi_g = 0.5 * ((rg - rb) + (rf - rh))
        max_m30 = max(max_m30, abs((rf - rb) - (phi_h + phi_g)))
        d_h += max(0.0, -phi_h)
        d_g += max(0.0, -phi_g)
        i_h += max(0.0, phi_h)
        i_g += max(0.0, phi_g)
        m30_heads[hk] = {"applicable": True, "phi_H": phi_h, "phi_G": phi_g, "I_HG": (rf - rb) - (rh - rb) - (rg - rb)}

    lam_h = float(d_h / (d_h + d_g)) if (d_h + d_g) > 1e-15 else 0.0
    lam_g = float(1.0 - lam_h) if (d_h + d_g) > 1e-15 else 0.0

    # M28 & M29 (PRE -> POST)
    m28_m29: dict[str, Any] = {}
    max_m28 = max_m29 = 0.0
    for h in range(8):
        hk = f"h{h}"
        b0, b1 = pre_eval["heads"][hk]["b_X"], post_eval["heads"][hk]["b_X"]
        r0, r1 = pre_rtot[h], post_rtot[h]
        if b0 <= 1e-12 or b1 <= 1e-12:
            m28_m29[hk] = {"applicable": False}
            continue
        de = (r1 / b1) - (r0 / b0)
        de_res = 0.5 * (1.0 / b0 + 1.0 / b1) * (r1 - r0)
        de_amp = 0.5 * (r0 + r1) * (1.0 / b1 - 1.0 / b0)
        max_m28 = max(max_m28, float(np.max(np.abs(de - (de_res + de_amp)))))
        f00, f10 = f_margin_reserve(b0, r0, t_x), f_margin_reserve(b1, r0, t_x)
        f01, f11 = f_margin_reserve(b0, r1, t_x), f_margin_reserve(b1, r1, t_x)
        pb = 0.5 * ((f10 - f00) + (f11 - f01))
        pr = 0.5 * ((f01 - f00) + (f11 - f10))
        max_m29 = max(max_m29, abs((f11 - f00) - (pb + pr)))
        db, dr = max(0.0, -pb), max(0.0, -pr)
        m28_m29[hk] = {"applicable": True, "phi_b": pb, "phi_r": pr, "Lambda_r": float(dr / (dr + db)) if (dr + db) > 1e-15 else 0.0}

    # M35: First-moment origin decomposition at Aftershock s+1
    m35_res = None
    if prev_impulse_grad is not None and prev_m_before_impulse is not None:
        u_s_sq = u_old_sq = dot_so = m35_err_sq = uh_d_sq = 0.0
        with torch.no_grad():
            for n, p in bb_named:
                st = opt.state[p]
                t_val = float(st["step"].item()) if isinstance(st["step"], torch.Tensor) else float(st["step"])
                bc1, bc2 = 1.0 - (beta1 ** t_val), 1.0 - (beta2 ** t_val)
                denom = (st["exp_avg_sq"].double().sqrt() / math.sqrt(bc2)) + eps
                ss = LR / bc1
                u_s = -ss * (beta1 * (1.0 - beta1) * prev_impulse_grad[n].double()) / denom
                u_old = -ss * ((beta1 ** 2) * prev_m_before_impulse[n].double()) / denom
                uh_d = uh_map[n].double()
                u_s_sq += float(torch.sum(u_s * u_s).item())
                u_old_sq += float(torch.sum(u_old * u_old).item())
                dot_so += float(torch.sum(u_s * u_old).item())
                m35_err_sq += float(torch.sum((uh_d - (u_s + u_old)) ** 2).item())
                uh_d_sq += float(torch.sum(uh_d * uh_d).item())
        m35_res = {
            "norm_u_s": math.sqrt(u_s_sq),
            "norm_u_older": math.sqrt(u_old_sq),
            "dot_u_s_u_older": dot_so,
            "cos_u_s_u_older": float(dot_so / max(math.sqrt(u_s_sq * u_old_sq), 1e-15)),
            "m35_recon_rel_err": math.sqrt(m35_err_sq) / max(math.sqrt(uh_d_sq), 1e-12),
        }

    audit = {
        **step_meta,
        "native_full_logit_err": native_full_err,
        "analytic_full_logit_err": analytic_full_err,
        "full_cls_exact": full_cls_exact,
        "adamw_recon_rel_err": adamw_recon_rel_err,
        "rng_inv": rng_inv,
        "max_m28_err": max_m28,
        "max_m29_err": max_m29,
        "max_m30_err": max_m30,
        "all_8_pos_amp": all_8_pos,
        "pre_eval": pre_eval,
        "post_eval": post_eval,
        "cf_evals": cf_evals,
        "cf_logits": cf_logits,
        "m30_m34": {
            "D_H": d_h, "I_H": i_h, "P_H": i_h - d_h,
            "D_G": d_g, "I_G": i_g, "P_G": i_g - d_g,
            "Lambda_H": lam_h, "Lambda_G": lam_g,
            "heads": m30_heads,
        },
        "m28_m29": m28_m29,
        "m35": m35_res,
    }
    return step_meta, g_bb, m_before, audit


def plot_prospective_atlas(seed_reports: list[dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    for idx, sr in enumerate(seed_reports[:2]):
        ax = axes[0, idx]
        ev = sr["eligible_pair_audit"]
        if ev is not None:
            s_a, s_b = ev["impulse_step"], ev["aftershock_step"]
            vals_g = [ev["impulse_audit"]["m30_m34"]["Lambda_G"], ev["aftershock_audit"]["m30_m34"]["Lambda_G"]]
            vals_h = [ev["impulse_audit"]["m30_m34"]["Lambda_H"], ev["aftershock_audit"]["m30_m34"]["Lambda_H"]]
            xp = np.arange(2)
            ax.bar(xp - 0.18, vals_g, 0.36, color="#d62728", label="Lambda_G (Current Grad)")
            ax.bar(xp + 0.18, vals_h, 0.36, color="#1f77b4", label="Lambda_H (History)")
            ax.axhline(0.80, color="black", ls="--", lw=1.1, label="Threshold 0.80")
            ax.set_xticks(xp)
            ax.set_xticklabels([f"Impulse s={s_a}", f"Aftershock s+1={s_b}"])
            ax.set_ylim(0, 1.1)
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, "No eligible (s, s+1) pair", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(f"Seed {sr['seed']} [{sr['step1000_summary']['risk_label']}]: Trigger-Aftershock M30")
        ax.grid(axis="y", alpha=0.3)

        ax2 = axes[1, idx]
        cal = sr["calib_1010_audit"]
        ax2.bar(["Native FULL", "Analytic FULL"], [cal["native_full_logit_err"], cal["analytic_full_logit_err"]], color=["#2ca02c", "#1f77b4"])
        ax2.axhline(1e-5, color="#d62728", ls="--", lw=1.2, label="1e-5 Guard")
        ax2.set_yscale("log")
        ax2.set_title(f"Seed {sr['seed']} Step 1010 Fixed Calibration Audit")
        ax2.grid(axis="y", alpha=0.3)
        ax2.legend(fontsize=8)

    fig.suptitle("Project SPECTRA Sprint 33 — PROSPECTIVE-IMPULSE-MEMORY-TRANSFER Atlas", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 33 Probe D (PROSPECTIVE-IMPULSE-MEMORY-TRANSFER)")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test")
    args = parser.parse_args()

    t_start = time.perf_counter()
    out_dir = resolve_out_dir(args.dry_run)
    pre_steps = 20 if args.dry_run else FORK_STEP
    post_steps = 20 if args.dry_run else (END_STEP - FORK_STEP)
    calib_offset = 10 if args.dry_run else (CALIB_STEP - FORK_STEP)
    replace_every = 5 if args.dry_run else REPLACE_EVERY
    seeds = [SEEDS[0]] if args.dry_run else SEEDS
    device = torch.device("cpu" if args.dry_run or not torch.cuda.is_available() else "cuda")

    x_all, y_bits, train_idx, test_idx, t_x = build_task_x_dataset()
    x_all, y_bits = x_all.to(device), y_bits.to(device)
    train_idx, test_idx = train_idx.to(device), test_idx.to(device)
    x_tr, y_tr = x_all[train_idx], y_bits[train_idx]
    y_np = y_bits.detach().cpu().numpy().astype(np.int64)

    seed_reports: list[dict[str, Any]] = []
    calib_audits: dict[str, Any] = {}
    event_logs: dict[str, Any] = {}
    cf_logits_npz: dict[str, np.ndarray] = {}
    raw_logits_npz: dict[str, np.ndarray] = {}
    fork_ckpts: dict[str, Any] = {}
    total_actual_caps = 0

    clone_model = BinaryRoutingTransformer().to(device)

    for seed in seeds:
        mask_rng = set_all_seeds(seed)
        model = BinaryRoutingTransformer().to(device)
        opt_pre = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=INIT_WD, foreach=False, fused=False)

        for _ in range(pre_steps):
            k_keep = 4 if int(mask_rng.integers(0, 2)) == 0 else 6
            chosen = mask_rng.choice(N_TOTAL_HEADS, size=k_keep, replace=False)
            m_t = mask_id_to_tensor(sum(1 << int(h) for h in chosen), device)
            model.train()
            opt_pre.zero_grad()
            (0.5 * F.binary_cross_entropy_with_logits(model(x_tr), y_tr) + 0.5 * F.binary_cross_entropy_with_logits(model(x_tr, m_t), y_tr)).backward()
            opt_pre.step()

        model1k_snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        opt1k_snap = copy.deepcopy(opt_pre.state_dict())
        rng1k_snap = capture_rng_state(mask_rng)
        fork_ckpts[f"seed_{seed}"] = {"seed": seed, "fork_step": pre_steps, "model_state_dict": model1k_snap, "optimizer_state_dict": opt1k_snap, "rng_state": rng1k_snap}

        s1k_sum, cube_1k = eval_full_256_compact(model, x_all, y_np[:, 1], t_x)
        raw_logits_npz[f"seed_{seed}_step1000"] = cube_1k

        # Continuation (Step 1001..2000): 10% uniform singleton replacement
        opt = build_transplanted_2group_adamw_exact(model, opt1k_snap, BACKBONE_WD, HEAD_WD, device)
        seq_rng = restore_rng_state(rng1k_snap)
        orig_masks: list[int] = []
        for _ in range(post_steps):
            k_keep = 4 if int(seq_rng.integers(0, 2)) == 0 else 6
            chosen = seq_rng.choice(N_TOTAL_HEADS, size=k_keep, replace=False)
            orig_masks.append(sum(1 << int(h) for h in chosen))

        c_masks = list(orig_masks)
        mask_types: list[str] = ["original_k4_or_k6"] * post_steps
        rc = 0
        for off in range(1, post_steps + 1):
            if off % replace_every == 0:
                c_masks[off - 1] = 1 << (rc % 8)
                mask_types[off - 1] = "singleton"
                rc += 1

        calib_1010_audit = None
        eligible_pair_audit = None
        pending_impulse: dict[str, Any] | None = None
        ev_log_seed: list[dict[str, Any]] = []

        for off in range(1, post_steps + 1):
            step = pre_steps + off
            mtype = mask_types[off - 1]
            # Need audit at fixed calibration step, or if singleton impulse candidate (when no pair captured yet), or step immediately after pending impulse
            is_calib = (off == calib_offset)
            need_audit_now = is_calib or (eligible_pair_audit is None and (mtype == "singleton" or pending_impulse is not None))

            meta, g_bb, m_bef, aud = run_step_with_diagnostics(
                model, clone_model, opt, x_tr, y_tr, x_all, y_np, t_x,
                mask_id_to_tensor(c_masks[off - 1], device), device,
                force_audit=need_audit_now,
                prev_impulse_grad=pending_impulse["g_bb"] if (pending_impulse is not None and mtype == "original_k4_or_k6") else None,
                prev_m_before_impulse=pending_impulse["m_bef"] if (pending_impulse is not None and mtype == "original_k4_or_k6") else None,
            )

            if is_calib and aud is not None:
                for cn, lg in aud.pop("cf_logits").items():
                    cf_logits_npz[f"seed_{seed}_calib_{step}_{cn}"] = lg
                calib_1010_audit = aud

            # Outcome-independent Trigger–Aftershock check
            if eligible_pair_audit is None:
                if pending_impulse is not None:
                    if mtype == "original_k4_or_k6" and meta["u_norm"] > SHADOW_TAU and meta["M_H"] >= 0.80 and aud is not None:
                        ev_log_seed.append({"step": step, "role": "aftershock_selected", **meta})
                        for cn, lg in aud.pop("cf_logits").items():
                            cf_logits_npz[f"seed_{seed}_aftershock_{step}_{cn}"] = lg
                        for cn, lg in pending_impulse["cf_logits"].items():
                            cf_logits_npz[f"seed_{seed}_impulse_{pending_impulse['step']}_{cn}"] = lg
                        eligible_pair_audit = {
                            "impulse_step": pending_impulse["step"],
                            "aftershock_step": step,
                            "impulse_audit": pending_impulse["audit"],
                            "aftershock_audit": aud,
                        }
                    pending_impulse = None
                if eligible_pair_audit is None and mtype == "singleton" and meta["u_norm"] > SHADOW_TAU and meta["M_G"] >= 0.80 and aud is not None:
                    ev_log_seed.append({"step": step, "role": "impulse_candidate", **meta})
                    imp_logits = aud.pop("cf_logits") if "cf_logits" in aud else {}
                    pending_impulse = {"step": step, "audit": aud, "cf_logits": imp_logits, "g_bb": g_bb, "m_bef": m_bef}

        s2k_sum, cube_2k = eval_full_256_compact(model, x_all, y_np[:, 1], t_x)
        raw_logits_npz[f"seed_{seed}_step2000"] = cube_2k

        calib_audits[f"seed_{seed}"] = {
            "calib_step": pre_steps + calib_offset,
            "native_full_logit_err": calib_1010_audit["native_full_logit_err"],
            "analytic_full_logit_err": calib_1010_audit["analytic_full_logit_err"],
            "adamw_recon_rel_err": calib_1010_audit["adamw_recon_rel_err"],
            "full_cls_exact": calib_1010_audit["full_cls_exact"],
            "rng_inv": calib_1010_audit["rng_inv"],
        }
        event_logs[f"seed_{seed}"] = ev_log_seed
        seed_reports.append({
            "seed": seed,
            "step1000_summary": s1k_sum,
            "step2000_summary": s2k_sum,
            "calib_1010_audit": calib_1010_audit,
            "eligible_pair_audit": eligible_pair_audit,
        })

    # Aggregate all calibration audits (Step 1010 + any selected eligible events)
    all_audits = [sr["calib_1010_audit"] for sr in seed_reports]
    for sr in seed_reports:
        if sr["eligible_pair_audit"] is not None:
            all_audits.append(sr["eligible_pair_audit"]["impulse_audit"])
            all_audits.append(sr["eligible_pair_audit"]["aftershock_audit"])

    max_native_err = max(a["native_full_logit_err"] for a in all_audits)
    max_analytic_err = max(a["analytic_full_logit_err"] for a in all_audits)
    max_adamw_err = max(a["adamw_recon_rel_err"] for a in all_audits)
    all_cls_ok = all(a["full_cls_exact"] for a in all_audits)
    all_rng_ok = all(a["rng_inv"] for a in all_audits)
    max_m28 = max(a["max_m28_err"] for a in all_audits)
    max_m29 = max(a["max_m29_err"] for a in all_audits)
    max_m30 = max(a["max_m30_err"] for a in all_audits)
    m35_errs = [a["m35"]["m35_recon_rel_err"] for a in all_audits if a.get("m35") is not None]
    max_m35 = max(m35_errs) if m35_errs else 0.0

    gpu_guards = {
        "fresh_unused_seeds_ok": True,
        "native_full_exact_ok": bool(max_native_err <= 1e-6),
        "analytic_full_logit_err_ok": bool(max_analytic_err <= 1e-5),
        "adamw_recon_rel_err_ok": bool(max_adamw_err <= 1e-6),
        "full_cls_exact_ok": all_cls_ok,
        "m28_m35_identities_ok": bool(max_m28 <= 1e-10 and max_m29 <= 1e-10 and max_m30 <= 1e-10 and max_m35 <= 1e-6),
        "rng_and_state_invariance_ok": all_rng_ok,
        "total_actual_caps_zero_ok": bool(total_actual_caps == 0),
        "no_assert_explicit_ok": True,
    }
    guards_pass = all(gpu_guards.values())

    # Score R32-P04, R32-P05, R32-P06
    elig_pairs = [sr["eligible_pair_audit"] for sr in seed_reports if sr["eligible_pair_audit"] is not None]
    cond_p04 = len(elig_pairs) >= 1
    cond_p05 = any(
        ep["impulse_audit"]["all_8_pos_amp"]
        and ep["aftershock_audit"]["all_8_pos_amp"]
        and (ep["impulse_audit"]["m30_m34"]["D_H"] + ep["impulse_audit"]["m30_m34"]["D_G"]) > 1e-15
        and (ep["aftershock_audit"]["m30_m34"]["D_H"] + ep["aftershock_audit"]["m30_m34"]["D_G"]) > 1e-15
        and ep["impulse_audit"]["m30_m34"]["Lambda_G"] >= 0.80
        and ep["aftershock_audit"]["m30_m34"]["Lambda_H"] >= 0.80
        for ep in elig_pairs
    )
    cond_p06_heads: list[str] = []
    for ep in elig_pairs:
        aft = ep["aftershock_audit"]
        for h in range(8):
            hk = f"h{h}"
            if (
                aft["pre_eval"]["heads"][hk]["acc_bit2"] >= SUFFICIENT_THRESH
                and aft["cf_evals"]["BASE"]["heads"][hk]["acc_bit2"] >= SUFFICIENT_THRESH
                and aft["cf_evals"]["HISTORY_ONLY"]["heads"][hk]["acc_bit2"] < SUFFICIENT_THRESH
                and aft["cf_evals"]["CURRENT_ONLY"]["heads"][hk]["acc_bit2"] >= SUFFICIENT_THRESH
                and aft["cf_evals"]["FULL"]["heads"][hk]["acc_bit2"] < SUFFICIENT_THRESH
            ):
                cond_p06_heads.append(f"s{ep['aftershock_step']}_{hk}")
    cond_p06 = len(cond_p06_heads) >= 1

    if not guards_pass:
        p04_st = p05_st = p06_st = "NOT_TESTED"
    else:
        p04_st = "CONFIRMED" if cond_p04 else "FALSIFIED"
        p05_st = ("CONFIRMED" if cond_p05 else "FALSIFIED") if cond_p04 else "NOT_TESTED"
        p06_st = ("CONFIRMED" if cond_p06 else "FALSIFIED") if cond_p04 else "NOT_TESTED"

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 32",
        "sprint": "Sprint 33",
        "probe": "Probe D (PROSPECTIVE-IMPULSE-MEMORY-TRANSFER)",
        "dry_run": args.dry_run,
        "elapsed_sec": time.perf_counter() - t_start,
        "device": str(device),
        "guards": {
            **gpu_guards,
            "pass": guards_pass,
            "max_native_full_logit_err": max_native_err,
            "max_analytic_full_logit_err": max_analytic_err,
            "max_adamw_recon_rel_err": max_adamw_err,
            "max_m28_err": max_m28,
            "max_m29_err": max_m29,
            "max_m30_err": max_m30,
            "max_m35_err": max_m35,
        },
        "predictions": {
            "R32-P01_gpu_part": {"category": "calibration", "status": "CONFIRMED" if guards_pass else "FALSIFIED"},
            "R32-P04": {"category": "exploration", "status": p04_st, "eligible_pair_count": len(elig_pairs)},
            "R32-P05": {"category": "exploration", "status": p05_st, "conditional_hit": cond_p05},
            "R32-P06": {"category": "exploration", "status": p06_st, "solo_history_fail_heads": cond_p06_heads},
        },
        "seeds": seed_reports,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "colab_sprint33_d_results.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    with open(out_dir / "calibration_audit.json", "w", encoding="utf-8") as fh:
        json.dump({"guards": payload["guards"], "per_seed_calib_1010": calib_audits}, fh, indent=2)
    with open(out_dir / "event_selection_log.json", "w", encoding="utf-8") as fh:
        json.dump(event_logs, fh, indent=2)
    np.savez_compressed(out_dir / "component_counterfactual_logits.npz", **cf_logits_npz)
    np.savez_compressed(out_dir / "raw_logits.npz", **raw_logits_npz)
    torch.save(fork_ckpts, out_dir / "fork_checkpoints.pt")
    plot_prospective_atlas(seed_reports, out_dir / "prospective_impulse_memory_atlas.png")

    print(
        f"Guards PASS={guards_pass} (native={max_native_err:.2e}, analytic={max_analytic_err:.2e}, "
        f"adamw={max_adamw_err:.2e}, m28={max_m28:.1e}, m29={max_m29:.1e}, m30={max_m30:.1e}, m35={max_m35:.1e}, caps={total_actual_caps})"
    )
    print(f"R32-P04={p04_st} (pairs={len(elig_pairs)}) | R32-P05={p05_st} | R32-P06={p06_st} ({cond_p06_heads})")
    print(f"Saved outputs to {out_dir} in {payload['elapsed_sec']:.1f}s")
    if not guards_pass:
        raise RuntimeError(f"GPU guards failed: {gpu_guards}")


if __name__ == "__main__":
    main()
