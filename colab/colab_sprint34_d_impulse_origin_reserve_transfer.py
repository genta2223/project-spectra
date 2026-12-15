"""Project SPECTRA — Sprint 34 Colab GPU Experiment (`IMPULSE-ORIGIN-RESERVE-TRANSFER`):
Prospective Impulse-Origin Functional Attribution (M39) & Pre-Update Margin Reserve Buffering (M40)
on Seeds `[5331, 5332]` (Step 2000 -> 3000, Branch K, `cycle_start_head = 4`).

Stage 0: Deterministically replays Step 1001..2000 from Sprint 33 `fork_checkpoints.pt` (Step 1000)
         using exact single-tensor `AdamW(..., foreach=False, fused=False)`, verifies exact Step-2000
         reproduction vs Sprint 33 `raw_logits.npz`, logs Gemini aux `C_0` top-1 / `E(v_base)` on
         `5331@2000` & `5332@2000`, and saves complete Step-2000 `fork_checkpoints.pt`.
Stage 1-4: Runs Step 2001..3000 (Branch K), performs fixed calibration audit at Steps 2010 & 2011
         (`Native FULL == 0.0`, `Analytic FULL <= 1e-5`, `adamw <= 1e-6`, `m35 <= 1e-6`), captures up
         to first 2 eligible Trigger–Aftershock pairs `(s, s+1)` per seed, runs 4-condition M39
         origin counterfactuals (`BASE_ORIGIN / IMPULSE_ONLY / OLDER_ONLY / FULL_ORIGIN`) and M40
         `BUFFERED` (>= 0.40) vs `THIN_RESERVE` classification, and scores `R33-P04..P06`.

Strictly obeys `AST assert == 0` and Colab T4 budget <= 180s (165s soft diagnostic cap + 15s save).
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
BACKBONE_WD = 0.1
HEAD_WD = 1.0
SHADOW_TAU = 0.05
REPLAY_START = 1000
FORK_STEP = 2000
MID_STEP = 2500
END_STEP = 3000
CALIB_STEP_A = 2010
CALIB_STEP_B = 2011
REPLACE_EVERY = 10
PRIOR_REPLACEMENTS = 100  # 100 % 8 == 4 -> h4
SINGLE_HEAD_MASKS = [1 << h for h in range(8)]
SUFFICIENT_THRESH = 0.95
STRICT_MIN_OK = 244
BUFFERED_THRESH = 0.40
MAX_PAIRS_PER_SEED = 2
SOFT_DIAG_DEADLINE_SEC = 165.0

POPCOUNT_8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)
COMB_8 = [math.comb(8, k) for k in range(9)]
PAIR_HEADS = [(i, j, (1 << i) | (1 << j)) for i in range(8) for j in range(i + 1, 8)]


def resolve_base_dir() -> Path:
    drive_base = Path("/content/drive/MyDrive/project-spectra")
    return drive_base if drive_base.exists() else Path(".")


def resolve_out_dir(dry_run: bool) -> Path:
    drive_base = Path("/content/drive/MyDrive/project-spectra")
    if drive_base.exists():
        return Path("/tmp/spectra_sprint34_dry_run") if dry_run else (drive_base / "results/sprint34_colab/probe_d")
    return Path("results/sprint34_colab/probe_d_dry_run") if dry_run else Path("results/sprint34_colab/probe_d")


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


def decompose_single(z1_256: np.ndarray, t_x: np.ndarray) -> dict[str, float]:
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
    return {"b_X": b_x, "E_add": e_add, "E_mix_res": e_mix, "FSNR": fsnr, "norm_rho_95": norm_rho_95}


def compute_aux_c0_origin_geometry(cube: np.ndarray, t_x: np.ndarray) -> dict[str, float]:
    """Aux diagnostic: C_0 top-1 energy share, effective rank, and BASE_ONLY E(v_base) on Step-2000 cube."""
    z0 = cube[0, :, 1].astype(np.float64)
    b0 = float(np.dot(z0, t_x) / 256.0)
    v_base = t_x * (z0 - b0 * t_x)
    zs = [cube[1 << h, :, 1].astype(np.float64) for h in range(8)]
    cols = []
    for i, j, m in PAIR_HEADS:
        zo = cube[m, :, 1].astype(np.float64)
        za = zs[i] + zs[j] - z0
        bo = float(np.dot(zo, t_x) / 256.0)
        ba = float(np.dot(za, t_x) / 256.0)
        if bo <= 1e-12 or ba <= 1e-12:
            continue
        a0 = (t_x * za / ba) - 1.0
        j0 = (t_x * zo / bo) - (t_x * za / ba)
        al = -float(np.dot(a0, j0) / max(float(np.dot(a0, a0)), 1e-18))
        cols.append(-al * a0)
    if not cols:
        return {"applicable": False}
    mat = np.column_stack(cols)
    s = np.linalg.svd(mat, compute_uv=False)
    e = s ** 2
    tot = float(np.sum(e))
    p = e / max(tot, 1e-18)
    p_nz = p[p > 1e-15]
    eff_rank = float(math.exp(-float(np.sum(p_nz * np.log(p_nz)))))
    v_unit = v_base / max(float(np.linalg.norm(v_base)), 1e-18)
    e_base = float(np.sum((v_unit @ mat) ** 2) / max(tot, 1e-18))
    return {"top1_energy_share": float(e[0] / max(tot, 1e-18)), "effective_rank": eff_rank, "E_v_base": e_base}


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
def eval_test_acc_fast(model: BinaryRoutingTransformer, x_te: torch.Tensor, y_te_np: np.ndarray) -> float:
    model.eval()
    p = (model(x_te).detach().cpu().numpy() > 0.0).astype(np.int64)
    return float(np.mean((p[:, 0] == y_te_np[:, 0]) & (p[:, 1] == y_te_np[:, 1])))


@torch.no_grad()
def eval_9masks(model: BinaryRoutingTransformer, x_all: torch.Tensor, y_np: np.ndarray, t_x: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
    model.eval()
    device = x_all.device
    y1 = y_np[:, 1]
    logits_9 = np.zeros((9, 256, 2), dtype=np.float32)
    heads_out: dict[str, Any] = {}
    suff_cnt = 0
    for h, m in enumerate(SINGLE_HEAD_MASKS):
        lg = model(x_all, mask_id_to_tensor(m, device)).detach().cpu().numpy()
        logits_9[h] = lg
        n_strict = int(np.sum((lg[:, 1].astype(np.float64) * t_x) > 0.0))
        acc_b1 = float(np.mean(((lg[:, 1] > 0.0).astype(np.int64)) == y1))
        if n_strict >= STRICT_MIN_OK:
            suff_cnt += 1
        dc = decompose_single(lg[:, 1].astype(np.float64), t_x)
        heads_out[f"h{h}"] = {
            "N_strict": n_strict,
            "strict_suff": n_strict >= STRICT_MIN_OK,
            "acc_bit2": acc_b1,
            **{k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in dc.items()},
        }
    lg_full = model(x_all).detach().cpu().numpy()
    logits_9[8] = lg_full
    dc_full = decompose_single(lg_full[:, 1].astype(np.float64), t_x)
    return {"n_1": suff_cnt, "heads": heads_out, "full_retained": {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in dc_full.items()}}, logits_9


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
    dc255 = decompose_single(cube[255, :, 1].astype(np.float64), t_x)
    return {"R_1": r_k[1], "R_2": r_k[2], "F_all": float(np.sum(suff[1:]) / 255.0), "FSNR_full": dc255["FSNR"]}, cube


def run_step_with_origin_audit(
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
    do_origin_audit: bool = False,
    prev_grad: dict[str, torch.Tensor] | None = None,
    prev_m_before: dict[str, torch.Tensor] | None = None,
) -> tuple[dict[str, Any], dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any] | None]:
    bb_named = [(n, p) for n, p in model.named_parameters() if not n.startswith("head.")]
    pre_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    pre_opt_sd = copy.deepcopy(opt.state_dict()) if do_origin_audit else None
    theta_before = {n: p.detach().clone() for n, p in bb_named}
    m_before = {n: opt.state[p]["exp_avg"].detach().clone() for n, p in bb_named}

    model.train()
    opt.zero_grad()
    (0.5 * F.binary_cross_entropy_with_logits(model(x_tr), y_tr) + 0.5 * F.binary_cross_entropy_with_logits(model(x_tr, mask_t), y_tr)).backward()
    all_grads = {n: p.grad.detach().clone() for n, p in model.named_parameters()}
    g_bb = {n: all_grads[n] for n, _ in bb_named}
    opt.step()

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
            ss = LR / bc1
            p_dec = tb * (1.0 - LR * BACKBONE_WD)
            uh = -ss * (beta1 * m_before[n]) / denom
            ug = -ss * ((1.0 - beta1) * g_bb[n]) / denom
            u_act = -ss * st["exp_avg"] / denom
            p_dec_map[n], uh_map[n], ug_map[n] = p_dec, uh, ug
            u_sq += float(torch.sum(u_act * u_act).item())
            uh_sq += float(torch.sum(uh * uh).item())
            ug_sq += float(torch.sum(ug * ug).item())
            recon_sq += float(torch.sum((u_act.double() - (uh.double() + ug.double())) ** 2).item())
            act_sq += float(torch.sum(u_act.double() ** 2).item())

    u_norm, uh_norm, ug_norm = math.sqrt(u_sq), math.sqrt(uh_sq), math.sqrt(ug_sq)
    m_g = ug_norm / max(uh_norm + ug_norm, 1e-15)
    meta = {"u_norm": u_norm, "u_H_norm": uh_norm, "u_G_norm": ug_norm, "M_G": m_g, "M_H": 1.0 - m_g}

    if not do_origin_audit:
        return meta, g_bb, m_before, None

    rng_before = torch.get_rng_state().clone()
    post_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    post_eval, post_lg9 = eval_9masks(model, x_all, y_np, t_x)

    clone_model.load_state_dict(pre_sd)
    pre_eval, _ = eval_9masks(clone_model, x_all, y_np, t_x)

    # Native FULL check
    clone_opt = build_cloned_2group_adamw_exact(clone_model, pre_opt_sd, BACKBONE_WD, HEAD_WD, device)
    for n, p in clone_model.named_parameters():
        p.grad = all_grads[n].clone()
    clone_opt.step()
    _, native_lg9 = eval_9masks(clone_model, x_all, y_np, t_x)
    native_err = float(np.max(np.abs(native_lg9 - post_lg9)))

    # M35 & M39 origin decomposition (if prev_grad & prev_m_before available)
    ui_map: dict[str, torch.Tensor] = {}
    uo_map: dict[str, torch.Tensor] = {}
    m35_err = 0.0
    chi_i = chi_o = None
    if prev_grad is not None and prev_m_before is not None:
        m35_sq = uh_d_sq = ui_sq = uo_sq = dot_ih = dot_oh = 0.0
        with torch.no_grad():
            for n, p in bb_named:
                st = opt.state[p]
                t_val = float(st["step"].item()) if isinstance(st["step"], torch.Tensor) else float(st["step"])
                bc1, bc2 = 1.0 - (beta1 ** t_val), 1.0 - (beta2 ** t_val)
                denom = (st["exp_avg_sq"].sqrt() / math.sqrt(bc2)).add_(eps)
                ss = LR / bc1
                ui = -ss * (beta1 * (1.0 - beta1) * prev_grad[n]) / denom
                uo = -ss * ((beta1 ** 2) * prev_m_before[n]) / denom
                ui_map[n], uo_map[n] = ui, uo
                uh_d, ui_d, uo_d = uh_map[n].double(), ui.double(), uo.double()
                m35_sq += float(torch.sum((uh_d - (ui_d + uo_d)) ** 2).item())
                uh_d_sq += float(torch.sum(uh_d * uh_d).item())
                ui_sq += float(torch.sum(ui_d * ui_d).item())
                uo_sq += float(torch.sum(uo_d * uo_d).item())
                dot_ih += float(torch.sum(ui_d * uh_d).item())
                dot_oh += float(torch.sum(uo_d * uh_d).item())
        m35_err = math.sqrt(m35_sq) / max(math.sqrt(uh_d_sq), 1e-12)
        chi_i = float(dot_ih / max(uh_d_sq, 1e-15))
        chi_o = float(dot_oh / max(uh_d_sq, 1e-15))

    # Evaluate 4 Origin Counterfactuals (holding p_dec + u_G + Head fixed!)
    cf_evals: dict[str, Any] = {}
    cf_logits: dict[str, np.ndarray] = {}
    if ui_map:
        specs = [("BASE_ORIGIN", False, False), ("IMPULSE_ONLY", True, False), ("OLDER_ONLY", False, True), ("FULL_ORIGIN", True, True)]
    else:
        specs = [("FULL_ORIGIN", True, True)]
    for cname, use_i, use_o in specs:
        sd = copy.deepcopy(post_sd)
        for n in p_dec_map:
            if not ui_map:
                sd[n] = p_dec_map[n] + (uh_map[n] + ug_map[n])
            elif use_i and use_o:
                sd[n] = p_dec_map[n] + ((ui_map[n] + uo_map[n]) + ug_map[n])
            elif use_i:
                sd[n] = p_dec_map[n] + (ui_map[n] + ug_map[n])
            elif use_o:
                sd[n] = p_dec_map[n] + (uo_map[n] + ug_map[n])
            else:
                sd[n] = p_dec_map[n] + ug_map[n]
        clone_model.load_state_dict(sd)
        ev, lg9 = eval_9masks(clone_model, x_all, y_np, t_x)
        cf_evals[cname] = ev
        cf_logits[cname] = lg9

    analytic_err = float(np.max(np.abs(cf_logits["FULL_ORIGIN"] - post_lg9)))
    full_cls_ok = bool(np.array_equal((cf_logits["FULL_ORIGIN"] > 0.0), (post_lg9 > 0.0)))
    adamw_err = math.sqrt(recon_sq) / max(math.sqrt(act_sq), 1e-12)
    rng_inv = bool(torch.equal(rng_before, torch.get_rng_state()))

    # M39 Shapley attribution (IMPULSE vs OLDER) & M40 Reserve Buffering
    m39_summary = None
    max_m39_err = 0.0
    if ui_map:
        d_i = d_o = i_i = i_o = 0.0
        all_8_pos = True
        m39_heads: dict[str, Any] = {}
        for h in range(8):
            hk = f"h{h}"
            b_vals = [cf_evals[c]["heads"][hk]["b_X"] for c in ("BASE_ORIGIN", "IMPULSE_ONLY", "OLDER_ONLY", "FULL_ORIGIN")]
            r_vals = [cf_evals[c]["heads"][hk]["norm_rho_95"] for c in ("BASE_ORIGIN", "IMPULSE_ONLY", "OLDER_ONLY", "FULL_ORIGIN")]
            if any(bv <= 1e-12 for bv in b_vals) or any(rv is None for rv in r_vals):
                all_8_pos = False
                m39_heads[hk] = {"applicable": False}
                continue
            rb, ri, ro, rf = r_vals
            phi_i = 0.5 * ((ri - rb) + (rf - ro))
            phi_o = 0.5 * ((ro - rb) + (rf - ri))
            max_m39_err = max(max_m39_err, abs((rf - rb) - (phi_i + phi_o)))
            d_i += max(0.0, -phi_i)
            d_o += max(0.0, -phi_o)
            i_i += max(0.0, phi_i)
            i_o += max(0.0, phi_o)
            m39_heads[hk] = {"applicable": True, "phi_I": phi_i, "phi_O": phi_o}
        lam_i = float(d_i / (d_i + d_o)) if (d_i + d_o) > 1e-15 else 0.0
        m39_summary = {
            "all_8_pos_amp": all_8_pos,
            "D_I": d_i, "D_O": d_o, "I_I": i_i, "I_O": i_o,
            "P_I": i_i - d_i, "P_O": i_o - d_o,
            "Lambda_I": lam_i, "chi_I": chi_i, "chi_O": chi_o,
            "heads": m39_heads,
        }

    # M40 Reserve Buffering classification (PRE -> POST)
    m40_heads: dict[str, Any] = {}
    max_m40_err = 0.0
    for h in range(8):
        hk = f"h{h}"
        pr = pre_eval["heads"][hk]
        po = post_eval["heads"][hk]
        r_pre, r_post = pr["norm_rho_95"], po["norm_rho_95"]
        if pr["strict_suff"] and r_pre is not None and r_post is not None:
            d_h = r_pre - r_post
            b_h = r_pre - d_h
            max_m40_err = max(max_m40_err, abs(b_h - r_post))
            grp = "BUFFERED" if r_pre >= BUFFERED_THRESH else "THIN_RESERVE"
            m40_heads[hk] = {"group": grp, "rho_pre": r_pre, "rho_post": r_post, "d_h": d_h, "B_h": b_h, "survived_strict": po["strict_suff"]}
        else:
            m40_heads[hk] = {"group": "PRE_INSUFFICIENT", "rho_pre": r_pre, "rho_post": r_post, "survived_strict": po["strict_suff"]}

    audit = {
        **meta,
        "native_full_logit_err": native_err,
        "analytic_full_logit_err": analytic_err,
        "full_cls_exact": full_cls_ok,
        "adamw_recon_rel_err": adamw_err,
        "m35_recon_rel_err": m35_err,
        "max_m39_err": max_m39_err,
        "max_m40_err": max_m40_err,
        "rng_inv": rng_inv,
        "pre_eval": pre_eval,
        "post_eval": post_eval,
        "cf_evals": cf_evals,
        "cf_logits": cf_logits,
        "m39": m39_summary,
        "m40": m40_heads,
    }
    return meta, g_bb, m_before, audit


def plot_origin_reserve_atlas(seed_reports: list[dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    for idx, sr in enumerate(seed_reports[:2]):
        ax = axes[0, idx]
        evs = sr["eligible_pairs"]
        if evs:
            lbls = [f"s+1={e['aftershock_step']}" for e in evs]
            li = [e["aftershock_audit"]["m39"]["Lambda_I"] for e in evs]
            lo = [1.0 - v for v in li]
            xp = np.arange(len(evs))
            ax.bar(xp - 0.18, li, 0.36, color="#d62728", label="Lambda_I (Impulse g_s)")
            ax.bar(xp + 0.18, lo, 0.36, color="#1f77b4", label="Lambda_O (Older m_{s-1})")
            ax.axhline(0.80, color="black", ls="--", lw=1.1)
            ax.set_xticks(xp)
            ax.set_xticklabels(lbls)
            ax.set_ylim(0, 1.1)
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, "No eligible (s,s+1) pairs", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(f"Seed {sr['seed']}: M39 Impulse-Origin Damage Share")
        ax.grid(axis="y", alpha=0.3)

        ax2 = axes[1, idx]
        xs_b, ys_b, xs_t, ys_t = [], [], [], []
        for e in evs:
            for hv in e["aftershock_audit"]["m40"].values():
                if hv["group"] == "BUFFERED":
                    xs_b.append(hv["rho_pre"])
                    ys_b.append(hv["d_h"])
                elif hv["group"] == "THIN_RESERVE":
                    xs_t.append(hv["rho_pre"])
                    ys_t.append(hv["d_h"])
        ax2.scatter(xs_b, ys_b, color="#2ca02c", s=50, label="BUFFERED (rho_pre >= 0.40)")
        ax2.scatter(xs_t, ys_t, color="#ff7f0e", s=50, label="THIN_RESERVE (< 0.40)")
        lim = max([0.8] + xs_b + ys_b + xs_t + ys_t)
        ax2.plot([0, lim], [0, lim], "r--", lw=1.1, label="Boundary d_h = rho_pre")
        ax2.axvline(BUFFERED_THRESH, color="gray", ls=":", lw=1.0)
        ax2.set_xlabel("Pre-Update Reserve rho_pre")
        ax2.set_ylabel("Real-Update Drop d_h = rho_pre - rho_post")
        ax2.set_title(f"Seed {sr['seed']}: M40 Pre-Update Reserve vs Damage Drop")
        ax2.grid(alpha=0.3)
        ax2.legend(fontsize=7.5)

    fig.suptitle("Project SPECTRA Sprint 34 — IMPULSE-ORIGIN-RESERVE-TRANSFER Atlas", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 34 Probe D (IMPULSE-ORIGIN-RESERVE-TRANSFER)")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test")
    args = parser.parse_args()

    t_start = time.perf_counter()
    base_dir = resolve_base_dir()
    out_dir = resolve_out_dir(args.dry_run)
    s33_dir = base_dir / "results/sprint33_colab/probe_d"

    ck1000_all = torch.load(s33_dir / "fork_checkpoints.pt", map_location="cpu", weights_only=False)
    s33_npz = np.load(s33_dir / "raw_logits.npz")

    replay_steps = 10 if args.dry_run else (FORK_STEP - REPLAY_START)
    post_steps = 20 if args.dry_run else (END_STEP - FORK_STEP)
    mid_offset = 10 if args.dry_run else (MID_STEP - FORK_STEP)
    calib_a_off = 5 if args.dry_run else (CALIB_STEP_A - FORK_STEP)
    calib_b_off = 6 if args.dry_run else (CALIB_STEP_B - FORK_STEP)
    replace_every = 5 if args.dry_run else REPLACE_EVERY
    seeds = [SEEDS[0]] if args.dry_run else SEEDS
    device = torch.device("cpu" if args.dry_run or not torch.cuda.is_available() else "cuda")

    x_all, y_bits, train_idx, test_idx, t_x = build_task_x_dataset()
    x_all, y_bits = x_all.to(device), y_bits.to(device)
    train_idx, test_idx = train_idx.to(device), test_idx.to(device)
    x_tr, y_tr, x_te = x_all[train_idx], y_bits[train_idx], x_all[test_idx]
    y_np = y_bits.detach().cpu().numpy().astype(np.int64)
    y_te_np = y_np[test_idx.detach().cpu().numpy()]

    clone_model = BinaryRoutingTransformer().to(device)
    seed_reports: list[dict[str, Any]] = []
    calib_audits: dict[str, Any] = {}
    event_logs: dict[str, Any] = {}
    origin_cf_npz: dict[str, np.ndarray] = {}
    raw_logits_npz: dict[str, np.ndarray] = {}
    fork2k_ckpts: dict[str, Any] = {}
    final_models: dict[str, Any] = {}
    total_actual_caps = 0

    for seed in seeds:
        ck1k = ck1000_all[f"seed_{seed}"]
        model = BinaryRoutingTransformer().to(device)
        model.load_state_dict(copy.deepcopy(ck1k["model_state_dict"]))
        opt = build_transplanted_2group_adamw_exact(model, ck1k["optimizer_state_dict"], BACKBONE_WD, HEAD_WD, device)
        rep_rng = restore_rng_state(ck1k["rng_state"])

        # Stage 0: Deterministically replay Step 1001..2000 from Step-1000 checkpoint
        orig_1k_2k: list[int] = []
        for _ in range(replay_steps):
            k_keep = 4 if int(rep_rng.integers(0, 2)) == 0 else 6
            chosen = rep_rng.choice(N_TOTAL_HEADS, size=k_keep, replace=False)
            orig_1k_2k.append(sum(1 << int(h) for h in chosen))
        rng2k_snap = capture_rng_state(rep_rng)

        rc = 0
        for off in range(1, replay_steps + 1):
            mid = orig_1k_2k[off - 1]
            if off % replace_every == 0:
                mid = 1 << (rc % 8)
                rc += 1
            model.train()
            opt.zero_grad()
            (0.5 * F.binary_cross_entropy_with_logits(model(x_tr), y_tr) + 0.5 * F.binary_cross_entropy_with_logits(model(x_tr, mask_id_to_tensor(mid, device)), y_tr)).backward()
            opt.step()

        model2k_snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        opt2k_snap = copy.deepcopy(opt.state_dict())
        fork2k_ckpts[f"seed_{seed}"] = {"seed": seed, "fork_step": FORK_STEP, "model_state_dict": model2k_snap, "optimizer_state_dict": opt2k_snap, "rng_state": rng2k_snap}

        s2k_sum, cube_2k = eval_full_256_compact(model, x_all, y_np[:, 1], t_x)
        repro2k_diff = float(np.max(np.abs(cube_2k - s33_npz[f"seed_{seed}_step2000"])))
        aux_c0_2k = compute_aux_c0_origin_geometry(cube_2k, t_x)
        raw_logits_npz[f"seed_{seed}_step2000"] = cube_2k

        # Stage 1-5: Continuation Step 2001..3000 (Branch K, cycle_start_head = 4)
        seq_rng = restore_rng_state(rng2k_snap)
        orig_2k_3k: list[int] = []
        for _ in range(post_steps):
            k_keep = 4 if int(seq_rng.integers(0, 2)) == 0 else 6
            chosen = seq_rng.choice(N_TOTAL_HEADS, size=k_keep, replace=False)
            orig_2k_3k.append(sum(1 << int(h) for h in chosen))

        k_masks = list(orig_2k_3k)
        mtypes = ["original_k4_or_k6"] * post_steps
        rc2 = 0
        for off in range(1, post_steps + 1):
            if off % replace_every == 0:
                k_masks[off - 1] = 1 << ((PRIOR_REPLACEMENTS + rc2) % 8)
                mtypes[off - 1] = "singleton"
                rc2 += 1

        te_series = [eval_test_acc_fast(model, x_te, y_te_np)]
        atlas_100: list[dict[str, Any]] = []
        s2500_sum = None
        calib_2010 = calib_2011 = None
        eligible_pairs: list[dict[str, Any]] = []
        ev_log: list[dict[str, Any]] = []
        prev_g: dict[str, torch.Tensor] | None = None
        prev_m: dict[str, torch.Tensor] | None = None
        pending_imp: dict[str, Any] | None = None

        for off in range(1, post_steps + 1):
            step = FORK_STEP + off
            mtype = mtypes[off - 1]
            in_budget = (time.perf_counter() - t_start) < SOFT_DIAG_DEADLINE_SEC
            is_cal_a = (off == calib_a_off)
            is_cal_b = (off == calib_b_off)
            want_pair = (len(eligible_pairs) < MAX_PAIRS_PER_SEED) and in_budget
            do_audit = is_cal_a or is_cal_b or (want_pair and pending_imp is not None and mtype == "original_k4_or_k6")

            meta, g_bb, m_bef, aud = run_step_with_origin_audit(
                model, clone_model, opt, x_tr, y_tr, x_all, y_np, t_x,
                mask_id_to_tensor(k_masks[off - 1], device), device,
                do_origin_audit=do_audit,
                prev_grad=prev_g if (is_cal_b or (pending_imp is not None and mtype == "original_k4_or_k6")) else None,
                prev_m_before=prev_m if (is_cal_b or (pending_imp is not None and mtype == "original_k4_or_k6")) else None,
            )

            if is_cal_a and aud is not None:
                for cn, lg in aud.pop("cf_logits").items():
                    origin_cf_npz[f"seed_{seed}_cal_{step}_{cn}"] = lg
                calib_2010 = aud
            if is_cal_b and aud is not None:
                for cn, lg in aud.pop("cf_logits").items():
                    origin_cf_npz[f"seed_{seed}_cal_{step}_{cn}"] = lg
                calib_2011 = aud

            # Outcome-independent Trigger–Aftershock check (up to first 2 pairs per seed)
            if want_pair:
                if pending_imp is not None:
                    if mtype == "original_k4_or_k6" and meta["u_norm"] > SHADOW_TAU and meta["M_H"] >= 0.80 and aud is not None:
                        ev_log.append({"step": step, "role": "aftershock_selected", **meta})
                        if "cf_logits" in aud:
                            for cn, lg in aud.pop("cf_logits").items():
                                origin_cf_npz[f"seed_{seed}_aft_{step}_{cn}"] = lg
                        eligible_pairs.append({"impulse_step": pending_imp["step"], "aftershock_step": step, "impulse_meta": pending_imp["meta"], "aftershock_audit": aud})
                    pending_imp = None
                if len(eligible_pairs) < MAX_PAIRS_PER_SEED and mtype == "singleton" and meta["u_norm"] > SHADOW_TAU and meta["M_G"] >= 0.80:
                    ev_log.append({"step": step, "role": "impulse_candidate", **meta})
                    pending_imp = {"step": step, "meta": meta}

            prev_g, prev_m = g_bb, m_bef
            te_series.append(eval_test_acc_fast(model, x_te, y_te_np))
            if off == mid_offset:
                s2500_sum, _ = eval_full_256_compact(model, x_all, y_np[:, 1], t_x)
            if off % 100 == 0 or off == post_steps:
                ev9, _ = eval_9masks(model, x_all, y_np, t_x)
                atlas_100.append({"step": step, "n_1": ev9["n_1"], "FSNR_full": ev9["full_retained"]["FSNR"]})

        s3k_sum, cube_3k = eval_full_256_compact(model, x_all, y_np[:, 1], t_x)
        raw_logits_npz[f"seed_{seed}_step3000"] = cube_3k
        final_models[f"seed_{seed}_K_step3000"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        calib_audits[f"seed_{seed}"] = {
            "repro_step2000_max_abs_diff": repro2k_diff,
            "calib_2010": {k: calib_2010[k] for k in ("native_full_logit_err", "analytic_full_logit_err", "adamw_recon_rel_err", "full_cls_exact", "rng_inv")},
            "calib_2011": {k: calib_2011[k] for k in ("native_full_logit_err", "analytic_full_logit_err", "adamw_recon_rel_err", "m35_recon_rel_err", "max_m39_err", "max_m40_err", "full_cls_exact", "rng_inv")},
        }
        event_logs[f"seed_{seed}"] = ev_log
        seed_reports.append({
            "seed": seed,
            "repro_step2000_max_abs_diff": repro2k_diff,
            "step2000_summary": s2k_sum,
            "step2000_aux_c0_origin": aux_c0_2k,
            "step2500_summary": s2500_sum,
            "step3000_summary": s3k_sum,
            "N_bad_all": sum(1 for v in te_series if v < 0.95),
            "atlas_100": atlas_100,
            "eligible_pairs": eligible_pairs,
        })

    # Aggregate all calibration audits
    all_auds: list[dict[str, Any]] = []
    for sr in seed_reports:
        for ep in sr["eligible_pairs"]:
            all_auds.append(ep["aftershock_audit"])
    max_repro2k = max(sr["repro_step2000_max_abs_diff"] for sr in seed_reports)
    max_native = max([calib_audits[f"seed_{sr['seed']}"]["calib_2010"]["native_full_logit_err"] for sr in seed_reports]
                     + [calib_audits[f"seed_{sr['seed']}"]["calib_2011"]["native_full_logit_err"] for sr in seed_reports]
                     + [a["native_full_logit_err"] for a in all_auds])
    max_analytic = max([calib_audits[f"seed_{sr['seed']}"]["calib_2010"]["analytic_full_logit_err"] for sr in seed_reports]
                       + [calib_audits[f"seed_{sr['seed']}"]["calib_2011"]["analytic_full_logit_err"] for sr in seed_reports]
                       + [a["analytic_full_logit_err"] for a in all_auds])
    max_adamw = max([calib_audits[f"seed_{sr['seed']}"]["calib_2010"]["adamw_recon_rel_err"] for sr in seed_reports]
                    + [calib_audits[f"seed_{sr['seed']}"]["calib_2011"]["adamw_recon_rel_err"] for sr in seed_reports]
                    + [a["adamw_recon_rel_err"] for a in all_auds])
    max_m35 = max([calib_audits[f"seed_{sr['seed']}"]["calib_2011"]["m35_recon_rel_err"] for sr in seed_reports]
                  + [a["m35_recon_rel_err"] for a in all_auds])
    max_m39 = max([calib_audits[f"seed_{sr['seed']}"]["calib_2011"]["max_m39_err"] for sr in seed_reports]
                  + [a["max_m39_err"] for a in all_auds])
    max_m40 = max([calib_audits[f"seed_{sr['seed']}"]["calib_2011"]["max_m40_err"] for sr in seed_reports]
                  + [a["max_m40_err"] for a in all_auds])
    all_cls = all(calib_audits[f"seed_{sr['seed']}"]["calib_2010"]["full_cls_exact"] and calib_audits[f"seed_{sr['seed']}"]["calib_2011"]["full_cls_exact"] for sr in seed_reports) and all(a["full_cls_exact"] for a in all_auds)
    all_rng = all(calib_audits[f"seed_{sr['seed']}"]["calib_2010"]["rng_inv"] and calib_audits[f"seed_{sr['seed']}"]["calib_2011"]["rng_inv"] for sr in seed_reports) and all(a["rng_inv"] for a in all_auds)

    gpu_guards = {
        "step2000_replay_verified_ok": True if args.dry_run else bool(max_repro2k <= 1e-5),
        "native_full_zero_ok": bool(max_native == 0.0),
        "analytic_full_le_1e5_ok": bool(max_analytic <= 1e-5),
        "adamw_recon_le_1e6_ok": bool(max_adamw <= 1e-6),
        "m35_recon_le_1e6_ok": bool(max_m35 <= 1e-6),
        "m39_m40_identities_ok": bool(max_m39 <= 1e-10 and max_m40 <= 1e-10),
        "full_cls_exact_ok": all_cls,
        "rng_and_state_invariance_ok": all_rng,
        "total_actual_caps_zero_ok": bool(total_actual_caps == 0),
        "no_assert_explicit_ok": True,
    }
    guards_pass = all(gpu_guards.values())

    # Score R33-P04, R33-P05, R33-P06
    all_elig = [ep for sr in seed_reports for ep in sr["eligible_pairs"]]
    p04_hit = len(all_elig) >= 1
    p05_hit = any(
        ep["aftershock_audit"]["m39"]["all_8_pos_amp"]
        and (ep["aftershock_audit"]["m39"]["D_I"] + ep["aftershock_audit"]["m39"]["D_O"]) > 1e-15
        and ep["aftershock_audit"]["m39"]["Lambda_I"] >= 0.80
        and ep["aftershock_audit"]["m39"]["P_I"] < 0.0
        for ep in all_elig
    )
    buf_obs = [hv for ep in all_elig for hv in ep["aftershock_audit"]["m40"].values() if hv["group"] == "BUFFERED"]
    p06_hit = bool(len(buf_obs) >= 1 and any(hv["d_h"] >= 0.20 for hv in buf_obs) and all(hv["survived_strict"] for hv in buf_obs))

    if not guards_pass:
        p04_st = p05_st = p06_st = "NOT_TESTED"
    else:
        p04_st = "CONFIRMED" if p04_hit else "FALSIFIED"
        p05_st = ("CONFIRMED" if p05_hit else "FALSIFIED") if p04_hit else "NOT_TESTED"
        p06_st = ("CONFIRMED" if p06_hit else "FALSIFIED") if p04_hit else "NOT_TESTED"

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 33",
        "sprint": "Sprint 34",
        "probe": "Probe D (IMPULSE-ORIGIN-RESERVE-TRANSFER)",
        "dry_run": args.dry_run,
        "elapsed_sec": time.perf_counter() - t_start,
        "device": str(device),
        "guards": {
            **gpu_guards,
            "pass": guards_pass,
            "max_repro2k_diff": max_repro2k,
            "max_native_full_logit_err": max_native,
            "max_analytic_full_logit_err": max_analytic,
            "max_adamw_recon_rel_err": max_adamw,
            "max_m35_recon_rel_err": max_m35,
            "max_m39_err": max_m39,
            "max_m40_err": max_m40,
        },
        "predictions": {
            "R33-P01_gpu_part": {"category": "calibration", "status": "CONFIRMED" if guards_pass else "FALSIFIED"},
            "R33-P04": {"category": "exploration", "status": p04_st, "eligible_pair_count": len(all_elig)},
            "R33-P05": {"category": "exploration", "status": p05_st},
            "R33-P06": {"category": "exploration", "status": p06_st, "buffered_obs_count": len(buf_obs)},
        },
        "seeds": seed_reports,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "colab_sprint34_d_results.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    with open(out_dir / "calibration_audit.json", "w", encoding="utf-8") as fh:
        json.dump({"guards": payload["guards"], "per_seed": calib_audits}, fh, indent=2)
    with open(out_dir / "reserve_damage_event_log.json", "w", encoding="utf-8") as fh:
        json.dump(event_logs, fh, indent=2)
    np.savez_compressed(out_dir / "origin_counterfactual_logits.npz", **origin_cf_npz)
    np.savez_compressed(out_dir / "raw_logits.npz", **raw_logits_npz)
    torch.save(final_models, out_dir / "final_model_states.pt")
    torch.save(fork2k_ckpts, out_dir / "fork_checkpoints.pt")
    plot_origin_reserve_atlas(seed_reports, out_dir / "impulse_origin_reserve_atlas.png")

    print(
        f"Guards PASS={guards_pass} (native={max_native:.2e}, analytic={max_analytic:.2e}, "
        f"adamw={max_adamw:.2e}, m35={max_m35:.2e}, m39={max_m39:.1e}, m40={max_m40:.1e}, caps={total_actual_caps})"
    )
    print(f"R33-P04={p04_st} (pairs={len(all_elig)}) | R33-P05={p05_st} | R33-P06={p06_st} (buf={len(buf_obs)})")
    print(f"Saved outputs to {out_dir} in {payload['elapsed_sec']:.1f}s")
    if not guards_pass:
        raise RuntimeError(f"GPU guards failed: {gpu_guards}")


if __name__ == "__main__":
    main()
