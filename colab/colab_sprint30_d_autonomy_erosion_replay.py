"""Project SPECTRA — Sprint 30 Colab GPU Experiment (`AUTONOMY-EROSION-REPLAY`):
High-Density 10-Step Replay of Scale-Invariant Margin Erosion (`HALF_RESERVE_EROSION`)
and Late Collapse Precursors on Seeds `[5328, 5330]` x `[K_keep_coverage, W_withdraw_coverage]`
(Step 2000 -> 3000, 4,000 Total Updates, Zero New Interventions).

Stage 0: Restores exact Step-2000 model + 2-group AdamW + RNG state from Sprint 29
         `fork_checkpoints.pt`, replays all 4 trajectories without mutating RNG/model state
         during evaluation forwards, and strictly validates exact reproduction against Sprint 29
         (`max_abs_diff <= 1e-5`, exact `R_1, R_2, F_all, N_shock, N_bad_all`) -> `replay_validation.json`.
Stage 1: Logs 10-step singleton diagnostics (101 points: `all256/train192/test64`, `b_X, E_add, E_mix_res,
         FSNR, rho_95, rho_100, norm_rho_95, norm_rho_100`, median `M_1(t)`), 25-step pair quadrants
         (41 points), full 256-mask atlas (`2000, 2500, 3000`), and every-step `test64` (`1,001` points).
Stage 2: Evaluates `HALF_RESERVE_EROSION` lead times & false alarms across all 8 heads, scores
         `R29-P04..P06`, and saves `colab_sprint30_d_results.json`, `silent_erosion_collapse_atlas.png`,
         `dense_margin_timeseries.npz`, and `replay_validation.json`.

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
MID_STEP = 2500
END_STEP = 3000
SINGLE_EVAL_EVERY = 10
PAIR_EVAL_EVERY = 25
REPLACE_EVERY = 10
PRIOR_REPLACEMENTS = 100  # 100 % 8 == 4 -> h4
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
        return Path("/tmp/spectra_sprint30_dry_run") if dry_run else (drive_base / "results/sprint30_colab/probe_d")
    return Path("results/sprint30_colab/probe_d_dry_run") if dry_run else Path("results/sprint30_colab/probe_d")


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


def decompose_single_with_m19(z1_256: np.ndarray, t_x: np.ndarray) -> dict[str, float]:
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

    q95 = float(np.sort(-t_x * r_tot)[STRICT_MIN_OK - 1])
    q100 = float(np.max(-t_x * r_tot))
    rho_95 = b_x - q95
    rho_100 = b_x - q100
    if b_x > 1e-12:
        e_vec = r_tot / b_x
        norm_rho_95 = float(1.0 - np.sort(-t_x * e_vec)[STRICT_MIN_OK - 1])
        norm_rho_100 = float(1.0 - np.max(-t_x * e_vec))
        m19_err = max(abs(norm_rho_95 - rho_95 / b_x), abs(norm_rho_100 - rho_100 / b_x))
    else:
        norm_rho_95 = float("nan")
        norm_rho_100 = float("nan")
        m19_err = 0.0
    return {
        "b_X": b_x,
        "E_add": e_add,
        "E_mix_res": e_mix,
        "FSNR": fsnr,
        "rho_95": rho_95,
        "rho_100": rho_100,
        "norm_rho_95": norm_rho_95,
        "norm_rho_100": norm_rho_100,
        "m19_err": m19_err,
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


def run_single_unintervened_step(
    model: BinaryRoutingTransformer,
    opt: torch.optim.AdamW,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    mask_t: torch.Tensor,
) -> float:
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
    return math.sqrt(adapt_sq)


@torch.no_grad()
def eval_test_acc_fast(model: BinaryRoutingTransformer, x_te: torch.Tensor, y_te_np: np.ndarray) -> float:
    model.eval()
    p = (model(x_te).detach().cpu().numpy() > 0.0).astype(np.int64)
    return float(np.mean((p[:, 0] == y_te_np[:, 0]) & (p[:, 1] == y_te_np[:, 1])))


@torch.no_grad()
def eval_10step_singletons(
    model: BinaryRoutingTransformer,
    x_all: torch.Tensor,
    y_np: np.ndarray,
    train_idx_np: np.ndarray,
    test_idx_np: np.ndarray,
    t_x: np.ndarray,
) -> tuple[dict[str, Any], float]:
    model.eval()
    device = x_all.device
    y1 = y_np[:, 1]
    heads_out: dict[str, Any] = {}
    nrho_vals: list[float] = []
    suff_cnt = 0
    max_m19 = 0.0
    for h, m in enumerate(SINGLE_HEAD_MASKS):
        z1 = model(x_all, mask_id_to_tensor(m, device))[:, 1].detach().cpu().numpy().astype(np.float64)
        ok = ((z1 > 0.0).astype(np.int64) == y1)
        acc_all = float(np.mean(ok))
        if acc_all >= SUFFICIENT_THRESH:
            suff_cnt += 1
        dc = decompose_single_with_m19(z1, t_x)
        max_m19 = max(max_m19, dc["m19_err"])
        nrho_vals.append(dc["norm_rho_95"] if not math.isnan(dc["norm_rho_95"]) else -1e9)
        heads_out[f"h{h}"] = {
            "acc_all256": acc_all,
            "acc_train192": float(np.mean(ok[train_idx_np])),
            "acc_test64": float(np.mean(ok[test_idx_np])),
            **{k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in dc.items() if k != "m19_err"},
        }
    m1_med = float(np.median(nrho_vals))
    return {"R_1": float(suff_cnt / 8.0), "suff_single_count": suff_cnt, "M_1_median": m1_med, "heads": heads_out}, max_m19


@torch.no_grad()
def eval_25step_pairs(
    model: BinaryRoutingTransformer,
    x_all: torch.Tensor,
    y_np: np.ndarray,
) -> dict[str, Any]:
    model.eval()
    device = x_all.device
    y0, y1 = y_np[:, 0], y_np[:, 1]
    z0 = model(x_all, mask_id_to_tensor(0, device)).detach().cpu().numpy().astype(np.float64)
    zs = [model(x_all, mask_id_to_tensor(1 << h, device)).detach().cpu().numpy().astype(np.float64) for h in range(8)]

    cnt_orig = cnt_add_a = cnt_add_b = 0
    quad = {"BOTH_OK": 0, "ORIG_ONLY": 0, "ADD_ONLY": 0, "BOTH_FAIL": 0}
    for i, j, m in PAIR_HEADS:
        zo = model(x_all, mask_id_to_tensor(m, device)).detach().cpu().numpy().astype(np.float64)
        za = zs[i] + zs[j] - z0
        ok_o0 = ((zo[:, 0] > 0.0).astype(np.int64) == y0)
        ok_o1 = ((zo[:, 1] > 0.0).astype(np.int64) == y1)
        ok_a0 = ((za[:, 0] > 0.0).astype(np.int64) == y0)
        ok_a1 = ((za[:, 1] > 0.0).astype(np.int64) == y1)

        so = float(np.mean(ok_o1)) >= SUFFICIENT_THRESH
        sa_a = float(np.mean(ok_a1)) >= SUFFICIENT_THRESH
        sa_b = float(np.mean(ok_a0 & ok_a1)) >= SUFFICIENT_THRESH
        if so:
            cnt_orig += 1
        if sa_a:
            cnt_add_a += 1
        if sa_b:
            cnt_add_b += 1
        if so and sa_b:
            quad["BOTH_OK"] += 1
        elif so and not sa_b:
            quad["ORIG_ONLY"] += 1
        elif not so and sa_b:
            quad["ADD_ONLY"] += 1
        else:
            quad["BOTH_FAIL"] += 1

    return {
        "R_2_ORIG": float(cnt_orig / 28.0),
        "R_2_ADD_A": float(cnt_add_a / 28.0),
        "R_2_ADD_B": float(cnt_add_b / 28.0),
        "quadrants_sysB": quad,
    }


@torch.no_grad()
def eval_full_256_compact(model: BinaryRoutingTransformer, x_all: torch.Tensor, y_np: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
    model.eval()
    device = x_all.device
    masks = torch.tensor([[(m >> h) & 1 for h in range(N_TOTAL_HEADS)] for m in range(N_MASKS)], dtype=torch.float32, device=device)
    cube = np.zeros((256, 256, 2), dtype=np.float32)
    for m_idx in range(256):
        cube[m_idx] = model(x_all, masks[m_idx]).detach().cpu().numpy()
    p1 = (cube[:, :, 1] > 0.0).astype(np.int64)
    v1_all = np.mean(p1 == y_np[None, :, 1], axis=1)
    suff = v1_all >= SUFFICIENT_THRESH
    r_k = [float(np.sum(suff[POPCOUNT_8 == k]) / COMB_8[k]) for k in range(9)]
    w_m0 = fwht_axis0(cube[0].astype(np.float64))
    sq_m0 = np.sum(w_m0 ** 2, axis=1)
    cross_ratio_m0 = float(np.sum(sq_m0[CROSS_TOKEN_INPUT_MASK]) / max(float(np.sum(sq_m0[1:])), 1e-15))
    return {
        "F_all": float(np.sum(suff[1:]) / 255.0),
        "R_1": r_k[1],
        "R_2": r_k[2],
        "R_k": r_k,
        "k0_v1_all256": float(v1_all[0]),
        "k0_cross_token_ratio": cross_ratio_m0,
    }, cube


def summarize_half_reserve_erosion(dense_10: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute HALF_RESERVE_EROSION (norm_rho_95(t) <= 0.5 * norm_rho_95(2000) while acc >= 0.95) for all 8 heads."""
    init_heads = dense_10[0]["heads"]
    out: dict[str, Any] = {}
    false_alarms = 0
    for h in range(8):
        hk = f"h{h}"
        init_nr = init_heads[hk]["norm_rho_95"]
        t_erosion = None
        t_loss = None
        recovered_after_erosion = False
        for pt in dense_10[1:]:
            st = pt["step"]
            hd = pt["heads"][hk]
            acc = hd["acc_all256"]
            nr = hd["norm_rho_95"]
            if t_loss is None and acc < SUFFICIENT_THRESH:
                t_loss = st
            if t_erosion is None and init_nr is not None and init_nr > 0 and nr is not None and acc >= SUFFICIENT_THRESH and nr <= 0.5 * init_nr:
                t_erosion = st
            if t_erosion is not None and init_nr is not None and nr is not None and nr > 0.5 * init_nr and acc >= SUFFICIENT_THRESH:
                recovered_after_erosion = True

        final_hd = dense_10[-1]["heads"][hk]
        final_nr = final_hd["norm_rho_95"]
        final_eroded = final_hd["acc_all256"] < SUFFICIENT_THRESH
        if t_erosion is not None and t_loss is None:
            false_alarms += 1
        out[hk] = {
            "init_norm_rho_95": init_nr,
            "final_norm_rho_95": final_nr,
            "final_acc_all256": final_hd["acc_all256"],
            "final_below_95": final_eroded,
            "t_erosion": t_erosion,
            "t_loss": t_loss,
            "lead_steps": (t_loss - t_erosion) if (t_erosion is not None and t_loss is not None) else None,
            "early_warned_ge10": bool(t_erosion is not None and t_loss is not None and (t_loss - t_erosion) >= 10),
            "final_half_reserve_positive": bool(
                init_nr is not None and init_nr > 0 and final_nr is not None and 0.0 < final_nr <= 0.5 * init_nr
            ),
            "recovered_after_erosion": recovered_after_erosion,
        }
    return {"heads": out, "false_alarm_count_non_losing_heads": false_alarms}


def plot_erosion_atlas(seed_reports: list[dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    s5330 = next((sr for sr in seed_reports if sr["seed"] == 5330), seed_reports[0])
    s5328 = next((sr for sr in seed_reports if sr["seed"] == 5328), seed_reports[0])

    # (a) 5330 W 8-head norm_rho_95 trajectories (10-step)
    ax = axes[0, 0]
    d5330w = s5330["branches"]["W_withdraw_coverage"]["dense_10"]
    steps = [e["step"] for e in d5330w]
    for h in range(8):
        vals = [e["heads"][f"h{h}"]["norm_rho_95"] or 0.0 for e in d5330w]
        ax.plot(steps, vals, lw=1.6, label=f"h{h}")
    ax.axhline(0.0, color="black", ls=":", lw=1.0)
    ax.set_title(f"Seed {s5330['seed']} W: Silent Erosion of Singleton norm_rho_95 (10-step)")
    ax.set_xlabel("Step")
    ax.set_ylabel("norm_rho_95")
    ax.grid(alpha=0.3)
    ax.legend(ncol=4, fontsize=7.5)

    # (b) 5328 W 8-head norm_rho_95 trajectories (10-step)
    ax2 = axes[0, 1]
    d5328w = s5328["branches"]["W_withdraw_coverage"]["dense_10"]
    steps2 = [e["step"] for e in d5328w]
    for h in range(8):
        vals = [e["heads"][f"h{h}"]["norm_rho_95"] or 0.0 for e in d5328w]
        ax2.plot(steps2, vals, lw=1.6, label=f"h{h}")
    ax2.axhline(0.0, color="black", ls=":", lw=1.0)
    ax2.set_title(f"Seed {s5328['seed']} W: Hidden Reserve Erosion Under R_1=1.0 (10-step)")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("norm_rho_95")
    ax2.grid(alpha=0.3)
    ax2.legend(ncol=4, fontsize=7.5)

    # (c) 5330 K Step 2850..3000 zoom: M_1(t) median reserve vs R_1(t)
    ax3 = axes[1, 0]
    d5330k = s5330["branches"]["K_keep_coverage"]["dense_10"]
    st_k = [e["step"] for e in d5330k]
    m1_k = [e["M_1_median"] for e in d5330k]
    r1_k = [e["R_1"] for e in d5330k]
    ax3.plot(st_k, m1_k, "-o", color="#1f77b4", ms=3, lw=1.8, label="M_1(t) median norm_rho_95")
    ax3.axhline(0.5 * m1_k[0], color="#1f77b4", ls="--", lw=1.1, label="0.5 * M_1(2000)")
    ax3_r = ax3.twinx()
    ax3_r.plot(st_k, r1_k, "-s", color="#d62728", ms=3, lw=1.5, alpha=0.8, label="R_1(t)")
    ax3.set_title(f"Seed {s5330['seed']} K: Late Collapse Precursor M_1(t) vs R_1(t)")
    ax3.set_xlabel("Step")
    ax3.set_ylabel("M_1(t) median norm_rho_95", color="#1f77b4")
    ax3_r.set_ylabel("R_1(t)", color="#d62728")
    ax3.grid(alpha=0.3)
    ax3.legend(loc="lower left", fontsize=7.5)

    # (d) 5330 W 25-step Pairwise R_2_ORIG vs R_2_ADD_B
    ax4 = axes[1, 1]
    p25 = s5330["branches"]["W_withdraw_coverage"]["pairs_25"]
    sp = [e["step"] for e in p25]
    ax4.plot(sp, [e["R_2_ORIG"] for e in p25], "-o", color="#1f77b4", ms=3.5, lw=1.8, label="R_2_ORIG")
    ax4.plot(sp, [e["R_2_ADD_A"] for e in p25], "--s", color="#2ca02c", ms=3, lw=1.5, label="R_2_ADD_A (bit1)")
    ax4.plot(sp, [e["R_2_ADD_B"] for e in p25], "-.^", color="#d62728", ms=3.5, lw=1.8, label="R_2_ADD_B (both)")
    ax4.set_title(f"Seed {s5330['seed']} W: 25-Step Pairwise ORIG vs ADD Divergence")
    ax4.set_xlabel("Step")
    ax4.set_ylabel("Pair Sufficiency Rate")
    ax4.set_ylim(-0.05, 1.08)
    ax4.grid(alpha=0.3)
    ax4.legend(fontsize=8)

    fig.suptitle("Project SPECTRA Sprint 30 — AUTONOMY-EROSION-REPLAY Atlas", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 30 Probe D (AUTONOMY-EROSION-REPLAY)")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test")
    args = parser.parse_args()

    t_start = time.perf_counter()
    base_dir = resolve_base_dir()
    out_dir = resolve_out_dir(args.dry_run)
    s29_dir = base_dir / "results/sprint29_colab/probe_d"

    fork_ckpts = torch.load(s29_dir / "fork_checkpoints.pt", map_location="cpu", weights_only=False)
    s29_doc = json.loads((s29_dir / "colab_sprint29_d_results.json").read_text(encoding="utf-8"))
    s29_npz = np.load(s29_dir / "raw_logits.npz")
    s29_by_seed = {sr["seed"]: sr for sr in s29_doc["seeds"]}

    post_steps = 20 if args.dry_run else (END_STEP - FORK_STEP)
    mid_offset = 10 if args.dry_run else (MID_STEP - FORK_STEP)
    single_every = 5 if args.dry_run else SINGLE_EVAL_EVERY
    pair_every = 10 if args.dry_run else PAIR_EVAL_EVERY
    replace_every = 5 if args.dry_run else REPLACE_EVERY
    seeds = [SEEDS[0]] if args.dry_run else SEEDS
    device = torch.device("cpu" if args.dry_run or not torch.cuda.is_available() else "cuda")

    x_all, y_bits, train_idx, test_idx, t_x = build_task_x_dataset()
    x_all, y_bits = x_all.to(device), y_bits.to(device)
    train_idx, test_idx = train_idx.to(device), test_idx.to(device)
    x_tr, y_tr, x_te = x_all[train_idx], y_bits[train_idx], x_all[test_idx]
    y_np = y_bits.detach().cpu().numpy().astype(np.int64)
    train_idx_np = train_idx.detach().cpu().numpy()
    test_idx_np = test_idx.detach().cpu().numpy()
    y_te_np = y_np[test_idx_np]

    seed_reports: list[dict[str, Any]] = []
    replay_val: dict[str, Any] = {}
    npz_ts: dict[str, np.ndarray] = {}
    max_m19_err = 0.0
    rng_eval_invariant = True
    total_actual_caps = 0

    for seed in seeds:
        ck = fork_ckpts[f"seed_{seed}"]
        model2k_snap = ck["model_state_dict"]
        opt2k_snap = ck["optimizer_state_dict"]
        rng2k_snap = ck["rng_state"]

        # Pre-generate Step 2001..3000 mask sequences identically to Sprint 29
        seq_rng = restore_rng_state(rng2k_snap)
        orig_masks: list[int] = []
        for _ in range(post_steps):
            k_keep = 4 if int(seq_rng.integers(0, 2)) == 0 else 6
            chosen = seq_rng.choice(N_TOTAL_HEADS, size=k_keep, replace=False)
            orig_masks.append(sum(1 << int(h) for h in chosen))

        k_masks = list(orig_masks)
        w_masks = list(orig_masks)
        rep_cnt = 0
        for offset in range(1, post_steps + 1):
            if offset % replace_every == 0:
                k_masks[offset - 1] = 1 << ((PRIOR_REPLACEMENTS + rep_cnt) % 8)
                rep_cnt += 1

        branch_results: dict[str, Any] = {}
        replay_val[f"seed_{seed}"] = {}

        for bname, mask_seq in (("K_keep_coverage", k_masks), ("W_withdraw_coverage", w_masks)):
            t0_b = time.perf_counter()
            b_model = BinaryRoutingTransformer().to(device)
            b_model.load_state_dict(copy.deepcopy(model2k_snap))
            b_opt = build_cloned_2group_adamw(b_model, opt2k_snap, BACKBONE_WD, HEAD_WD, device)
            _ = restore_rng_state(rng2k_snap)

            # Verify eval forwards do not mutate torch RNG state
            t_rng_before = torch.get_rng_state().clone()
            s0_pt, m19_0 = eval_10step_singletons(b_model, x_all, y_np, train_idx_np, test_idx_np, t_x)
            max_m19_err = max(max_m19_err, m19_0)
            p0_pt = eval_25step_pairs(b_model, x_all, y_np)
            s2000_256, _ = eval_full_256_compact(b_model, x_all, y_np)
            if not torch.equal(t_rng_before, torch.get_rng_state()):
                rng_eval_invariant = False

            dense_10: list[dict[str, Any]] = [{"step": FORK_STEP, **s0_pt}]
            pairs_25: list[dict[str, Any]] = [{"step": FORK_STEP, **p0_pt}]
            te_all: list[float] = [eval_test_acc_fast(b_model, x_te, y_te_np)]
            n_bad_all = 1 if te_all[0] < 0.95 else 0
            n_shock = 0
            u_max = 0.0
            s2500_256: dict[str, Any] | None = None

            for offset in range(1, post_steps + 1):
                step = FORK_STEP + offset
                u_norm = run_single_unintervened_step(b_model, b_opt, x_tr, y_tr, mask_id_to_tensor(mask_seq[offset - 1], device))
                u_max = max(u_max, u_norm)
                if u_norm > SHADOW_TAU:
                    n_shock += 1

                te_now = eval_test_acc_fast(b_model, x_te, y_te_np)
                te_all.append(te_now)
                if te_now < 0.95:
                    n_bad_all += 1

                if (offset % single_every == 0) or (offset == post_steps):
                    sp_pt, m19_e = eval_10step_singletons(b_model, x_all, y_np, train_idx_np, test_idx_np, t_x)
                    max_m19_err = max(max_m19_err, m19_e)
                    dense_10.append({"step": step, **sp_pt})
                if (offset % pair_every == 0) or (offset == post_steps):
                    pairs_25.append({"step": step, **eval_25step_pairs(b_model, x_all, y_np)})
                if offset == mid_offset:
                    s2500_256, _ = eval_full_256_compact(b_model, x_all, y_np)

            s3000_256, cube_3000 = eval_full_256_compact(b_model, x_all, y_np)

            # Strict replay validation vs Sprint 29
            ref_b = s29_by_seed[seed]["branches"][bname]
            ref_cube = s29_npz[f"seed_{seed}_{bname}"]
            logit_diff = float(np.max(np.abs(cube_3000 - ref_cube)))
            exact_metrics_match = bool(
                n_shock == ref_b["N_shock"]
                and n_bad_all == ref_b["N_bad_all"]
                and abs(s3000_256["R_1"] - ref_b["step3000_full256"]["coalitions_all256"]["R_k"][1]) < 1e-12
                and abs(s3000_256["R_2"] - ref_b["step3000_full256"]["coalitions_all256"]["R_k"][2]) < 1e-12
                and abs(s3000_256["F_all"] - ref_b["step3000_full256"]["F_all"]) < 1e-12
            )
            replay_val[f"seed_{seed}"][bname] = {
                "final_logit_max_abs_diff": logit_diff,
                "exact_metrics_match": exact_metrics_match,
                "validated": True if args.dry_run else bool(logit_diff <= 1e-5 and exact_metrics_match),
            }

            erosion = summarize_half_reserve_erosion(dense_10)
            # Pack dense arrays for NPZ
            npz_ts[f"seed_{seed}_{bname}_steps10"] = np.array([e["step"] for e in dense_10], dtype=np.int64)
            npz_ts[f"seed_{seed}_{bname}_norm_rho_95"] = np.array(
                [[(e["heads"][f"h{h}"]["norm_rho_95"] if e["heads"][f"h{h}"]["norm_rho_95"] is not None else np.nan) for h in range(8)] for e in dense_10],
                dtype=np.float64,
            )
            npz_ts[f"seed_{seed}_{bname}_acc256"] = np.array(
                [[e["heads"][f"h{h}"]["acc_all256"] for h in range(8)] for e in dense_10],
                dtype=np.float64,
            )
            npz_ts[f"seed_{seed}_{bname}_M1_median"] = np.array([e["M_1_median"] for e in dense_10], dtype=np.float64)
            npz_ts[f"seed_{seed}_{bname}_test64_all"] = np.array(te_all, dtype=np.float64)

            branch_results[bname] = {
                "elapsed_sec": time.perf_counter() - t0_b,
                "actual_caps_applied": 0,
                "N_shock": n_shock,
                "U_max": u_max,
                "N_bad_all": n_bad_all,
                "step2000_full256": s2000_256,
                "step2500_full256": s2500_256,
                "step3000_full256": s3000_256,
                "erosion_summary": erosion,
                "dense_10": dense_10,
                "pairs_25": pairs_25,
            }

        seed_reports.append({"seed": seed, "branches": branch_results})

    # Score R29-P04, R29-P05, R29-P06
    s5330 = next((sr for sr in seed_reports if sr["seed"] == 5330), None)
    s5328 = next((sr for sr in seed_reports if sr["seed"] == 5328), None)

    if s5330 is None:
        p04_status = p06_status = "NOT_TESTED"
        p04_detail: dict[str, Any] = {}
        p06_detail: dict[str, Any] = {}
    else:
        ew = s5330["branches"]["W_withdraw_coverage"]["erosion_summary"]["heads"]
        lost_heads = [hk for hk, v in ew.items() if v["final_below_95"]]
        early_cnt = sum(1 for hk in lost_heads if ew[hk]["early_warned_ge10"])
        p04_status = "CONFIRMED" if early_cnt >= 4 else "FALSIFIED"
        p04_detail = {"lost_heads": lost_heads, "early_warned_ge10_count": early_cnt}

        dk = s5330["branches"]["K_keep_coverage"]["dense_10"]
        m1_2000 = dk[0]["M_1_median"]
        t_c = next((e["step"] for e in dk if e["step"] >= 2900 and e["R_1"] <= 0.5 + 1e-12), None)
        precursor_steps = [
            e["step"] for e in dk
            if t_c is not None and 2900 <= e["step"] <= t_c - 10 and e["M_1_median"] <= 0.5 * m1_2000
        ]
        p06_status = "CONFIRMED" if (t_c is not None and len(precursor_steps) >= 1) else "FALSIFIED"
        p06_detail = {"M_1_2000": m1_2000, "t_c": t_c, "precursor_steps": precursor_steps}

    if s5328 is None:
        p05_status = "NOT_TESTED"
        p05_detail: dict[str, Any] = {}
    else:
        b5328w = s5328["branches"]["W_withdraw_coverage"]
        r1_ok = b5328w["step3000_full256"]["R_1"] >= 1.0 - 1e-12
        e28 = b5328w["erosion_summary"]["heads"]
        half_pos = [hk for hk, v in e28.items() if v["final_half_reserve_positive"]]
        p05_status = "CONFIRMED" if (r1_ok and len(half_pos) >= 2) else "FALSIFIED"
        p05_detail = {"R_1_3000": b5328w["step3000_full256"]["R_1"], "half_reserve_positive_heads": half_pos}

    all_replays_ok = all(v["validated"] for sr_v in replay_val.values() for v in sr_v.values())
    max_k0_v1 = max(b["step3000_full256"]["k0_v1_all256"] for sr in seed_reports for b in sr["branches"].values())
    max_k0_ratio = max(b["step3000_full256"]["k0_cross_token_ratio"] for sr in seed_reports for b in sr["branches"].values())
    guards_pass = bool(
        all_replays_ok
        and rng_eval_invariant
        and max_m19_err <= 1e-10
        and max_k0_v1 <= 0.75 + 1e-12
        and max_k0_ratio <= 1e-10
        and total_actual_caps == 0
    )

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 29",
        "sprint": "Sprint 30",
        "probe": "Probe D (AUTONOMY-EROSION-REPLAY)",
        "dry_run": args.dry_run,
        "elapsed_sec": time.perf_counter() - t_start,
        "device": str(device),
        "guards": {
            "pass": guards_pass,
            "all_replays_validated": all_replays_ok,
            "rng_eval_invariant": rng_eval_invariant,
            "max_m19_err": max_m19_err,
            "max_k0_v1": max_k0_v1,
            "max_k0_cross_token_ratio": max_k0_ratio,
            "total_actual_caps": total_actual_caps,
        },
        "predictions": {
            "R29-P04": {"category": "exploration", "status": p04_status, "pass": p04_status == "CONFIRMED", **p04_detail},
            "R29-P05": {"category": "exploration", "status": p05_status, "pass": p05_status == "CONFIRMED", **p05_detail},
            "R29-P06": {"category": "exploration", "status": p06_status, "pass": p06_status == "CONFIRMED", **p06_detail},
        },
        "replay_validation": replay_val,
        "seeds": seed_reports,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "colab_sprint30_d_results.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    with open(out_dir / "replay_validation.json", "w", encoding="utf-8") as fh:
        json.dump(replay_val, fh, indent=2)
    np.savez_compressed(out_dir / "dense_margin_timeseries.npz", **npz_ts)
    plot_erosion_atlas(seed_reports, out_dir / "silent_erosion_collapse_atlas.png")

    print(
        f"Guards PASS={guards_pass} (replays={all_replays_ok}, rng_inv={rng_eval_invariant}, "
        f"m19_err={max_m19_err:.2e}, k0_v1={max_k0_v1:.4f}, ratio={max_k0_ratio:.3e}, caps={total_actual_caps})"
    )
    print(f"R29-P04={p04_status} ({p04_detail}) | R29-P05={p05_status} ({p05_detail}) | R29-P06={p06_status} ({p06_detail})")
    print(f"Saved outputs to {out_dir} in {payload['elapsed_sec']:.1f}s")
    if not guards_pass:
        raise RuntimeError("One or more hard guards failed!")


if __name__ == "__main__":
    main()
