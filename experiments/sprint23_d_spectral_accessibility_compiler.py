"""Project SPECTRA — Sprint 23 CPU Experiment 1 (`SPECTRAL-ACCESSIBILITY-COMPILER`):
Train-Only SVD Spectral Accessibility, Whitened Ridge Recovery, Common Whitened Head Integration,
Minimum-Norm Separating Margin Oracle, and Sprint 22 Autonomy Auxiliary Check.

1) Analyzes primary 6 archived Sprint 20 states (`5321, 5322` x `A, C, D`) in float64, computing
   train192-only centered SVD (primary rtol=1e-6; sensitivity [1e-5, 1e-7]), Ridge shrinkage
   squared error L_ridge, and 3 readout heads (RAW-RIDGE, TSVD-RIDGE, WHITENED-RIDGE).
2) Verifies R22-P01 (logit recon <= 1e-5, exact Sprint 22 Ridge match, whitening train covariance
   identity err <= 1e-8, synthetic 1e-4 spectral-barrier control: RAW fails & WHITENED recovers).
3) Scores R22-P02 (5322 L1-only L_ridge >= 0.50 in >= 12/18 conditions) and R22-P03 (5322 L1-only
   pair-specific WHITENED-RIDGE recovers >= 4/6 pairs to test64 >= 0.95 in >= 1 state).
4) Evaluates Common Whitened Head (even 14 pairs + full, train192) on held-out odd 14 pairs,
   minimum-norm separating margin oracle on 5322 L1-only 18 conditions, and independent auxiliary
   autonomy check on Sprint 22 all 6 models (`auxiliary_autonomy_check_s22`).

Strictly obeys `AST assert == 0`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import platform
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linprog, minimize
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.spectra_audit import save_json, utc_now_iso

POPCOUNT_8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)
COMB_8 = [math.comb(8, k) for k in range(9)]
PAIR_MASKS = [m for m in range(256) if POPCOUNT_8[m] == 2]
FEAT_MASKS = [255] + PAIR_MASKS
L1_ONLY_PAIRS = [m for m in PAIR_MASKS if (m & 0x0F) == 0]
EVEN_PAIR_POS = list(range(0, 28, 2))
ODD_PAIR_POS = list(range(1, 28, 2))

RIDGE_LAMBDA = 1e-3
PRIMARY_RTOL = 1e-6
SENS_RTOLS = [1e-5, 1e-6, 1e-7]
SUFFICIENT_THRESH = 0.95


def build_task_x_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    feats = np.zeros((256, 2, 4), dtype=np.float32)
    y0 = np.zeros(256, dtype=np.int64)
    y1 = np.zeros(256, dtype=np.int64)
    t_x = np.zeros(256, dtype=np.float64)
    strata: dict[tuple[int, int, int], list[int]] = {}
    for idx in range(256):
        a, b = idx // 16, idx % 16
        a_bits = [(a >> k) & 1 for k in range(4)]
        b_bits = [(b >> k) & 1 for k in range(4)]
        feats[idx, 0, :] = a_bits
        feats[idx, 1, :] = b_bits
        y0[idx] = a_bits[0]
        y1[idx] = a_bits[1] ^ b_bits[0]
        t_x[idx] = -(1.0 if a_bits[1] == 0 else -1.0) * (1.0 if b_bits[0] == 0 else -1.0)
        strata.setdefault((a_bits[0], a_bits[1], b_bits[0]), []).append(idx)

    rng = np.random.default_rng(202608)
    train_idx, test_idx = [], []
    for key in sorted(strata.keys()):
        bucket = np.array(strata[key], dtype=np.int64)
        rng.shuffle(bucket)
        train_idx.extend(bucket[:24].tolist())
        test_idx.extend(bucket[24:].tolist())
    return feats, y0, y1, t_x, np.array(sorted(train_idx), dtype=np.int64), np.array(sorted(test_idx), dtype=np.int64)


def fit_3readouts_train_only(
    h_all: np.ndarray,
    t_x: np.ndarray,
    y1: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    rtol: float = PRIMARY_RTOL,
    ridge_lambda: float = RIDGE_LAMBDA,
) -> dict[str, Any]:
    """Fit RAW-RIDGE, TSVD-RIDGE, and WHITENED-RIDGE strictly on train_idx."""
    h_tr = h_all[train_idx]
    t_tr = t_x[train_idx]
    n_tr = len(train_idx)

    mu = h_tr.mean(axis=0)
    xc = h_tr - mu
    t_mean = float(t_tr.mean())
    tc = t_tr - t_mean

    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    s0 = float(s[0]) if len(s) > 0 else 0.0
    r = int(np.sum(s > rtol * s0)) if s0 > 0.0 else 0

    # Shrinkage factors f_i = s_i^2 / (s_i^2 + n_tr * lambda)
    f_all = (s ** 2) / (s ** 2 + n_tr * ridge_lambda)
    proj_all = u.T @ tc
    e_all = proj_all ** 2

    e_ret = e_all[:r]
    f_ret = f_all[:r]
    e_ret_sum = float(np.sum(e_ret))
    l_ridge = float(np.sum(((1.0 - f_ret) ** 2) * e_ret) / e_ret_sum) if e_ret_sum > 1e-18 else 0.0
    e_trunc = float(np.sum(tc ** 2) - e_ret_sum)

    # 1. RAW-RIDGE (all SVD modes)
    coeff_raw = (s / (s ** 2 + n_tr * ridge_lambda)) * proj_all
    w_raw = vt.T @ coeff_raw
    b_raw = t_mean - float(mu @ w_raw)

    # 2. TSVD-RIDGE (retained r modes)
    w_tsvd = vt[:r].T @ coeff_raw[:r] if r > 0 else np.zeros(h_all.shape[1], dtype=np.float64)
    b_tsvd = t_mean - float(mu @ w_tsvd)

    # 3. WHITENED-RIDGE on retained r modes: Z = (H - mu) @ V_r @ diag(sqrt(n_tr) / s_r)
    if r > 0:
        vr = vt[:r].T  # (d, r)
        inv_scale = math.sqrt(n_tr) / s[:r]  # (r,)
        z_tr = (xc @ vr) * inv_scale[None, :]  # (n_tr, r)
        cov_err = float(np.max(np.abs((z_tr.T @ z_tr) / n_tr - np.eye(r))))

        w_z = (z_tr.T @ tc) / (n_tr * (1.0 + ridge_lambda))
        b_z = t_mean
        z_all = ((h_all - mu) @ vr) * inv_scale[None, :]
        pred_z = z_all @ w_z + b_z

        w_white = vr @ (inv_scale * w_z)
        b_white = b_z - float(mu @ w_white)
        pred_orig = h_all @ w_white + b_white
        pullback_err = float(np.max(np.abs(pred_z - pred_orig)))
    else:
        cov_err = 0.0
        pullback_err = 0.0
        w_white = np.zeros(h_all.shape[1], dtype=np.float64)
        b_white = t_mean

    def eval_wb(w: np.ndarray, b: float) -> dict[str, Any]:
        z = h_all @ w + b
        p = (z > 0.0).astype(np.int64)
        margins = np.sort(z * t_x)
        return {
            "train192_acc": float(np.mean(p[train_idx] == y1[train_idx])),
            "test64_acc": float(np.mean(p[test_idx] == y1[test_idx])),
            "all256_acc": float(np.mean(p == y1)),
            "head_norm": float(np.linalg.norm(w)),
            "min_margin": float(margins[0]),
            "margin_13th": float(margins[12]),
        }

    return {
        "rank_r": r,
        "s_max": s0,
        "s_min_ret": float(s[r - 1]) if r > 0 else 0.0,
        "L_ridge": l_ridge,
        "E_retained": e_ret_sum,
        "E_truncated": e_trunc,
        "whitening_cov_err": cov_err,
        "pullback_pred_err": pullback_err,
        "RAW_RIDGE": eval_wb(w_raw, b_raw),
        "TSVD_RIDGE": eval_wb(w_tsvd, b_tsvd),
        "WHITENED_RIDGE": eval_wb(w_white, b_white),
        "svals_top16": [float(v) for v in s[:16]],
        "e_top16": [float(v) for v in e_all[:16]],
        "f_top16": [float(v) for v in f_all[:16]],
    }


def run_synthetic_spectral_barrier_control() -> dict[str, Any]:
    """Synthetic control: separable target compressed by 1e-4 -> RAW-RIDGE fails, WHITENED-RIDGE recovers."""
    rng = np.random.default_rng(202623)
    n_tot, n_tr, d = 256, 192, 16
    y1 = np.array([i % 2 for i in range(n_tot)], dtype=np.int64)
    t = np.where(y1 == 1, 1.0, -1.0)
    h = rng.normal(0.0, 1.0, size=(n_tot, d))
    h[:, 0] = 1e-4 * t  # compressed clean signal
    train_idx = np.arange(n_tr)
    test_idx = np.arange(n_tr, n_tot)
    res = fit_3readouts_train_only(h, t, y1, train_idx, test_idx, rtol=PRIMARY_RTOL, ridge_lambda=RIDGE_LAMBDA)
    passed = bool(
        res["whitening_cov_err"] <= 1e-8
        and res["RAW_RIDGE"]["test64_acc"] < 0.70
        and res["WHITENED_RIDGE"]["test64_acc"] >= 0.99
    )
    return {
        "pass": passed,
        "raw_test64": res["RAW_RIDGE"]["test64_acc"],
        "whitened_test64": res["WHITENED_RIDGE"]["test64_acc"],
        "L_ridge": res["L_ridge"],
        "whitening_cov_err": res["whitening_cov_err"],
    }


def solve_min_norm_margin_oracle(h_256: np.ndarray, t_x: np.ndarray, timeout_sec: float = 1.5) -> dict[str, Any]:
    """Minimum-norm separating hyperplane min 0.5*||w||^2 s.t. t_x*(H*w + c) >= 1."""
    t0 = time.perf_counter()
    n, d = h_256.shape
    h_tilde = np.hstack([h_256, np.ones((n, 1), dtype=np.float64)])
    lp = linprog(np.zeros(d + 1), A_ub=-(t_x[:, None] * h_tilde), b_ub=-np.ones(n), bounds=(None, None), method="highs", options={"time_limit": 0.5})
    if lp.status != 0 or lp.x is None:
        return {"status": "INFEASIBLE" if lp.status == 2 else "UNRESOLVED", "w_norm": None, "geo_margin": None}

    x0 = lp.x
    a_mat = t_x[:, None] * h_tilde

    def fun(u: np.ndarray) -> float:
        return 0.5 * float(np.dot(u[:d], u[:d]))

    def jac(u: np.ndarray) -> np.ndarray:
        g = np.zeros(d + 1, dtype=np.float64)
        g[:d] = u[:d]
        return g

    cons = {"type": "ineq", "fun": lambda u: a_mat @ u - 1.0, "jac": lambda u: a_mat}
    res = minimize(fun, x0, jac=jac, method="SLSQP", constraints=cons, options={"maxiter": 150, "ftol": 1e-7})
    elapsed = time.perf_counter() - t0
    u_opt = res.x if (res.x is not None and elapsed <= timeout_sec * 2) else x0
    min_c = float(np.min(a_mat @ u_opt))
    if min_c >= 1.0 - 1e-3:
        wn = float(np.linalg.norm(u_opt[:d]))
        return {
            "status": "SOLVED" if res.success else "FEASIBLE_APPROX",
            "w_norm": wn,
            "geo_margin": float(min_c / max(wn, 1e-18)),
            "min_constraint": min_c,
        }
    return {"status": "UNRESOLVED", "w_norm": None, "geo_margin": None, "min_constraint": min_c}


def eval_common_whitened_head(
    h_29: np.ndarray,
    z0_full: np.ndarray,
    y0: np.ndarray,
    y1: np.ndarray,
    t_x: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> dict[str, Any]:
    """Common whitening + common Ridge head fit strictly on even-14 pairs (0.5) + full (0.5) train192."""
    n_tr = len(train_idx)
    t_tr = t_x[train_idx]
    h_list = [(0.5, h_29[0, train_idx])] + [(0.5 / 14.0, h_29[1 + j, train_idx]) for j in EVEN_PAIR_POS]

    mu = sum(w * hm.mean(axis=0) for w, hm in h_list)
    t_mean = float(t_tr.mean())
    tc = t_tr - t_mean

    cov = np.zeros((64, 64), dtype=np.float64)
    xty = np.zeros(64, dtype=np.float64)
    for w, hm in h_list:
        xc = hm - mu
        cov += (w / n_tr) * (xc.T @ xc)
        xty += (w / n_tr) * (xc.T @ tc)

    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    r = int(np.sum(evals > (PRIMARY_RTOL ** 2) * evals[0]))
    vr = evecs[:, :r]
    inv_sqrt = 1.0 / np.sqrt(evals[:r])

    # In whitened coords: cov_z = I_r, z^T tc / n = inv_sqrt * (vr^T xty)
    w_z = (inv_sqrt * (vr.T @ xty)) / (1.0 + RIDGE_LAMBDA)
    w_orig = vr @ (inv_sqrt * w_z)
    b_orig = t_mean - float(mu @ w_orig)

    z1_full = h_29[0] @ w_orig + b_orig
    p0_te = (z0_full[test_idx] > 0.0).astype(np.int64)
    p1_te = (z1_full[test_idx] > 0.0).astype(np.int64)
    full_te_both = float(np.mean((p0_te == y0[test_idx]) & (p1_te == y1[test_idx])))

    z1_pairs = np.einsum("mnd,d->mn", h_29[1:], w_orig) + b_orig
    p1_pairs = (z1_pairs > 0.0).astype(np.int64)
    v1_te = np.mean(p1_pairs[:, test_idx] == y1[None, test_idx], axis=1)
    v1_all = np.mean(p1_pairs == y1[None, :], axis=1)
    l1_pos = [i for i, m in enumerate(PAIR_MASKS) if m in L1_ONLY_PAIRS]

    return {
        "rank_r": r,
        "head_norm": float(np.linalg.norm(w_orig)),
        "full_test64_both_acc": full_te_both,
        "odd14_suff_test64": int(sum(1 for i in ODD_PAIR_POS if v1_te[i] >= SUFFICIENT_THRESH)),
        "all28_suff_test64": int(np.sum(v1_te >= SUFFICIENT_THRESH)),
        "all28_suff_all256": int(np.sum(v1_all >= SUFFICIENT_THRESH)),
        "l1_6_suff_test64": int(sum(1 for i in l1_pos if v1_te[i] >= SUFFICIENT_THRESH)),
    }


# Minimal model for Sprint 22 autonomy auxiliary diagnostic
class RoutingBlock(nn.Module):
    def __init__(self, d_model: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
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
    def __init__(self) -> None:
        super().__init__()
        self.bit_proj = nn.Linear(4, 64)
        self.pos_emb = nn.Parameter(torch.randn(1, 2, 64) * 0.02)
        self.blocks = nn.ModuleList([RoutingBlock(64, 4) for _ in range(2)])
        self.ln_f = nn.LayerNorm(64)
        self.head = nn.Linear(64, 2)

    def forward_features(self, x_bits: torch.Tensor, full_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.bit_proj(x_bits) + self.pos_emb
        for li, blk in enumerate(self.blocks):
            hm = None if full_mask is None else full_mask[li * 4 : (li + 1) * 4]
            h = blk(h, hm)
        return self.ln_f(h).mean(dim=1)


def fsnr_single(z1_256: np.ndarray, t_x: np.ndarray) -> float:
    zg = z1_256.reshape(16, 16)
    c = float(zg.mean())
    add = (c + (zg.mean(axis=1) - c)[:, None] + (zg.mean(axis=0) - c)[None, :]).reshape(256)
    m = z1_256 - add
    b = float(np.dot(m, t_x) / float(np.dot(t_x, t_x)))
    r = m - b * t_x
    rv = (float(np.sum(add ** 2)) + float(np.sum(r ** 2))) / 256.0
    return float((b ** 2) / rv) if rv > 1e-18 else 1e18


@torch.no_grad()
def run_aux_autonomy_check_s22(
    x_feats: np.ndarray,
    y1: np.ndarray,
    t_x: np.ndarray,
    train_idx: np.ndarray,
) -> dict[str, Any]:
    s22_dir = REPO_ROOT / "results/sprint22_colab/probe_d"
    finals = torch.load(s22_dir / "final_model_states.pt", map_location="cpu", weights_only=False)
    x_t = torch.from_numpy(x_feats)
    masks = torch.tensor([[(m >> h) & 1 for h in range(8)] for m in range(256)], dtype=torch.float32)
    t_tr = t_x[train_idx]
    ones = np.ones((len(train_idx), 1), dtype=np.float64)

    out: dict[str, Any] = {}
    for key in sorted(finals.keys()):
        model = BinaryRoutingTransformer()
        model.load_state_dict(finals[key])
        model.eval()
        h_all = np.zeros((256, 256, 64), dtype=np.float64)
        for m in range(256):
            h_all[m] = model.forward_features(x_t, masks[m]).numpy().astype(np.float64)

        w0 = model.head.weight[1].detach().numpy().astype(np.float64)
        b0 = float(model.head.bias[1].detach().item())
        z_orig = np.einsum("mnd,d->mn", h_all, w0) + b0

        # Fit SINGLE_EVEN_HEAD (even 14 pairs + full, train192, lambda=1e-3)
        xf = np.hstack([h_all[255, train_idx], ones])
        gram = (0.5 / len(train_idx)) * (xf.T @ xf)
        rhs = (0.5 / len(train_idx)) * (xf.T @ t_tr)
        wm = 0.5 / (len(train_idx) * 14)
        for j in EVEN_PAIR_POS:
            xm = np.hstack([h_all[PAIR_MASKS[j], train_idx], ones])
            gram += wm * (xm.T @ xm)
            rhs += wm * (xm.T @ t_tr)
        theta = np.linalg.solve(gram + np.diag([RIDGE_LAMBDA] * 64 + [0.0]), rhs)
        z_ref = np.einsum("mnd,d->mn", h_all, theta[:64]) + float(theta[64])

        def summarize(z: np.ndarray) -> dict[str, float]:
            suff = np.mean(((z > 0.0).astype(np.int64)) == y1[None, :], axis=1) >= SUFFICIENT_THRESH
            r_k = [float(np.sum(suff[POPCOUNT_8 == k]) / COMB_8[k]) for k in range(9)]
            return {
                "R_1": r_k[1],
                "R_2": r_k[2],
                "A_mid": float((r_k[4] + r_k[5] + r_k[6]) / 3.0),
                "mask_15_FSNR": fsnr_single(z[15], t_x),
                "mask_240_FSNR": fsnr_single(z[240], t_x),
            }

        out[key] = {"ORIGINAL": summarize(z_orig), "SINGLE_EVEN_HEAD": summarize(z_ref)}
    return out


def main() -> None:
    x_feats, y0, y1, t_x, train_idx, test_idx = build_task_x_data()
    syn_ctrl = run_synthetic_spectral_barrier_control()

    in_dir = REPO_ROOT / "results/sprint20_colab/probe_d"
    feats_npz = np.load(in_dir / "pre_head_features.npz")
    logits_npz = np.load(in_dir / "raw_logits.npz")
    final_states = torch.load(in_dir / "final_model_states.pt", map_location="cpu", weights_only=False)
    s22_cpu = json.loads((REPO_ROOT / "results/sprint22/probe_d/sprint22_d_representation_boundary_compiler.json").read_text(encoding="utf-8"))

    state_keys = [
        f"seed_{seed}_{br}"
        for seed in (5321, 5322)
        for br in ("A_strong_all", "C_backbone_relief", "D_weak_all")
    ]

    max_recon_err = 0.0
    max_s22_ridge_diff = 0.0
    max_white_cov_err = 0.0
    max_pullback_err = 0.0
    state_reports: dict[str, Any] = {}

    for key in state_keys:
        h_29 = feats_npz[key].astype(np.float64)
        z_ref_29 = logits_npz[key][FEAT_MASKS].astype(np.float64)
        sd = final_states[key]
        w_orig = sd["head.weight"].detach().cpu().numpy().astype(np.float64)
        b_orig = sd["head.bias"].detach().cpu().numpy().astype(np.float64)
        z_recon = np.einsum("mnd,cd->mnc", h_29, w_orig) + b_orig[None, None, :]
        max_recon_err = max(max_recon_err, float(np.max(np.abs(z_recon - z_ref_29))))

        s22_pairs_map = {e["mask_id"]: e["pair_specific_ridge"]["acc_test64"] for e in s22_cpu["states"][key]["pairs"]}
        pair_results: list[dict[str, Any]] = []

        for i, m in enumerate(PAIR_MASKS):
            h_s = h_29[1 + i]
            res = fit_3readouts_train_only(h_s, t_x, y1, train_idx, test_idx, rtol=PRIMARY_RTOL, ridge_lambda=RIDGE_LAMBDA)
            max_white_cov_err = max(max_white_cov_err, res["whitening_cov_err"])
            max_pullback_err = max(max_pullback_err, res["pullback_pred_err"])
            max_s22_ridge_diff = max(max_s22_ridge_diff, abs(res["RAW_RIDGE"]["test64_acc"] - s22_pairs_map[m]))

            is_l1 = (m in L1_ONLY_PAIRS)
            sens = {}
            oracle = None
            if is_l1 and ("5322" in key):
                for rt in SENS_RTOLS:
                    sr = fit_3readouts_train_only(h_s, t_x, y1, train_idx, test_idx, rtol=rt, ridge_lambda=RIDGE_LAMBDA)
                    sens[f"{rt:.0e}"] = {"rank": sr["rank_r"], "L_ridge": sr["L_ridge"], "whitened_te64": sr["WHITENED_RIDGE"]["test64_acc"]}
                oracle = solve_min_norm_margin_oracle(h_s, t_x)

            pair_results.append({
                "mask_id": m,
                "is_L1_only": is_l1,
                **res,
                "sensitivity": sens,
                "min_norm_oracle": oracle,
            })

        l1_list = [e for e in pair_results if e["is_L1_only"]]
        common_white = eval_common_whitened_head(h_29, z_recon[0, :, 0], y0, y1, t_x, train_idx, test_idx)
        state_reports[key] = {
            "L1_only_summary": {
                "mean_L_ridge": float(np.mean([e["L_ridge"] for e in l1_list])),
                "count_L_ridge_ge_050": int(sum(1 for e in l1_list if e["L_ridge"] >= 0.50)),
                "raw_te64_ge95": int(sum(1 for e in l1_list if e["RAW_RIDGE"]["test64_acc"] >= 0.95)),
                "tsvd_te64_ge95": int(sum(1 for e in l1_list if e["TSVD_RIDGE"]["test64_acc"] >= 0.95)),
                "whitened_te64_ge95": int(sum(1 for e in l1_list if e["WHITENED_RIDGE"]["test64_acc"] >= 0.95)),
                "mean_raw_te64": float(np.mean([e["RAW_RIDGE"]["test64_acc"] for e in l1_list])),
                "mean_whitened_te64": float(np.mean([e["WHITENED_RIDGE"]["test64_acc"] for e in l1_list])),
            },
            "common_whitened_head": common_white,
            "pairs": pair_results,
        }

    # Score R22-P01, R22-P02, R22-P03
    p01_pass = bool(
        max_recon_err <= 1e-5
        and max_s22_ridge_diff <= 1e-12
        and max_white_cov_err <= 1e-8
        and max_pullback_err <= 1e-8
        and syn_ctrl["pass"]
    )
    s5322_keys = ["seed_5322_A_strong_all", "seed_5322_C_backbone_relief", "seed_5322_D_weak_all"]
    p02_cnt = sum(state_reports[k]["L1_only_summary"]["count_L_ridge_ge_050"] for k in s5322_keys)
    p02_pass = bool(p02_cnt >= 12)
    p03_by_state = {k: state_reports[k]["L1_only_summary"]["whitened_te64_ge95"] for k in s5322_keys}
    p03_pass = bool(any(v >= 4 for v in p03_by_state.values()))

    aux_s22 = run_aux_autonomy_check_s22(x_feats, y1, t_x, train_idx)

    out_dir = REPO_ROOT / "results/sprint23/probe_d"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "sprint23_d_spectral_accessibility_compiler.json"
    png_path = out_dir / "spectral_accessibility_frontier.png"

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 22",
        "sprint": "Sprint 23",
        "probe": "Probe D (SPECTRAL-ACCESSIBILITY-COMPILER)",
        "timestamp_utc": utc_now_iso(),
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__},
        "calibration": {
            "max_recon_err": max_recon_err,
            "max_s22_ridge_diff": max_s22_ridge_diff,
            "max_whitening_cov_err": max_white_cov_err,
            "max_pullback_pred_err": max_pullback_err,
            "synthetic_spectral_barrier_control": syn_ctrl,
        },
        "states": state_reports,
        "predictions": {
            "R22-P01": {"category": "calibration", "status": "PASS" if p01_pass else "FALSIFIED", "pass": p01_pass},
            "R22-P02": {"category": "exploration", "status": "CONFIRMED" if p02_pass else "FALSIFIED", "pass": p02_pass, "count_L_ridge_ge_050": p02_cnt, "total": 18},
            "R22-P03": {"category": "exploration", "status": "CONFIRMED" if p03_pass else "FALSIFIED", "pass": p03_pass, "whitened_ge95_by_state": p03_by_state},
        },
        "auxiliary_autonomy_check_s22": aux_s22,
    }
    save_json(payload, json_path)

    # Visualization: 2x3 frontier on 5322 A/C/D (top: SVD spectrum + shrinkage, bottom: RAW/TSVD/WHITENED test64 on 6 L1 pairs)
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.6), dpi=160)
    for col, key in enumerate(s5322_keys):
        l1_pairs = [e for e in state_reports[key]["pairs"] if e["is_L1_only"]]
        ax_top = axes[0, col]
        idx_sv = np.arange(1, 17)
        mean_sv = np.mean([e["svals_top16"] for e in l1_pairs], axis=0)
        mean_f = np.mean([e["f_top16"] for e in l1_pairs], axis=0)
        ax_top.semilogy(idx_sv, mean_sv, marker="o", color="#1f77b4", label="Mean sigma_i")
        ax_t2 = ax_top.twinx()
        ax_t2.plot(idx_sv, mean_f, marker="s", linestyle="--", color="#d62728", label="Mean f_i")
        ax_t2.set_ylim(-0.05, 1.08)
        ax_top.set_title(f"{key} — L1 Top-16 SVD & Shrinkage (L_ridge={state_reports[key]['L1_only_summary']['mean_L_ridge']:.2f})", fontsize=8.8)
        ax_top.set_xlabel("Singular Mode Index")
        ax_top.set_ylabel("Singular Value (log)", color="#1f77b4")
        ax_t2.set_ylabel("Ridge Shrinkage f_i", color="#d62728")
        ax_top.grid(alpha=0.25)

        ax_bot = axes[1, col]
        xp = np.arange(6)
        w = 0.26
        ax_bot.bar(xp - w, [e["RAW_RIDGE"]["test64_acc"] for e in l1_pairs], width=w, color="#d62728", label="RAW-RIDGE")
        ax_bot.bar(xp, [e["TSVD_RIDGE"]["test64_acc"] for e in l1_pairs], width=w, color="#ff7f0e", label="TSVD-RIDGE")
        ax_bot.bar(xp + w, [e["WHITENED_RIDGE"]["test64_acc"] for e in l1_pairs], width=w, color="#2ca02c", label="WHITENED-RIDGE")
        ax_bot.axhline(0.95, color="black", linestyle="--", linewidth=0.9)
        ax_bot.set_xticks(xp)
        ax_bot.set_xticklabels([str(e["mask_id"]) for e in l1_pairs], fontsize=8)
        ax_bot.set_ylim(0.4, 1.05)
        ax_bot.set_xlabel("L1-only Pair Mask ID")
        ax_bot.set_ylabel("test64 Accuracy")
        ax_bot.set_title(f"L1 Recovery: RAW={state_reports[key]['L1_only_summary']['raw_te64_ge95']}/6 -> WHITE={state_reports[key]['L1_only_summary']['whitened_te64_ge95']}/6", fontsize=9)
        ax_bot.legend(fontsize=7.2, loc="lower right")
        ax_bot.grid(axis="y", alpha=0.25)

    fig.suptitle("Project SPECTRA Sprint 23 — SPECTRAL-ACCESSIBILITY-COMPILER (5322 L1-Only Pairs)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved JSON: {json_path}")
    print(f"Saved PNG:  {png_path}")
    print(f"R22-P01 (calibration): {payload['predictions']['R22-P01']['status']} (recon={max_recon_err:.2e}, s22_diff={max_s22_ridge_diff:.2e}, cov={max_white_cov_err:.2e}, syn={syn_ctrl['raw_test64']:.3f}->{syn_ctrl['whitened_test64']:.3f})")
    print(f"R22-P02 (5322 L1 L_ridge>=0.50 >=12/18): {payload['predictions']['R22-P02']['status']} ({p02_cnt}/18)")
    print(f"R22-P03 (5322 L1 WHITENED>=4/6 in >=1):  {payload['predictions']['R22-P03']['status']} ({p03_by_state})")
    for k in s5322_keys:
        s = state_reports[k]["L1_only_summary"]
        cw = state_reports[k]["common_whitened_head"]
        print(
            f"  {k:28s}: mean_L={s['mean_L_ridge']:.3f} ({s['count_L_ridge_ge_050']}/6) | "
            f"RAW={s['raw_te64_ge95']}/6 ({s['mean_raw_te64']:.3f}) -> WHITE={s['whitened_te64_ge95']}/6 ({s['mean_whitened_te64']:.3f}) | "
            f"CommonWhite: odd={cw['odd14_suff_test64']}/14, L1={cw['l1_6_suff_test64']}/6, full_te={cw['full_test64_both_acc']:.3f}"
        )
    print("\n=== AUXILIARY SPRINT 22 AUTONOMY CHECK ===")
    for k, v in aux_s22.items():
        o, r = v["ORIGINAL"], v["SINGLE_EVEN_HEAD"]
        print(
            f"  {k:32s}: R1 {o['R_1']:.3f}->{r['R_1']:.3f} | R2 {o['R_2']:.4f}->{r['R_2']:.4f} | "
            f"m15_FSNR {o['mask_15_FSNR']:5.2f}->{r['mask_15_FSNR']:5.2f} | m240_FSNR {o['mask_240_FSNR']:5.2f}->{r['mask_240_FSNR']:5.2f}"
        )


if __name__ == "__main__":
    main()
