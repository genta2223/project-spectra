"""Project SPECTRA — Sprint 22 CPU Experiment 1 (`REPRESENTATION-BOUNDARY-COMPILER`):
Layerwise Linear Representability (`Q_decode`), Pair-Specific Ridge, LP Linear Separability Oracle,
Exact Feature Collision Ceiling, and Auxiliary Elastic-Shock Test on `5322 M2_independent`.

1) Analyzes all 6 archived Sprint 20 states (`5321, 5322` x `A, C, D`) x 28 head pairs = 168 conditions
   in float64 without Backbone training:
   - Layerwise split: L0_only (6), L1_only (6: [48,80,96,144,160,192]), cross (16).
   - Original Head, Common Ridge Head, and Pair-Specific Ridge Head (train192 only, lambda=1e-3, test64 eval).
   - SVD linear representability Q_decode (primary rtol=1e-6; sensitivity [1e-5, 1e-7]).
   - Exact LP linear separability oracle (HiGHS, time_limit=2s) with synthetic FEASIBLE/INFEASIBLE controls.
   - Exact feature collision ceiling A_collision (+ rounded 1e-5 approximate collision auxiliary).
2) Scores R21-P01 (calibration), R21-P02 (5322 L1-only Q_decode <= 0.10 in >= 12/18 conditions),
   and R21-P03 (pair-specific Ridge recovers <= 1/6 L1-only pairs to test64 >= 0.95 in every 5322 state).
3) Runs independent auxiliary elastic-shock test on Sprint 21 `seed_5322_M2_independent` (Step 2000)
   to test whether R2=8/28 and D_hole=0.1625 are linearly recoverable via frozen-representation readout refit.

Strictly obeys `AST assert == 0`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import platform
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linprog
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
L0_ONLY_PAIRS = [m for m in PAIR_MASKS if (m & 0xF0) == 0]
L1_ONLY_PAIRS = [m for m in PAIR_MASKS if (m & 0x0F) == 0]
CROSS_PAIRS = [m for m in PAIR_MASKS if ((m & 0x0F) != 0) and ((m & 0xF0) != 0)]
EVEN_PAIR_POS = list(range(0, 28, 2))
ODD_PAIR_POS = list(range(1, 28, 2))

RIDGE_LAMBDA = 1e-3
SUFFICIENT_THRESH = 0.95
PRIMARY_RTOL = 1e-6
SENS_RTOLS = [1e-5, 1e-6, 1e-7]


def build_task_x_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    feats = np.zeros((256, 2, 4), dtype=np.float32)
    y0 = np.zeros(256, dtype=np.int64)
    y1 = np.zeros(256, dtype=np.int64)
    t_x = np.zeros(256, dtype=np.float64)
    strata: dict[tuple[int, int, int], list[int]] = {}
    for idx in range(256):
        a = idx // 16
        b = idx % 16
        a_bits = [(a >> k) & 1 for k in range(4)]
        b_bits = [(b >> k) & 1 for k in range(4)]
        feats[idx, 0, :] = a_bits
        feats[idx, 1, :] = b_bits
        y0[idx] = a_bits[0]
        y1[idx] = a_bits[1] ^ b_bits[0]
        t_x[idx] = -(1.0 if a_bits[1] == 0 else -1.0) * (1.0 if b_bits[0] == 0 else -1.0)
        strata.setdefault((a_bits[0], a_bits[1], b_bits[0]), []).append(idx)

    rng = np.random.default_rng(202608)
    train_idx: list[int] = []
    test_idx: list[int] = []
    for key in sorted(strata.keys()):
        bucket = np.array(strata[key], dtype=np.int64)
        rng.shuffle(bucket)
        train_idx.extend(bucket[:24].tolist())
        test_idx.extend(bucket[24:].tolist())
    return (
        feats,
        y0,
        y1,
        t_x,
        np.array(sorted(train_idx), dtype=np.int64),
        np.array(sorted(test_idx), dtype=np.int64),
    )


def pair_layer_group(mask_id: int) -> str:
    if (mask_id & 0xF0) == 0:
        return "L0_only"
    if (mask_id & 0x0F) == 0:
        return "L1_only"
    return "cross"


def pair_head_indices(mask_id: int) -> tuple[int, int]:
    hs = [h for h in range(8) if (mask_id >> h) & 1]
    return hs[0], hs[1]


def fit_ridge_single(h_tr: np.ndarray, t_tr: np.ndarray, ridge_lambda: float = RIDGE_LAMBDA) -> tuple[np.ndarray, float]:
    n_tr, d = h_tr.shape
    x = np.hstack([h_tr, np.ones((n_tr, 1), dtype=np.float64)])
    gram = (1.0 / n_tr) * (x.T @ x) + np.diag([ridge_lambda] * d + [0.0])
    rhs = (1.0 / n_tr) * (x.T @ t_tr)
    theta = np.linalg.solve(gram, rhs)
    return theta[:d], float(theta[d])


def fit_weighted_ridge(
    h_full_tr: np.ndarray,
    h_pairs_tr: list[np.ndarray],
    t_tr: np.ndarray,
    ridge_lambda: float = RIDGE_LAMBDA,
) -> tuple[np.ndarray, float]:
    n_tr, d = h_full_tr.shape
    ones = np.ones((n_tr, 1), dtype=np.float64)
    xf = np.hstack([h_full_tr, ones])
    gram = (0.5 / n_tr) * (xf.T @ xf)
    rhs = (0.5 / n_tr) * (xf.T @ t_tr)
    n_m = len(h_pairs_tr)
    if n_m > 0:
        wm = 0.5 / (n_tr * n_m)
        for hm in h_pairs_tr:
            xm = np.hstack([hm, ones])
            gram += wm * (xm.T @ xm)
            rhs += wm * (xm.T @ t_tr)
    theta = np.linalg.solve(gram + np.diag([ridge_lambda] * d + [0.0]), rhs)
    return theta[:d], float(theta[d])


def compute_q_decode(h_256: np.ndarray, t_x: np.ndarray) -> tuple[dict[str, float], dict[str, int], float]:
    h_tilde = np.hstack([h_256, np.ones((256, 1), dtype=np.float64)])
    u, s, _ = np.linalg.svd(h_tilde, full_matrices=False)
    s0 = float(s[0]) if len(s) > 0 else 0.0
    t_sq = float(np.dot(t_x, t_x))
    q_map: dict[str, float] = {}
    rank_map: dict[str, int] = {}
    max_proj_err = 0.0

    for rtol in SENS_RTOLS:
        r = int(np.sum(s > rtol * s0)) if s0 > 0.0 else 0
        rank_map[f"{rtol:.0e}"] = r
        if r == 0:
            q_map[f"{rtol:.0e}"] = 0.0
            continue
        ur = u[:, :r]
        proj = ur @ (ur.T @ t_x)
        q_val = float(np.dot(proj, proj) / t_sq)
        ortho_err = float(abs(np.dot(proj, t_x - proj)) / t_sq)
        max_proj_err = max(max_proj_err, ortho_err)
        q_map[f"{rtol:.0e}"] = q_val

    return q_map, rank_map, max_proj_err


def run_lp_separability(h_mat: np.ndarray, t_vec: np.ndarray, time_limit: float = 2.0) -> str:
    n, d = h_mat.shape
    h_tilde = np.hstack([h_mat, np.ones((n, 1), dtype=np.float64)])
    a_ub = -(t_vec[:, None] * h_tilde)
    b_ub = -np.ones(n, dtype=np.float64)
    c = np.zeros(d + 1, dtype=np.float64)
    res = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=(None, None), method="highs", options={"time_limit": time_limit})
    if res.status == 0 and res.x is not None:
        margins = t_vec * (h_tilde @ res.x)
        if float(np.min(margins)) >= 1.0 - 1e-6:
            return "FEASIBLE"
        return "UNRESOLVED"
    if res.status == 2:
        return "INFEASIBLE"
    return "UNRESOLVED"


def collision_upper_bounds(h_256: np.ndarray, y1: np.ndarray) -> tuple[float, float, int]:
    # Exact float64 equivalence classes
    exact_groups: dict[bytes, list[int]] = {}
    approx_groups: dict[tuple[float, ...], list[int]] = {}
    h_round = np.round(h_256, 5)
    for i in range(256):
        kb = h_256[i].tobytes()
        exact_groups.setdefault(kb, []).append(int(y1[i]))
        kr = tuple(h_round[i].tolist())
        approx_groups.setdefault(kr, []).append(int(y1[i]))

    exact_max = sum(max(v.count(0), v.count(1)) for v in exact_groups.values()) / 256.0
    approx_max = sum(max(v.count(0), v.count(1)) for v in approx_groups.values()) / 256.0
    return float(exact_max), float(approx_max), len(exact_groups)


def eval_logit_vec(z1: np.ndarray, y1: np.ndarray, t_x: np.ndarray, test_idx: np.ndarray) -> dict[str, float]:
    pred = (z1 > 0.0).astype(np.int64)
    acc_all = float(np.mean(pred == y1))
    acc_te = float(np.mean(pred[test_idx] == y1[test_idx]))

    zg = z1.reshape(16, 16)
    c = float(zg.mean())
    g = zg.mean(axis=1) - c
    h = zg.mean(axis=0) - c
    add = (c + g[:, None] + h[None, :]).reshape(256)
    m = z1 - add
    b_s = float(np.dot(m, t_x) / float(np.dot(t_x, t_x)))
    margins = np.sort(z1 * t_x)
    g13 = float(margins[12] / b_s) if b_s > 1e-10 else float("nan")
    return {
        "acc_all256": acc_all,
        "acc_test64": acc_te,
        "b_S": b_s,
        "raw_margin_13th": float(margins[12]),
        "norm_margin_13th": g13 if not math.isnan(g13) else None,
    }


# Minimal model definition for auxiliary elastic-shock test on Sprint 21 5322 M2_independent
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
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor, head_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(bsz, seqlen, 3, self.n_heads, self.d_head)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        att = F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(self.d_head), dim=-1)
        out = att @ v
        if head_mask is not None:
            out = out * head_mask.view(1, self.n_heads, 1, 1)
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, self.d_model)
        x = x + self.proj(out)
        x = x + self.mlp(self.ln2(x))
        return x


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


def decompose_d_hole_and_r(v_by_mask: np.ndarray) -> dict[str, Any]:
    suff = v_by_mask >= SUFFICIENT_THRESH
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
        return {"R_2": r_k[2], "A_mid": a_mid, "D_hole": None, "R_k": r_k, "suff_pairs": 0}
    up_m = np.zeros(256, dtype=bool)
    for s in range(256):
        for m in min_masks:
            if (s & m) == m:
                up_m[s] = True
                break
    d_hole = float(np.sum(up_m & (~suff)) / np.sum(up_m))
    return {"R_2": r_k[2], "A_mid": a_mid, "D_hole": d_hole, "R_k": r_k, "suff_pairs": int(np.sum(suff[POPCOUNT_8 == 2]))}


@torch.no_grad()
def run_aux_elastic_shock_5322_m2(
    x_feats: np.ndarray,
    y0: np.ndarray,
    y1: np.ndarray,
    t_x: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> dict[str, Any]:
    s21_dir = REPO_ROOT / "results/sprint21_colab/probe_d"
    finals = torch.load(s21_dir / "final_model_states.pt", map_location="cpu", weights_only=False)
    raw_npz = np.load(s21_dir / "raw_logits.npz")

    model = BinaryRoutingTransformer()
    model.load_state_dict(finals["seed_5322_M2_independent"])
    model.eval()

    x_t = torch.from_numpy(x_feats)
    masks = torch.tensor([[(m >> h) & 1 for h in range(8)] for m in range(256)], dtype=torch.float32)
    h_all = np.zeros((256, 256, 64), dtype=np.float64)
    for m in range(256):
        h_all[m] = model.forward_features(x_t, masks[m]).numpy().astype(np.float64)

    w_orig = model.head.weight.detach().numpy().astype(np.float64)
    b_orig = model.head.bias.detach().numpy().astype(np.float64)
    z_orig = np.einsum("mnd,cd->mnc", h_all, w_orig) + b_orig[None, None, :]
    recon_err = float(np.max(np.abs(z_orig - raw_npz["seed_5322_M2_independent"].astype(np.float64))))

    v1_orig = np.mean(((z_orig[:, :, 1] > 0.0).astype(np.int64)) == y1[None, :], axis=1)
    orig_coal = decompose_d_hole_and_r(v1_orig)

    # LOO Ridge on 28 pairs (train192)
    t_tr = t_x[train_idx]
    h_full_tr = h_all[255, train_idx]
    h_pairs_tr = [h_all[m, train_idx] for m in PAIR_MASKS]
    z1_pairs_loo = np.zeros((28, 256), dtype=np.float64)
    for i, m in enumerate(PAIR_MASKS):
        other = [h_pairs_tr[j] for j in range(28) if j != i]
        wi, bi = fit_weighted_ridge(h_full_tr, other, t_tr, ridge_lambda=RIDGE_LAMBDA)
        z1_pairs_loo[i] = h_all[m] @ wi + bi
    v1_pairs_loo = np.mean(((z1_pairs_loo > 0.0).astype(np.int64)) == y1[None, :], axis=1)
    loo_suff_pairs = int(np.sum(v1_pairs_loo >= SUFFICIENT_THRESH))

    # Single Fixed Head (14 even pairs + full, train192) applied to ALL 256 masks -> evaluates R_2, A_mid, D_hole
    even_tr = [h_pairs_tr[j] for j in EVEN_PAIR_POS]
    w_ev, b_ev = fit_weighted_ridge(h_full_tr, even_tr, t_tr, ridge_lambda=RIDGE_LAMBDA)
    z1_all_ev = np.einsum("mnd,d->mn", h_all, w_ev) + b_ev
    v1_all_ev = np.mean(((z1_all_ev > 0.0).astype(np.int64)) == y1[None, :], axis=1)
    ev_coal = decompose_d_hole_and_r(v1_all_ev)

    p0_te = (z_orig[255, test_idx, 0] > 0.0).astype(np.int64)
    p1_te_ev = (z1_all_ev[255, test_idx] > 0.0).astype(np.int64)
    full_te_both_ev = float(np.mean((p0_te == y0[test_idx]) & (p1_te_ev == y1[test_idx])))

    return {
        "state": "seed_5322_M2_independent",
        "logit_recon_err": recon_err,
        "ORIGINAL": orig_coal,
        "LOO_REFIT": {"suff_pairs": loo_suff_pairs, "R_2": float(loo_suff_pairs / 28.0)},
        "SINGLE_EVEN_HEAD_ALL256": {**ev_coal, "full_test64_both_acc": full_te_both_ev},
    }


def main() -> None:
    x_feats, y0, y1, t_x, train_idx, test_idx = build_task_x_data()
    t_tr = t_x[train_idx]

    # Synthetic LP controls (for R21-P01)
    syn_sep_h = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    syn_sep_t = np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float64)
    syn_xor_t = np.array([-1.0, 1.0, 1.0, -1.0], dtype=np.float64)
    lp_ctrl_sep = run_lp_separability(syn_sep_h, syn_sep_t)
    lp_ctrl_xor = run_lp_separability(syn_sep_h, syn_xor_t)

    in_dir = REPO_ROOT / "results/sprint20_colab/probe_d"
    feats_npz = np.load(in_dir / "pre_head_features.npz")
    logits_npz = np.load(in_dir / "raw_logits.npz")
    final_states = torch.load(in_dir / "final_model_states.pt", map_location="cpu", weights_only=False)

    state_keys = [
        f"seed_{seed}_{br}"
        for seed in (5321, 5322)
        for br in ("A_strong_all", "C_backbone_relief", "D_weak_all")
    ]

    max_recon_err = 0.0
    max_r2_diff = 0.0
    max_proj_err = 0.0
    state_reports: dict[str, Any] = {}

    for key in state_keys:
        h_29 = feats_npz[key].astype(np.float64)
        z_ref_29 = logits_npz[key][FEAT_MASKS].astype(np.float64)
        sd = final_states[key]
        w_orig = sd["head.weight"].detach().cpu().numpy().astype(np.float64)
        b_orig = sd["head.bias"].detach().cpu().numpy().astype(np.float64)

        z_recon_29 = np.einsum("mnd,cd->mnc", h_29, w_orig) + b_orig[None, None, :]
        recon_err = float(np.max(np.abs(z_recon_29 - z_ref_29)))
        max_recon_err = max(max_recon_err, recon_err)

        ref_r2 = float(np.mean(np.mean(((z_ref_29[1:, :, 1] > 0.0).astype(np.int64)) == y1[None, :], axis=1) >= SUFFICIENT_THRESH))
        rec_r2 = float(np.mean(np.mean(((z_recon_29[1:, :, 1] > 0.0).astype(np.int64)) == y1[None, :], axis=1) >= SUFFICIENT_THRESH))
        max_r2_diff = max(max_r2_diff, abs(ref_r2 - rec_r2))

        # Common Ridge head (full 0.5 + all 28 pairs 0.5, train192)
        h_full_tr = h_29[0, train_idx]
        h_pairs_tr = [h_29[1 + i, train_idx] for i in range(28)]
        w_comm, b_comm = fit_weighted_ridge(h_full_tr, h_pairs_tr, t_tr, ridge_lambda=RIDGE_LAMBDA)

        pair_entries: list[dict[str, Any]] = []
        for i, m in enumerate(PAIR_MASKS):
            h_s = h_29[1 + i]  # (256, 64)
            grp = pair_layer_group(m)
            q_map, rank_map, perr = compute_q_decode(h_s, t_x)
            max_proj_err = max(max_proj_err, perr)

            lp_status = run_lp_separability(h_s, t_x, time_limit=2.0)
            a_col_exact, a_col_approx, n_unique = collision_upper_bounds(h_s, y1)

            z_orig_s = z_recon_29[1 + i, :, 1]
            z_comm_s = h_s @ w_comm + b_comm
            w_spec, b_spec = fit_ridge_single(h_s[train_idx], t_tr, ridge_lambda=RIDGE_LAMBDA)
            z_spec_s = h_s @ w_spec + b_spec

            pair_entries.append({
                "mask_id": m,
                "heads": list(pair_head_indices(m)),
                "layer_group": grp,
                "Q_decode_primary": q_map["1e-06"],
                "Q_decode_sensitivity": q_map,
                "effective_svd_ranks": rank_map,
                "lp_status": lp_status,
                "A_collision_exact": a_col_exact,
                "A_collision_approx_1e5": a_col_approx,
                "unique_feature_rows": n_unique,
                "orig_head": eval_logit_vec(z_orig_s, y1, t_x, test_idx),
                "common_ridge": eval_logit_vec(z_comm_s, y1, t_x, test_idx),
                "pair_specific_ridge": eval_logit_vec(z_spec_s, y1, t_x, test_idx),
            })

        # Layerwise R2 summaries
        def group_r2(gname: str, field: str, acc_key: str) -> float:
            sub = [e for e in pair_entries if e["layer_group"] == gname]
            return float(np.mean([e[field][acc_key] >= SUFFICIENT_THRESH for e in sub]))

        l1_entries = [e for e in pair_entries if e["layer_group"] == "L1_only"]
        state_reports[key] = {
            "logit_recon_err": recon_err,
            "layerwise_R2_orig_all256": {
                "L0_only": group_r2("L0_only", "orig_head", "acc_all256"),
                "L1_only": group_r2("L1_only", "orig_head", "acc_all256"),
                "cross": group_r2("cross", "orig_head", "acc_all256"),
            },
            "layerwise_R2_pair_specific_test64": {
                "L0_only": group_r2("L0_only", "pair_specific_ridge", "acc_test64"),
                "L1_only": group_r2("L1_only", "pair_specific_ridge", "acc_test64"),
                "cross": group_r2("cross", "pair_specific_ridge", "acc_test64"),
            },
            "L1_only_summary": {
                "mean_Q_decode_1e6": float(np.mean([e["Q_decode_primary"] for e in l1_entries])),
                "max_Q_decode_1e6": float(np.max([e["Q_decode_primary"] for e in l1_entries])),
                "count_Q_le_010": int(sum(1 for e in l1_entries if e["Q_decode_primary"] <= 0.10)),
                "count_pair_specific_te64_ge95": int(sum(1 for e in l1_entries if e["pair_specific_ridge"]["acc_test64"] >= 0.95)),
                "lp_counts": {st: int(sum(1 for e in l1_entries if e["lp_status"] == st)) for st in ("FEASIBLE", "INFEASIBLE", "UNRESOLVED")},
                "mean_A_collision_exact": float(np.mean([e["A_collision_exact"] for e in l1_entries])),
            },
            "pairs": pair_entries,
        }

    # Score R21-P01, R21-P02, R21-P03
    p01_pass = bool(
        max_recon_err <= 1e-5
        and max_r2_diff <= 1e-12
        and max_proj_err <= 1e-10
        and lp_ctrl_sep == "FEASIBLE"
        and lp_ctrl_xor == "INFEASIBLE"
    )
    s5322_keys = ["seed_5322_A_strong_all", "seed_5322_C_backbone_relief", "seed_5322_D_weak_all"]
    p02_cnt = sum(state_reports[k]["L1_only_summary"]["count_Q_le_010"] for k in s5322_keys)
    p02_pass = bool(p02_cnt >= 12)
    p03_rec_per_state = {k: state_reports[k]["L1_only_summary"]["count_pair_specific_te64_ge95"] for k in s5322_keys}
    p03_pass = bool(all(v <= 1 for v in p03_rec_per_state.values()))

    # Auxiliary elastic-shock diagnostic (strictly independent of R21-P01..P03)
    aux_elastic = run_aux_elastic_shock_5322_m2(x_feats, y0, y1, t_x, train_idx, test_idx)

    out_dir = REPO_ROOT / "results/sprint22/probe_d"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "sprint22_d_representation_boundary_compiler.json"
    png_path = out_dir / "layerwise_representation_boundary_atlas.png"

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 21",
        "sprint": "Sprint 22",
        "probe": "Probe D (REPRESENTATION-BOUNDARY-COMPILER)",
        "timestamp_utc": utc_now_iso(),
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__},
        "calibration": {
            "max_logit_recon_err": max_recon_err,
            "max_r2_diff_vs_raw": max_r2_diff,
            "max_svd_proj_ortho_err": max_proj_err,
            "lp_control_separable": lp_ctrl_sep,
            "lp_control_xor": lp_ctrl_xor,
        },
        "states": state_reports,
        "predictions": {
            "R21-P01": {"category": "calibration", "status": "PASS" if p01_pass else "FALSIFIED", "pass": p01_pass},
            "R21-P02": {
                "category": "exploration",
                "status": "CONFIRMED" if p02_pass else "FALSIFIED",
                "pass": p02_pass,
                "s5322_l1_q_le_010_count": p02_cnt,
                "total_l1_conditions": 18,
            },
            "R21-P03": {
                "category": "exploration",
                "status": "CONFIRMED" if p03_pass else "FALSIFIED",
                "pass": p03_pass,
                "s5322_l1_pair_specific_recovered_by_state": p03_rec_per_state,
            },
        },
        "auxiliary_elastic_shock_5322_M2": aux_elastic,
    }
    save_json(payload, json_path)

    # Visualization: 2x3 grid of 8x8 head-pair matrices (upper triangle = Q_decode, lower triangle = pair-specific test64 acc, cell text = LP F/I)
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 9.5), dpi=160)
    for idx_k, key in enumerate(state_keys):
        ax = axes[idx_k // 3, idx_k % 3]
        mat = np.full((8, 8), np.nan, dtype=np.float64)
        lp_grid = [["" for _ in range(8)] for _ in range(8)]
        for e in state_reports[key]["pairs"]:
            h0, h1 = e["heads"]
            mat[h0, h1] = e["Q_decode_primary"]  # upper triangle: Q_decode
            mat[h1, h0] = e["pair_specific_ridge"]["acc_test64"]  # lower triangle: pair-specific test64 acc
            tag = "F" if e["lp_status"] == "FEASIBLE" else ("I" if e["lp_status"] == "INFEASIBLE" else "?")
            lp_grid[h0][h1] = f"{e['Q_decode_primary']:.2f}\n{tag}"
            lp_grid[h1][h0] = f"{e['pair_specific_ridge']['acc_test64']:.2f}"

        im = ax.imshow(mat, vmin=0.0, vmax=1.0, cmap="RdYlGn")
        for r in range(8):
            for c in range(8):
                if lp_grid[r][c]:
                    ax.text(c, r, lp_grid[r][c], ha="center", va="center", fontsize=6.0, color="black")
        # Layer boundary lines between L0 (0..3) and L1 (4..7)
        ax.axhline(3.5, color="navy", linewidth=1.8)
        ax.axvline(3.5, color="navy", linewidth=1.8)
        ax.set_xticks(range(8))
        ax.set_yticks(range(8))
        ax.set_xticklabels([f"L0h{i}" for i in range(4)] + [f"L1h{i}" for i in range(4)], fontsize=7, rotation=30)
        ax.set_yticklabels([f"L0h{i}" for i in range(4)] + [f"L1h{i}" for i in range(4)], fontsize=7)
        l1s = state_reports[key]["L1_only_summary"]
        ax.set_title(f"{key}\nL1 Q<=0.1: {l1s['count_Q_le_010']}/6 | Spec>=.95: {l1s['count_pair_specific_te64_ge95']}/6", fontsize=8.8)

    fig.suptitle("Project SPECTRA Sprint 22 — Layerwise Representation Boundary (Upper: Q_decode + LP F/I, Lower: Pair-Specific Ridge test64)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved JSON: {json_path}")
    print(f"Saved PNG:  {png_path}")
    print(f"R21-P01 (calibration): {payload['predictions']['R21-P01']['status']} (recon={max_recon_err:.2e}, r2_diff={max_r2_diff:.2e}, proj={max_proj_err:.2e}, LP={lp_ctrl_sep}/{lp_ctrl_xor})")
    print(f"R21-P02 (5322 L1 Q<=0.10 >=12/18): {payload['predictions']['R21-P02']['status']} ({p02_cnt}/18)")
    print(f"R21-P03 (5322 L1 pair-spec rec<=1 each): {payload['predictions']['R21-P03']['status']} ({p03_rec_per_state})")
    for key in state_keys:
        l1s = state_reports[key]["L1_only_summary"]
        lr_o = state_reports[key]["layerwise_R2_orig_all256"]
        print(
            f"  {key:28s}: L0/L1/X orig_R2={lr_o['L0_only']:.2f}/{lr_o['L1_only']:.2f}/{lr_o['cross']:.2f} | "
            f"L1 mean_Q={l1s['mean_Q_decode_1e6']:.4f} (max={l1s['max_Q_decode_1e6']:.4f}) | "
            f"LP={l1s['lp_counts']} | A_col={l1s['mean_A_collision_exact']:.4f}"
        )
    print("\n=== AUXILIARY ELASTIC SHOCK (5322 M2_independent) ===")
    print(
        f"  recon={aux_elastic['logit_recon_err']:.2e} | "
        f"ORIG: R2={aux_elastic['ORIGINAL']['suff_pairs']}/28 ({aux_elastic['ORIGINAL']['R_2']:.4f}), A_mid={aux_elastic['ORIGINAL']['A_mid']:.4f}, D_hole={aux_elastic['ORIGINAL']['D_hole']:.4f} | "
        f"LOO: R2={aux_elastic['LOO_REFIT']['suff_pairs']}/28 ({aux_elastic['LOO_REFIT']['R_2']:.4f}) | "
        f"SINGLE_EVEN_ALL256: R2={aux_elastic['SINGLE_EVEN_HEAD_ALL256']['suff_pairs']}/28 ({aux_elastic['SINGLE_EVEN_HEAD_ALL256']['R_2']:.4f}), "
        f"A_mid={aux_elastic['SINGLE_EVEN_HEAD_ALL256']['A_mid']:.4f}, D_hole={aux_elastic['SINGLE_EVEN_HEAD_ALL256']['D_hole']:.4f}, full_te={aux_elastic['SINGLE_EVEN_HEAD_ALL256']['full_test64_both_acc']:.4f}"
    )


if __name__ == "__main__":
    main()
