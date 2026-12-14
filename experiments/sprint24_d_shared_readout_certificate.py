"""Project SPECTRA — Sprint 24 CPU Experiment 1 (`SHARED-READOUT-CERTIFICATE`):
Exact Shared-Readout LP Compatibility, Wolfe Minimum-Norm-Point Primal-Dual Margin Duality,
Caratheodory/Farkas Incompatibility Certificates, Train192 Max-Margin Rescue, and Auxiliary Checks.

1) Analyzes primary states `5322` x `[A_strong_all, C_backbone_relief, D_weak_all]` and positive
   control `5321 A_strong_all` in original common 65D augmented readout space [H_S(x), 1] (float64).
2) Solves oracle LP (all 256 inputs) + Wolfe MNP primal-dual margin Gamma(A) = min_{p in Delta} ||A^T p||_2
   for INDIVIDUAL L1 pairs, SHARED-L1 (6 pairs), SHARED-L1-FULL (7 masks), and SHARED-ALL (29 masks).
3) Extracts sparse Farkas incompatibility certificates (|W| <= 66) for INFEASIBLE families,
   classifying EXACT / NUMERICAL / UNRESOLVED, and saves `shared_readout_certificates.json`.
4) Evaluates strict train192-only Shared Max-Margin Head (and 7-mask Common Whitened Ridge) on
   L1-only 6 pairs + full (R23-P03), plus auxiliary cosine & Sprint 23 C_global_cap autonomy checks.
5) Verifies R23-P01 (calibration), scores R23-P02 & R23-P03, and renders
   `coalition_readout_compatibility_frontier.png`.

Strictly obeys `AST assert == 0`.
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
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
L1_ONLY_PAIRS = [m for m in PAIR_MASKS if (m & 0x0F) == 0]
L1_POS = [i for i, m in enumerate(PAIR_MASKS) if m in L1_ONLY_PAIRS]
EVEN_PAIR_POS = list(range(0, 28, 2))
ODD_PAIR_POS = list(range(1, 28, 2))
RIDGE_LAMBDA = 1e-3
PRIMARY_RTOL = 1e-6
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


def run_lp_exact(a_mat: np.ndarray, time_limit: float = 4.0) -> str:
    m, d = a_mat.shape
    res = linprog(np.zeros(d), A_ub=-a_mat, b_ub=-np.ones(m), bounds=(None, None), method="highs", options={"time_limit": time_limit})
    if res.status == 0 and res.x is not None:
        if float(np.min(a_mat @ res.x)) >= 1.0 - 1e-6:
            return "FEASIBLE"
        return "UNRESOLVED"
    if res.status == 2:
        return "INFEASIBLE"
    return "UNRESOLVED"


def wolfe_min_norm_point(a_mat: np.ndarray, max_iter: int = 800, tol: float = 1e-11) -> dict[str, Any]:
    """Wolfe's Minimum-Norm-Point algorithm for min_{p in Delta} ||A^T p||_2.
    Returns exact dual norm, primal unit vector u = v/||v||, primal-dual gap, and sparse corral S (|S| <= d+1).
    """
    norms_sq = np.sum(a_mat ** 2, axis=1)
    i0 = int(np.argmin(norms_sq))
    s_idx = [i0]
    p = np.array([1.0], dtype=np.float64)

    for _ in range(max_iter):
        a_s = a_mat[s_idx]  # (k, d)
        v = p @ a_s  # (d,)
        v_norm = float(np.linalg.norm(v))
        if v_norm <= 1e-12:
            return {
                "dual_norm": v_norm,
                "primal_margin": 0.0,
                "pd_gap": v_norm,
                "u_primal": None,
                "support_idx": list(s_idx),
                "support_weights": [float(w) for w in p],
                "residual_norm": v_norm,
            }

        dots = a_mat @ v
        j_star = int(np.argmin(dots))
        primal_m = float(dots[j_star] / v_norm)
        gap = v_norm - primal_m
        if gap <= tol or j_star in s_idx:
            return {
                "dual_norm": v_norm,
                "primal_margin": primal_m,
                "pd_gap": max(0.0, gap),
                "u_primal": v / v_norm,
                "support_idx": list(s_idx),
                "support_weights": [float(w) for w in p],
                "residual_norm": v_norm,
            }

        s_idx.append(j_star)
        p = np.append(p, 0.0)

        # Minor cycle: affine minimizer -> project back to simplex if needed
        for _minor in range(200):
            k = len(s_idx)
            a_s = a_mat[s_idx]
            gram = a_s @ a_s.T
            kkt = np.zeros((k + 1, k + 1), dtype=np.float64)
            kkt[:k, :k] = gram + 1e-15 * np.eye(k)
            kkt[:k, k] = 1.0
            kkt[k, :k] = 1.0
            rhs = np.zeros(k + 1, dtype=np.float64)
            rhs[k] = 1.0
            try:
                sol = np.linalg.solve(kkt, rhs)
                w = sol[:k]
            except np.linalg.LinAlgError:
                sol, _, _, _ = np.linalg.lstsq(kkt, rhs, rcond=None)
                w = sol[:k]

            if np.all(w > 1e-14):
                p = w / np.sum(w)
                break

            neg = w <= 1e-14
            denom = p[neg] - w[neg]
            valid = denom > 1e-15
            if not np.any(valid):
                p = np.maximum(p, 0.0)
                p = p / np.sum(p)
                break
            theta = float(np.min(p[neg][valid] / denom[valid]))
            theta = min(max(theta, 0.0), 1.0)
            p = p + theta * (w - p)
            keep = p > 1e-14
            if not np.any(keep):
                keep[int(np.argmax(p))] = True
            s_idx = [s_idx[idx_k] for idx_k in range(k) if keep[idx_k]]
            p = p[keep]
            p = p / np.sum(p)

    a_s = a_mat[s_idx]
    v = p @ a_s
    v_norm = float(np.linalg.norm(v))
    primal_m = float(np.min(a_mat @ (v / v_norm))) if v_norm > 1e-12 else 0.0
    return {
        "dual_norm": v_norm,
        "primal_margin": primal_m,
        "pd_gap": max(0.0, v_norm - primal_m),
        "u_primal": (v / v_norm) if v_norm > 1e-12 else None,
        "support_idx": list(s_idx),
        "support_weights": [float(w) for w in p],
        "residual_norm": v_norm,
    }


def verify_farkas_certificate_status(a_mat: np.ndarray, mnp: dict[str, Any]) -> tuple[str, float]:
    """Classify Farkas certificate as EXACT (exact rational check on small support), NUMERICAL, or UNRESOLVED."""
    s_idx = mnp["support_idx"]
    w = np.array(mnp["support_weights"], dtype=np.float64)
    res_norm = float(np.linalg.norm(w @ a_mat[s_idx]))
    # Attempt exact rational verification if support is small and exact system has rational zero
    if len(s_idx) <= 66 and res_norm <= 1e-10:
        # Check exact rational linear combination with Fraction.from_float
        a_sub = a_mat[s_idx]
        zero_exact = True
        for col in range(a_sub.shape[1]):
            acc = Fraction(0)
            for r_i, wi in enumerate(w):
                acc += Fraction.from_float(float(wi)) * Fraction.from_float(float(a_sub[r_i, col]))
            if acc != 0:
                zero_exact = False
                break
        if zero_exact:
            return "EXACT", 0.0
    if res_norm <= 1e-6:
        return "NUMERICAL", res_norm
    return "UNRESOLVED", res_norm


def build_constraint_matrix(h_29: np.ndarray, feat_indices: list[int], t_x: np.ndarray, input_indices: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int, float]]]:
    rows = []
    meta = []
    for fi in feat_indices:
        mid = FEAT_MASKS[fi]
        hs = h_29[fi, input_indices]
        ones = np.ones((len(input_indices), 1), dtype=np.float64)
        ht = np.hstack([hs, ones])
        ts = t_x[input_indices]
        rows.append(ts[:, None] * ht)
        for ii, tv in zip(input_indices.tolist(), ts.tolist()):
            meta.append((mid, ii, tv))
    return np.vstack(rows), meta


def run_synthetic_shared_controls() -> dict[str, Any]:
    # 1. Shared feasible: 2 masks agree on x0 > 0.5
    h_base = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    t_pos = np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float64)
    ht = np.hstack([h_base, np.ones((4, 1))])
    a_feas = np.vstack([t_pos[:, None] * ht, t_pos[:, None] * (ht * 1.2)])
    lp_f = run_lp_exact(a_feas)
    mnp_f = wolfe_min_norm_point(a_feas)

    # 2. Shared infeasible: mask 1 wants +t_pos, mask 2 wants -t_pos on identical features
    a_inf = np.vstack([t_pos[:, None] * ht, (-t_pos)[:, None] * ht])
    lp_i = run_lp_exact(a_inf)
    mnp_i = wolfe_min_norm_point(a_inf)
    cert_st, cert_res = verify_farkas_certificate_status(a_inf, mnp_i)

    passed = bool(
        lp_f == "FEASIBLE"
        and lp_i == "INFEASIBLE"
        and mnp_f["pd_gap"] <= 1e-8
        and mnp_i["dual_norm"] <= 1e-8
    )
    return {
        "pass": passed,
        "feasible_lp": lp_f,
        "feasible_gamma": mnp_f["dual_norm"],
        "feasible_pd_gap": mnp_f["pd_gap"],
        "infeasible_lp": lp_i,
        "infeasible_dual_norm": mnp_i["dual_norm"],
        "infeasible_cert_status": cert_st,
        "infeasible_cert_res": cert_res,
    }


def fit_7mask_common_whitened(h_29: np.ndarray, feat_indices: list[int], t_x: np.ndarray, train_idx: np.ndarray) -> tuple[np.ndarray, float]:
    n_tr = len(train_idx)
    t_tr = t_x[train_idx]
    w_each = 1.0 / len(feat_indices)
    h_list = [(w_each, h_29[fi, train_idx]) for fi in feat_indices]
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
    w_z = (inv_sqrt * (vr.T @ xty)) / (1.0 + RIDGE_LAMBDA)
    w_orig = vr @ (inv_sqrt * w_z)
    b_orig = t_mean - float(mu @ w_orig)
    return w_orig, b_orig


def pair_whitened_direction(h_tr: np.ndarray, t_tr: np.ndarray) -> np.ndarray:
    n_tr = len(t_tr)
    mu = h_tr.mean(axis=0)
    xc = h_tr - mu
    tc = t_tr - float(t_tr.mean())
    _, s, vt = np.linalg.svd(xc, full_matrices=False)
    r = int(np.sum(s > PRIMARY_RTOL * s[0]))
    vr = vt[:r].T
    inv_sc = math.sqrt(n_tr) / s[:r]
    z_tr = (xc @ vr) * inv_sc[None, :]
    w_z = (z_tr.T @ tc) / (n_tr * (1.0 + RIDGE_LAMBDA))
    return vr @ (inv_sc * w_z)


# Minimal model for auxiliary Sprint 23 C_global_cap autonomy check
class RoutingBlock(nn.Module):
    def __init__(self, d_model: int = 64, n_heads: int = 4) -> None:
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
def run_aux_s23_global_cap(x_feats: np.ndarray, y1: np.ndarray, t_x: np.ndarray, train_idx: np.ndarray) -> dict[str, Any]:
    s23_dir = REPO_ROOT / "results/sprint23_colab/probe_d"
    finals = torch.load(s23_dir / "final_model_states.pt", map_location="cpu", weights_only=False)
    model = BinaryRoutingTransformer()
    model.load_state_dict(finals["seed_5321_C_global_cap"])
    model.eval()
    x_t = torch.from_numpy(x_feats)
    masks = torch.tensor([[(m >> h) & 1 for h in range(8)] for m in range(256)], dtype=torch.float32)
    h_all = np.zeros((256, 256, 64), dtype=np.float64)
    for m in range(256):
        h_all[m] = model.forward_features(x_t, masks[m]).numpy().astype(np.float64)
    w0 = model.head.weight[1].detach().numpy().astype(np.float64)
    b0 = float(model.head.bias[1].detach().item())
    z_orig = np.einsum("mnd,d->mn", h_all, w0) + b0

    t_tr = t_x[train_idx]
    ones = np.ones((len(train_idx), 1), dtype=np.float64)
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

    def summ(z: np.ndarray) -> dict[str, float]:
        suff = np.mean(((z > 0.0).astype(np.int64)) == y1[None, :], axis=1) >= SUFFICIENT_THRESH
        r_k = [float(np.sum(suff[POPCOUNT_8 == k]) / COMB_8[k]) for k in range(9)]
        return {"R_1": r_k[1], "R_2": r_k[2], "A_mid": float((r_k[4] + r_k[5] + r_k[6]) / 3.0), "mask_15_FSNR": fsnr_single(z[15], t_x)}

    return {"state": "seed_5321_C_global_cap", "ORIGINAL": summ(z_orig), "SINGLE_EVEN_HEAD": summ(z_ref)}


def main() -> None:
    x_feats, y0, y1, t_x, train_idx, test_idx = build_task_x_data()
    all_idx = np.arange(256, dtype=np.int64)
    syn_ctrl = run_synthetic_shared_controls()

    in_dir = REPO_ROOT / "results/sprint20_colab/probe_d"
    feats_npz = np.load(in_dir / "pre_head_features.npz")
    logits_npz = np.load(in_dir / "raw_logits.npz")
    final_states = torch.load(in_dir / "final_model_states.pt", map_location="cpu", weights_only=False)
    s22_cpu = json.loads((REPO_ROOT / "results/sprint22/probe_d/sprint22_d_representation_boundary_compiler.json").read_text(encoding="utf-8"))

    target_keys = [
        "seed_5322_A_strong_all",
        "seed_5322_C_backbone_relief",
        "seed_5322_D_weak_all",
        "seed_5321_A_strong_all",
    ]

    l1_feat_indices = [1 + i for i in L1_POS]
    l1_full_feat_indices = [0] + l1_feat_indices
    all29_feat_indices = list(range(29))

    max_recon_err = 0.0
    s22_lp_mismatches = 0
    monotonicity_violations = 0
    state_reports: dict[str, Any] = {}
    certificates_export: dict[str, Any] = {}
    aux_cosines: dict[str, Any] = {}

    for key in target_keys:
        h_29_f32 = feats_npz[key]
        h_sha = hashlib.sha256(h_29_f32.tobytes()).hexdigest()
        h_29 = h_29_f32.astype(np.float64)
        z_ref_29 = logits_npz[key][FEAT_MASKS].astype(np.float64)
        sd = final_states[key]
        w_orig = sd["head.weight"].detach().cpu().numpy().astype(np.float64)
        b_orig = sd["head.bias"].detach().cpu().numpy().astype(np.float64)
        z_recon = np.einsum("mnd,cd->mnc", h_29, w_orig) + b_orig[None, None, :]
        max_recon_err = max(max_recon_err, float(np.max(np.abs(z_recon - z_ref_29))))

        # 1. Individual L1 pair LPs & margins (cross-check against Sprint 22)
        s22_lp_map = {e["mask_id"]: e["lp_status"] for e in s22_cpu["states"][key]["pairs"]}
        indiv_l1: dict[str, Any] = {}
        for fi in l1_feat_indices:
            mid = FEAT_MASKS[fi]
            a_i, _ = build_constraint_matrix(h_29, [fi], t_x, all_idx)
            lp_st = run_lp_exact(a_i)
            if lp_st != s22_lp_map[mid]:
                s22_lp_mismatches += 1
            mnp_i = wolfe_min_norm_point(a_i)
            indiv_l1[str(mid)] = {"lp_status": lp_st, "gamma": mnp_i["dual_norm"], "pd_gap": mnp_i["pd_gap"]}

        min_indiv_gamma = min(v["gamma"] for v in indiv_l1.values())

        # 2. Shared families: SHARED-L1, SHARED-L1-FULL, SHARED-ALL
        shared_fams: dict[str, Any] = {}
        for fname, findices in [
            ("SHARED_L1", l1_feat_indices),
            ("SHARED_L1_FULL", l1_full_feat_indices),
            ("SHARED_ALL", all29_feat_indices),
        ]:
            a_f, meta_f = build_constraint_matrix(h_29, findices, t_x, all_idx)
            lp_st = run_lp_exact(a_f)
            mnp_f = wolfe_min_norm_point(a_f)
            gamma_f = mnp_f["dual_norm"] if lp_st == "FEASIBLE" else 0.0
            k_compat = float(gamma_f / min_indiv_gamma) if (lp_st == "FEASIBLE" and min_indiv_gamma > 1e-12) else 0.0
            if fname in ("SHARED_L1", "SHARED_L1_FULL") and gamma_f > min_indiv_gamma + 1e-7:
                monotonicity_violations += 1

            cert_info = None
            if lp_st == "INFEASIBLE":
                c_st, c_res = verify_farkas_certificate_status(a_f, mnp_f)
                witness = [
                    {
                        "mask_id": meta_f[r_idx][0],
                        "input_id": meta_f[r_idx][1],
                        "target_sign": meta_f[r_idx][2],
                        "weight": float(wt),
                    }
                    for r_idx, wt in zip(mnp_f["support_idx"], mnp_f["support_weights"])
                ]
                cert_info = {
                    "status": c_st,
                    "residual_norm": c_res,
                    "support_size": len(witness),
                    "feature_sha256": h_sha,
                }
                certificates_export[f"{key}:{fname}"] = {**cert_info, "witness": witness}

            shared_fams[fname] = {
                "lp_status": lp_st,
                "gamma": gamma_f,
                "dual_norm": mnp_f["dual_norm"],
                "pd_gap": mnp_f["pd_gap"],
                "K_compat": k_compat,
                "certificate": cert_info,
            }

        # 3. Strict Train192-only Shared Max-Margin Head (SHARED_L1_FULL) + 7-mask Common Whitened comparison
        a_tr7, _ = build_constraint_matrix(h_29, l1_full_feat_indices, t_x, train_idx)
        lp_tr7 = run_lp_exact(a_tr7)
        mnp_tr7 = wolfe_min_norm_point(a_tr7)
        if lp_tr7 == "FEASIBLE" and mnp_tr7["u_primal"] is not None:
            u_mm = mnp_tr7["u_primal"]
            w_mm, b_mm = u_mm[:64], float(u_mm[64])
        else:
            # Soft fallback: 7-mask common whitened ridge if train192 itself is infeasible
            w_mm, b_mm = fit_7mask_common_whitened(h_29, l1_full_feat_indices, t_x, train_idx)

        w_cw7, b_cw7 = fit_7mask_common_whitened(h_29, l1_full_feat_indices, t_x, train_idx)

        def eval_7mask_head(w_h: np.ndarray, b_h: float) -> dict[str, Any]:
            z1_full = h_29[0] @ w_h + b_h
            p0_te = (z_recon[0, test_idx, 0] > 0.0).astype(np.int64)
            p1_te = (z1_full[test_idx] > 0.0).astype(np.int64)
            full_te = float(np.mean((p0_te == y0[test_idx]) & (p1_te == y1[test_idx])))
            l1_te_accs = {}
            for fi in l1_feat_indices:
                z_m = h_29[fi] @ w_h + b_h
                l1_te_accs[str(FEAT_MASKS[fi])] = float(np.mean(((z_m[test_idx] > 0.0).astype(np.int64)) == y1[test_idx]))
            l1_rec = sum(1 for v in l1_te_accs.values() if v >= SUFFICIENT_THRESH)
            return {
                "full_test64_both_acc": full_te,
                "l1_recovered_te64_ge95": l1_rec,
                "l1_mean_test64_acc": float(np.mean(list(l1_te_accs.values()))),
                "l1_per_pair_test64": l1_te_accs,
            }

        mm_eval = eval_7mask_head(w_mm, b_mm)
        cw7_eval = eval_7mask_head(w_cw7, b_cw7)

        state_reports[key] = {
            "feature_sha256": h_sha,
            "min_indiv_L1_gamma": min_indiv_gamma,
            "individual_L1": indiv_l1,
            "shared_families": shared_fams,
            "train192_shared_L1_full_lp": lp_tr7,
            "train192_max_margin_head": mm_eval,
            "train192_common_whitened_7mask": cw7_eval,
        }

        # Auxiliary cosine similarity among pair-specific whitened directions on 5322 C, D
        if key in ("seed_5322_C_backbone_relief", "seed_5322_D_weak_all"):
            dirs = [pair_whitened_direction(h_29[fi, train_idx], t_x[train_idx]) for fi in l1_feat_indices]
            dirs_u = [d / max(float(np.linalg.norm(d)), 1e-12) for d in dirs]
            w_full_u = w_orig[1] / max(float(np.linalg.norm(w_orig[1])), 1e-12)
            pair_cos = [float(np.dot(dirs_u[i], dirs_u[j])) for i in range(6) for j in range(i + 1, 6)]
            full_cos = [float(np.dot(d, w_full_u)) for d in dirs_u]
            aux_cosines[key] = {
                "mean_l1_pairwise_cos": float(np.mean(pair_cos)),
                "min_l1_pairwise_cos": float(np.min(pair_cos)),
                "max_l1_pairwise_cos": float(np.max(pair_cos)),
                "mean_cos_with_orig_head": float(np.mean(full_cos)),
            }

    # Score R23-P01, R23-P02, R23-P03
    p01_pass = bool(
        max_recon_err <= 1e-5
        and s22_lp_mismatches == 0
        and monotonicity_violations == 0
        and syn_ctrl["pass"]
    )
    cd_keys = ["seed_5322_C_backbone_relief", "seed_5322_D_weak_all"]
    p02_statuses = {k: state_reports[k]["shared_families"]["SHARED_L1_FULL"]["lp_status"] for k in cd_keys}
    p02_pass = bool(any(st == "INFEASIBLE" for st in p02_statuses.values()))

    p03_rescued = {
        k: bool(
            state_reports[k]["train192_max_margin_head"]["full_test64_both_acc"] >= 0.95
            and state_reports[k]["train192_max_margin_head"]["l1_recovered_te64_ge95"] >= 4
        )
        for k in cd_keys
    }
    p03_pass = bool(not any(p03_rescued.values()))

    aux_s23 = run_aux_s23_global_cap(x_feats, y1, t_x, train_idx)

    out_dir = REPO_ROOT / "results/sprint24/probe_d"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "sprint24_d_shared_readout_certificate.json"
    cert_path = out_dir / "shared_readout_certificates.json"
    png_path = out_dir / "coalition_readout_compatibility_frontier.png"

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 23",
        "sprint": "Sprint 24",
        "probe": "Probe D (SHARED-READOUT-CERTIFICATE)",
        "timestamp_utc": utc_now_iso(),
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__},
        "calibration": {
            "max_recon_err": max_recon_err,
            "s22_lp_mismatches": s22_lp_mismatches,
            "monotonicity_violations": monotonicity_violations,
            "synthetic_shared_controls": syn_ctrl,
        },
        "states": state_reports,
        "predictions": {
            "R23-P01": {"category": "calibration", "status": "PASS" if p01_pass else "FALSIFIED", "pass": p01_pass},
            "R23-P02": {"category": "exploration", "status": "CONFIRMED" if p02_pass else "FALSIFIED", "pass": p02_pass, "shared_l1_full_lp": p02_statuses},
            "R23-P03": {"category": "exploration", "status": "CONFIRMED" if p03_pass else "FALSIFIED", "pass": p03_pass, "max_margin_rescued": p03_rescued},
        },
        "auxiliary_pair_direction_cosine": aux_cosines,
        "auxiliary_s23_global_cap_autonomy": aux_s23,
    }
    save_json(payload, json_path)
    save_json({"project": "Project SPECTRA", "sprint": "Sprint 24", "certificates": certificates_export}, cert_path)

    # Visualization: coalition_readout_compatibility_frontier.png
    fig, ax = plt.subplots(figsize=(8.2, 6.2), dpi=160)
    colors = {"seed_5322_A_strong_all": "#d62728", "seed_5322_C_backbone_relief": "#ff7f0e", "seed_5322_D_weak_all": "#9467bd", "seed_5321_A_strong_all": "#2ca02c"}
    markers = {"SHARED_L1": "o", "SHARED_L1_FULL": "s", "SHARED_ALL": "^"}
    max_x = 0.0
    for key in target_keys:
        rep = state_reports[key]
        x_val = rep["min_indiv_L1_gamma"]
        max_x = max(max_x, x_val)
        mm = rep["train192_max_margin_head"]
        for fname in ("SHARED_L1", "SHARED_L1_FULL", "SHARED_ALL"):
            sf = rep["shared_families"][fname]
            y_val = sf["gamma"]
            ax.scatter(x_val, y_val, color=colors[key], marker=markers[fname], s=85, edgecolors="black", linewidths=0.7,
                       label=f"{key.replace('seed_', '')} {fname} ({sf['lp_status'][:4]})")
            if fname == "SHARED_L1_FULL":
                ax.annotate(f"{key.replace('seed_', '')}\n{sf['lp_status']} | MM:{mm['l1_recovered_te64_ge95']}/6",
                            (x_val, y_val), textcoords="offset points", xytext=(6, 5), fontsize=7.2)
    lim = max(max_x * 1.15, 0.05)
    ax.plot([0, lim], [0, lim], linestyle="--", color="gray", linewidth=1.1, label="Gamma_shared = min Gamma_indiv")
    ax.set_xlim(-0.002, lim)
    ax.set_ylim(-0.005, lim)
    ax.set_xlabel("Min Individual L1 Pair Normalized Margin min_S Gamma(A_S)")
    ax.set_ylabel("Shared Coalition Normalized Margin Gamma(A_F)")
    ax.set_title("Project SPECTRA Sprint 24 — Coalition Readout Compatibility Frontier (T01/T03)")
    ax.legend(fontsize=6.5, loc="upper left", ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved JSON: {json_path}")
    print(f"Saved CERT: {cert_path}")
    print(f"Saved PNG:  {png_path}")
    print(f"R23-P01 (calibration): {payload['predictions']['R23-P01']['status']} (recon={max_recon_err:.2e}, s22_mis={s22_lp_mismatches}, mono_viol={monotonicity_violations}, syn_pd={syn_ctrl['feasible_pd_gap']:.2e})")
    print(f"R23-P02 (5322 C/D SHARED_L1_FULL INFEASIBLE): {payload['predictions']['R23-P02']['status']} ({p02_statuses})")
    print(f"R23-P03 (5322 C/D train192 MM cannot rescue): {payload['predictions']['R23-P03']['status']} ({p03_rescued})")
    for key in target_keys:
        rep = state_reports[key]
        sf = rep["shared_families"]
        mm = rep["train192_max_margin_head"]
        cw = rep["train192_common_whitened_7mask"]
        print(
            f"  {key:28s}: min_indiv_G={rep['min_indiv_L1_gamma']:.4e} | "
            f"L1={sf['SHARED_L1']['lp_status']} (G={sf['SHARED_L1']['gamma']:.3e}, K={sf['SHARED_L1']['K_compat']:.3f}) | "
            f"L1+F={sf['SHARED_L1_FULL']['lp_status']} (G={sf['SHARED_L1_FULL']['gamma']:.3e}, K={sf['SHARED_L1_FULL']['K_compat']:.3f}, cert={sf['SHARED_L1_FULL']['certificate']}) | "
            f"ALL={sf['SHARED_ALL']['lp_status']} | MM_te: L1={mm['l1_recovered_te64_ge95']}/6 (mean={mm['l1_mean_test64_acc']:.3f}, full={mm['full_test64_both_acc']:.3f}) | CW7: L1={cw['l1_recovered_te64_ge95']}/6"
        )
    print("AUX COSINES:", aux_cosines)
    print("AUX S23 GLOBAL CAP:", aux_s23)


if __name__ == "__main__":
    main()
