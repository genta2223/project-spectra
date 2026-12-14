"""Project SPECTRA — Sprint 25 CPU Experiment 1 (`EXACT-COALITION-WITNESS`):
Exact Rational Farkas Certification (Bareiss Fraction-Free Elimination), Mask-Family Localization,
Matched-Denominator Compatibility Tax Audit, and 29-Mask Soft-Margin Separation Test.

1) Loads `results/sprint20_colab/probe_d/pre_head_features.npz` (exact stored float32 -> exact IEEE
   dyadic rationals, zero rounding) and Sprint 24 certificates, verifying all 8 calibration guards (R24-P01).
2) Upgrades Sprint 24 numerical 65-constraint witnesses on `5322 A_strong_all` and `5322 C_backbone_relief`
   (SHARED_ALL, 29 masks) to EXACT zero-residual rational Farkas certificates (|W| <= 66, p >= 0, sum(p)=1,
   A_W^T p == 0 identically in `fractions.Fraction`) -> scores R24-P02 & saves `exact_coalition_certificates.json`.
3) Localizes incompatibility to a reduced mask family (<= 30 LP solves per state, fixed ascending order).
4) Audits SPECTRA-D-M05 Compatibility Tax with matched full-mask denominator.
5) Fits a single soft-margin Head strictly on train192 + all 29 masks (||u||_2 <= 1, squared-hinge mu=1e-3,
   full weight 1/2 + each pair 1/56, bit-0 fixed) -> scores R24-P03.
6) Runs auxiliary row-normalized LP on `5322 D_weak_all` (`auxiliary_5322_D_row_normalized_lp`).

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
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linprog, minimize
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.spectra_audit import save_json, utc_now_iso

POPCOUNT_8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)
PAIR_MASKS = [m for m in range(256) if POPCOUNT_8[m] == 2]
FEAT_MASKS = [255] + PAIR_MASKS  # 29 masks: 0=full, 1..28=pairs
L1_ONLY_PAIRS = [m for m in PAIR_MASKS if (m & 0x0F) == 0]
L0_ONLY_PAIRS = [m for m in PAIR_MASKS if (m & 0xF0) == 0]
L1_POS = [i for i, m in enumerate(PAIR_MASKS) if m in L1_ONLY_PAIRS]
MU_HINGE = 1e-3
SUFFICIENT_THRESH = 0.95


def build_task_x_split() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    y0 = np.zeros(256, dtype=np.int64)
    y1 = np.zeros(256, dtype=np.int64)
    t_x = np.zeros(256, dtype=np.float64)
    strata: dict[tuple[int, int, int], list[int]] = {}
    for idx in range(256):
        a, b = idx // 16, idx % 16
        a0, a1, b0 = a & 1, (a >> 1) & 1, b & 1
        y0[idx] = a0
        y1[idx] = a1 ^ b0
        t_x[idx] = -(1.0 if a1 == 0 else -1.0) * (1.0 if b0 == 0 else -1.0)
        strata.setdefault((a0, a1, b0), []).append(idx)

    rng = np.random.default_rng(202608)
    train_idx, test_idx = [], []
    for key in sorted(strata.keys()):
        bucket = np.array(strata[key], dtype=np.int64)
        rng.shuffle(bucket)
        train_idx.extend(bucket[:24].tolist())
        test_idx.extend(bucket[24:].tolist())
    return y0, y1, t_x, np.array(sorted(train_idx), dtype=np.int64), np.array(sorted(test_idx), dtype=np.int64)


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


def wolfe_mnp(a_mat: np.ndarray, max_iter: int = 800, tol: float = 1e-11) -> dict[str, Any]:
    i0 = int(np.argmin(np.sum(a_mat ** 2, axis=1)))
    s_idx = [i0]
    p = np.array([1.0], dtype=np.float64)
    for _ in range(max_iter):
        a_s = a_mat[s_idx]
        v = p @ a_s
        vn = float(np.linalg.norm(v))
        if vn <= 1e-12:
            return {"dual_norm": vn, "support_idx": list(s_idx), "support_weights": [float(w) for w in p], "v": v}
        dots = a_mat @ v
        j = int(np.argmin(dots))
        if (vn - float(dots[j] / vn)) <= tol or j in s_idx:
            return {"dual_norm": vn, "support_idx": list(s_idx), "support_weights": [float(w) for w in p], "v": v}
        s_idx.append(j)
        p = np.append(p, 0.0)
        for _minor in range(200):
            k = len(s_idx)
            a_s = a_mat[s_idx]
            kkt = np.zeros((k + 1, k + 1), dtype=np.float64)
            kkt[:k, :k] = a_s @ a_s.T + 1e-15 * np.eye(k)
            kkt[:k, k] = 1.0
            kkt[k, :k] = 1.0
            rhs = np.zeros(k + 1, dtype=np.float64)
            rhs[k] = 1.0
            try:
                w = np.linalg.solve(kkt, rhs)[:k]
            except np.linalg.LinAlgError:
                w = np.linalg.lstsq(kkt, rhs, rcond=None)[0][:k]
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
            th = min(max(float(np.min(p[neg][valid] / denom[valid])), 0.0), 1.0)
            p = p + th * (w - p)
            keep = p > 1e-14
            if not np.any(keep):
                keep[int(np.argmax(p))] = True
            s_idx = [s_idx[idx_k] for idx_k in range(k) if keep[idx_k]]
            p = p[keep]
            p = p / np.sum(p)
    v = p @ a_mat[s_idx]
    return {"dual_norm": float(np.linalg.norm(v)), "support_idx": list(s_idx), "support_weights": [float(w) for w in p], "v": v}


def float_matrix_to_exact_int_scaled(mat: np.ndarray) -> tuple[list[list[int]], int]:
    """Convert IEEE floats to exact integer matrix by multiplying by exact power-of-2 common denominator."""
    fracs = [[Fraction.from_float(float(v)) for v in row] for row in mat]
    max_den = max(f.denominator for row in fracs for f in row)
    # Every IEEE float has denominator 2^k, so max_den is exact LCM of all denominators
    int_mat = [[int(f.numerator * (max_den // f.denominator)) for f in row] for row in fracs]
    return int_mat, max_den


def bareiss_solve_exact(mat_int: list[list[int]], rhs_int: list[int]) -> list[Fraction] | None:
    """Exact fraction-free Bareiss Gaussian elimination for square n x n integer system M x = b.
    Returns exact list[Fraction] if nonsingular, else None.
    """
    n = len(mat_int)
    a = [list(row) + [rhs_int[i]] for i, row in enumerate(mat_int)]
    prev_piv = 1

    for k in range(n):
        # Find nonzero pivot
        piv_row = -1
        for i in range(k, n):
            if a[i][k] != 0:
                piv_row = i
                break
        if piv_row == -1:
            return None
        if piv_row != k:
            a[k], a[piv_row] = a[piv_row], a[k]

        piv = a[k][k]
        for i in range(k + 1, n):
            aik = a[i][k]
            for j in range(k + 1, n + 1):
                a[i][j] = (piv * a[i][j] - aik * a[k][j]) // prev_piv
            a[i][k] = 0
        prev_piv = piv

    # Exact back-substitution using Fractions
    det_val = a[n - 1][n - 1]
    if det_val == 0:
        return None
    x = [Fraction(0)] * n
    for i in range(n - 1, -1, -1):
        s = Fraction(a[i][n])
        for j in range(i + 1, n):
            s -= Fraction(a[i][j]) * x[j]
        x[i] = s / Fraction(a[i][i])
    return x


def verify_exact_rational_farkas(a_rows: np.ndarray, p_fracs: list[Fraction]) -> bool:
    """Independent exact Fraction verification of p >= 0, sum(p) == 1, A^T p == 0."""
    if any(pf < 0 for pf in p_fracs):
        return False
    if sum(p_fracs, Fraction(0)) != Fraction(1):
        return False
    n_rows, d = a_rows.shape
    for col in range(d):
        acc = Fraction(0)
        for r in range(n_rows):
            if p_fracs[r] != 0:
                acc += p_fracs[r] * Fraction.from_float(float(a_rows[r, col]))
        if acc != 0:
            return False
    return True


def attempt_exact_farkas_upgrade(
    a_all: np.ndarray,
    init_support: list[int],
    init_weights: list[float],
    max_candidates: int = 8,
) -> dict[str, Any]:
    """Upgrade a numerical witness to an EXACT zero-residual rational Farkas certificate (|W| <= d+1).
    First solves the Farkas primal LP (A^T p = 0, sum(p) = 1, p >= 0) with simplex (highs-ds) to obtain
    a basic feasible support of size <= d+1, then verifies exact zero residual via Bareiss elimination.
    """
    m, d = a_all.shape
    cand_supports: list[list[int]] = []

    # Primary: Simplex basic feasible solution for A^T p = 0, sum(p) = 1, p >= 0
    a_eq = np.vstack([a_all.T, np.ones((1, m), dtype=np.float64)])
    b_eq = np.zeros(d + 1, dtype=np.float64)
    b_eq[d] = 1.0
    res_f = linprog(np.zeros(m), A_eq=a_eq, b_eq=b_eq, bounds=(0.0, None), method="highs-ds", options={"time_limit": 8.0})
    if res_f.status == 0 and res_f.x is not None:
        nz = [int(i) for i in np.where(res_f.x > 1e-12)[0]]
        if 1 <= len(nz) <= d + 1:
            cand_supports.append(nz)

    if len(init_support) == d + 1:
        cand_supports.append(list(init_support))
    elif len(init_support) == d:
        v = np.array(init_weights, dtype=np.float64) @ a_all[init_support]
        dots = a_all @ v
        s_set = set(init_support)
        for j in np.argsort(dots):
            jj = int(j)
            if jj not in s_set:
                cand_supports.append(list(init_support) + [jj])
                if len(cand_supports) >= max_candidates + 1:
                    break
    else:
        cand_supports.append(list(init_support))

    for supp in cand_supports:
        k = len(supp)
        a_sub = a_all[supp]  # (k, d)
        if k == d + 1:
            # Square (d+1) x (d+1) system: [A_sub^T; 1^T] p = [0; 1]
            int_a, scale_den = float_matrix_to_exact_int_scaled(a_sub.T)  # d x (d+1)
            sys_mat = int_a + [[1] * (d + 1)]
            rhs = [0] * d + [1]
            sol = bareiss_solve_exact(sys_mat, rhs)
            if sol is not None and verify_exact_rational_farkas(a_sub, sol):
                # Drop exact zeros if any
                nz_idx = [i for i, pf in enumerate(sol) if pf > 0]
                supp_nz = [supp[i] for i in nz_idx]
                sol_nz = [sol[i] for i in nz_idx]
                if verify_exact_rational_farkas(a_all[supp_nz], sol_nz):
                    return {
                        "status": "EXACT",
                        "support_idx": supp_nz,
                        "weights_exact": sol_nz,
                        "residual_norm": 0.0,
                    }
        else:
            # For small k <= d (e.g. synthetic): find independent rows of A_sub^T + sum(p)=1
            int_a, _ = float_matrix_to_exact_int_scaled(a_sub.T)  # d x k
            # Build k x k square system from linearly independent rows + sum(p)=1
            sys_rows: list[list[int]] = [[1] * k]
            rhs = [1]
            # Use numpy rank selection for row indices
            a_t = a_sub.T
            chosen_r: list[int] = []
            cur_mat = np.ones((1, k), dtype=np.float64)
            for r_i in range(d):
                test_m = np.vstack([cur_mat, a_t[r_i : r_i + 1]])
                if np.linalg.matrix_rank(test_m) > cur_mat.shape[0]:
                    cur_mat = test_m
                    chosen_r.append(r_i)
                    sys_rows.append(int_a[r_i])
                    rhs.append(0)
                    if len(sys_rows) == k:
                        break
            if len(sys_rows) == k:
                sol = bareiss_solve_exact(sys_rows, rhs)
                if sol is not None and verify_exact_rational_farkas(a_sub, sol):
                    return {
                        "status": "EXACT",
                        "support_idx": supp,
                        "weights_exact": sol,
                        "residual_norm": 0.0,
                    }

    # Fallback: numerical residual
    res_num = float(np.linalg.norm(np.array(init_weights, dtype=np.float64) @ a_all[init_support]))
    return {
        "status": "NUMERICAL" if res_num <= 1e-6 else "UNRESOLVED",
        "support_idx": list(init_support),
        "weights_exact": None,
        "residual_norm": res_num,
    }


def build_constraint_matrix(h_29: np.ndarray, feat_indices: list[int], t_x: np.ndarray, input_indices: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int, float]]]:
    rows, meta = [], []
    for fi in feat_indices:
        mid = FEAT_MASKS[fi]
        hs = h_29[fi, input_indices]
        ht = np.hstack([hs, np.ones((len(input_indices), 1), dtype=np.float64)])
        ts = t_x[input_indices]
        rows.append(ts[:, None] * ht)
        for ii, tv in zip(input_indices.tolist(), ts.tolist()):
            meta.append((mid, ii, tv))
    return np.vstack(rows), meta


def fit_soft_margin_29mask(h_29: np.ndarray, t_x: np.ndarray, train_idx: np.ndarray, mu: float = MU_HINGE) -> tuple[np.ndarray, float, float]:
    """Minimize 0.5*L_full(u) + (1/56)*sum_pairs L_S(u) over ||u||_2 <= 1,
    where L_S(u) = mean_{x in train192} max(0, mu - a_{S,x}^T u)^2.
    """
    n_tr = len(train_idx)
    a_list = []
    w_list = []
    for fi in range(29):
        hs = h_29[fi, train_idx]
        ht = np.hstack([hs, np.ones((n_tr, 1), dtype=np.float64)])
        a_list.append(t_x[train_idx, None] * ht)
        w_list.append((0.5 if fi == 0 else (0.5 / 28.0)) / n_tr)

    a_all = np.vstack(a_list)  # (29*192, 65)
    weights = np.concatenate([np.full(n_tr, w, dtype=np.float64) for w in w_list])

    # Optimize over unit sphere u = v / ||v||_2 via L-BFGS-B with exact analytic gradient
    def obj_grad_sphere(v: np.ndarray) -> tuple[float, np.ndarray]:
        vn = float(np.linalg.norm(v))
        if vn < 1e-12:
            return 1e6, np.zeros_like(v)
        u = v / vn
        margins = a_all @ u
        viol = np.maximum(0.0, mu - margins)
        loss = float(np.dot(weights, viol ** 2))
        # dL/du = -2 * A^T (weights * viol)
        g_u = -2.0 * (a_all.T @ (weights * viol))
        # dL/dv = (g_u - (g_u . u) u) / vn
        g_v = (g_u - float(np.dot(g_u, u)) * u) / vn
        return loss, g_v

    # Initialize from weighted mean of constraints
    v0 = a_all.T @ weights
    v0 = v0 / max(float(np.linalg.norm(v0)), 1e-12)
    res = minimize(obj_grad_sphere, v0, jac=True, method="L-BFGS-B", options={"maxiter": 600, "ftol": 1e-15, "gtol": 1e-12})
    u_opt = res.x / max(float(np.linalg.norm(res.x)), 1e-12)
    final_loss, _ = obj_grad_sphere(u_opt)
    return u_opt[:64], float(u_opt[64]), final_loss


def run_synthetic_controls() -> dict[str, Any]:
    # 1. Exact separable
    h_sep = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    t_sep = np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float64)
    a_sep = t_sep[:, None] * np.hstack([h_sep, np.ones((4, 1))])
    lp_sep = run_lp_exact(a_sep)

    # 2. Exact incompatible -> EXACT rational certificate
    a_inf = np.vstack([a_sep, (-t_sep)[:, None] * np.hstack([h_sep, np.ones((4, 1))])])
    lp_inf = run_lp_exact(a_inf)
    mnp_inf = wolfe_mnp(a_inf)
    cert_inf = attempt_exact_farkas_upgrade(a_inf, mnp_inf["support_idx"], mnp_inf["support_weights"])

    # 3. Separation control: strictly infeasible yet >= 95% separable (100 points, 1 exact duplicate with flipped label)
    rng = np.random.default_rng(202625)
    x_pts = rng.normal(0.0, 1.0, size=(100, 2))
    x_pts[:, 0] = np.where(np.arange(100) < 50, -2.0 - np.abs(x_pts[:, 0]), 2.0 + np.abs(x_pts[:, 0]))
    t_pts = np.where(np.arange(100) < 50, -1.0, 1.0)
    x_pts[0] = x_pts[1]  # exact duplicate point in negative cluster
    t_pts[0] = 1.0       # opposite label on identical feature -> provably INFEASIBLE LP, yet 99% separable!
    a_cor = t_pts[:, None] * np.hstack([x_pts, np.ones((100, 1))])
    lp_cor = run_lp_exact(a_cor)
    acc_cor = float(np.mean((x_pts[:, 0] > 0.0) == (t_pts > 0.0)))

    passed = bool(
        lp_sep == "FEASIBLE"
        and lp_inf == "INFEASIBLE"
        and cert_inf["status"] == "EXACT"
        and cert_inf["residual_norm"] == 0.0
        and lp_cor == "INFEASIBLE"
        and acc_cor >= 0.95
    )
    return {
        "pass": passed,
        "exact_sep_lp": lp_sep,
        "exact_inf_lp": lp_inf,
        "exact_inf_cert_status": cert_inf["status"],
        "separation_ctrl_lp": lp_cor,
        "separation_ctrl_acc": acc_cor,
    }


def main() -> None:
    t0_all = time.perf_counter()
    y0, y1, t_x, train_idx, test_idx = build_task_x_split()
    all_idx = np.arange(256, dtype=np.int64)
    syn_ctrl = run_synthetic_controls()

    in_dir = REPO_ROOT / "results/sprint20_colab/probe_d"
    feats_npz = np.load(in_dir / "pre_head_features.npz")
    logits_npz = np.load(in_dir / "raw_logits.npz")
    final_states = torch.load(in_dir / "final_model_states.pt", map_location="cpu", weights_only=False)
    s24_json = json.loads((REPO_ROOT / "results/sprint24/probe_d/sprint24_d_shared_readout_certificate.json").read_text(encoding="utf-8"))
    s24_certs = json.loads((REPO_ROOT / "results/sprint24/probe_d/shared_readout_certificates.json").read_text(encoding="utf-8"))["certificates"]

    primary_keys = ["seed_5322_A_strong_all", "seed_5322_C_backbone_relief"]
    all_keys = ["seed_5322_A_strong_all", "seed_5322_C_backbone_relief", "seed_5322_D_weak_all", "seed_5321_A_strong_all"]
    l1_feat_indices = [1 + i for i in L1_POS]

    max_recon_err = 0.0
    hash_mismatches = 0
    exact_certs_export: dict[str, Any] = {}
    state_reports: dict[str, Any] = {}

    for key in all_keys:
        h_29_raw = feats_npz[key]
        h_dtype = str(h_29_raw.dtype)
        h_sha = hashlib.sha256(h_29_raw.tobytes()).hexdigest()
        if h_sha != s24_json["states"][key]["feature_sha256"]:
            hash_mismatches += 1

        h_29 = h_29_raw.astype(np.float64)
        z_ref_29 = logits_npz[key][FEAT_MASKS].astype(np.float64)
        sd = final_states[key]
        w_orig = sd["head.weight"].detach().cpu().numpy().astype(np.float64)
        b_orig = sd["head.bias"].detach().cpu().numpy().astype(np.float64)
        z_recon = np.einsum("mnd,cd->mnc", h_29, w_orig) + b_orig[None, None, :]
        max_recon_err = max(max_recon_err, float(np.max(np.abs(z_recon - z_ref_29))))

        # Obs 3: Matched-denominator Compatibility Tax (including full mask Gamma)
        a_full, _ = build_constraint_matrix(h_29, [0], t_x, all_idx)
        gamma_full = wolfe_mnp(a_full)["dual_norm"]
        min_l1_g = s24_json["states"][key]["min_indiv_L1_gamma"]
        min_l1_full_g = min(min_l1_g, gamma_full)
        g_shared_l1 = s24_json["states"][key]["shared_families"]["SHARED_L1"]["gamma"]
        g_shared_l1_full = s24_json["states"][key]["shared_families"]["SHARED_L1_FULL"]["gamma"]
        k_matched_l1 = float(g_shared_l1 / min_l1_g) if min_l1_g > 1e-12 else 0.0
        k_matched_l1_full = float(g_shared_l1_full / min_l1_full_g) if min_l1_full_g > 1e-12 else 0.0
        tax_l1_full = float(1.0 / k_matched_l1_full) if k_matched_l1_full > 1e-12 else None

        # Obs 1 & Obs 2: Exact rational Farkas upgrade + Mask-family localization on primary keys
        exact_cert_summary = None
        localization_summary = None
        if key in primary_keys:
            a_all29, meta29 = build_constraint_matrix(h_29, list(range(29)), t_x, all_idx)
            s24_w = s24_certs[f"{key}:SHARED_ALL"]["witness"]
            meta_to_row = {(m, ii): idx_r for idx_r, (m, ii, _) in enumerate(meta29)}
            init_supp = [meta_to_row[(e["mask_id"], e["input_id"])] for e in s24_w]
            init_wts = [float(e["weight"]) for e in s24_w]

            up = attempt_exact_farkas_upgrade(a_all29, init_supp, init_wts)
            used_masks = sorted({meta29[r][0] for r in up["support_idx"]})
            exact_cert_summary = {
                "status": up["status"],
                "support_size": len(up["support_idx"]),
                "distinct_mask_count": len(used_masks),
                "mask_ids": used_masks,
                "residual_norm": up["residual_norm"],
                "source_feature_hash": h_sha,
                "source_feature_dtype": h_dtype,
            }
            exact_certs_export[f"{key}:SHARED_ALL"] = {
                **exact_cert_summary,
                "entries": [
                    {
                        "mask_id": meta29[r][0],
                        "input_id": meta29[r][1],
                        "target_sign": meta29[r][2],
                        "p_num": str(up["weights_exact"][idx_w].numerator) if up["weights_exact"] is not None else None,
                        "p_den": str(up["weights_exact"][idx_w].denominator) if up["weights_exact"] is not None else None,
                    }
                    for idx_w, r in enumerate(up["support_idx"])
                ],
            }

            # Obs 2: Greedy mask-family reduction (fixed ascending order, <= 29 LP solves)
            active_masks = list(used_masks)
            lp_solves = 0
            for cand_m in list(used_masks):
                if len(active_masks) <= 2:
                    break
                trial_masks = [m for m in active_masks if m != cand_m]
                trial_fis = [FEAT_MASKS.index(m) for m in trial_masks]
                a_tr_m, _ = build_constraint_matrix(h_29, trial_fis, t_x, all_idx)
                lp_solves += 1
                if run_lp_exact(a_tr_m) == "INFEASIBLE":
                    active_masks = trial_masks

            # Exact rational check on reduced mask family
            red_fis = [FEAT_MASKS.index(m) for m in active_masks]
            a_red, meta_red = build_constraint_matrix(h_29, red_fis, t_x, all_idx)
            mnp_red = wolfe_mnp(a_red)
            up_red = attempt_exact_farkas_upgrade(a_red, mnp_red["support_idx"], mnp_red["support_weights"])

            localization_summary = {
                "lp_solves_used": lp_solves,
                "initial_distinct_masks": len(used_masks),
                "reduced_mask_count": len(active_masks),
                "reduced_mask_ids": active_masks,
                "has_full": (255 in active_masks),
                "count_L0_only": sum(1 for m in active_masks if m in L0_ONLY_PAIRS),
                "count_L1_only": sum(1 for m in active_masks if m in L1_ONLY_PAIRS),
                "count_cross": sum(1 for m in active_masks if m not in L0_ONLY_PAIRS and m not in L1_ONLY_PAIRS and m != 255),
                "reduced_exact_status": up_red["status"],
                "reduced_support_size": len(up_red["support_idx"]),
            }

        # Obs 4: Soft-margin 29-mask Head (train192 ONLY, mu=1e-3, ||u||_2 <= 1, bit-0 fixed)
        w_sm, b_sm, sm_loss = fit_soft_margin_29mask(h_29, t_x, train_idx, mu=MU_HINGE)
        z1_full_sm = h_29[0] @ w_sm + b_sm
        p0_te = (z_recon[0, test_idx, 0] > 0.0).astype(np.int64)
        p1_te = (z1_full_sm[test_idx] > 0.0).astype(np.int64)
        full_te_both = float(np.mean((p0_te == y0[test_idx]) & (p1_te == y1[test_idx])))

        z1_pairs_sm = np.einsum("mnd,d->mn", h_29[1:], w_sm) + b_sm
        p1_pairs_sm = (z1_pairs_sm > 0.0).astype(np.int64)
        v1_te_pairs = np.mean(p1_pairs_sm[:, test_idx] == y1[None, test_idx], axis=1)
        v1_all_pairs = np.mean(p1_pairs_sm == y1[None, :], axis=1)
        suff_te_cnt = int(np.sum(v1_te_pairs >= SUFFICIENT_THRESH))
        suff_all_cnt = int(np.sum(v1_all_pairs >= SUFFICIENT_THRESH))

        orig_suff = np.mean(((z_recon[1:, :, 1] > 0.0).astype(np.int64)) == y1[None, :], axis=1) >= SUFFICIENT_THRESH
        orig_pres = float(np.sum(orig_suff & (v1_all_pairs >= SUFFICIENT_THRESH)) / max(int(np.sum(orig_suff)), 1))

        state_reports[key] = {
            "source_feature_hash": h_sha,
            "source_feature_dtype": h_dtype,
            "compatibility_tax_audit": {
                "gamma_full": gamma_full,
                "min_indiv_L1_gamma": min_l1_g,
                "min_indiv_L1_full_gamma": min_l1_full_g,
                "K_compat_matched_L1": k_matched_l1,
                "K_compat_matched_L1_FULL": k_matched_l1_full,
                "T_compat_L1_FULL": tax_l1_full,
            },
            "exact_certificate": exact_cert_summary,
            "mask_localization": localization_summary,
            "soft_margin_29mask": {
                "train_loss": sm_loss,
                "full_test64_both_acc": full_te_both,
                "suff_pairs_test64": suff_te_cnt,
                "R_2_test64": float(suff_te_cnt / 28.0),
                "suff_pairs_all256": suff_all_cnt,
                "R_2_all256": float(suff_all_cnt / 28.0),
                "l1_suff_test64": int(sum(1 for i in L1_POS if v1_te_pairs[i] >= SUFFICIENT_THRESH)),
                "orig_suff_preservation_all256": orig_pres,
            },
        }

    # Auxiliary: Row-normalized LP on 5322 D_weak_all SHARED_ALL
    h_5322d = feats_npz["seed_5322_D_weak_all"].astype(np.float64)
    a_5322d, _ = build_constraint_matrix(h_5322d, list(range(29)), t_x, all_idx)
    row_norms = np.linalg.norm(a_5322d, axis=1, keepdims=True)
    a_5322d_norm = a_5322d / np.maximum(row_norms, 1e-12)
    lp_5322d_norm = run_lp_exact(a_5322d_norm)
    aux_5322d = {"state": "seed_5322_D_weak_all", "row_normalized_SHARED_ALL_lp": lp_5322d_norm}

    # Score R24-P01, R24-P02, R24-P03
    p01_pass = bool(max_recon_err <= 1e-5 and hash_mismatches == 0 and syn_ctrl["pass"])
    p02_statuses = {k: state_reports[k]["exact_certificate"]["status"] for k in primary_keys}
    p02_pass = bool(any(st == "EXACT" for st in p02_statuses.values()))
    p02_status = "CONFIRMED" if p02_pass else "UNRESOLVED"

    p03_hits = [
        k for k in primary_keys
        if state_reports[k]["soft_margin_29mask"]["full_test64_both_acc"] >= 0.95
        and state_reports[k]["soft_margin_29mask"]["suff_pairs_test64"] >= 26
    ]
    p03_pass = bool(len(p03_hits) >= 1)

    out_dir = REPO_ROOT / "results/sprint25/probe_d"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "sprint25_d_exact_coalition_witness.json"
    cert_path = out_dir / "exact_coalition_certificates.json"
    png_path = out_dir / "certified_coalition_compatibility_frontier.png"

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 24",
        "sprint": "Sprint 25",
        "probe": "Probe D (EXACT-COALITION-WITNESS)",
        "timestamp_utc": utc_now_iso(),
        "elapsed_sec": time.perf_counter() - t0_all,
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__},
        "calibration": {
            "max_recon_err": max_recon_err,
            "hash_mismatches": hash_mismatches,
            "synthetic_controls": syn_ctrl,
        },
        "states": state_reports,
        "auxiliary_5322_D_row_normalized_lp": aux_5322d,
        "predictions": {
            "R24-P01": {"category": "calibration", "status": "PASS" if p01_pass else "FALSIFIED", "pass": p01_pass},
            "R24-P02": {"category": "exploration", "status": p02_status, "pass": p02_pass, "cert_statuses": p02_statuses},
            "R24-P03": {"category": "exploration", "status": "CONFIRMED" if p03_pass else "FALSIFIED", "pass": p03_pass, "matching_states": p03_hits},
        },
    }
    save_json(payload, json_path)
    save_json({"project": "Project SPECTRA", "sprint": "Sprint 25", "exact_certificates": exact_certs_export}, cert_path)

    # Visualization: 1x2 figure (Left: Soft-margin 29-mask test64 R_2 vs exact SHARED_ALL feasibility; Right: Compatibility Tax T_compat)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0), dpi=160)
    labels = [k.replace("seed_", "").replace("_strong_all", "_A").replace("_backbone_relief", "_C").replace("_weak_all", "_D") for k in all_keys]
    x = np.arange(len(all_keys))

    ax0 = axes[0]
    sm_te = [state_reports[k]["soft_margin_29mask"]["R_2_test64"] for k in all_keys]
    sm_all = [state_reports[k]["soft_margin_29mask"]["R_2_all256"] for k in all_keys]
    w = 0.34
    ax0.bar(x - w / 2, sm_te, width=w, color="#2ca02c", label="Soft-Margin R_2 (test64)")
    ax0.bar(x + w / 2, sm_all, width=w, color="#1f77b4", label="Soft-Margin R_2 (all256)")
    ax0.axhline(26.0 / 28.0, color="red", linestyle="--", linewidth=1.0, label="26/28 threshold")
    for i, k in enumerate(all_keys):
        st = state_reports[k]["exact_certificate"]["status"] if state_reports[k]["exact_certificate"] else ("FEAS" if "5321" in k else aux_5322d["row_normalized_SHARED_ALL_lp"][:4])
        ax0.text(i, max(sm_te[i], sm_all[i]) + 0.02, f"{st}\n{state_reports[k]['soft_margin_29mask']['suff_pairs_test64']}/28", ha="center", fontsize=7.5)
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, fontsize=8.5)
    ax0.set_ylim(0, 1.15)
    ax0.set_ylabel("Pair Sufficiency Rate R_2")
    ax0.set_title("A. Soft-Margin 29-Mask Rescue vs Exact Infeasibility")
    ax0.legend(fontsize=7.5, loc="lower right")
    ax0.grid(axis="y", alpha=0.3)

    ax1 = axes[1]
    taxes = [state_reports[k]["compatibility_tax_audit"]["T_compat_L1_FULL"] or 0.0 for k in all_keys]
    ax1.bar(x, taxes, color=["#d62728", "#ff7f0e", "#9467bd", "#2ca02c"])
    ax1.set_yscale("log")
    for i, tv in enumerate(taxes):
        ax1.text(i, tv * 1.15, f"{tv:.1f}x", ha="center", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Compatibility Tax T_compat = 1 / K_compat (log)")
    ax1.set_title("B. Matched-Denominator Compatibility Tax (L1+full)")
    ax1.grid(axis="y", alpha=0.3)

    fig.suptitle("Project SPECTRA Sprint 25 — EXACT-COALITION-WITNESS Frontier", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved JSON: {json_path} ({payload['elapsed_sec']:.1f}s)")
    print(f"Saved CERT: {cert_path}")
    print(f"Saved PNG:  {png_path}")
    print(f"R24-P01 (calibration): {payload['predictions']['R24-P01']['status']} (recon={max_recon_err:.2e}, hash_mis={hash_mismatches}, syn={syn_ctrl})")
    print(f"R24-P02 (EXACT rational cert): {payload['predictions']['R24-P02']['status']} ({p02_statuses})")
    print(f"R24-P03 (Soft-margin 29-mask >=26/28): {payload['predictions']['R24-P03']['status']} ({p03_hits})")
    for k in all_keys:
        rep = state_reports[k]
        ct = rep["compatibility_tax_audit"]
        sm = rep["soft_margin_29mask"]
        print(
            f"  {k:28s}: T_compat={ct['T_compat_L1_FULL']:.2f}x (g_full={ct['gamma_full']:.3e}) | "
            f"SM29: full_te={sm['full_test64_both_acc']:.3f}, te64={sm['suff_pairs_test64']}/28, "
            f"all256={sm['suff_pairs_all256']}/28, L1_te={sm['l1_suff_test64']}/6, pres={sm['orig_suff_preservation_all256']:.3f}"
        )
        if rep["exact_certificate"]:
            ec, loc = rep["exact_certificate"], rep["mask_localization"]
            print(
                f"    EXACT={ec['status']} (|W|={ec['support_size']}, masks={ec['distinct_mask_count']}, res={ec['residual_norm']}) | "
                f"LOC: {loc['initial_distinct_masks']}->{loc['reduced_mask_count']} masks "
                f"(L0={loc['count_L0_only']}, L1={loc['count_L1_only']}, X={loc['count_cross']}, full={loc['has_full']}, red_exact={loc['reduced_exact_status']})"
            )
    print("AUX 5322 D row-normalized LP:", aux_5322d)


if __name__ == "__main__":
    main()
