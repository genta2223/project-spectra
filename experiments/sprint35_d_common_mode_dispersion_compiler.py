"""Project SPECTRA — Sprint 35 CPU Experiment (`COMMON-MODE-DISPERSION-COMPILER`):
Exact Rational Common-Mode & Orthogonal Dispersion Factorization of Q (M41, M42),
Exact Rational Weighted Variance Decomposition of C_0 (M43),
SVD Gap Verification for INCIDENCE_MEAN (R34-P03),
M45/M46 Margin-Reserve Lower Bounds & Perturbation Radius Verification on Archived Cubes,
and CPU Pre-Check of R34-P04 (`5332 K` Full-Retained rho_100 Drop).

All M41..M43 identities, orthogonal dispersion Delta_perp, weighted energy ratios,
R34-P02 inequality, and strict positive-margin counts (>= 244/256) are evaluated
in exact rational arithmetic (`fractions.Fraction`). SVD spectrum diagnostics use `float64`.

Strictly obeys `AST assert == 0` and CPU budget <= 120s.
"""

from __future__ import annotations

from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common.spectra_audit import save_json

S29_GPU_DIR = REPO_ROOT / "results/sprint29_colab/probe_d"
S34_GPU_DIR = REPO_ROOT / "results/sprint34_colab/probe_d"
OUT_DIR = REPO_ROOT / "results/sprint35/probe_d"
SCORECARD_PATH = REPO_ROOT / "results/sprint35/round34_full_scorecard.json"

FIXED_6_PAIRS = [(1, 3), (0, 7), (1, 7), (2, 7), (3, 7), (5, 7)]
FIXED_6_NAMES = [f"h{i}_h{j}" for i, j in FIXED_6_PAIRS]
PAIR_HEADS = [(i, j, (1 << i) | (1 << j)) for i in range(8) for j in range(i + 1, 8)]
PAIR_NAMES = [f"h{i}_h{j}" for i, j, _ in PAIR_HEADS]
STRICT_MIN_OK = 244
DELTA_PERT = Fraction(-1, 5)  # fixed -0.20


def build_task_x_t_int() -> list[int]:
    t_int = [0] * 256
    for idx in range(256):
        a, b = idx // 16, idx % 16
        a1 = (a >> 1) & 1
        b0 = b & 1
        t_int[idx] = -(1 if a1 == 0 else -1) * (1 if b0 == 0 else -1)
    return t_int


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def f32_to_frac_vec(arr: np.ndarray) -> list[Fraction]:
    return [Fraction(float(np.float32(v))) for v in arr]


def dot_frac(u: list[Fraction], v: list[Fraction]) -> Fraction:
    acc = Fraction(0)
    for x in range(len(u)):
        acc += u[x] * v[x]
    return acc


def norm2_frac(u: list[Fraction]) -> Fraction:
    return dot_frac(u, u)


def frac_str(f: Fraction) -> str:
    return f"{f.numerator}/{f.denominator}"


def analyze_state_exact(cube: np.ndarray, t_int: list[int], state_name: str) -> dict[str, Any]:
    """Run exact rational M41, M42, M43 decomposition + float64 SVD diagnostics on a (256,256,2) cube."""
    zero, one = Fraction(0), Fraction(1)
    n256 = Fraction(256)

    z0 = f32_to_frac_vec(cube[0, :, 1])
    b0 = sum(z0[x] * t_int[x] for x in range(256)) / n256
    r0 = [t_int[x] * (z0[x] - b0 * t_int[x]) for x in range(256)]

    zs = [f32_to_frac_vec(cube[1 << h, :, 1]) for h in range(8)]
    bs = [sum(zs[h][x] * t_int[x] for x in range(256)) / n256 for h in range(8)]
    rh = [[t_int[x] * (zs[h][x] - bs[h] * t_int[x]) for x in range(256)] for h in range(8)]

    rbar = [sum(rh[h][x] for h in range(8)) / Fraction(8) for x in range(256)]
    v_incid = [r0[x] - Fraction(2) * rbar[x] for x in range(256)]
    d_vecs = [[rh[h][x] - rbar[x] for x in range(256)] for h in range(8)]

    # Verify sum_h d_h == 0 identically
    d_sum_zero = all(sum(d_vecs[h][x] for h in range(8)) == zero for x in range(256))

    # Build Q (unweighted: q_ij = r0 - r_i - r_j = v - (d_i + d_j)) and C_0 (weighted: c_ij = s_ij * q_ij)
    q_cols: list[list[Fraction]] = []
    c0_cols: list[list[Fraction]] = []
    s_scales: list[Fraction] = []
    q_eq_mismatches = 0
    m37_mismatches = 0
    all_pos_amp = True

    for i, j, m in PAIR_HEADS:
        q_col = [r0[x] - rh[i][x] - rh[j][x] for x in range(256)]
        for x in range(256):
            if q_col[x] != v_incid[x] - (d_vecs[i][x] + d_vecs[j][x]):
                q_eq_mismatches += 1
        q_cols.append(q_col)

        zo = f32_to_frac_vec(cube[m, :, 1])
        za = [zs[i][x] + zs[j][x] - z0[x] for x in range(256)]
        bo = sum(zo[x] * t_int[x] for x in range(256)) / n256
        ba = sum(za[x] * t_int[x] for x in range(256)) / n256
        if bo <= zero or ba <= zero:
            all_pos_amp = False
            s_p = zero
            c_col = [zero] * 256
        else:
            a0 = [t_int[x] * za[x] / ba - one for x in range(256)]
            j0 = [t_int[x] * zo[x] / bo - t_int[x] * za[x] / ba for x in range(256)]
            aa = dot_frac(a0, a0)
            alpha0 = -dot_frac(a0, j0) / aa if aa > zero else zero
            c_col = [-alpha0 * a0[x] for x in range(256)]
            s_p = alpha0 / ba
            for x in range(256):
                if c_col[x] != s_p * q_col[x]:
                    m37_mismatches += 1
        s_scales.append(s_p)
        c0_cols.append(c_col)

    # M41: ||Q||_F^2 == 28 ||v||_2^2 + 6 ||D||_F^2, plus exact quadratic form checks w^T Q Q^T w
    q_frob2 = sum(norm2_frac(col) for col in q_cols)
    v_norm2 = norm2_frac(v_incid)
    d_frob2 = sum(norm2_frac(d) for d in d_vecs)
    m41_frob_exact = (q_frob2 == Fraction(28) * v_norm2 + Fraction(6) * d_frob2)

    quad_mismatches = 0
    for w_vec in [v_incid] + d_vecs:
        lhs = sum(dot_frac(w_vec, col) ** 2 for col in q_cols)
        rhs = Fraction(28) * (dot_frac(w_vec, v_incid) ** 2) + Fraction(6) * sum(dot_frac(w_vec, d) ** 2 for d in d_vecs)
        if lhs != rhs:
            quad_mismatches += 1

    # Full float64 matrix check of Q Q^T == 28 v v^T + 6 D D^T
    q_np = np.column_stack([[float(val) for val in col] for col in q_cols])
    v_np = np.array([float(val) for val in v_incid], dtype=np.float64)
    d_np = np.column_stack([[float(val) for val in d] for d in d_vecs])
    gram_lhs = q_np @ q_np.T
    gram_rhs = 28.0 * np.outer(v_np, v_np) + 6.0 * (d_np @ d_np.T)
    m41_gram_rel_err = float(np.linalg.norm(gram_lhs - gram_rhs) / max(np.linalg.norm(gram_lhs), 1e-18))

    eta_common = (Fraction(28) * v_norm2) / q_frob2 if q_frob2 > zero else zero
    eta_disp_raw = (Fraction(6) * d_frob2) / q_frob2 if q_frob2 > zero else zero

    # M42: Orthogonal dispersion Delta_perp = 6 ||(I - P_v) D||_F^2 / ||Q||_F^2 == 1 - E_Q(v)
    proj_d_on_v = sum((dot_frac(v_incid, d) ** 2) for d in d_vecs) / v_norm2 if v_norm2 > zero else zero
    d_perp_frob2 = d_frob2 - proj_d_on_v
    delta_perp = (Fraction(6) * d_perp_frob2) / q_frob2 if q_frob2 > zero else zero

    e_q_v = sum(dot_frac(v_incid, col) ** 2 for col in q_cols) / (v_norm2 * q_frob2) if (v_norm2 > zero and q_frob2 > zero) else zero
    m42_identity_exact = (delta_perp == one - e_q_v)

    # Also E_Q(v_base) and aux gamma = ||r0||^2 / (mean_h ||r_h||^2)
    r0_norm2 = norm2_frac(r0)
    rh_mean_norm2 = sum(norm2_frac(r) for r in rh) / Fraction(8)
    gamma_ratio = r0_norm2 / rh_mean_norm2 if rh_mean_norm2 > zero else zero
    e_q_base = sum(dot_frac(r0, col) ** 2 for col in q_cols) / (r0_norm2 * q_frob2) if (r0_norm2 > zero and q_frob2 > zero) else zero

    # M43: Weighted variance decomposition ||C_0||_F^2 == W ||mu_w||_2^2 + sum_p w_p ||q_p - mu_w||_2^2
    c0_frob2 = sum(norm2_frac(col) for col in c0_cols)
    weights = [s * s for s in s_scales]
    w_sum = sum(weights, zero)
    if w_sum > zero and c0_frob2 > zero:
        mu_w = [sum(weights[p] * q_cols[p][x] for p in range(28)) / w_sum for x in range(256)]
        mu_w_norm2 = norm2_frac(mu_w)
        w_var = sum(weights[p] * norm2_frac([q_cols[p][x] - mu_w[x] for x in range(256)]) for p in range(28))
        m43_identity_exact = (c0_frob2 == w_sum * mu_w_norm2 + w_var)
        eta_w = (w_sum * mu_w_norm2) / c0_frob2
        e_c0_incid = sum(dot_frac(v_incid, col) ** 2 for col in c0_cols) / (v_norm2 * c0_frob2) if v_norm2 > zero else zero
        e_c0_base = sum(dot_frac(r0, col) ** 2 for col in c0_cols) / (r0_norm2 * c0_frob2) if r0_norm2 > zero else zero
        w_sq_sum = sum(w * w for w in weights)
        eff_weight_count = float((w_sum * w_sum) / w_sq_sum) if w_sq_sum > zero else 0.0
        w_floats = [float(w) for w in weights]
        w_min, w_max = min(w_floats), max(w_floats)
        w_ratio = w_max / max(w_min, 1e-18)
    else:
        m43_identity_exact = False
        eta_w = zero
        e_c0_incid = zero
        e_c0_base = zero
        eff_weight_count = 0.0
        w_floats = [0.0] * 28
        w_min = w_max = w_ratio = 0.0

    # SVD diagnostics (float64) on Q and C_0
    sq = np.linalg.svd(q_np, compute_uv=False)
    eq = sq ** 2
    pq = eq / max(float(np.sum(eq)), 1e-18)
    pq_nz = pq[pq > 1e-15]
    q_top1 = float(eq[0] / max(float(np.sum(eq)), 1e-18))
    q_eff_rank = float(math.exp(-float(np.sum(pq_nz * np.log(pq_nz)))))

    c0_np = np.column_stack([[float(val) for val in col] for col in c0_cols])
    sc = np.linalg.svd(c0_np, compute_uv=False)
    ec = sc ** 2
    pc = ec / max(float(np.sum(ec)), 1e-18)
    pc_nz = pc[pc > 1e-15]
    c0_top1 = float(ec[0] / max(float(np.sum(ec)), 1e-18))
    c0_eff_rank = float(math.exp(-float(np.sum(pc_nz * np.log(pc_nz)))))
    gap_c0_incid = c0_top1 - float(e_c0_incid)
    gap_c0_base = c0_top1 - float(e_c0_base)
    gap_q_incid = q_top1 - float(e_q_v)

    return {
        "state": state_name,
        "all_pos_amp": all_pos_amp,
        "guards": {
            "d_sum_zero": d_sum_zero,
            "q_eq_mismatches": q_eq_mismatches,
            "m37_mismatches": m37_mismatches,
            "m41_frob_exact": m41_frob_exact,
            "m41_quad_mismatches": quad_mismatches,
            "m41_gram_rel_err": m41_gram_rel_err,
            "m42_identity_exact": m42_identity_exact,
            "m43_identity_exact": m43_identity_exact,
        },
        "exact_fractions": {
            "eta_common": eta_common,
            "eta_disp_raw": eta_disp_raw,
            "Delta_perp": delta_perp,
            "E_Q_v_incid": e_q_v,
            "E_Q_v_base": e_q_base,
            "gamma_r0_over_mean_rh": gamma_ratio,
            "eta_w": eta_w,
            "E_C0_v_incid": e_c0_incid,
            "E_C0_v_base": e_c0_base,
        },
        "metrics": {
            "eta_common": float(eta_common),
            "eta_disp_raw": float(eta_disp_raw),
            "Delta_perp": float(delta_perp),
            "E_Q_v_incid": float(e_q_v),
            "E_Q_v_base": float(e_q_base),
            "Q_top1": q_top1,
            "Q_eff_rank": q_eff_rank,
            "gap_Q_incid": gap_q_incid,
            "gamma_r0_over_mean_rh": float(gamma_ratio),
            "eta_w": float(eta_w),
            "E_C0_v_incid": float(e_c0_incid),
            "E_C0_v_base": float(e_c0_base),
            "C0_top1": c0_top1,
            "C0_eff_rank": c0_eff_rank,
            "gap_C0_incid": gap_c0_incid,
            "gap_C0_base": gap_c0_base,
            "weight_min": w_min,
            "weight_max": w_max,
            "weight_max_over_min": w_ratio,
            "weight_eff_count": eff_weight_count,
        },
        "arrays": {
            "weights": np.array(w_floats, dtype=np.float64),
            "Q_sv": sq,
            "C0_sv": sc,
        },
    }


def eval_m45_m46_mask(z1_f32: np.ndarray, t_int: list[int], delta_pert: Fraction = DELTA_PERT) -> dict[str, Any]:
    """Evaluate exact rational M45 bounds and M46 perturbation radius on a single mask's 256 logits."""
    zero, one = Fraction(0), Fraction(1)
    n256 = Fraction(256)
    z = f32_to_frac_vec(z1_f32)
    b = sum(z[x] * t_int[x] for x in range(256)) / n256
    if b <= zero:
        return {"applicable": False, "b_X": float(b)}
    r_tot = [z[x] - b * t_int[x] for x in range(256)]
    r_tot_norm2 = norm2_frac(r_tot)
    # Exact FSNR = 256 * b^2 / ||r_tot||_2^2
    fsnr_frac = (n256 * b * b) / r_tot_norm2 if r_tot_norm2 > zero else Fraction(10**18)
    # Signed residual ratios u_x = -t_x * r_tot[x] / b; margin_x / b = 1 - u_x
    u_sorted = sorted([-t_int[x] * r_tot[x] / b for x in range(256)])
    rho_100 = one - u_sorted[255]
    rho_95 = one - u_sorted[STRICT_MIN_OK - 1]
    n_strict = sum(1 for x in range(256) if t_int[x] * z[x] > zero)
    # M45 exact lower bounds: rho_100 >= 1 - sqrt(256/FSNR), rho_95 >= 1 - sqrt(256/(13*FSNR))
    fsnr_f = float(fsnr_frac)
    lb_100 = 1.0 - math.sqrt(256.0 / max(fsnr_f, 1e-18))
    lb_95 = 1.0 - math.sqrt(256.0 / max(13.0 * fsnr_f, 1e-18))
    m45_100_ok = (float(rho_100) >= lb_100 - 1e-12)
    m45_95_ok = (float(rho_95) >= lb_95 - 1e-12)

    # M46 perturbation radius r_pert = rho_95 * b and fixed delta = -0.20 strict count
    r_pert = rho_95 * b
    # Perturbed signed margins: t_x * z[x] + delta_pert * b
    n_strict_pert = sum(1 for x in range(256) if (t_int[x] * z[x] + delta_pert * b) > zero)
    m46_pred_survive = (rho_95 + delta_pert > zero)
    m46_exact_ok = (n_strict_pert >= STRICT_MIN_OK) == m46_pred_survive
    return {
        "applicable": True,
        "b_X": float(b),
        "FSNR": fsnr_f,
        "N_strict": n_strict,
        "rho_100": float(rho_100),
        "rho_95": float(rho_95),
        "rho_100_frac": frac_str(rho_100),
        "rho_95_frac": frac_str(rho_95),
        "m45_lb_100": lb_100,
        "m45_lb_95": lb_95,
        "m45_100_ok": m45_100_ok,
        "m45_95_ok": m45_95_ok,
        "r_pert_95": float(r_pert),
        "delta_pert": float(delta_pert),
        "N_strict_after_pert": n_strict_pert,
        "m46_pred_survive": m46_pred_survive,
        "m46_exact_ok": m46_exact_ok,
    }


def check_5330_fixed6_repro(cube_0: np.ndarray, cube_1: np.ndarray, t_int: list[int]) -> dict[str, Any]:
    """Reproduce Sprint 34 fixed-6 pair BASE_ONLY (4/6) and INCIDENCE_MEAN (6/6) exact strict counts."""
    zero, one = Fraction(0), Fraction(1)
    n256 = Fraction(256)
    z0_0 = f32_to_frac_vec(cube_0[0, :, 1])
    b0_0 = sum(z0_0[x] * t_int[x] for x in range(256)) / n256
    r0_0 = [t_int[x] * (z0_0[x] - b0_0 * t_int[x]) for x in range(256)]
    zs_0 = [f32_to_frac_vec(cube_0[1 << h, :, 1]) for h in range(8)]
    bs_0 = [sum(zs_0[h][x] * t_int[x] for x in range(256)) / n256 for h in range(8)]
    rh_0 = [[t_int[x] * (zs_0[h][x] - bs_0[h] * t_int[x]) for x in range(256)] for h in range(8)]
    rbar_0 = [sum(rh_0[h][x] for h in range(8)) / Fraction(8) for x in range(256)]
    v_incid = [r0_0[x] - Fraction(2) * rbar_0[x] for x in range(256)]

    z0_1 = f32_to_frac_vec(cube_1[0, :, 1])
    zs_1 = [f32_to_frac_vec(cube_1[1 << h, :, 1]) for h in range(8)]

    res: dict[str, dict[str, int]] = {}
    base_ok = incid_ok = 0
    for i, j in FIXED_6_PAIRS:
        m = (1 << i) | (1 << j)
        pn = f"h{i}_h{j}"
        zo_0 = f32_to_frac_vec(cube_0[m, :, 1])
        za_0 = [zs_0[i][x] + zs_0[j][x] - z0_0[x] for x in range(256)]
        bo_0 = sum(zo_0[x] * t_int[x] for x in range(256)) / n256
        ba_0 = sum(za_0[x] * t_int[x] for x in range(256)) / n256
        a0 = [t_int[x] * za_0[x] / ba_0 - one for x in range(256)]
        j0 = [t_int[x] * zo_0[x] / bo_0 - t_int[x] * za_0[x] / ba_0 for x in range(256)]
        alpha0 = -dot_frac(a0, j0) / dot_frac(a0, a0)
        c_p = [-alpha0 * a0[x] for x in range(256)]

        za_1 = [zs_1[i][x] + zs_1[j][x] - z0_1[x] for x in range(256)]
        ba_1 = sum(za_1[x] * t_int[x] for x in range(256)) / n256
        a1_norm = [t_int[x] * za_1[x] / ba_1 for x in range(256)]

        lam_base = -dot_frac(a0, r0_0) / norm2_frac(r0_0)
        lam_inc = -dot_frac(a0, v_incid) / norm2_frac(v_incid)
        nb = sum(1 for x in range(256) if (a1_norm[x] + lam_base * r0_0[x]) > zero)
        ni = sum(1 for x in range(256) if (a1_norm[x] + lam_inc * v_incid[x]) > zero)
        base_ok += int(nb >= STRICT_MIN_OK)
        incid_ok += int(ni >= STRICT_MIN_OK)
        res[pn] = {"BASE_ONLY": nb, "INCIDENCE_MEAN": ni}
    return {"pairs": res, "BASE_ONLY_pass": base_ok, "INCIDENCE_MEAN_pass": incid_ok, "repro_ok": (base_ok == 4 and incid_ok == 6)}


def run_synthetic_controls() -> dict[str, Any]:
    """Verify M41..M43 on pure common-mode, pure dispersed-mode, weighted, and zero-denom/margin controls."""
    zero, one = Fraction(0), Fraction(1)
    dim = 16
    # 1) Pure common-mode: d_h = 0, v != 0
    v_c = [Fraction(k + 1) for k in range(dim)]
    d_c = [[zero] * dim for _ in range(8)]
    q_c = [list(v_c) for _ in range(28)]
    qf2_c = sum(norm2_frac(q) for q in q_c)
    eta_c = (Fraction(28) * norm2_frac(v_c)) / qf2_c
    dp_c = (Fraction(6) * (sum(norm2_frac(d) for d in d_c) - sum(dot_frac(v_c, d) ** 2 for d in d_c) / norm2_frac(v_c))) / qf2_c
    ctrl_common_ok = (eta_c == one and dp_c == zero and qf2_c == Fraction(28) * norm2_frac(v_c))

    # 2) Pure dispersed-mode: v = 0, sum_h d_h = 0, d_h != 0
    d_d = [[Fraction((h - 3) * 2 - 1 if k == h else 0) for k in range(dim)] for h in range(8)]
    # Center d_d so sum_h d_h == 0
    dm = [sum(d_d[h][k] for h in range(8)) / Fraction(8) for k in range(dim)]
    d_d = [[d_d[h][k] - dm[k] for k in range(dim)] for h in range(8)]
    q_d = [[-(d_d[i][k] + d_d[j][k]) for k in range(dim)] for i in range(8) for j in range(i + 1, 8)]
    qf2_d = sum(norm2_frac(q) for q in q_d)
    df2_d = sum(norm2_frac(d) for d in d_d)
    ctrl_disp_ok = (qf2_d == Fraction(6) * df2_d and qf2_d > zero)

    # 3) Weighted M43 exact control
    s_w = [Fraction(p + 1, 3) for p in range(28)]
    q_w = [[v_c[k] - (d_d[i][k] + d_d[j][k]) for k in range(dim)] for i in range(8) for j in range(i + 1, 8)]
    c_w = [[s_w[p] * q_w[p][k] for k in range(dim)] for p in range(28)]
    ws = [s * s for s in s_w]
    wsum = sum(ws, zero)
    mu_w = [sum(ws[p] * q_w[p][k] for p in range(28)) / wsum for k in range(dim)]
    lhs_w = sum(norm2_frac(c) for c in c_w)
    rhs_w = wsum * norm2_frac(mu_w) + sum(ws[p] * norm2_frac([q_w[p][k] - mu_w[k] for k in range(dim)]) for p in range(28))
    ctrl_weighted_ok = (lhs_w == rhs_w)

    # 4) Zero-denominator & zero-margin convention control
    t_int = build_task_x_t_int()
    z_zero = np.zeros(256, dtype=np.float32)
    zero_den_res = eval_m45_m46_mask(z_zero, t_int)
    z_tie = np.array(t_int, dtype=np.float32)
    z_tie[0] = 0.0  # exact zero margin must NOT count as strictly positive
    tie_strict = sum(1 for x in range(256) if t_int[x] * Fraction(float(z_tie[x])) > zero)
    ctrl_zero_ok = (not zero_den_res["applicable"]) and (tie_strict == 255)

    return {
        "pure_common_mode_ok": ctrl_common_ok,
        "pure_dispersed_mode_ok": ctrl_disp_ok,
        "weighted_m43_ok": ctrl_weighted_ok,
        "zero_denom_and_zero_margin_ok": ctrl_zero_ok,
        "all_pass": bool(ctrl_common_ok and ctrl_disp_ok and ctrl_weighted_ok and ctrl_zero_ok),
    }


def plot_dispersion_atlas(
    primary: dict[str, dict[str, Any]],
    m45_summary: dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    states = ["5330_step2000", "5331_step2000", "5332_step2000"]
    lbls = ["5330@2000\n(W-ref)", "5331@2000\n(Fresh)", "5332@2000\n(Fresh)"]
    xp = np.arange(len(states))

    # (0,0) M41/M42 Orthogonal Dispersion Delta_perp vs Common-Mode Ratio
    ax = axes[0, 0]
    ec = [primary[s]["metrics"]["eta_common"] for s in states]
    dp = [primary[s]["metrics"]["Delta_perp"] for s in states]
    ax.bar(xp - 0.18, ec, 0.36, color="#1f77b4", label="eta_common = 28||v||^2 / ||Q||_F^2")
    ax.bar(xp + 0.18, dp, 0.36, color="#d62728", label="Delta_perp = 1 - E_Q(v)")
    for i in range(len(states)):
        ax.text(i - 0.18, ec[i] + 0.015, f"{ec[i]:.3f}", ha="center", fontsize=8)
        ax.text(i + 0.18, dp[i] + 0.015, f"{dp[i]:.3f}", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels(lbls)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Exact Rational Energy Share")
    ax.set_title("M41/M42: Common-Mode vs Orthogonal Dispersion (Q)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # (0,1) M43: C_0 top-1 vs E_C0(v_incid) vs E_C0(v_base)
    ax2 = axes[0, 1]
    t1 = [primary[s]["metrics"]["C0_top1"] for s in states]
    ei = [primary[s]["metrics"]["E_C0_v_incid"] for s in states]
    eb = [primary[s]["metrics"]["E_C0_v_base"] for s in states]
    ax2.bar(xp - 0.24, t1, 0.24, color="#7f7f7f", label="C_0 SVD top-1")
    ax2.bar(xp, ei, 0.24, color="#2ca02c", label="E_C0(v_incid)")
    ax2.bar(xp + 0.24, eb, 0.24, color="#ff7f0e", label="E_C0(v_base)")
    for i in range(len(states)):
        ax2.text(i, ei[i] + 0.015, f"gap={t1[i]-ei[i]:.4f}", ha="center", fontsize=7.5, fontweight="bold")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(lbls)
    ax2.set_ylim(0, 1.12)
    ax2.set_ylabel("Frobenius Energy Share")
    ax2.set_title("R34-P03: Weighted C_0 Top-1 vs INCIDENCE_MEAN & BASE_ONLY")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=8)

    # (1,0) Pair weight distribution w_ij = s_ij^2 (log scale)
    ax3 = axes[1, 0]
    for s, col, mk in zip(states, ["#1f77b4", "#2ca02c", "#d62728"], ["o", "s", "^"]):
        ws = np.sort(primary[s]["arrays"]["weights"])[::-1]
        ws_norm = ws / max(float(np.sum(ws)), 1e-18)
        ax3.plot(np.arange(1, 29), ws_norm, marker=mk, ms=4, color=col, label=f"{s} (N_eff={primary[s]['metrics']['weight_eff_count']:.1f})")
    ax3.set_xlabel("Pair Rank (sorted by w_ij = s_ij^2)")
    ax3.set_ylabel("Normalized Weight Share")
    ax3.set_title("M43: Pair Weight Concentration Across 28 Pairs")
    ax3.grid(alpha=0.3)
    ax3.legend(fontsize=8)

    # (1,1) Archived Step 2000 -> 3000 Full-Retained Margin rho_100 & rho_95 (R34-P04 CPU check)
    ax4 = axes[1, 1]
    k_lbls = ["5331@2000", "5331@3000", "5332@2000", "5332@3000"]
    xk = np.arange(4)
    r100 = [m45_summary[k]["full_retained"]["rho_100"] for k in k_lbls]
    r95 = [m45_summary[k]["full_retained"]["rho_95"] for k in k_lbls]
    lb100 = [m45_summary[k]["full_retained"]["m45_lb_100"] for k in k_lbls]
    ax4.bar(xk - 0.18, r100, 0.34, color="#1f77b4", label="rho_100 (exact)")
    ax4.bar(xk + 0.18, r95, 0.34, color="#2ca02c", label="rho_95 (exact)")
    ax4.scatter(xk - 0.18, lb100, color="#d62728", marker="D", s=38, zorder=5, label="M45 lb_100")
    for i in range(4):
        ax4.text(i - 0.18, r100[i] + 0.02, f"{r100[i]:.3f}", ha="center", fontsize=7.5)
    ax4.set_xticks(xk)
    ax4.set_xticklabels(k_lbls)
    ax4.set_ylim(-0.2, 1.15)
    ax4.set_ylabel("Normalized Margin")
    ax4.set_title("M45 & R34-P04 Pre-Check: Full-Retained Margin Erosion")
    ax4.grid(axis="y", alpha=0.3)
    ax4.legend(fontsize=7.5)

    fig.suptitle("Project SPECTRA Sprint 35 — COMMON-MODE-DISPERSION-COMPILER Atlas", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_int = build_task_x_t_int()

    s29_npz = np.load(S29_GPU_DIR / "raw_logits.npz")
    s34_npz = np.load(S34_GPU_DIR / "raw_logits.npz")
    step2500_raw_avail = ("seed_5331_step2500" in s34_npz.files) or ("seed_5332_step2500" in s34_npz.files)

    # Primary Step-2000 states + aux 5328 + temporal Step-3000 states
    cubes = {
        "5330_step2000": s29_npz["seed_5330_step2000"],
        "5331_step2000": s34_npz["seed_5331_step2000"],
        "5332_step2000": s34_npz["seed_5332_step2000"],
        "5328_step2000": s29_npz["seed_5328_step2000"],
        "5331_step3000": s34_npz["seed_5331_step3000"],
        "5332_step3000": s34_npz["seed_5332_step3000"],
    }

    analyzed: dict[str, dict[str, Any]] = {}
    for name, cube in cubes.items():
        analyzed[name] = analyze_state_exact(cube, t_int, name)

    # Stage 1 repro: 5330 fixed-6 pair BASE_ONLY (4/6) & INCIDENCE_MEAN (6/6)
    repro_5330 = check_5330_fixed6_repro(s29_npz["seed_5330_step2000"], s29_npz["seed_5330_W_withdraw_coverage"], t_int)
    # Origin energy repro vs Sprint 34 exact archived values
    e_base_repro_ok = (
        abs(analyzed["5330_step2000"]["metrics"]["E_C0_v_base"] - 0.92976258) < 1e-4
        and abs(analyzed["5331_step2000"]["metrics"]["E_C0_v_base"] - 0.90726731) < 1e-4
        and abs(analyzed["5332_step2000"]["metrics"]["E_C0_v_base"] - 0.76965074) < 1e-4
    )

    # Stage 5 & 6: M45/M46 on archived 5331/5332 Step 2000 & 3000 + R34-P04 CPU pre-check
    m45_m46_states: dict[str, Any] = {}
    all_m45_ok = True
    all_m46_ok = True
    for key, cube_k in [
        ("5331@2000", cubes["5331_step2000"]),
        ("5331@3000", cubes["5331_step3000"]),
        ("5332@2000", cubes["5332_step2000"]),
        ("5332@3000", cubes["5332_step3000"]),
    ]:
        full_res = eval_m45_m46_mask(cube_k[255, :, 1], t_int)
        singles = {}
        for h in range(8):
            sr = eval_m45_m46_mask(cube_k[1 << h, :, 1], t_int)
            singles[f"h{h}"] = sr
            if sr["applicable"]:
                all_m45_ok = all_m45_ok and sr["m45_100_ok"] and sr["m45_95_ok"]
                all_m46_ok = all_m46_ok and sr["m46_exact_ok"]
        if full_res["applicable"]:
            all_m45_ok = all_m45_ok and full_res["m45_100_ok"] and full_res["m45_95_ok"]
            all_m46_ok = all_m46_ok and full_res["m46_exact_ok"]
        m45_m46_states[key] = {"full_retained": full_res, "singletons": singles}

    # Synthetic controls
    synth = run_synthetic_controls()

    # Exact rational R34-P02 check: Delta_perp(5332) >= max(Delta_perp(5330), Delta_perp(5331)) + 1/20
    dp_5330 = analyzed["5330_step2000"]["exact_fractions"]["Delta_perp"]
    dp_5331 = analyzed["5331_step2000"]["exact_fractions"]["Delta_perp"]
    dp_5332 = analyzed["5332_step2000"]["exact_fractions"]["Delta_perp"]
    dp_max_ref = dp_5330 if dp_5330 >= dp_5331 else dp_5331
    dp_gap_exact = dp_5332 - dp_max_ref
    p02_confirmed = (dp_gap_exact >= Fraction(1, 20))

    # R34-P03 check: 0 <= sigma_1(C_s)^2/||C_s||_F^2 - E_{C_s}(v_incid) <= 0.02 on BOTH 5331 and 5332
    g_5331 = analyzed["5331_step2000"]["metrics"]["gap_C0_incid"]
    g_5332 = analyzed["5332_step2000"]["metrics"]["gap_C0_incid"]
    p03_5331_ok = (-1e-14 <= g_5331 <= 0.02)
    p03_5332_ok = (-1e-14 <= g_5332 <= 0.02)
    p03_confirmed = bool(p03_5331_ok and p03_5332_ok)

    # R34-P04 CPU pre-check on 5332 K full-retained
    f2k = m45_m46_states["5332@2000"]["full_retained"]
    f3k = m45_m46_states["5332@3000"]["full_retained"]
    rho100_drop_5332 = float(f2k["rho_100"] - f3k["rho_100"]) if (f2k["applicable"] and f3k["applicable"]) else float("nan")
    p04_cpu_precheck = bool(f2k["applicable"] and f3k["applicable"] and rho100_drop_5332 >= 0.10)

    # CPU Calibration Guard Summary
    all_state_guards = all(
        v["guards"]["d_sum_zero"]
        and v["guards"]["q_eq_mismatches"] == 0
        and v["guards"]["m37_mismatches"] == 0
        and v["guards"]["m41_frob_exact"]
        and v["guards"]["m41_quad_mismatches"] == 0
        and v["guards"]["m41_gram_rel_err"] < 1e-12
        and v["guards"]["m42_identity_exact"]
        and v["guards"]["m43_identity_exact"]
        for v in analyzed.values()
    )
    cpu_guards = {
        "all_6_states_m41_m42_m43_exact": all_state_guards,
        "origin_energy_repro_ok": e_base_repro_ok,
        "seed_5330_fixed6_repro_ok": repro_5330["repro_ok"],
        "all_m45_lower_bounds_ok": all_m45_ok,
        "all_m46_perturbation_exact_ok": all_m46_ok,
        "synthetic_controls_ok": synth["all_pass"],
        "step2500_raw_logits_available": step2500_raw_avail,
        "all_pass": bool(all_state_guards and e_base_repro_ok and repro_5330["repro_ok"] and all_m45_ok and all_m46_ok and synth["all_pass"]),
    }

    if not cpu_guards["all_pass"]:
        raise RuntimeError(f"Sprint 35 CPU calibration guard failed: {cpu_guards}")

    # Save exact rational certificates
    cert_out = {
        "schema_version": "1.0",
        "experiment": "COMMON-MODE-DISPERSION-COMPILER",
        "sprint": "Sprint 35",
        "states": {
            name: {
                "guards": v["guards"],
                "exact_rationals": {k: frac_str(fv) for k, fv in v["exact_fractions"].items()},
                "float_metrics": v["metrics"],
            }
            for name, v in analyzed.items()
        },
        "r34_p02_exact": {
            "Delta_perp_5330": frac_str(dp_5330),
            "Delta_perp_5331": frac_str(dp_5331),
            "Delta_perp_5332": frac_str(dp_5332),
            "gap_5332_minus_max_ref": frac_str(dp_gap_exact),
            "gap_float": float(dp_gap_exact),
            "threshold_exact": "1/20",
            "status": "CONFIRMED" if p02_confirmed else "FALSIFIED",
        },
        "r34_p03_svd_gap": {
            "seed_5331_gap": g_5331,
            "seed_5332_gap": g_5332,
            "seed_5330_gap_ref": analyzed["5330_step2000"]["metrics"]["gap_C0_incid"],
            "seed_5328_gap_aux": analyzed["5328_step2000"]["metrics"]["gap_C0_incid"],
            "status": "CONFIRMED" if p03_confirmed else "FALSIFIED",
        },
        "r34_p04_cpu_precheck": {
            "seed_5332_full_rho100_2000": f2k["rho_100"],
            "seed_5332_full_rho100_3000": f3k["rho_100"],
            "rho100_drop": rho100_drop_5332,
            "seed_5331_full_rho100_2000": m45_m46_states["5331@2000"]["full_retained"]["rho_100"],
            "seed_5331_full_rho100_3000": m45_m46_states["5331@3000"]["full_retained"]["rho_100"],
            "status_cpu_precheck": "CONFIRMED" if p04_cpu_precheck else "FALSIFIED",
        },
    }
    save_json(cert_out, OUT_DIR / "exact_common_mode_certificates.json")

    # Save NPZ diagnostics
    npz_dict: dict[str, np.ndarray] = {}
    for name, v in analyzed.items():
        npz_dict[f"{name}_weights"] = v["arrays"]["weights"]
        npz_dict[f"{name}_Q_sv"] = v["arrays"]["Q_sv"]
        npz_dict[f"{name}_C0_sv"] = v["arrays"]["C0_sv"]
    np.savez_compressed(OUT_DIR / "weighted_dispersion_diagnostics.npz", **npz_dict)

    # Plot atlas
    plot_dispersion_atlas(analyzed, m45_m46_states, OUT_DIR / "common_mode_dispersion_atlas.png")

    elapsed = time.perf_counter() - t0
    main_res = {
        "schema_version": "1.0",
        "experiment": "COMMON-MODE-DISPERSION-COMPILER",
        "sprint": "Sprint 35",
        "round": "Round 34",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "elapsed_sec": elapsed,
        "sources": {
            "sprint29_npz": str(S29_GPU_DIR / "raw_logits.npz"),
            "sprint29_npz_sha256": sha256_file(S29_GPU_DIR / "raw_logits.npz"),
            "sprint34_npz": str(S34_GPU_DIR / "raw_logits.npz"),
            "sprint34_npz_sha256": sha256_file(S34_GPU_DIR / "raw_logits.npz"),
            "step2500_raw_logits_available": step2500_raw_avail,
        },
        "cpu_guards": cpu_guards,
        "repro_5330_fixed6": repro_5330,
        "synthetic_controls": synth,
        "state_metrics": {name: v["metrics"] for name, v in analyzed.items()},
        "m45_m46_archived": m45_m46_states,
        "predictions": {
            "R34-P01_cpu": "PASS",
            "R34-P02": "CONFIRMED" if p02_confirmed else "FALSIFIED",
            "R34-P03": "CONFIRMED" if p03_confirmed else "FALSIFIED",
            "R34-P04_cpu_precheck": "CONFIRMED" if p04_cpu_precheck else "FALSIFIED",
        },
        "r34_p02_summary": cert_out["r34_p02_exact"],
        "r34_p03_summary": cert_out["r34_p03_svd_gap"],
        "r34_p04_cpu_precheck_summary": cert_out["r34_p04_cpu_precheck"],
    }
    save_json(main_res, OUT_DIR / "sprint35_d_common_mode_dispersion_compiler.json")

    # Write Round 34 scorecard (CPU filled, GPU PENDING)
    scorecard = {
        "project": "Project SPECTRA",
        "round": "Round 34",
        "sprint": "Sprint 35",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "CPU_COMPLETE_GPU_PENDING",
        "calibration": {
            "R34-P01": {
                "status": "PENDING_GPU",
                "cpu_status": "PASS",
                "gpu_status": "PENDING",
                "evidence": f"CPU M41..M43 exact rational + M45/M46 + synth controls PASS ({elapsed:.2f}s); GPU pending.",
            }
        },
        "exploration": {
            "R34-P02": {
                "environment": "CPU",
                "status": main_res["predictions"]["R34-P02"],
                "evidence": f"Delta_perp(5330)={float(dp_5330):.4f}, Delta_perp(5331)={float(dp_5331):.4f}, Delta_perp(5332)={float(dp_5332):.4f}; gap={float(dp_gap_exact):+.4f} vs +0.0500.",
            },
            "R34-P03": {
                "environment": "CPU",
                "status": main_res["predictions"]["R34-P03"],
                "evidence": f"gap(5331)={g_5331:.6f}, gap(5332)={g_5332:.6f} (both <= 0.02 required).",
            },
            "R34-P04": {
                "environment": "CPU+GPU",
                "status": "PENDING_GPU",
                "cpu_precheck": main_res["predictions"]["R34-P04_cpu_precheck"],
                "evidence": f"CPU archived pre-check on 5332 K full-retained: rho_100 {f2k['rho_100']:.4f} -> {f3k['rho_100']:.4f} (drop={rho100_drop_5332:+.4f} vs +0.10); awaiting GPU K_keep bit-exact replay confirmation.",
            },
            "R34-P05": {
                "environment": "GPU",
                "status": "PENDING",
                "evidence": "Awaiting Colab T4 GPU execution of colab_sprint35_d_silent_robustness_erosion_fork.py.",
            },
            "R34-P06": {
                "environment": "GPU",
                "status": "PENDING",
                "evidence": "Awaiting Colab T4 GPU execution of colab_sprint35_d_silent_robustness_erosion_fork.py.",
            },
        },
    }
    save_json(scorecard, SCORECARD_PATH)

    print(f"[Sprint 35 CPU] Done in {elapsed:.2f}s | Guards PASS={cpu_guards['all_pass']}")
    print(f"  R34-P02={main_res['predictions']['R34-P02']} (Delta_perp: 5330={float(dp_5330):.4f}, 5331={float(dp_5331):.4f}, 5332={float(dp_5332):.4f}, gap={float(dp_gap_exact):+.4f})")
    print(f"  R34-P03={main_res['predictions']['R34-P03']} (gap_C0_incid: 5331={g_5331:.6f}, 5332={g_5332:.6f})")
    print(f"  R34-P04 CPU pre-check={main_res['predictions']['R34-P04_cpu_precheck']} (5332 full rho_100: {f2k['rho_100']:.4f} -> {f3k['rho_100']:.4f}, drop={rho100_drop_5332:+.4f})")


if __name__ == "__main__":
    main()
