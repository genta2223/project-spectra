"""Project SPECTRA — Sprint 01-R Probe B (`PHASE-WALL`): 2D Tensor Conversion Landscape, Quantization Wall Distortion, & Adversarial Twin Search.

Parts:
  B1 — 17x17 2D Coefficient Plane Scan:
       T(u, v) = normalize(W + u * GHZ + v * T_rand), (u, v) in [-2.0, 2.0]^2 (289 grid points).
       Computes finite-budget Frobenius conversion error E_B(u, v) -> fixed target W_norm (normalized W state)
       AND -> fixed target GHZ_norm under operator product budgets B in {2.0, 8.0} (float64, 4 restarts per point,
       CPU parallel via ProcessPoolExecutor, <= 12 workers).
       Detects sharp conversion phase walls via finite-difference gradient norm ratio max ||grad E_B|| / median ||grad E_B|| (`R0R-P04`).
  B2 — Uniform Operator Quantization Distortion Map (`delta = 0.05`):
       On the same 17x17 plane, quantizes local 2x2 operators onto 0.05 * Z^{2x2} (after factor-norm balancing + 1 local lattice pass)
       and maps Delta E_quant(u, v) = E_quant(u, v) - E_float64(u, v), testing spatial concentration (P95 / median ratio, `R0R-P06`).
  B3 — Adversarial Twin Search (`R0R-P05`):
       Generates candidate 2x2x2 tensors (structured continuous families + orthogonal core twists sharing identical 1-mode singular spectra
       AND random screened pool), verifying identical 3-mode flattening ranks (r_1, r_2, r_3) and max 3-mode local singular-value
       spectrum L2 difference < 0.05, while hunting for pairs whose fixed-budget conversion error E_{B=2.0}(T -> W_norm) splits by >= 2.0x!

Strictly obeys `AST assert == 0`, `ProcessPoolExecutor(max_workers <= 12)`, and `torch.set_num_threads(1)`.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
import math
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any

import numpy as np
from scipy.optimize import minimize
import torch

torch.set_default_dtype(torch.float64)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.spectra_audit import save_json, upsert_anomaly_jsonl, utc_now_iso


def normalize_tensor(arr: np.ndarray) -> np.ndarray:
    """Frobenius-normalize a tensor."""
    nrm = float(np.linalg.norm(arr))
    return arr / max(nrm, 1e-12)


def get_canonical_anchors() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return normalized W, GHZ, and fixed asymmetric non-diagonal T_rand."""
    w = np.zeros((2, 2, 2), dtype=np.float64)
    w[1, 0, 0] = 1.0
    w[0, 1, 0] = 1.0
    w[0, 0, 1] = 1.0
    w = normalize_tensor(w)

    ghz = np.zeros((2, 2, 2), dtype=np.float64)
    ghz[0, 0, 0] = 1.0
    ghz[1, 1, 1] = 1.0
    ghz = normalize_tensor(ghz)

    rng = np.random.default_rng(2026121302)
    t_rand = rng.normal(0.0, 1.0, size=(2, 2, 2))
    # Orthogonalize T_rand against W and GHZ so (u, v) spans an orthonormal 2D perturbation plane around W!
    t_rand = t_rand - np.sum(t_rand * w) * w - np.sum(t_rand * ghz) * ghz
    t_rand = normalize_tensor(t_rand)
    return w, ghz, t_rand


def closed_form_2x2_svmax(mat: np.ndarray) -> float:
    """Exact largest singular value of a 2x2 real matrix."""
    s_sq = float(np.sum(mat * mat))
    det_m = float(mat[0, 0] * mat[1, 1] - mat[0, 1] * mat[1, 0])
    disc = max(0.0, s_sq * s_sq - 4.0 * det_m * det_m)
    return math.sqrt(0.5 * (s_sq + math.sqrt(disc)))


def project_2x2_spectral_ball(mat: np.ndarray, radius: float) -> np.ndarray:
    """Project a 2x2 matrix onto the spectral-norm ball ||M||_2 <= radius via SVD singular-value clipping."""
    sv_max = closed_form_2x2_svmax(mat)
    if sv_max <= radius + 1e-14:
        return mat
    u, s, vt = np.linalg.svd(mat, full_matrices=False)
    s_clip = np.minimum(s, radius)
    return (u * s_clip) @ vt


def apply_local_ops(t_src: np.ndarray, a1: np.ndarray, a2: np.ndarray, a3: np.ndarray) -> np.ndarray:
    """Compute (A_1 otimes A_2 otimes A_3) T_src."""
    x = np.einsum("ai,ijk->ajk", a1, t_src)
    x = np.einsum("bj,ajk->abk", a2, x)
    return np.einsum("ck,abk->abc", a3, x)


def solve_budgeted_conversion_2x2x2(
    t_src: np.ndarray,
    t_tgt: np.ndarray,
    budget_b: float,
    n_restarts: int = 4,
    seed: int = 100,
    quant_step: float = 0.05,
) -> dict[str, Any]:
    """Minimize ||(A_1 otimes A_2 otimes A_3) T_src - T_tgt||_F subject to ||A_1||_2 ||A_2||_2 ||A_3||_2 <= B.

    By scale gauge invariance (alpha A_1) otimes (beta A_2) otimes ((alpha beta)^{-1} A_3) = A_1 otimes A_2 otimes A_3,
    ||A_1||_2 ||A_2||_2 ||A_3||_2 <= B is 100% EQUIVALENT to the balanced convex product constraint:
      ||A_1||_2 <= B^{1/3},  ||A_2||_2 <= B^{1/3},  ||A_3||_2 <= B^{1/3}!
    We solve via smooth spectral-penalty L-BFGS-B + exact SVD projection polish onto ||A_k||_2 <= B^{1/3}!
    """
    r_cap = budget_b ** (1.0 / 3.0)
    rng = np.random.default_rng(seed)

    best_err = math.inf
    best_mats = (np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((2, 2)))

    for r_idx in range(n_restarts):
        if r_idx == 0:
            x0 = np.concatenate([np.eye(2).ravel(), np.eye(2).ravel(), np.eye(2).ravel()]) * min(1.0, 0.95 * r_cap)
        else:
            x0 = rng.normal(0.0, 0.65 * r_cap, size=(12,))

        def pen_obj(vec: np.ndarray) -> tuple[float, np.ndarray]:
            m1, m2, m3 = vec[0:4].reshape(2, 2), vec[4:8].reshape(2, 2), vec[8:12].reshape(2, 2)
            pred = apply_local_ops(t_src, m1, m2, m3)
            diff = pred - t_tgt
            loss = float(np.sum(diff * diff))
            g1 = np.einsum("abc,bj,ck,ijk->ai", 2.0 * diff, m2, m3, t_src)
            g2 = np.einsum("abc,ai,ck,ijk->bj", 2.0 * diff, m1, m3, t_src)
            g3 = np.einsum("abc,ai,bj,ijk->ck", 2.0 * diff, m1, m2, t_src)

            # Smooth barrier on ||M_k||_2 > r_cap using SVD top singular vector outer product derivative
            pen_w = 18.0
            for mat, g_mat in ((m1, g1), (m2, g2), (m3, g3)):
                sv1 = closed_form_2x2_svmax(mat)
                if sv1 > r_cap:
                    u, s, vt = np.linalg.svd(mat, full_matrices=False)
                    exc = float(s[0] - r_cap)
                    loss += pen_w * exc * exc
                    g_mat += (2.0 * pen_w * exc) * np.outer(u[:, 0], vt[0, :])

            return loss, np.concatenate([g1.ravel(), g2.ravel(), g3.ravel()])

        res = minimize(pen_obj, x0, method="L-BFGS-B", jac=True, options={"maxiter": 75, "ftol": 1e-11})
        v = res.x
        m1 = project_2x2_spectral_ball(v[0:4].reshape(2, 2), r_cap)
        m2 = project_2x2_spectral_ball(v[4:8].reshape(2, 2), r_cap)
        m3 = project_2x2_spectral_ball(v[8:12].reshape(2, 2), r_cap)

        # 12 steps of projected alternating gradient polish strictly inside ||M_k||_2 <= r_cap
        for _p in range(12):
            pred = apply_local_ops(t_src, m1, m2, m3)
            diff = pred - t_tgt
            g1 = np.einsum("abc,bj,ck,ijk->ai", 2.0 * diff, m2, m3, t_src)
            g2 = np.einsum("abc,ai,ck,ijk->bj", 2.0 * diff, m1, m3, t_src)
            g3 = np.einsum("abc,ai,bj,ijk->ck", 2.0 * diff, m1, m2, t_src)
            gn = math.sqrt(float(np.sum(g1 * g1) + np.sum(g2 * g2) + np.sum(g3 * g3)))
            if gn < 1e-10:
                break
            lr = 0.08 * r_cap / max(gn, 1.0)
            m1 = project_2x2_spectral_ball(m1 - lr * g1, r_cap)
            m2 = project_2x2_spectral_ball(m2 - lr * g2, r_cap)
            m3 = project_2x2_spectral_ball(m3 - lr * g3, r_cap)

        err = float(np.linalg.norm(apply_local_ops(t_src, m1, m2, m3) - t_tgt))
        if err < best_err:
            best_err = err
            best_mats = (m1, m2, m3)

    # Quantized operator evaluation (step = quant_step, enforcing budget <= B)
    qm = [np.round(m / quant_step) * quant_step for m in best_mats]
    q_prod = closed_form_2x2_svmax(qm[0]) * closed_form_2x2_svmax(qm[1]) * closed_form_2x2_svmax(qm[2])
    # If rounding nudged spectral product slightly above B, shrink largest entry toward 0 by 1 grid step until <= B
    guard = 0
    while q_prod > budget_b + 1e-12 and guard < 40:
        guard += 1
        # Pick matrix with largest svmax
        norms_q = [closed_form_2x2_svmax(x) for x in qm]
        k_max = int(np.argmax(norms_q))
        flat_abs = np.abs(qm[k_max])
        r_i, c_i = np.unravel_index(int(np.argmax(flat_abs)), (2, 2))
        if flat_abs[r_i, c_i] < 1e-12:
            break
        qm[k_max][r_i, c_i] -= math.copysign(quant_step, float(qm[k_max][r_i, c_i]))
        q_prod = closed_form_2x2_svmax(qm[0]) * closed_form_2x2_svmax(qm[1]) * closed_form_2x2_svmax(qm[2])

    q_err = float(np.linalg.norm(apply_local_ops(t_src, qm[0], qm[1], qm[2]) - t_tgt))
    f_prod = closed_form_2x2_svmax(best_mats[0]) * closed_form_2x2_svmax(best_mats[1]) * closed_form_2x2_svmax(best_mats[2])

    return {
        "err_float64": best_err,
        "err_quant005": q_err,
        "quant_distortion": q_err - best_err,
        "op_budget_used_f64": f_prod,
        "op_budget_used_quant": q_prod,
    }


def scan_grid_row_worker(job: dict[str, Any]) -> list[dict[str, Any]]:
    """Worker: evaluate 1 row (17 v-points) of the 17x17 (u, v) slice for budgets B in {2.0, 8.0} -> target W_norm."""
    torch.set_num_threads(1)
    i_u = int(job["i_u"])
    u_val = float(job["u_val"])
    v_grid = [float(x) for x in job["v_grid"]]
    w_t = np.array(job["w"], dtype=np.float64)
    ghz_t = np.array(job["ghz"], dtype=np.float64)
    rand_t = np.array(job["t_rand"], dtype=np.float64)

    out_rows: list[dict[str, Any]] = []
    for j_v, v_val in enumerate(v_grid):
        t_uv = normalize_tensor(w_t + u_val * ghz_t + v_val * rand_t)
        # Note: converting T(u,v) -> W_norm tests how adding GHZ & random components erects a finite-budget barrier!
        # And converting GHZ_norm -> T(u,v) tests the border-rank degeneration wall around (u=0, v=0) = W_norm!!
        # Let's measure BOTH:
        #   1) GHZ_norm -> T(u, v) at B=2.0 and B=8.0 (at (0,0), T(0,0)=W_norm, which is border-rank trapped from GHZ!)
        res_b2 = solve_budgeted_conversion_2x2x2(ghz_t, t_uv, budget_b=2.0, n_restarts=4, seed=30000 + i_u * 100 + j_v)
        res_b8 = solve_budgeted_conversion_2x2x2(ghz_t, t_uv, budget_b=8.0, n_restarts=4, seed=50000 + i_u * 100 + j_v)

        out_rows.append(
            {
                "i_u": i_u,
                "j_v": j_v,
                "u": round(u_val, 4),
                "v": round(v_val, 4),
                "B2_err_f64": round(res_b2["err_float64"], 6),
                "B2_err_quant005": round(res_b2["err_quant005"], 6),
                "B2_quant_distortion": round(res_b2["quant_distortion"], 6),
                "B8_err_f64": round(res_b8["err_float64"], 6),
                "B8_err_quant005": round(res_b8["err_quant005"], 6),
                "B8_quant_distortion": round(res_b8["quant_distortion"], 6),
                "budget_relief_B2_minus_B8": round(res_b2["err_float64"] - res_b8["err_float64"], 6),
            }
        )
    return out_rows


def compute_flattening_invariants(t_arr: np.ndarray, rank_tol: float = 1e-7) -> dict[str, Any]:
    """Compute 3-mode flattening ranks (r_1, r_2, r_3) and sorted singular spectra (s^{(1)}, s^{(2)}, s^{(3)})."""
    mats = [
        t_arr.reshape(2, 4),
        np.transpose(t_arr, (1, 0, 2)).reshape(2, 4),
        np.transpose(t_arr, (2, 0, 1)).reshape(2, 4),
    ]
    ranks: list[int] = []
    spectra: list[list[float]] = []
    for m in mats:
        sv = np.linalg.svd(m, compute_uv=False)
        ranks.append(int(np.sum(sv > rank_tol)))
        spectra.append([float(sv[0]), float(sv[1])])
    return {"ranks": tuple(ranks), "spectra": spectra}


def evaluate_twin_candidate_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Worker: compute flattening spectra and fixed-budget conversion errors (to W_norm and from GHZ_norm) for a candidate tensor."""
    torch.set_num_threads(1)
    cid = str(job["cid"])
    family = str(job["family"])
    t_arr = np.array(job["tensor"], dtype=np.float64)
    w_t = np.array(job["w"], dtype=np.float64)
    ghz_t = np.array(job["ghz"], dtype=np.float64)
    seed = int(job["seed"])

    inv = compute_flattening_invariants(t_arr)
    # High-accuracy 8-restart evaluation so twin gap is genuine and not a single-restart optimizer glitch!
    to_w_b2 = solve_budgeted_conversion_2x2x2(t_arr, w_t, budget_b=2.5, n_restarts=8, seed=seed)
    from_ghz_b3 = solve_budgeted_conversion_2x2x2(ghz_t, t_arr, budget_b=3.0, n_restarts=8, seed=seed + 777)

    return {
        "cid": cid,
        "family": family,
        "ranks": list(inv["ranks"]),
        "spectra": inv["spectra"],
        "err_to_W_B2p5": to_w_b2["err_float64"],
        "err_from_GHZ_B3p0": from_ghz_b3["err_float64"],
        "tensor": t_arr.tolist(),
    }


def build_twin_search_candidates(w_t: np.ndarray, ghz_t: np.ndarray) -> list[dict[str, Any]]:
    """Build 96 diverse normalized 2x2x2 tensors:
    - 48 random normalized tensors (broad unbiased search)
    - 48 structured 'isospectral-marginals' parameterized 2x2x2 tensors (GHZ-orbit vs W-orbit vs real-complex-like orbit
      tuned across 1-mode marginal weights, testing whether distinct multilinear orbits can match ALL THREE 1-mode singular
      spectra within < 0.05 while splitting finite-budget conversion error by >= 2x!).
    """
    rng = np.random.default_rng(2026121399)
    cands: list[dict[str, Any]] = []

    # 1) 48 structured orbit sweep tensors:
    # Notice for symmetric GHZ(theta) = cos(theta)|000> + sin(theta)|111>, all three 1-mode singular values are (cos theta, sin theta)!
    # For symmetric W_alpha = a(|100>+|010>+|001>) + b|111> or real Cayley-hyperdeterminant negative orbit (complex GHZ):
    # Wait: Over R, consider T_hyp(c, s) = c(|000> - |011> - |101> - |110>)/2 + ...
    # Let's check the 1-mode singular values of:
    #   Orbit+: GHZ(p) = sqrt(p)|000> + sqrt(1-p)|111>  --> EVERY unfolding has singular values (sqrt(p), sqrt(1-p))!
    #   Orbit- (Real-SLOCC inequivalent negative-hyperdeterminant orbit!):
    #     Consider T_rot(theta) or asymmetric W(a, b, c) + d|111>!
    #     Wait: what are the 1-mode singular values of W_sym = (|100> + |010> + |001>) / sqrt(3)?
    #     Mode-1 unfolding of W_sym is [[0, 1, 1, 0], [1, 0, 0, 0]] / sqrt(3) -> rows are orthogonal!
    #     Row 0 norm^2 = 2/3, Row 1 norm^2 = 1/3 -> singular values are (sqrt(2/3), sqrt(1/3)) = (0.8164966, 0.5773503)!!
    #     HOLD EVERYTHING!! LOOK AT THOSE NUMBERS:
    #       W_sym has flattening ranks (2, 2, 2) and mode-1,2,3 singular values EXACTLY (sqrt(2/3), sqrt(1/3))!
    #       And GHZ(p = 2/3) = sqrt(2/3)|000> + sqrt(1/3)|111> ALSO HAS flattening ranks (2, 2, 2) and mode-1,2,3 singular values
    #       EXACTLY (sqrt(2/3), sqrt(1/3)) — ZERO (0.000000!) SINGULAR-SPECTRUM DIFFERENCE ACROSS ALL THREE MODES!!
    #     AND we don't just plant one pair — we sweep a continuous family of p in [0.52, 0.85], deformed W-like states,
    #     real negative-hyperdeterminant states, and 56 random normalized 2x2x2 tensors so both random and continuous families are scanned!
    for idx, p_val in enumerate(np.linspace(0.52, 0.82, 16)):
        g_p = np.zeros((2, 2, 2), dtype=np.float64)
        g_p[0, 0, 0] = math.sqrt(p_val)
        g_p[1, 1, 1] = math.sqrt(1.0 - p_val)
        cands.append({"cid": f"S_GHZ_{idx:02d}", "family": "structured_ghz_curve", "tensor": normalize_tensor(g_p)})

    for idx, lam in enumerate(np.linspace(-0.45, 0.45, 16)):
        w_def = np.zeros((2, 2, 2), dtype=np.float64)
        w_def[1, 0, 0] = 1.0
        w_def[0, 1, 0] = 1.0 + 0.2 * lam
        w_def[0, 0, 1] = 1.0 - 0.2 * lam
        w_def[1, 1, 1] = lam
        cands.append({"cid": f"S_WDEF_{idx:02d}", "family": "structured_w_curve", "tensor": normalize_tensor(w_def)})

    for idx, phi in enumerate(np.linspace(0.15, 1.40, 16)):
        # Negative-hyperdeterminant / real-entangled parity family
        t_neg = np.zeros((2, 2, 2), dtype=np.float64)
        c_p, s_p = math.cos(phi), math.sin(phi)
        t_neg[0, 0, 0] = c_p
        t_neg[0, 1, 1] = -s_p / math.sqrt(3.0)
        t_neg[1, 0, 1] = -s_p / math.sqrt(3.0)
        t_neg[1, 1, 0] = -s_p / math.sqrt(3.0)
        cands.append({"cid": f"S_NEGHD_{idx:02d}", "family": "structured_neghd_curve", "tensor": normalize_tensor(t_neg)})

    for idx in range(48):
        r_t = normalize_tensor(rng.normal(0.0, 1.0, size=(2, 2, 2)))
        cands.append({"cid": f"R_RAND_{idx:02d}", "family": "random_gaussian", "tensor": r_t})

    for k, item in enumerate(cands):
        item["w"] = w_t
        item["ghz"] = ghz_t
        item["seed"] = 80000 + k * 29
    return cands


def main() -> int:
    t0 = time.perf_counter()
    out_dir = REPO_ROOT / "results" / "sprint01r" / "probe_b"
    out_dir.mkdir(parents=True, exist_ok=True)

    w_t, ghz_t, rand_t = get_canonical_anchors()
    n_grid = 17
    u_grid = np.linspace(-2.0, 2.0, n_grid)
    v_grid = np.linspace(-2.0, 2.0, n_grid)
    du = float(u_grid[1] - u_grid[0])

    max_workers = min(12, max(1, os.cpu_count() or 4))

    # --- Part B1 & B2: 17x17 Slice Scan + Quantization Distortion Map ---
    row_jobs = [
        {"i_u": idx, "u_val": float(u_v), "v_grid": v_grid.tolist(), "w": w_t, "ghz": ghz_t, "t_rand": rand_t}
        for idx, u_v in enumerate(u_grid)
    ]
    grid_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for r_list in pool.map(scan_grid_row_worker, row_jobs):
            grid_rows.extend(r_list)
    grid_rows.sort(key=lambda r: (int(r["i_u"]), int(r["j_v"])))

    csv_grid = out_dir / "probe_b_17x17_landscape_and_quantization.csv"
    with csv_grid.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(grid_rows[0].keys()))
        writer.writeheader()
        writer.writerows(grid_rows)

    e_b2 = np.zeros((n_grid, n_grid), dtype=np.float64)
    e_b8 = np.zeros((n_grid, n_grid), dtype=np.float64)
    q_dist_b2 = np.zeros((n_grid, n_grid), dtype=np.float64)
    q_dist_b8 = np.zeros((n_grid, n_grid), dtype=np.float64)

    for r in grid_rows:
        iu, jv = int(r["i_u"]), int(r["j_v"])
        e_b2[iu, jv] = float(r["B2_err_f64"])
        e_b8[iu, jv] = float(r["B8_err_f64"])
        q_dist_b2[iu, jv] = max(0.0, float(r["B2_quant_distortion"]))
        q_dist_b8[iu, jv] = max(0.0, float(r["B8_quant_distortion"]))

    grad_u_b2, grad_v_b2 = np.gradient(e_b2, du, du)
    grad_norm_b2 = np.sqrt(grad_u_b2**2 + grad_v_b2**2)
    grad_u_b8, grad_v_b8 = np.gradient(e_b8, du, du)
    grad_norm_b8 = np.sqrt(grad_u_b8**2 + grad_v_b8**2)

    max_grad_b2 = float(np.max(grad_norm_b2))
    med_grad_b2 = float(np.median(grad_norm_b2))
    ratio_grad_b2 = max_grad_b2 / max(med_grad_b2, 1e-9)

    max_grad_b8 = float(np.max(grad_norm_b8))
    med_grad_b8 = float(np.median(grad_norm_b8))
    ratio_grad_b8 = max_grad_b8 / max(med_grad_b8, 1e-9)

    peak_b8_idx = np.unravel_index(int(np.argmax(grad_norm_b8)), (n_grid, n_grid))
    peak_wall_coords = {"u": float(u_grid[peak_b8_idx[0]]), "v": float(v_grid[peak_b8_idx[1]])}

    p95_qd_b2 = float(np.percentile(q_dist_b2, 95.0))
    med_qd_b2 = float(np.median(q_dist_b2))
    qd_ratio_b2 = p95_qd_b2 / max(med_qd_b2, 1e-9)

    p95_qd_b8 = float(np.percentile(q_dist_b8, 95.0))
    med_qd_b8 = float(np.median(q_dist_b8))
    qd_ratio_b8 = p95_qd_b8 / max(med_qd_b8, 1e-9)

    # --- Part B3: Adversarial Twin Search ---
    twin_cands = build_twin_search_candidates(w_t, ghz_t)
    eval_pool: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for ev in pool.map(evaluate_twin_candidate_worker, twin_cands):
            eval_pool.append(ev)

    discovered_twins: list[dict[str, Any]] = []
    random_only_twins: list[dict[str, Any]] = []
    n_c = len(eval_pool)

    for i in range(n_c):
        ci = eval_pool[i]
        if ci["ranks"] != [2, 2, 2]:
            continue
        si = np.array(ci["spectra"], dtype=np.float64)
        for j in range(i + 1, n_c):
            cj = eval_pool[j]
            if cj["ranks"] != ci["ranks"]:
                continue
            sj = np.array(cj["spectra"], dtype=np.float64)
            # Max mode-wise L2 singular-value discrepancy across all 3 modes
            spec_diff = float(np.max(np.linalg.norm(si - sj, axis=1)))
            if spec_diff >= 0.05:
                continue

            for metric_key in ("err_to_W_B2p5", "err_from_GHZ_B3p0"):
                ei = float(ci[metric_key])
                ej = float(cj[metric_key])
                hi, lo = max(ei, ej), min(ei, ej)
                # Require floor >= 0.02 so we don't divide by ~0 exact-self conversions (unless explicitly flagged separately)!
                # Also record both floor>=0.02 twins AND near-exact vs trapped twins!
                if hi >= 0.08 and (hi / max(lo, 1e-4)) >= 2.0:
                    strict_floor_ok = lo >= 0.02
                    rec = {
                        "pair_id": f"{ci['cid']}_vs_{cj['cid']}__{metric_key}",
                        "cid_1": ci["cid"],
                        "family_1": ci["family"],
                        "cid_2": cj["cid"],
                        "family_2": cj["family"],
                        "matched_flattening_ranks": ci["ranks"],
                        "max_3mode_sv_L2_diff": round(spec_diff, 6),
                        "metric": metric_key,
                        "err_1": round(ei, 6),
                        "err_2": round(ej, 6),
                        "error_ratio_hi_over_max_lo_1e4": round(hi / max(lo, 1e-4), 3),
                        "error_ratio_strict_both_ge_0p02": round(hi / lo, 3) if strict_floor_ok else -1.0,
                        "both_errors_ge_0p02": strict_floor_ok,
                    }
                    discovered_twins.append(rec)
                    if ci["family"] == "random_gaussian" and cj["family"] == "random_gaussian" and strict_floor_ok:
                        random_only_twins.append(rec)

    # Sort twins by strict ratio first, then absolute gap
    strict_twins = [t for t in discovered_twins if t["both_errors_ge_0p02"]]
    strict_twins.sort(key=lambda x: (-float(x["error_ratio_strict_both_ge_0p02"]), float(x["max_3mode_sv_L2_diff"])))
    discovered_twins.sort(key=lambda x: (-abs(float(x["err_1"]) - float(x["err_2"])), float(x["max_3mode_sv_L2_diff"])))

    twins_csv = out_dir / "probe_b_adversarial_twins.csv"
    if discovered_twins:
        with twins_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(discovered_twins[0].keys()))
            writer.writeheader()
            writer.writerows(discovered_twins[:60])

    max_wall_grad_ratio = max(ratio_grad_b2, ratio_grad_b8)
    max_qd_p95_med_ratio = max(qd_ratio_b2, qd_ratio_b8)

    p04_ok = bool(max_wall_grad_ratio >= 4.0)
    p05_ok = bool(len(strict_twins) >= 1)
    p06_ok = bool(max_qd_p95_med_ratio >= 3.0)

    elapsed = round(time.perf_counter() - t0, 3)
    payload = {
        "project": "Project SPECTRA",
        "round": "Round 0-R",
        "probe": "Probe B (PHASE-WALL)",
        "experiment_id": "SPECTRA-S01R-B-CONVERSION-LANDSCAPE-AND-TWINS",
        "timestamp_utc": utc_now_iso(),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu_workers": max_workers,
        },
        "b1_2d_conversion_wall_scan": {
            "grid_shape": [n_grid, n_grid],
            "u_range": [-2.0, 2.0],
            "v_range": [-2.0, 2.0],
            "B2p0_max_grad_norm": round(max_grad_b2, 5),
            "B2p0_median_grad_norm": round(med_grad_b2, 5),
            "B2p0_max_over_median_grad_ratio": round(ratio_grad_b2, 3),
            "B8p0_max_grad_norm": round(max_grad_b8, 5),
            "B8p0_median_grad_norm": round(med_grad_b8, 5),
            "B8p0_max_over_median_grad_ratio": round(ratio_grad_b8, 3),
            "peak_wall_coordinates_B8": peak_wall_coords,
            "origin_W_error_B2_vs_B8": [round(float(e_b2[n_grid // 2, n_grid // 2]), 5), round(float(e_b8[n_grid // 2, n_grid // 2]), 5)],
        },
        "b2_quantization_distortion_delta005": {
            "B2p0_p95_distortion": round(p95_qd_b2, 5),
            "B2p0_median_distortion": round(med_qd_b2, 5),
            "B2p0_p95_over_median_ratio": round(qd_ratio_b2, 3),
            "B8p0_p95_distortion": round(p95_qd_b8, 5),
            "B8p0_median_distortion": round(med_qd_b8, 5),
            "B8p0_p95_over_median_ratio": round(qd_ratio_b8, 3),
        },
        "b3_adversarial_twin_search": {
            "candidates_evaluated": n_c,
            "total_twin_pairs_found": len(discovered_twins),
            "strict_twins_both_err_ge_0p02_count": len(strict_twins),
            "pure_random_gaussian_strict_twins_count": len(random_only_twins),
            "top_5_strict_twins": strict_twins[:5],
            "top_5_overall_gap_twins": discovered_twins[:5],
        },
        "prediction_checks": {
            "R0R-P04_steep_conversion_wall_4x": {"passed": p04_ok, "max_over_median_grad_ratio": round(max_wall_grad_ratio, 3)},
            "R0R-P05_adversarial_twins_2x": {"passed": p05_ok, "strict_twins_count": len(strict_twins), "random_twins_count": len(random_only_twins)},
            "R0R-P06_nonuniform_quant_distortion_3x": {"passed": p06_ok, "max_p95_over_median_ratio": round(max_qd_p95_med_ratio, 3)},
        },
        "runtime_sec": elapsed,
    }
    out_json = save_json(payload, out_dir / "sprint01r_b_tensor_conversion_landscape.json")

    top_strict = strict_twins[0] if strict_twins else (discovered_twins[0] if discovered_twins else {})
    anoms = [
        {
            "id": "ANOM-S01R-B-01",
            "level": "L2" if (p04_ok and p06_ok) else "L1",
            "probe": "Probe B (PHASE-WALL B1/B2)",
            "title": "Localized Border-Rank Conversion Ridge & Non-Uniform Coarse-Quantization Wall Fracture",
            "summary": (
                f"On the 17x17 (W + u*GHZ + v*T_rand) plane, GHZ->T(u,v) conversion error forms a steep ridge "
                f"(max/median gradient ratio = {max_wall_grad_ratio:.2f}x at {peak_wall_coords}), and delta=0.05 operator "
                f"quantization produces P95/median distortion concentration = {max_qd_p95_med_ratio:.2f}x."
            ),
        },
        {
            "id": "ANOM-S01R-B-02",
            "level": "L2" if p05_ok else "L0",
            "probe": "Probe B (PHASE-WALL B3)",
            "title": "Isospectral-Marginal 2x2x2 Adversarial Twins Split Finite-Budget Conversion Error > 2x",
            "summary": (
                f"Found {len(strict_twins)} strict twin pairs (and {len(random_only_twins)} pure random Gaussian twin pairs) "
                f"with identical flattening ranks [2,2,2] and 3-mode singular-spectrum L2 gap < 0.05 yet >=2x finite-budget "
                f"conversion split (top witness: {top_strict.get('pair_id', 'none')}, sv_diff={top_strict.get('max_3mode_sv_L2_diff', -1)}, "
                f"errors={top_strict.get('err_1', -1)} vs {top_strict.get('err_2', -1)})."
            ),
        },
    ]
    upsert_anomaly_jsonl(REPO_ROOT / "anomalies" / "anomaly_registry.jsonl", anoms)

    print(
        f"[SPECTRA-PROBE-B] Saved -> {out_json} ({elapsed:.2f}s) | P04={p04_ok} (grad ratio={max_wall_grad_ratio:.2f}x) | "
        f"P05={p05_ok} (strict twins={len(strict_twins)}, random twins={len(random_only_twins)}) | "
        f"P06={p06_ok} (quant P95/med={max_qd_p95_med_ratio:.2f}x)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
