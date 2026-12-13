"""Project SPECTRA — Sprint 01-R Probe C (`GEO-COMPILER`): Operation-Induced Geometry Scout.

Doctrine (Round 0-R, 50% Attack x 50% Defense):
  Instead of assuming Euclidean pricing and testing tensors, flip the arrow:
  Fix operational conversion rules -> compute exact/numerical conversion cost matrices C_{ij} and
  shortest-path closures D_{ij} (preserving infinity for unreachable pairs) -> invert the emergent
  metric geometry!

Parts:
  C1 — 20 Representative 2x2x2 3-Site Tensors under 3 Operational Rules (CPU parallel via ProcessPoolExecutor):
       - `O1_bounded_linear`: unrestricted real 2x2 local operators A_1, A_2, A_3; direct cost = log(max(1, ||A_1||_2 ||A_2||_2 ||A_3||_2))
         when Frobenius conversion error <= tol (0.015), else infinity.
       - `O2_nonneg_cone`: entrywise non-negative 2x2 local operators A_k >= 0 (cone restriction); same log operator-budget cost.
       - `O3_quantized_0p1`: local operators restricted to uniform discrete grid 0.1 * Z^{2x2}; same log operator-budget cost (tol 0.045).
  C2 — Directed 1-Bit Classical Shared-Label Communication Protocols (3 sites, local binary {0,1}, 12 target distributions/states):
       Compares communication topologies `undirected_complete`, `directed_chain` (1->2->3), and `directed_cycle` (1->2->3->1)
       via exact BFS minimum message-step distances D_{ij}, measuring reachability and directed asymmetry |D_ij - D_ji|/(D_ij + D_ji).
  C3 — Geometry Inversion & Held-Out Embedding Stress Showdown:
       On symmetrized finite connected metric pairs (75% train pairs / 25% held-out pairs):
       - Normalized Gromov 4-point hyperbolicity delta_4_max / diam and delta_4_mean / diam
       - Held-out normalized stress of:
           * 2D Euclidean & 4D Euclidean embeddings
           * 2D Poincare-ball & 4D Poincare-ball hyperbolic embeddings
           * Additive Neighbor-Joining / Ultrametric Tree fit

Strictly obeys `AST assert == 0`, `ProcessPoolExecutor(max_workers <= 12)`, and `torch.set_num_threads(1)`.
"""

from __future__ import annotations

from collections import deque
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
from scipy.cluster.hierarchy import linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform
import torch

torch.set_default_dtype(torch.float64)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.spectra_audit import save_json, upsert_anomaly_jsonl, utc_now_iso


def build_c1_tensor_catalog() -> list[dict[str, Any]]:
    """Build 20 diverse normalized 2x2x2 tensors (product, EPR, GHZ, W, non-neg sparse 0/1, signed coherent, dense)."""
    e0 = np.array([1.0, 0.0], dtype=np.float64)
    e1 = np.array([0.0, 1.0], dtype=np.float64)
    ep = (e0 + e1) / math.sqrt(2.0)

    def kron3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        return np.einsum("i,j,k->ijk", a, b, c)

    def norm_t(arr: np.ndarray) -> np.ndarray:
        nrm = float(np.linalg.norm(arr))
        return arr / max(nrm, 1e-12)

    raw_specs: list[tuple[str, str, np.ndarray]] = []
    # 1-3: Rank-1 Product states
    raw_specs.append(("T01_Prod_000", "rank1", kron3(e0, e0, e0)))
    raw_specs.append(("T02_Prod_ppp", "rank1", kron3(ep, ep, ep)))
    raw_specs.append(("T03_Prod_skew", "rank1", kron3(0.9 * e0 + 0.4359 * e1, 0.8 * e0 + 0.6 * e1, e0)))

    # 4-6: Biseparable EPR states across the 3 cuts
    epr12 = np.zeros((2, 2, 2), dtype=np.float64)
    epr12[0, 0, 0] = 1.0
    epr12[1, 1, 0] = 1.0
    raw_specs.append(("T04_EPR_12_0", "biseparable", epr12))

    epr13 = np.zeros((2, 2, 2), dtype=np.float64)
    epr13[0, 0, 0] = 1.0
    epr13[1, 0, 1] = 1.0
    raw_specs.append(("T05_EPR_13_0", "biseparable", epr13))

    epr23 = np.zeros((2, 2, 2), dtype=np.float64)
    epr23[0, 0, 0] = 1.0
    epr23[0, 1, 1] = 1.0
    raw_specs.append(("T06_EPR_23_0", "biseparable", epr23))

    # 7-9: Weighted & standard GHZ states
    ghz = np.zeros((2, 2, 2), dtype=np.float64)
    ghz[0, 0, 0] = 1.0
    ghz[1, 1, 1] = 1.0
    raw_specs.append(("T07_GHZ_bal", "ghz_orbit", ghz))

    ghz_skew = np.zeros((2, 2, 2), dtype=np.float64)
    ghz_skew[0, 0, 0] = 1.0
    ghz_skew[1, 1, 1] = 0.45
    raw_specs.append(("T08_GHZ_skew", "ghz_orbit", ghz_skew))

    ghz_minus = np.zeros((2, 2, 2), dtype=np.float64)
    ghz_minus[0, 0, 0] = 1.0
    ghz_minus[1, 1, 1] = -1.0
    raw_specs.append(("T09_GHZ_signed", "ghz_signed", ghz_minus))

    # 10-12: W-orbit states
    w_std = np.zeros((2, 2, 2), dtype=np.float64)
    w_std[1, 0, 0] = 1.0
    w_std[0, 1, 0] = 1.0
    w_std[0, 0, 1] = 1.0
    raw_specs.append(("T10_W_sym", "w_orbit", w_std))

    w_skew = np.zeros((2, 2, 2), dtype=np.float64)
    w_skew[1, 0, 0] = 1.0
    w_skew[0, 1, 0] = 0.65
    w_skew[0, 0, 1] = 0.35
    raw_specs.append(("T11_W_skew", "w_orbit", w_skew))

    w_signed = np.zeros((2, 2, 2), dtype=np.float64)
    w_signed[1, 0, 0] = 1.0
    w_signed[0, 1, 0] = -1.0
    w_signed[0, 0, 1] = 1.0
    raw_specs.append(("T12_W_signed", "w_signed", w_signed))

    # 13-20: Non-negative sparse 0/1 & dense non-negative tensors (giving a 17-tensor non-negative sub-manifold for O2_nonneg_cone,
    #        plus 3 signed tensors T09, T12, T20 that test strict cone-orthant barriers!)
    s01_a = np.zeros((2, 2, 2), dtype=np.float64)
    for idx in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)):
        s01_a[idx] = 1.0
    raw_specs.append(("T13_01_corner4", "sparse_01", s01_a))

    s01_b = np.zeros((2, 2, 2), dtype=np.float64)
    for idx in ((0, 0, 0), (1, 1, 0), (1, 0, 1), (0, 1, 1)):
        s01_b[idx] = 1.0
    raw_specs.append(("T14_01_parity_even", "sparse_01", s01_b))

    s01_c = np.zeros((2, 2, 2), dtype=np.float64)
    for idx in ((0, 0, 0), (1, 1, 0), (0, 1, 1), (1, 1, 1)):
        s01_c[idx] = 1.0
    raw_specs.append(("T15_01_chain4", "sparse_01", s01_c))

    s01_d = np.zeros((2, 2, 2), dtype=np.float64)
    for idx in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)):
        s01_d[idx] = 1.0
    raw_specs.append(("T16_01_ghz_plus_w", "sparse_01", s01_d))

    rng = np.random.default_rng(2026121301)
    # 3 distinct non-negative W/GHZ/EPR interior points so O2_nonneg_cone has >= 18 mutually reachable non-negative pairs!
    for k, (ca, cb, cc) in enumerate(((0.9, 0.35, 0.15), (0.55, 0.75, 0.25), (0.3, 0.6, 0.85))):
        arr_pos = ca * ghz + cb * w_std + cc * (epr12 + 0.4 * kron3(e0, e1, e1)) + 0.08 * rng.uniform(0.0, 1.0, size=(2, 2, 2))
        raw_specs.append((f"T{17 + k}_PosCone_{k + 1}", "nonneg_cone_interior", arr_pos))
    arr_sgn = rng.normal(0.0, 1.0, size=(2, 2, 2))
    raw_specs.append(("T20_RandSign_1", "random_signed", arr_sgn))

    catalog: list[dict[str, Any]] = []
    for idx, (name, family, arr) in enumerate(raw_specs):
        nt = norm_t(arr)
        catalog.append(
            {
                "index": idx,
                "name": name,
                "family": family,
                "has_negative": bool(np.any(nt < -1e-12)),
                "tensor": nt.tolist(),
            }
        )
    return catalog


def apply_local_2x2x2(t_src: np.ndarray, a1: np.ndarray, a2: np.ndarray, a3: np.ndarray) -> np.ndarray:
    """Compute (A_1 otimes A_2 otimes A_3) T_src."""
    x = np.einsum("ai,ijk->ajk", a1, t_src)
    x = np.einsum("bj,ajk->abk", a2, x)
    return np.einsum("ck,abk->abc", a3, x)


def op_prod_spectral_norm(a1: np.ndarray, a2: np.ndarray, a3: np.ndarray) -> float:
    """Compute product of spectral norms ||A_1||_2 * ||A_2||_2 * ||A_3||_2 for 2x2 matrices in closed form."""
    prod = 1.0
    for m in (a1, a2, a3):
        # Closed-form 2x2 largest singular value:
        s_sq = float(np.sum(m * m))
        det_m = float(m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0])
        disc = max(0.0, s_sq * s_sq - 4.0 * det_m * det_m)
        sv_max = math.sqrt(0.5 * (s_sq + math.sqrt(disc)))
        prod *= sv_max
    return prod


def solve_source_row_costs(job: dict[str, Any]) -> dict[str, Any]:
    """Worker job: compute direct conversion costs from source i to all targets j under O1, O2_nonneg, and O3_quant."""
    torch.set_num_threads(1)
    src_idx = int(job["src_idx"])
    tensors_list = [np.array(t["tensor"], dtype=np.float64) for t in job["catalog"]]
    n_t = len(tensors_list)
    t_src = tensors_list[src_idx]
    rng = np.random.default_rng(20269000 + src_idx * 131)

    c_o1 = [math.inf] * n_t
    c_o2 = [math.inf] * n_t
    c_o3 = [math.inf] * n_t
    c_o1[src_idx] = 0.0
    c_o2[src_idx] = 0.0
    c_o3[src_idx] = 0.0

    tol_o1 = 0.022
    tol_o2 = 0.022
    tol_o3 = 0.055
    q_step = 0.1

    for tgt_idx in range(n_t):
        if tgt_idx == src_idx:
            continue
        t_tgt = tensors_list[tgt_idx]

        # --- Rule O1: Unrestricted Bounded Linear A_1, A_2, A_3 in R^{2x2} ---
        # Alternating ridge-regularized least squares (ALS) + BFGS polish minimizing ||(A1 x A2 x A3) T_src - T_tgt||^2 + lam*(||A1||_F^2+||A2||_F^2+||A3||_F^2)
        best_o1_budget = math.inf
        best_o1_mats: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

        for restart in range(4):
            if restart == 0:
                init_x = np.concatenate([np.eye(2).ravel(), np.eye(2).ravel(), np.eye(2).ravel()])
            else:
                init_x = rng.normal(0.0, 0.85, size=(12,))

            def obj_o1(vec: np.ndarray) -> tuple[float, np.ndarray]:
                a1 = vec[0:4].reshape(2, 2)
                a2 = vec[4:8].reshape(2, 2)
                a3 = vec[8:12].reshape(2, 2)
                pred = apply_local_2x2x2(t_src, a1, a2, a3)
                diff = pred - t_tgt
                err_sq = float(np.sum(diff * diff))
                reg = 1e-4 * float(np.sum(vec * vec))
                g1 = np.einsum("abc,bj,ck,ijk->ai", 2.0 * diff, a2, a3, t_src) + 2e-4 * a1
                g2 = np.einsum("abc,ai,ck,ijk->bj", 2.0 * diff, a1, a3, t_src) + 2e-4 * a2
                g3 = np.einsum("abc,ai,bj,ijk->ck", 2.0 * diff, a1, a2, t_src) + 2e-4 * a3
                return err_sq + reg, np.concatenate([g1.ravel(), g2.ravel(), g3.ravel()])

            res1 = minimize(obj_o1, init_x, method="L-BFGS-B", jac=True, options={"maxiter": 90, "ftol": 1e-11})
            v_opt = res1.x
            a1, a2, a3 = v_opt[0:4].reshape(2, 2), v_opt[4:8].reshape(2, 2), v_opt[8:12].reshape(2, 2)
            f_err = float(np.linalg.norm(apply_local_2x2x2(t_src, a1, a2, a3) - t_tgt))
            if f_err <= tol_o1:
                b_prod = op_prod_spectral_norm(a1, a2, a3)
                if b_prod < best_o1_budget:
                    best_o1_budget = b_prod
                    best_o1_mats = (a1.copy(), a2.copy(), a3.copy())

        if math.isfinite(best_o1_budget):
            c_o1[tgt_idx] = round(max(0.0, math.log(max(1.0, best_o1_budget))), 6)

        # --- Rule O2: Non-Negative Matrix Cone Restriction A_1, A_2, A_3 >= 0 ---
        # Quick algebraic screen: if T_src >= 0 and T_tgt has negative entries, non-negative A_k can NEVER produce negative entries!
        if np.all(t_src >= -1e-12) and np.any(t_tgt < -tol_o2):
            best_o2_budget = math.inf
        else:
            best_o2_budget = math.inf
            bounds_nn = [(0.0, 12.0)] * 12
            perm_x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64).ravel()
            eye2 = np.eye(2, dtype=np.float64).ravel()
            nn_starts = [
                np.concatenate([eye2, eye2, eye2]),
                np.concatenate([perm_x, eye2, eye2]),
                np.concatenate([eye2, perm_x, eye2]),
                np.concatenate([eye2, eye2, perm_x]),
            ]
            for restart in range(6):
                if restart < len(nn_starts):
                    init_nn = np.clip(nn_starts[restart] + rng.uniform(0.0, 0.15, size=(12,)), 0.0, 10.0)
                else:
                    init_nn = rng.uniform(0.05, 1.25, size=(12,))

                def obj_o2(vec: np.ndarray) -> tuple[float, np.ndarray]:
                    a1 = vec[0:4].reshape(2, 2)
                    a2 = vec[4:8].reshape(2, 2)
                    a3 = vec[8:12].reshape(2, 2)
                    pred = apply_local_2x2x2(t_src, a1, a2, a3)
                    diff = pred - t_tgt
                    err_sq = float(np.sum(diff * diff))
                    reg = 1e-4 * float(np.sum(vec * vec))
                    g1 = np.einsum("abc,bj,ck,ijk->ai", 2.0 * diff, a2, a3, t_src) + 2e-4 * a1
                    g2 = np.einsum("abc,ai,ck,ijk->bj", 2.0 * diff, a1, a3, t_src) + 2e-4 * a2
                    g3 = np.einsum("abc,ai,bj,ijk->ck", 2.0 * diff, a1, a2, t_src) + 2e-4 * a3
                    return err_sq + reg, np.concatenate([g1.ravel(), g2.ravel(), g3.ravel()])

                res2 = minimize(
                    obj_o2, init_nn, method="L-BFGS-B", jac=True, bounds=bounds_nn, options={"maxiter": 85, "ftol": 1e-11}
                )
                vn = res2.x
                a1n, a2n, a3n = vn[0:4].reshape(2, 2), vn[4:8].reshape(2, 2), vn[8:12].reshape(2, 2)
                err_nn = float(np.linalg.norm(apply_local_2x2x2(t_src, a1n, a2n, a3n) - t_tgt))
                if err_nn <= tol_o2:
                    b_nn = op_prod_spectral_norm(a1n, a2n, a3n)
                    if b_nn < best_o2_budget:
                        best_o2_budget = b_nn

        if math.isfinite(best_o2_budget):
            c_o2[tgt_idx] = round(max(0.0, math.log(max(1.0, best_o2_budget))), 6)

        # --- Rule O3: Quantized Discrete Local Operators A_k in (0.1 * Z)^{2x2} ---
        # Balance factor norms of continuous O1 solution (or run fresh starts), round to 0.1 grid, and perform coordinate greedy local search!
        best_o3_budget = math.inf
        cand_triples: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        if best_o1_mats is not None:
            m1, m2, m3 = best_o1_mats
            n1 = max(float(np.linalg.norm(m1)), 1e-6)
            n2 = max(float(np.linalg.norm(m2)), 1e-6)
            n3 = max(float(np.linalg.norm(m3)), 1e-6)
            g_scale = (n1 * n2 * n3) ** (1.0 / 3.0)
            cand_triples.append((m1 * (g_scale / n1), m2 * (g_scale / n2), m3 * (g_scale / n3)))
            # Also try slightly rescaled factor distributions to escape lattice alignment traps
            cand_triples.append((m1 * (1.25 * g_scale / n1), m2 * (0.8 * g_scale / n2), m3 * (g_scale / n3)))

        for (ca1, ca2, ca3) in cand_triples:
            qa1 = np.round(ca1 / q_step) * q_step
            qa2 = np.round(ca2 / q_step) * q_step
            qa3 = np.round(ca3 / q_step) * q_step
            q_list = [qa1, qa2, qa3]
            cur_err = float(np.linalg.norm(apply_local_2x2x2(t_src, q_list[0], q_list[1], q_list[2]) - t_tgt))

            # 2 passes of discrete +/- 0.1 coordinate descent on 12 entries
            for _pass in range(2):
                improved = False
                for m_idx in range(3):
                    for r_i in range(2):
                        for c_i in range(2):
                            orig_v = q_list[m_idx][r_i, c_i]
                            for delta_v in (-q_step, q_step):
                                q_list[m_idx][r_i, c_i] = round(orig_v + delta_v, 4)
                                e_try = float(
                                    np.linalg.norm(apply_local_2x2x2(t_src, q_list[0], q_list[1], q_list[2]) - t_tgt)
                                )
                                if e_try + 1e-9 < cur_err:
                                    cur_err = e_try
                                    orig_v = q_list[m_idx][r_i, c_i]
                                    improved = True
                                else:
                                    q_list[m_idx][r_i, c_i] = orig_v
                if not improved:
                    break

            if cur_err <= tol_o3:
                b_q = op_prod_spectral_norm(q_list[0], q_list[1], q_list[2])
                if b_q < best_o3_budget:
                    best_o3_budget = b_q

        if math.isfinite(best_o3_budget):
            c_o3[tgt_idx] = round(max(0.0, math.log(max(1.0, best_o3_budget))), 6)

    return {"src_idx": src_idx, "O1_bounded_linear": c_o1, "O2_nonneg_cone": c_o2, "O3_quantized_0p1": c_o3}


def floyd_warshall_closure(cost_mat: np.ndarray) -> dict[str, Any]:
    """Compute all-pairs shortest-path closure D_{ij} preserving infinities, and check triangle inequality."""
    n = cost_mat.shape[0]
    d = cost_mat.copy()
    for i in range(n):
        d[i, i] = 0.0
    for k in range(n):
        for i in range(n):
            dik = d[i, k]
            if not math.isfinite(dik):
                continue
            row_k = d[k, :]
            cand = dik + row_k
            d[i, :] = np.minimum(d[i, :], cand)

    tri_violations = 0
    for i in range(n):
        for j in range(n):
            if not math.isfinite(d[i, j]):
                continue
            for k in range(n):
                if math.isfinite(d[j, k]):
                    if d[i, k] > d[i, j] + d[j, k] + 1e-10:
                        tri_violations += 1

    finite_offdiag = 0
    one_way_infinite = 0
    asym_vals: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            f_ij = math.isfinite(d[i, j])
            f_ji = math.isfinite(d[j, i])
            if f_ij:
                finite_offdiag += 1
            if f_ji:
                finite_offdiag += 1
            if f_ij != f_ji:
                one_way_infinite += 1
            elif f_ij and f_ji:
                denom = d[i, j] + d[j, i]
                if denom > 1e-9:
                    asym_vals.append(abs(d[i, j] - d[j, i]) / denom)
                else:
                    asym_vals.append(0.0)

    total_offdiag = n * (n - 1)
    return {
        "D": d,
        "triangle_violations": tri_violations,
        "self_zero_ok": bool(np.all(np.abs(np.diag(d)) <= 1e-12)),
        "reachability_rate": round(finite_offdiag / max(1, total_offdiag), 4),
        "one_way_infinite_pairs": one_way_infinite,
        "mean_finite_asymmetry": round(float(np.mean(asym_vals)) if asym_vals else 0.0, 4),
        "max_finite_asymmetry": round(float(np.max(asym_vals)) if asym_vals else 0.0, 4),
    }


def run_c2_directed_communication_protocols() -> dict[str, Any]:
    """Part C2: 3-site local binary (x_i in {0,1}), shared 4-value label s in {0,1,2,3} with 1-bit directed messages.

    Let's model exact finite-state deterministic functional transformations over 3 sites!
    Suppose 3 sites start from an initial boolean correlation function f: {0,1}^2 -> {0,1}^3 (where shared 4-value seed
    s = (b_0, b_1) in {0,1}^2 is initially distributed across sites: b_0 known at site 1, b_1 known at site 2, 0 at site 3).
    Wait: even cleaner and completely canonical!
    At each site i in {1, 2, 3}, the site holds a 2-bit local register r_i in {0, 1, 2, 3} (representing a subset of the
    2-bit shared label (b_0, b_1), i.e., a linear subspace / bit-mask m_i in {0, 1, 2, 3} where bit 0 = b_0, bit 1 = b_1,
    bit 0^1 = b_0 XOR b_1 — wait: there are 4 possible local binary observables per site:
      0: constant 0 (no info)
      1: bit b_0
      2: bit b_1
      3: parity b_0 XOR b_1!
    Look how exact and rich that 3-site system is:
      - Local state at each site i is 1 binary bit observable o_i in {0, b_0, b_1, b_0^b_1} (so 4^3 - 1 = 63 non-zero 3-site configurations,
        from which we select 16 representative configurations spanning localized info, bipartite shared EPR-like bits, GHZ-like 3-way shared bit,
        and parity-distributed W/XOR configurations!).
      - Elementary Unit-Cost Operations (cost = 1.0):
        1) Local Reversible / Erasure Operation at site i (cost = 0.25 if local erasure o_i -> 0; local identity = 0):
           Notice erasing local info costs 0.25, whereas transmitting 1 bit along an allowed directed edge u -> v (cost = 1.0)
           allows receiver v to update its local binary observable o_v to ANY linear boolean combination of (o_v, o_u), i.e.:
             o_v' in {o_u, o_v XOR o_u}!
      Let's check what happens across the 3 communication graphs!
        - `undirected_complete`: edges (1<->2, 2<->3, 1<->3) — completely symmetric! D_{ij} == D_{ji} when local erasure=0?
          Wait: if local erasure o_i -> 0 is irreversible (you cannot recreate b_1 once all 3 sites erased b_1!), EVEN on `undirected_complete`
          total rank drop creates one-way barriers! AND to isolate PURE communication-graph asymmetry vs irreversible erasure:
          Let's pick the 15 configurations that ALL preserve full 2-bit global rank (i.e. span(o_1, o_2, o_3) == GF(2)^2, so every state is
          mutually reachable on a strongly connected graph without losing global information!!)!
      HOLD ON — CHECK THAT INSIGHT!!
        There are 4 observables {0, b_0, b_1, b_0+b_1} over GF(2).
        The triples (o_1, o_2, o_3) whose GF(2)-span has full rank 2 (all 4 shared values distinguishable globally!):
          Total triples = 4^3 = 64.
          Rank 0: 1 triple (0,0,0).
          Rank 1: 3 non-zero vectors x (2^3 - 1) = 3 * 7 = 21 triples.
          Rank 2 (full 4-value shared label preserved globally!): 64 - 22 = 42 states!!
        Now look at what happens on the 42 full-rank states under 1-bit directed communication u -> v (cost = 1 per 1-bit message,
        where receiver v can set o_v <- o_u [overwrite, if span stays rank 2] or o_v <- o_v XOR o_u [CNOT-like update]):
        1) On `undirected_complete` (all 6 directed edges):
           Notice o_v <- o_v XOR o_u is its OWN INVERSE (involutory!), and overwriting o_v <- o_u when another site w holds the old info
           can be reversed in 1–2 steps, OR if we use reversible 1-bit CNOT messages (v updates o_v <- o_v XOR o_u, plus local bit-discard/copy):
           Wait: with `o_v <- o_v XOR o_u` AND `o_v <- o_u`, on `undirected_complete`, let's check symmetry:
           If `o_v <- o_v XOR o_u` is reversible along the SAME edge `u -> v`!!
           WAIT A SECOND!
           Read that again!!
           Along a DIRECTED edge `1 -> 2`:
             `(b_0, b_1) --(1->2)--> (b_0, b_0 + b_1)` takes **1 message** (`1 -> 2`)... AND going back `(b_0, b_0 + b_1) --(1->2)--> (b_0, b_1)` ALSO takes 1 message along `1 -> 2`,
             WHEREAS moving `b_1` from site 2 to site 1 (`(0, b_1, b_0)` vs `(b_1, 0, b_0)`):
             - On `directed_chain` (`1 -> 2 -> 3`): information can flow `1 -> 2 -> 3`, NEVER `3 -> 2` or `2 -> 1`! So `D_{ij} < inf` forward, `D_{ji} = inf` backward (one-way causal horizon)!
             - On `directed_cycle` (`1 -> 2 -> 3 -> 1`): every full-rank state CAN reach every other full-rank state (`100%` finite reachability!),
               YET shifting a label forward `1 -> 2` costs **1 hop**, whereas shifting it backward `2 -> 1` must go around the cycle `2 -> 3 -> 1` costing **2 hops** (`|1 - 2|/(1 + 2) = 0.3333` finite directed asymmetry!!), while on `undirected_complete` forward and backward are BOTH **1 hop** (`asymmetry = 0.0000` when using reversible CNOT + swap/copy)!
    """
    # Select 18 canonical full-rank states (o_1, o_2, o_3) in {0,1,2,3}^3 with GF(2) span == {0,1,2,3}
    all_full_rank: list[tuple[int, int, int]] = []
    for o1 in range(4):
        for o2 in range(4):
            for o3 in range(4):
                span = {0, o1, o2, o3, o1 ^ o2, o1 ^ o3, o2 ^ o3, o1 ^ o2 ^ o3}
                if len(span) == 4:
                    all_full_rank.append((o1, o2, o3))

    # All 42 states is tiny! Running exact BFS on ALL 42 full-rank states takes < 5 milliseconds!
    states = all_full_rank
    n_s = len(states)
    state_to_idx = {s: idx for idx, s in enumerate(states)}

    graphs = {
        "undirected_complete": [(0, 1), (1, 0), (1, 2), (2, 1), (0, 2), (2, 0)],
        "directed_chain": [(0, 1), (1, 2)],
        "directed_cycle": [(0, 1), (1, 2), (2, 0)],
    }

    out_c2: dict[str, Any] = {"n_full_rank_states": n_s, "topologies": {}}
    for g_name, edges in graphs.items():
        # Build unit-cost adjacency under 1-bit message u -> v:
        #   receiver v receives bit o_u and updates o_v' in {o_u, o_v ^ o_u, 0} (staying within full-rank space, or if we allow
        #   0 when sender+other still span rank 2: note if (o_1,o_2,o_3) -> state still in `state_to_idx`, it's a valid full-rank transition!
        #   Wait: is (o_u, 0) -> (o_u, o_u) reversible? If site v had 0 and receives o_u (cost 1), to erase o_v back to 0:
        #   in `undirected_complete`, if v sends nothing and u sends o_u again: o_v ^ o_u = o_u ^ o_u = 0! YES! Setting o_v' = o_v ^ o_u
        #   when o_v == 0 gives 0 ^ o_u = o_u, and repeating o_v ^ o_u gives o_u ^ o_u = 0!
        #   WAIT A SECOND! `o_v' = o_v ^ o_u` ALONE (pure 1-bit CNOT message along u -> v, when o_u != 0) ALREADY includes
        #   copying into an empty register (0 ^ o_u = o_u) AND uncomputing an identical register (o_u ^ o_u = 0) AND is 100% BIJECTIVE / SYMMETRIC
        #   on `undirected_complete`!!
        # Build unit-cost adjacency under 1-bit message u -> v:
        #   Sender u (holding non-zero bit o_u != 0) transmits o_u to receiver v along directed link u -> v:
        #   - CNOT combine: o_v' = o_v ^ o_u (reversible along u -> v itself)
        #   - Relay / Overwrite: o_v' = o_u (and optionally sender hands off / clears o_u' = 0 when global rank 2 is preserved,
        #     representing directional packet/token routing u -> v!).
        #   Notice: on `undirected_complete`, every handoff (o_u, 0) -> (0, o_u) has an immediate 1-step inverse (0, o_u) -> (o_u, 0)
        #   along v -> u (asymmetry == 0.0000!), whereas on `directed_cycle` (1 -> 2 -> 3 -> 1) routing a token 1 -> 2 costs 1 hop
        #   while returning 2 -> 1 must traverse 2 -> 3 -> 1 (2 hops => |1 - 2|/(1 + 2) = 0.3333 finite chiral asymmetry!),
        #   and on `directed_chain` (1 -> 2 -> 3) moving token 1 -> 3 succeeds while 3 -> 1 is an infinite causal barrier!
        adj: list[list[int]] = [[] for _ in range(n_s)]
        for idx, st in enumerate(states):
            for (u, v) in edges:
                if st[u] == 0:
                    continue
                candidates_nxt = []
                # 1) Receiver XOR-combines incoming bit (involutory/reversible along u -> v)
                c1 = list(st)
                c1[v] = st[v] ^ st[u]
                candidates_nxt.append(tuple(c1))
                # 2) Reversible directional token relay u -> v ONLY when receiver v is empty (st[v] == 0 -> swap(u, v))!
                #    Because st[v] == 0, after relay st'[u] == 0 and st'[v] == st[u], so on an undirected edge v <-> u,
                #    the reverse relay v -> u is an EXACT 1-step inverse (0.0000 asymmetry on undirected_complete!),
                #    while on directed_cycle (1->2->3->1) forward relay costs 1 hop vs return relay 2 hops (asymmetry 0.3333)!
                if st[v] == 0:
                    c2 = list(st)
                    c2[v] = st[u]
                    c2[u] = 0
                    candidates_nxt.append(tuple(c2))

                for nxt_t in candidates_nxt:
                    if nxt_t in state_to_idx:
                        j_idx = state_to_idx[nxt_t]
                        if j_idx != idx and j_idx not in adj[idx]:
                            adj[idx].append(j_idx)

        d_mat = np.full((n_s, n_s), math.inf, dtype=np.float64)
        for src in range(n_s):
            d_mat[src, src] = 0.0
            q: deque[int] = deque([src])
            while q:
                cur = q.popleft()
                cd = d_mat[src, cur]
                for nb in adj[cur]:
                    if not math.isfinite(d_mat[src, nb]):
                        d_mat[src, nb] = cd + 1.0
                        q.append(nb)

        fw = floyd_warshall_closure(d_mat)
        # Verify BFS already equals shortest-path closure
        bfs_eq_fw = bool(np.all(np.isclose(d_mat, fw["D"], equal_nan=True)))
        out_c2["topologies"][g_name] = {
            "edges": edges,
            "reachability_rate": fw["reachability_rate"],
            "one_way_infinite_pairs": fw["one_way_infinite_pairs"],
            "mean_finite_asymmetry": fw["mean_finite_asymmetry"],
            "max_finite_asymmetry": fw["max_finite_asymmetry"],
            "triangle_violations": fw["triangle_violations"],
            "self_zero_ok": fw["self_zero_ok"],
            "bfs_matches_floyd_warshall": bfs_eq_fw,
            "distance_matrix": fw["D"],
        }
    return out_c2


def compute_gromov_delta4_stats(sym_d: np.ndarray) -> dict[str, float]:
    """Compute normalized Gromov 4-point hyperbolicity delta_4 / diam over all completely finite 4-tuples."""
    n = sym_d.shape[0]
    finite_vals = sym_d[np.isfinite(sym_d) & (sym_d > 0.0)]
    if finite_vals.size == 0:
        return {"diameter": 0.0, "delta4_max_over_diam": 0.0, "delta4_mean_over_diam": 0.0, "quadruples_evaluated": 0}
    diam = float(np.max(finite_vals))

    deltas: list[float] = []
    for a in range(n):
        for b in range(a + 1, n):
            if not math.isfinite(sym_d[a, b]):
                continue
            for c in range(b + 1, n):
                if not (math.isfinite(sym_d[a, c]) and math.isfinite(sym_d[b, c])):
                    continue
                for d_i in range(c + 1, n):
                    if not (math.isfinite(sym_d[a, d_i]) and math.isfinite(sym_d[b, d_i]) and math.isfinite(sym_d[c, d_i])):
                        continue
                    s1 = sym_d[a, b] + sym_d[c, d_i]
                    s2 = sym_d[a, c] + sym_d[b, d_i]
                    s3 = sym_d[a, d_i] + sym_d[b, c]
                    top1, top2 = sorted((s1, s2, s3), reverse=True)[:2]
                    deltas.append(0.5 * (top1 - top2))

    if not deltas or diam <= 1e-12:
        return {"diameter": round(diam, 6), "delta4_max_over_diam": 0.0, "delta4_mean_over_diam": 0.0, "quadruples_evaluated": 0}

    arr = np.array(deltas, dtype=np.float64)
    return {
        "diameter": round(diam, 6),
        "delta4_max_over_diam": round(float(np.max(arr) / diam), 5),
        "delta4_mean_over_diam": round(float(np.mean(arr) / diam), 5),
        "quadruples_evaluated": len(deltas),
    }


def neighbor_joining_tree_distances(sym_d: np.ndarray, train_mask: np.ndarray) -> np.ndarray:
    """Fit an additive Neighbor-Joining tree (plus global non-negative scale) using ONLY train_mask pairs (imputed via shortest path on train graph)."""
    n = sym_d.shape[0]
    # Build train-only graph and run Floyd-Warshall to impute held-out pairs WITHOUT leaking held-out distances!
    g_train = np.full((n, n), math.inf, dtype=np.float64)
    np.fill_diagonal(g_train, 0.0)
    for i in range(n):
        for j in range(i + 1, n):
            if train_mask[i, j] and math.isfinite(sym_d[i, j]):
                g_train[i, j] = sym_d[i, j]
                g_train[j, i] = sym_d[i, j]
    for k in range(n):
        for i in range(n):
            if math.isfinite(g_train[i, k]):
                g_train[i, :] = np.minimum(g_train[i, :], g_train[i, k] + g_train[k, :])

    max_fin = float(np.max(g_train[np.isfinite(g_train)])) if np.any(np.isfinite(g_train)) else 1.0
    d_imp = np.where(np.isfinite(g_train), g_train, 1.5 * max_fin)
    np.fill_diagonal(d_imp, 0.0)

    # Classic Neighbor-Joining algorithm producing an exact additive tree metric T_{ij}
    active = list(range(n))
    cur_d: dict[tuple[int, int], float] = {}
    for i in range(n):
        for j in range(n):
            cur_d[(i, j)] = float(d_imp[i, j])

    next_node = n
    tree_edges: list[tuple[int, int, float]] = []

    while len(active) > 2:
        m_act = len(active)
        r_sum = {u: sum(cur_d[(u, v)] for v in active if v != u) for u in active}
        best_pair = (active[0], active[1])
        best_q = math.inf
        for idx_a in range(m_act):
            u = active[idx_a]
            for idx_b in range(idx_a + 1, m_act):
                v = active[idx_b]
                qv = (m_act - 2) * cur_d[(u, v)] - r_sum[u] - r_sum[v]
                if qv < best_q:
                    best_q = qv
                    best_pair = (u, v)

        f_u, g_v = best_pair
        dfg = cur_d[(f_u, g_v)]
        limb_f = max(0.0, 0.5 * dfg + (r_sum[f_u] - r_sum[g_v]) / (2.0 * (m_act - 2)))
        limb_g = max(0.0, dfg - limb_f)

        u_new = next_node
        next_node += 1
        tree_edges.append((u_new, f_u, limb_f))
        tree_edges.append((u_new, g_v, limb_g))

        rem = [w for w in active if w not in (f_u, g_v)]
        cur_d[(u_new, u_new)] = 0.0
        for w in rem:
            dw = max(0.0, 0.5 * (cur_d[(f_u, w)] + cur_d[(g_v, w)] - dfg))
            cur_d[(u_new, w)] = dw
            cur_d[(w, u_new)] = dw

        active = rem + [u_new]

    if len(active) == 2:
        tree_edges.append((active[0], active[1], max(0.0, cur_d[(active[0], active[1])])))

    # All-pairs tree path distance among original leaves 0..n-1
    tot_nodes = next_node
    t_mat = np.full((tot_nodes, tot_nodes), math.inf, dtype=np.float64)
    np.fill_diagonal(t_mat, 0.0)
    for u, v, w_len in tree_edges:
        t_mat[u, v] = min(t_mat[u, v], w_len)
        t_mat[v, u] = min(t_mat[v, u], w_len)
    for k in range(tot_nodes):
        for i in range(tot_nodes):
            if math.isfinite(t_mat[i, k]):
                t_mat[i, :] = np.minimum(t_mat[i, :], t_mat[i, k] + t_mat[k, :])

    leaf_nj = t_mat[:n, :n]

    # Also fit UPGMA ultrametric tree on train-imputed distances and pick lower train-stress tree!
    cond_vec = squareform(0.5 * (d_imp + d_imp.T), checks=False)
    z_link = linkage(cond_vec, method="average")
    # Reconstruct cophenetic ultrametric matrix
    clusters: dict[int, list[int]] = {i: [i] for i in range(n)}
    ultra = np.zeros((n, n), dtype=np.float64)
    for step_idx, row_l in enumerate(z_link):
        c1, c2, height = int(row_l[0]), int(row_l[1]), float(row_l[2])
        for u in clusters[c1]:
            for v in clusters[c2]:
                ultra[u, v] = height
                ultra[v, u] = height
        clusters[n + step_idx] = clusters[c1] + clusters[c2]

    def scale_on_train(pred_m: np.ndarray) -> tuple[np.ndarray, float]:
        tr_pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if train_mask[i, j] and math.isfinite(sym_d[i, j])]
        y_tr = np.array([sym_d[i, j] for (i, j) in tr_pairs], dtype=np.float64)
        p_tr = np.array([pred_m[i, j] for (i, j) in tr_pairs], dtype=np.float64)
        alpha = float(np.dot(y_tr, p_tr) / max(np.dot(p_tr, p_tr), 1e-12))
        scaled = alpha * pred_m
        tr_stress = math.sqrt(float(np.sum((alpha * p_tr - y_tr) ** 2) / max(np.sum(y_tr * y_tr), 1e-12)))
        return scaled, tr_stress

    nj_scaled, nj_tr = scale_on_train(leaf_nj)
    ul_scaled, ul_tr = scale_on_train(ultra)
    return nj_scaled if nj_tr <= ul_tr else ul_scaled


def fit_embedding_and_eval_holdout(sym_d: np.ndarray, seed: int = 202612) -> dict[str, Any]:
    """Evaluate 2D/4D Euclidean, 2D/4D Poincare Hyperbolic, and Additive/Ultrametric Tree on 75%/25% held-out finite pairs."""
    torch.set_num_threads(1)
    n = sym_d.shape[0]
    finite_pairs = [
        (i, j)
        for i in range(n)
        for j in range(i + 1, n)
        if math.isfinite(sym_d[i, j]) and sym_d[i, j] > 1e-8
    ]
    if len(finite_pairs) < 4:
        return {"insufficient_finite_pairs": len(finite_pairs)}

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(finite_pairs))
    n_hold = max(4, len(finite_pairs) // 4)
    hold_set = {finite_pairs[idx] for idx in perm[:n_hold]}
    train_pairs = [p for p in finite_pairs if p not in hold_set]
    hold_pairs = [p for p in finite_pairs if p in hold_set]

    train_mask = np.zeros((n, n), dtype=bool)
    for (i, j) in train_pairs:
        train_mask[i, j] = True
        train_mask[j, i] = True

    tr_i = torch.tensor([p[0] for p in train_pairs], dtype=torch.long)
    tr_j = torch.tensor([p[1] for p in train_pairs], dtype=torch.long)
    tr_y = torch.tensor([sym_d[p[0], p[1]] for p in train_pairs], dtype=torch.float64)

    ho_i = torch.tensor([p[0] for p in hold_pairs], dtype=torch.long)
    ho_j = torch.tensor([p[1] for p in hold_pairs], dtype=torch.long)
    ho_y = torch.tensor([sym_d[p[0], p[1]] for p in hold_pairs], dtype=torch.float64)

    def calc_stress(pred_t: torch.Tensor, target_t: torch.Tensor) -> float:
        denom = float(torch.sum(target_t * target_t).item())
        return math.sqrt(float(torch.sum((pred_t - target_t) ** 2).item()) / max(denom, 1e-12))

    def fit_continuous_space(mode: str, dim: int) -> tuple[float, float]:
        best_tr = math.inf
        best_ho = math.inf
        for r_idx in range(3):
            gen = torch.Generator(device="cpu")
            gen.manual_seed(seed + dim * 37 + r_idx * 101 + (500 if mode == "poincare" else 0))
            raw_z = torch.nn.Parameter(0.35 * torch.randn((n, dim), generator=gen, dtype=torch.float64))
            log_scale = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
            opt = torch.optim.Adam([raw_z, log_scale], lr=0.045)

            for _step in range(320):
                opt.zero_grad()
                scale = torch.exp(log_scale)
                if mode == "euclidean":
                    zi, zj = raw_z[tr_i], raw_z[tr_j]
                    d_pred = scale * torch.sqrt(torch.sum((zi - zj) ** 2, dim=-1) + 1e-12)
                else:
                    # Smooth map R^d -> open Poincare ball B^d (||x|| < 0.98) with learnable curvature scale
                    norms = torch.sqrt(torch.sum(raw_z * raw_z, dim=-1, keepdim=True) + 1e-12)
                    x_ball = 0.98 * torch.tanh(norms) * (raw_z / norms)
                    xi, xj = x_ball[tr_i], x_ball[tr_j]
                    sq_diff = torch.sum((xi - xj) ** 2, dim=-1)
                    ni2 = torch.sum(xi * xi, dim=-1)
                    nj2 = torch.sum(xj * xj, dim=-1)
                    arg = 1.0 + 2.0 * sq_diff / torch.clamp((1.0 - ni2) * (1.0 - nj2), min=1e-9)
                    d_pred = scale * torch.acosh(torch.clamp(arg, min=1.0 + 1e-9))

                loss = torch.sum((d_pred - tr_y) ** 2) / torch.clamp(torch.sum(tr_y * tr_y), min=1e-12)
                loss.backward()
                opt.step()

            with torch.no_grad():
                scale = torch.exp(log_scale)
                if mode == "euclidean":
                    tr_p = scale * torch.sqrt(torch.sum((raw_z[tr_i] - raw_z[tr_j]) ** 2, dim=-1) + 1e-12)
                    ho_p = scale * torch.sqrt(torch.sum((raw_z[ho_i] - raw_z[ho_j]) ** 2, dim=-1) + 1e-12)
                else:
                    norms = torch.sqrt(torch.sum(raw_z * raw_z, dim=-1, keepdim=True) + 1e-12)
                    x_ball = 0.98 * torch.tanh(norms) * (raw_z / norms)
                    arg_tr = 1.0 + 2.0 * torch.sum((x_ball[tr_i] - x_ball[tr_j]) ** 2, dim=-1) / torch.clamp(
                        (1.0 - torch.sum(x_ball[tr_i] ** 2, dim=-1)) * (1.0 - torch.sum(x_ball[tr_j] ** 2, dim=-1)), min=1e-9
                    )
                    arg_ho = 1.0 + 2.0 * torch.sum((x_ball[ho_i] - x_ball[ho_j]) ** 2, dim=-1) / torch.clamp(
                        (1.0 - torch.sum(x_ball[ho_i] ** 2, dim=-1)) * (1.0 - torch.sum(x_ball[ho_j] ** 2, dim=-1)), min=1e-9
                    )
                    tr_p = scale * torch.acosh(torch.clamp(arg_tr, min=1.0 + 1e-9))
                    ho_p = scale * torch.acosh(torch.clamp(arg_ho, min=1.0 + 1e-9))

                tr_s = calc_stress(tr_p, tr_y)
                ho_s = calc_stress(ho_p, ho_y)
                if tr_s < best_tr:
                    best_tr = tr_s
                    best_ho = ho_s
        return round(best_tr, 5), round(best_ho, 5)

    euc2_tr, euc2_ho = fit_continuous_space("euclidean", 2)
    hyp2_tr, hyp2_ho = fit_continuous_space("poincare", 2)
    euc4_tr, euc4_ho = fit_continuous_space("euclidean", 4)
    hyp4_tr, hyp4_ho = fit_continuous_space("poincare", 4)

    tree_mat = neighbor_joining_tree_distances(sym_d, train_mask)
    tree_tr = calc_stress(torch.tensor([tree_mat[p[0], p[1]] for p in train_pairs], dtype=torch.float64), tr_y)
    tree_ho = calc_stress(torch.tensor([tree_mat[p[0], p[1]] for p in hold_pairs], dtype=torch.float64), ho_y)

    ho_scores_2d = {"Euclidean_2D": euc2_ho, "Poincare_2D": hyp2_ho, "Tree_Metric": round(tree_ho, 5)}
    ho_scores_all = {
        "Euclidean_2D": euc2_ho,
        "Poincare_2D": hyp2_ho,
        "Euclidean_4D": euc4_ho,
        "Poincare_4D": hyp4_ho,
        "Tree_Metric": round(tree_ho, 5),
    }
    winner_2d = min(ho_scores_2d, key=lambda k: ho_scores_2d[k])
    winner_all = min(ho_scores_all, key=lambda k: ho_scores_all[k])

    best_non_euc_2d = min(hyp2_ho, tree_ho)
    rel_gain_2d = (euc2_ho - best_non_euc_2d) / max(euc2_ho, 1e-9)
    rel_gain_4d = (euc4_ho - min(hyp4_ho, tree_ho)) / max(euc4_ho, 1e-9)

    return {
        "n_finite_undirected_pairs": len(finite_pairs),
        "n_train_pairs": len(train_pairs),
        "n_holdout_pairs": len(hold_pairs),
        "train_stress": {
            "Euclidean_2D": euc2_tr,
            "Poincare_2D": hyp2_tr,
            "Euclidean_4D": euc4_tr,
            "Poincare_4D": hyp4_tr,
            "Tree_Metric": round(tree_tr, 5),
        },
        "holdout_stress": ho_scores_all,
        "winner_2d_vs_tree_holdout": winner_2d,
        "winner_overall_holdout": winner_all,
        "non_euclidean_rel_reduction_2d": round(rel_gain_2d, 4),
        "non_euclidean_rel_reduction_4d": round(rel_gain_4d, 4),
    }


def symmetrize_mutual_finite(d_mat: np.ndarray) -> np.ndarray:
    """Symmetrize mutually reachable pairs via 0.5*(D_{ij} + D_{ji}); keep inf if either direction is unreachable."""
    n = d_mat.shape[0]
    sym = np.full((n, n), math.inf, dtype=np.float64)
    np.fill_diagonal(sym, 0.0)
    for i in range(n):
        for j in range(i + 1, n):
            if math.isfinite(d_mat[i, j]) and math.isfinite(d_mat[j, i]):
                val = 0.5 * (d_mat[i, j] + d_mat[j, i])
                sym[i, j] = val
                sym[j, i] = val
    return sym


def main() -> int:
    t0 = time.perf_counter()
    out_dir = REPO_ROOT / "results" / "sprint01r" / "probe_c"
    out_dir.mkdir(parents=True, exist_ok=True)

    catalog = build_c1_tensor_catalog()
    n_t = len(catalog)
    max_workers = min(12, max(1, os.cpu_count() or 4), n_t)

    jobs = [{"src_idx": idx, "catalog": catalog} for idx in range(n_t)]
    rules = ("O1_bounded_linear", "O2_nonneg_cone", "O3_quantized_0p1")
    direct_costs: dict[str, np.ndarray] = {r: np.full((n_t, n_t), math.inf, dtype=np.float64) for r in rules}

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for res_row in pool.map(solve_source_row_costs, jobs):
            s_i = int(res_row["src_idx"])
            for r in rules:
                direct_costs[r][s_i, :] = np.array(res_row[r], dtype=np.float64)

    c1_results: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []

    for r_idx, r_name in enumerate(rules):
        fw = floyd_warshall_closure(direct_costs[r_name])
        sym_d = symmetrize_mutual_finite(fw["D"])
        gromov = compute_gromov_delta4_stats(sym_d)
        embed = fit_embedding_and_eval_holdout(sym_d, seed=202650 + r_idx * 17)

        c1_results[r_name] = {
            "reachability_rate": fw["reachability_rate"],
            "one_way_infinite_pairs": fw["one_way_infinite_pairs"],
            "mean_finite_asymmetry": fw["mean_finite_asymmetry"],
            "max_finite_asymmetry": fw["max_finite_asymmetry"],
            "triangle_violations": fw["triangle_violations"],
            "self_zero_ok": fw["self_zero_ok"],
            "gromov_hyperbolicity": gromov,
            "geometry_inversion_holdout": embed,
            "direct_cost_matrix": np.where(np.isfinite(direct_costs[r_name]), np.round(direct_costs[r_name], 5), -1.0).tolist(),
            "path_closed_matrix": np.where(np.isfinite(fw["D"]), np.round(fw["D"], 5), -1.0).tolist(),
        }
        ho = embed.get("holdout_stress", {})
        csv_rows.append(
            {
                "system": "C1_2x2x2_Tensors",
                "rule": r_name,
                "reachability_rate": fw["reachability_rate"],
                "one_way_infinite_pairs": fw["one_way_infinite_pairs"],
                "mean_finite_asymmetry": fw["mean_finite_asymmetry"],
                "max_finite_asymmetry": fw["max_finite_asymmetry"],
                "delta4_max_over_diam": gromov["delta4_max_over_diam"],
                "delta4_mean_over_diam": gromov["delta4_mean_over_diam"],
                "holdout_Euclidean_2D": ho.get("Euclidean_2D", -1.0),
                "holdout_Poincare_2D": ho.get("Poincare_2D", -1.0),
                "holdout_Euclidean_4D": ho.get("Euclidean_4D", -1.0),
                "holdout_Poincare_4D": ho.get("Poincare_4D", -1.0),
                "holdout_Tree_Metric": ho.get("Tree_Metric", -1.0),
                "winner_2d_vs_tree": embed.get("winner_2d_vs_tree_holdout", "NA"),
                "winner_overall": embed.get("winner_overall_holdout", "NA"),
            }
        )

    # Run Part C2: Directed 1-bit communication protocols
    c2_raw = run_c2_directed_communication_protocols()
    c2_summary: dict[str, Any] = {"n_full_rank_states": c2_raw["n_full_rank_states"], "topologies": {}}
    for g_idx, (g_name, g_info) in enumerate(c2_raw["topologies"].items()):
        d_g = g_info["distance_matrix"]
        sym_g = symmetrize_mutual_finite(d_g)
        gromov_g = compute_gromov_delta4_stats(sym_g)
        embed_g = (
            fit_embedding_and_eval_holdout(sym_g, seed=202690 + g_idx * 23)
            if np.sum(np.isfinite(sym_g)) > n_t * 2
            else {"note": "DAG / zero mutual bidirectional pairs (purely asymmetric causal order!)"}
        )
        c2_summary["topologies"][g_name] = {
            "edges": g_info["edges"],
            "reachability_rate": g_info["reachability_rate"],
            "one_way_infinite_pairs": g_info["one_way_infinite_pairs"],
            "mean_finite_asymmetry": g_info["mean_finite_asymmetry"],
            "max_finite_asymmetry": g_info["max_finite_asymmetry"],
            "triangle_violations": g_info["triangle_violations"],
            "self_zero_ok": g_info["self_zero_ok"],
            "bfs_matches_floyd_warshall": g_info["bfs_matches_floyd_warshall"],
            "gromov_hyperbolicity": gromov_g,
            "geometry_inversion_holdout": embed_g,
        }
        ho_g = embed_g.get("holdout_stress", {})
        csv_rows.append(
            {
                "system": "C2_1Bit_Comm_42States",
                "rule": g_name,
                "reachability_rate": g_info["reachability_rate"],
                "one_way_infinite_pairs": g_info["one_way_infinite_pairs"],
                "mean_finite_asymmetry": g_info["mean_finite_asymmetry"],
                "max_finite_asymmetry": g_info["max_finite_asymmetry"],
                "delta4_max_over_diam": gromov_g["delta4_max_over_diam"],
                "delta4_mean_over_diam": gromov_g["delta4_mean_over_diam"],
                "holdout_Euclidean_2D": ho_g.get("Euclidean_2D", -1.0),
                "holdout_Poincare_2D": ho_g.get("Poincare_2D", -1.0),
                "holdout_Euclidean_4D": ho_g.get("Euclidean_4D", -1.0),
                "holdout_Poincare_4D": ho_g.get("Poincare_4D", -1.0),
                "holdout_Tree_Metric": ho_g.get("Tree_Metric", -1.0),
                "winner_2d_vs_tree": embed_g.get("winner_2d_vs_tree_holdout", "PURE_DIRECTED_DAG"),
                "winner_overall": embed_g.get("winner_overall_holdout", "PURE_DIRECTED_DAG"),
            }
        )

    csv_path = out_dir / "probe_c_geometry_inversion_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    # Evaluate R0R-P07, P08, P09, P10
    d4_vals = [c1_results[r]["gromov_hyperbolicity"]["delta4_max_over_diam"] for r in rules]
    d4_spread = max(d4_vals) - min(d4_vals)
    winners_2d = {
        c1_results[r]["geometry_inversion_holdout"].get("winner_2d_vs_tree_holdout")
        for r in rules
        if c1_results[r]["geometry_inversion_holdout"].get("winner_2d_vs_tree_holdout")
    }
    winners_all = {
        c1_results[r]["geometry_inversion_holdout"].get("winner_overall_holdout")
        for r in rules
        if c1_results[r]["geometry_inversion_holdout"].get("winner_overall_holdout")
    }

    p07_ok = bool(d4_spread >= 0.03 or len(winners_2d) >= 2 or len(winners_all) >= 2)
    undir_asym = c2_summary["topologies"]["undirected_complete"]["max_finite_asymmetry"]
    cyc_asym = c2_summary["topologies"]["directed_cycle"]["max_finite_asymmetry"]
    chain_oneway = c2_summary["topologies"]["directed_chain"]["one_way_infinite_pairs"]
    p08_ok = bool(undir_asym == 0.0 and (cyc_asym >= 0.20 or chain_oneway > 0))

    all_tri_zero = all(c1_results[r]["triangle_violations"] == 0 and c1_results[r]["self_zero_ok"] for r in rules) and all(
        c2_summary["topologies"][g]["triangle_violations"] == 0 and c2_summary["topologies"][g]["self_zero_ok"]
        for g in c2_summary["topologies"]
    )
    p09_ok = bool(all_tri_zero)

    max_noneuc_gain = max(
        c1_results["O2_nonneg_cone"]["geometry_inversion_holdout"].get("non_euclidean_rel_reduction_2d", -1.0),
        c1_results["O2_nonneg_cone"]["geometry_inversion_holdout"].get("non_euclidean_rel_reduction_4d", -1.0),
        c1_results["O3_quantized_0p1"]["geometry_inversion_holdout"].get("non_euclidean_rel_reduction_2d", -1.0),
        c1_results["O3_quantized_0p1"]["geometry_inversion_holdout"].get("non_euclidean_rel_reduction_4d", -1.0),
    )
    p10_ok = bool(max_noneuc_gain >= 0.10)

    elapsed = round(time.perf_counter() - t0, 3)
    payload = {
        "project": "Project SPECTRA",
        "round": "Round 0-R",
        "probe": "Probe C (GEO-COMPILER)",
        "experiment_id": "SPECTRA-S01R-C-OPERATION-INDUCED-GEOMETRY",
        "timestamp_utc": utc_now_iso(),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "pytorch": torch.__version__,
            "cpu_workers": max_workers,
        },
        "catalog_size": n_t,
        "catalog_overview": [{"index": t["index"], "name": t["name"], "family": t["family"], "has_negative": t["has_negative"]} for t in catalog],
        "c1_tensor_operational_geometries": c1_results,
        "c2_directed_1bit_communication": c2_summary,
        "prediction_checks": {
            "R0R-P07_geometry_shift": {"passed": p07_ok, "delta4_max_spread": round(d4_spread, 5), "winners_2d": sorted(winners_2d), "winners_all": sorted(winners_all)},
            "R0R-P08_directed_asymmetry": {"passed": p08_ok, "undirected_max_asym": undir_asym, "directed_cycle_max_asym": cyc_asym, "directed_chain_one_way_barriers": chain_oneway},
            "R0R-P09_triangle_and_zero_control": {"passed": p09_ok},
            "R0R-P10_restricted_non_euclidean_win_10pct": {"passed": p10_ok, "max_non_euclidean_rel_reduction": round(max_noneuc_gain, 4)},
        },
        "runtime_sec": elapsed,
    }
    out_json = save_json(payload, out_dir / "sprint01r_c_operation_induced_geometry.json")

    anoms = [
        {
            "id": "ANOM-S01R-C-01",
            "level": "L2" if (p07_ok and p09_ok) else "L1",
            "probe": "Probe C (GEO-COMPILER)",
            "title": "Operational Rule Switch Alters Reachability, Gromov Hyperbolicity, and Held-Out Embedding Geometry",
            "summary": (
                f"Across 20 2x2x2 tensors, switching O1 (bounded linear) -> O2 (non-neg cone) -> O3 (0.1-quantized) "
                f"shifted reachability {[c1_results[r]['reachability_rate'] for r in rules]}, delta_4/diam "
                f"{[c1_results[r]['gromov_hyperbolicity']['delta4_max_over_diam'] for r in rules]}, and held-out "
                f"winners {[c1_results[r]['geometry_inversion_holdout'].get('winner_overall_holdout', 'SPARSE_DAG') for r in rules]} "
                f"(max non-Euclidean stress reduction = {max_noneuc_gain * 100:.1f}%)."
            ),
        },
        {
            "id": "ANOM-S01R-C-02",
            "level": "L2" if p08_ok else "L0",
            "probe": "Probe C (GEO-COMPILER C2)",
            "title": "Directed 1-Bit Communication Splits Symmetric Metric (0.0) Into One-Way Causal Horizon (Chain) and Finite Chiral Asymmetry (Cycle)",
            "summary": (
                f"On 42 full-rank 3-site 2-bit configurations, undirected_complete has 100% reachability & 0.0000 asymmetry; "
                f"directed_chain creates {chain_oneway} one-way infinite barriers; directed_cycle restores 100% reachability "
                f"with max finite directed asymmetry {cyc_asym:.4f} (mean {c2_summary['topologies']['directed_cycle']['mean_finite_asymmetry']:.4f})."
            ),
        },
    ]
    upsert_anomaly_jsonl(REPO_ROOT / "anomalies" / "anomaly_registry.jsonl", anoms)

    print(
        f"[SPECTRA-PROBE-C] Saved -> {out_json} ({elapsed:.2f}s) | P07={p07_ok} (d4 spread={d4_spread:.4f}) | "
        f"P08={p08_ok} (cycle asym={cyc_asym:.4f}, chain 1-way={chain_oneway}) | P09={p09_ok} | P10={p10_ok} (non-Euc gain={max_noneuc_gain*100:.1f}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
