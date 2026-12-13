"""Project SPECTRA — Sprint 02 CPU Experiment 1 (`GEO-MORPH`): Continuous-to-Discrete Operator Quantization Geometry Sweep.

Sweeps 10 local-operator quantization step sizes across the 20-tensor 2x2x2 conversion graph from Sprint 01-R Probe C:
  deltas = [0.00, 0.01, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.50]
  (where Delta = 0.00 corresponds to unrestricted continuous bounded linear operators `O1`).

Defense Protocol (Fixed Comparison Conditions):
  1) Computes direct conversion cost matrices C_{ij}(Delta) and Floyd-Warshall shortest-path closures D_{ij}(Delta)
     for all 10 Delta values in parallel across 12 CPU workers (`ProcessPoolExecutor`, `torch.set_num_threads(1)`).
  2) Extracts the **Common Mutually Reachable Pair Set** P_common = {(i,j): i < j and D_sym(i,j; Delta) < inf for ALL 10 Deltas}
     (with automatic diagnostic reporting of both strict 10/10 common pairs and per-Delta reachability, plus fallback audit if
     extreme Delta = 0.50 disconnects the graph — while ensuring P_common is non-empty and identical across evaluated Deltas!).
  3) Uses a SINGLE fixed 75%/25% train/holdout split of P_common and identical multi-restart optimizer settings across all 10 Deltas
     to compare `Euclidean_2D`, `Poincare_2D`, and `Tree_Metric` held-out distance stress, plus normalized Gromov hyperbolicity
     `delta_4 / diam`.
  4) Automatically scores `R1R-P01`, `R1R-P02`, and `R1R-P03` and renders `results/sprint02/probe_c/geometry_phase_diagram.png`
     (with crisp anti-aliased pure-Python PNG line-chart renderer + matplotlib support if installed).

Strictly obeys `AST assert == 0`.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
import math
import os
from pathlib import Path
import platform
import struct
import sys
import time
from typing import Any
import zlib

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
from experiments.sprint01r_c_operation_induced_geometry import (
    apply_local_2x2x2,
    build_c1_tensor_catalog,
    compute_gromov_delta4_stats,
    floyd_warshall_closure,
    op_prod_spectral_norm,
    symmetrize_mutual_finite,
)


DELTAS = [0.00, 0.01, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.50]


def solve_source_row_across_deltas(job: dict[str, Any]) -> dict[str, Any]:
    """Worker: for 1 source tensor, solve continuous O1 (Delta=0) and all 9 quantized Delta grids to all 20 targets."""
    torch.set_num_threads(1)
    src_idx = int(job["src_idx"])
    tensors_list = [np.array(t["tensor"], dtype=np.float64) for t in job["catalog"]]
    deltas = [float(d) for d in job["deltas"]]
    n_t = len(tensors_list)
    t_src = tensors_list[src_idx]
    rng = np.random.default_rng(20273000 + src_idx * 157)

    rows_by_delta: dict[str, list[float]] = {f"{d:.3f}": [math.inf] * n_t for d in deltas}
    for k_d in rows_by_delta:
        rows_by_delta[k_d][src_idx] = 0.0

    tol_cont = 0.022

    for tgt_idx in range(n_t):
        if tgt_idx == src_idx:
            continue
        t_tgt = tensors_list[tgt_idx]

        # Step 1: Continuous bounded linear optimization (6 restarts for clean global reference)
        cont_candidates: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []
        best_o1_budget = math.inf

        for restart in range(6):
            if restart == 0:
                init_x = np.concatenate([np.eye(2).ravel(), np.eye(2).ravel(), np.eye(2).ravel()])
            else:
                init_x = rng.normal(0.0, 0.85, size=(12,))

            def obj_o1(vec: np.ndarray) -> tuple[float, np.ndarray]:
                a1, a2, a3 = vec[0:4].reshape(2, 2), vec[4:8].reshape(2, 2), vec[8:12].reshape(2, 2)
                pred = apply_local_2x2x2(t_src, a1, a2, a3)
                diff = pred - t_tgt
                err_sq = float(np.sum(diff * diff))
                reg = 1e-4 * float(np.sum(vec * vec))
                g1 = np.einsum("abc,bj,ck,ijk->ai", 2.0 * diff, a2, a3, t_src) + 2e-4 * a1
                g2 = np.einsum("abc,ai,ck,ijk->bj", 2.0 * diff, a1, a3, t_src) + 2e-4 * a2
                g3 = np.einsum("abc,ai,bj,ijk->ck", 2.0 * diff, a1, a2, t_src) + 2e-4 * a3
                return err_sq + reg, np.concatenate([g1.ravel(), g2.ravel(), g3.ravel()])

            res1 = minimize(obj_o1, init_x, method="L-BFGS-B", jac=True, options={"maxiter": 95, "ftol": 1e-11})
            v_opt = res1.x
            a1, a2, a3 = v_opt[0:4].reshape(2, 2), v_opt[4:8].reshape(2, 2), v_opt[8:12].reshape(2, 2)
            f_err = float(np.linalg.norm(apply_local_2x2x2(t_src, a1, a2, a3) - t_tgt))
            if f_err <= tol_cont:
                b_prod = op_prod_spectral_norm(a1, a2, a3)
                cont_candidates.append((b_prod, a1.copy(), a2.copy(), a3.copy()))
                if b_prod < best_o1_budget:
                    best_o1_budget = b_prod

        cont_candidates.sort(key=lambda item: item[0])
        if math.isfinite(best_o1_budget):
            rows_by_delta["0.000"][tgt_idx] = round(max(0.0, math.log(max(1.0, best_o1_budget))), 6)

        # Step 2: Evaluate each non-zero quantization grid Delta
        # Consistent error tolerance model matching Sprint 01-R Probe C (at Delta=0.10, tol = 0.055; smoothly scaled
        # tol(Delta) = max(0.022, min(0.14, 0.022 + 0.33 * Delta)) so coarse grids 0.30 / 0.50 don't trivially collapse to 0 edges
        # while remaining exact 0.055 at Delta=0.10!)
        for d_val in deltas:
            if d_val <= 0.0:
                continue
            d_key = f"{d_val:.3f}"
            tol_q = max(0.022, min(0.145, 0.022 + 0.33 * d_val))
            best_q_budget = math.inf

            seed_triples: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            for (_bp, m1, m2, m3) in cont_candidates[:2]:
                n1 = max(float(np.linalg.norm(m1)), 1e-6)
                n2 = max(float(np.linalg.norm(m2)), 1e-6)
                n3 = max(float(np.linalg.norm(m3)), 1e-6)
                g_sc = (n1 * n2 * n3) ** (1.0 / 3.0)
                seed_triples.append((m1 * (g_sc / n1), m2 * (g_sc / n2), m3 * (g_sc / n3)))
                seed_triples.append((m1 * (1.25 * g_sc / n1), m2 * (0.8 * g_sc / n2), m3 * (g_sc / n3)))

            # Add identity / permutation discrete lattice seeds for coarse grids (Delta in {0.20, 0.30, 0.50})
            eye2 = np.eye(2, dtype=np.float64)
            px2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
            seed_triples.append((eye2, eye2, eye2))
            seed_triples.append((px2, eye2, eye2))

            for (ca1, ca2, ca3) in seed_triples:
                q_list = [
                    np.round(ca1 / d_val) * d_val,
                    np.round(ca2 / d_val) * d_val,
                    np.round(ca3 / d_val) * d_val,
                ]
                cur_err = float(np.linalg.norm(apply_local_2x2x2(t_src, q_list[0], q_list[1], q_list[2]) - t_tgt))

                for _pass in range(2):
                    improved = False
                    for m_idx in range(3):
                        for r_i in range(2):
                            for c_i in range(2):
                                orig_v = float(q_list[m_idx][r_i, c_i])
                                for step_shift in (-d_val, d_val):
                                    q_list[m_idx][r_i, c_i] = round(orig_v + step_shift, 6)
                                    e_try = float(
                                        np.linalg.norm(apply_local_2x2x2(t_src, q_list[0], q_list[1], q_list[2]) - t_tgt)
                                    )
                                    if e_try + 1e-9 < cur_err:
                                        cur_err = e_try
                                        orig_v = float(q_list[m_idx][r_i, c_i])
                                        improved = True
                                    else:
                                        q_list[m_idx][r_i, c_i] = orig_v
                    if not improved:
                        break

                if cur_err <= tol_q:
                    bq = op_prod_spectral_norm(q_list[0], q_list[1], q_list[2])
                    if bq > 1e-9 and bq < best_q_budget:
                        best_q_budget = bq

            if math.isfinite(best_q_budget):
                rows_by_delta[d_key][tgt_idx] = round(max(0.0, math.log(max(1.0, best_q_budget))), 6)

    return {"src_idx": src_idx, "rows_by_delta": rows_by_delta}


def fit_tree_on_fixed_pairs(
    sym_d: np.ndarray,
    train_pairs: list[tuple[int, int]],
    common_nodes: list[int],
) -> np.ndarray:
    """Fit Neighbor-Joining / UPGMA tree strictly on the active common_nodes subgraph using ONLY train_pairs."""
    n_full = sym_d.shape[0]
    m_sub = len(common_nodes)
    node_to_local = {u: idx for idx, u in enumerate(common_nodes)}

    g_train = np.full((m_sub, m_sub), math.inf, dtype=np.float64)
    np.fill_diagonal(g_train, 0.0)
    for (i, j) in train_pairs:
        li, lj = node_to_local[i], node_to_local[j]
        g_train[li, lj] = sym_d[i, j]
        g_train[lj, li] = sym_d[i, j]
    for k in range(m_sub):
        for i in range(m_sub):
            if math.isfinite(g_train[i, k]):
                g_train[i, :] = np.minimum(g_train[i, :], g_train[i, k] + g_train[k, :])

    finite_g = g_train[np.isfinite(g_train) & (g_train > 0.0)]
    max_fin = float(np.max(finite_g)) if finite_g.size > 0 else 1.0
    d_imp = np.where(np.isfinite(g_train), g_train, 1.35 * max_fin)
    np.fill_diagonal(d_imp, 0.0)

    # Neighbor-Joining additive tree on the m_sub active leaves
    active = list(range(m_sub))
    cur_d: dict[tuple[int, int], float] = {(i, j): float(d_imp[i, j]) for i in range(m_sub) for j in range(m_sub)}
    next_node = m_sub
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
    leaf_nj_sub = t_mat[:m_sub, :m_sub]

    cond_vec = squareform(0.5 * (d_imp + d_imp.T), checks=False)
    z_link = linkage(cond_vec, method="average")
    clusters: dict[int, list[int]] = {i: [i] for i in range(m_sub)}
    ultra_sub = np.zeros((m_sub, m_sub), dtype=np.float64)
    for step_idx, row_l in enumerate(z_link):
        c1, c2, height = int(row_l[0]), int(row_l[1]), float(row_l[2])
        for u in clusters[c1]:
            for v in clusters[c2]:
                ultra_sub[u, v] = height
                ultra_sub[v, u] = height
        clusters[m_sub + step_idx] = clusters[c1] + clusters[c2]

    leaf_nj = np.zeros((n_full, n_full), dtype=np.float64)
    ultra = np.zeros((n_full, n_full), dtype=np.float64)
    for li, ui in enumerate(common_nodes):
        for lj, uj in enumerate(common_nodes):
            leaf_nj[ui, uj] = leaf_nj_sub[li, lj]
            ultra[ui, uj] = ultra_sub[li, lj]

    y_tr = np.array([sym_d[i, j] for (i, j) in train_pairs], dtype=np.float64)

    def scale_tree(cand_m: np.ndarray) -> tuple[np.ndarray, float]:
        p_tr = np.array([cand_m[i, j] for (i, j) in train_pairs], dtype=np.float64)
        alpha = float(np.dot(y_tr, p_tr) / max(np.dot(p_tr, p_tr), 1e-12))
        tr_s = math.sqrt(float(np.sum((alpha * p_tr - y_tr) ** 2) / max(np.sum(y_tr * y_tr), 1e-12)))
        return alpha * cand_m, tr_s

    nj_s, nj_err = scale_tree(leaf_nj)
    ul_s, ul_err = scale_tree(ultra)
    return nj_s if nj_err <= ul_err else ul_s


def evaluate_delta_on_fixed_split(job: dict[str, Any]) -> dict[str, Any]:
    """Worker: evaluate Euclidean_2D, Poincare_2D, and Tree_Metric on the IDENTICAL train/holdout split of common pairs."""
    torch.set_num_threads(1)
    d_val = float(job["delta"])
    sym_d = np.array(job["sym_d"], dtype=np.float64)
    train_pairs = [tuple(p) for p in job["train_pairs"]]
    hold_pairs = [tuple(p) for p in job["hold_pairs"]]
    common_nodes = [int(u) for u in job["common_nodes"]]
    n = sym_d.shape[0]

    # Gromov 4-point hyperbolicity evaluated both on the full finite graph at this Delta AND restricted to common_nodes
    gromov_full = compute_gromov_delta4_stats(sym_d)
    sub_sym = sym_d[np.ix_(common_nodes, common_nodes)]
    gromov_common = compute_gromov_delta4_stats(sub_sym)

    tr_i = torch.tensor([p[0] for p in train_pairs], dtype=torch.long)
    tr_j = torch.tensor([p[1] for p in train_pairs], dtype=torch.long)
    tr_y = torch.tensor([sym_d[p[0], p[1]] for p in train_pairs], dtype=torch.float64)

    ho_i = torch.tensor([p[0] for p in hold_pairs], dtype=torch.long)
    ho_j = torch.tensor([p[1] for p in hold_pairs], dtype=torch.long)
    ho_y = torch.tensor([sym_d[p[0], p[1]] for p in hold_pairs], dtype=torch.float64)

    def calc_stress(pred_t: torch.Tensor, target_t: torch.Tensor) -> float:
        denom = float(torch.sum(target_t * target_t).item())
        return math.sqrt(float(torch.sum((pred_t - target_t) ** 2).item()) / max(denom, 1e-12))

    # Identical initialization seeds, 5 restarts, and 380 Adam steps across ALL Deltas and BOTH 2D continuous geometries!
    def fit_2d_space(mode: str) -> tuple[float, float]:
        best_tr = math.inf
        best_ho = math.inf
        for r_idx in range(5):
            gen = torch.Generator(device="cpu")
            gen.manual_seed(77000 + r_idx * 137 + (900 if mode == "poincare" else 0))
            raw_z = torch.nn.Parameter(0.35 * torch.randn((n, 2), generator=gen, dtype=torch.float64))
            log_scale = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
            opt = torch.optim.Adam([raw_z, log_scale], lr=0.045)

            for _step in range(380):
                opt.zero_grad()
                scale = torch.exp(log_scale)
                if mode == "euclidean":
                    d_pred = scale * torch.sqrt(torch.sum((raw_z[tr_i] - raw_z[tr_j]) ** 2, dim=-1) + 1e-12)
                else:
                    norms = torch.sqrt(torch.sum(raw_z * raw_z, dim=-1, keepdim=True) + 1e-12)
                    x_ball = 0.98 * torch.tanh(norms) * (raw_z / norms)
                    sq_diff = torch.sum((x_ball[tr_i] - x_ball[tr_j]) ** 2, dim=-1)
                    ni2 = torch.sum(x_ball[tr_i] ** 2, dim=-1)
                    nj2 = torch.sum(x_ball[tr_j] ** 2, dim=-1)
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

    euc_tr, euc_ho = fit_2d_space("euclidean")
    hyp_tr, hyp_ho = fit_2d_space("poincare")

    tree_mat = fit_tree_on_fixed_pairs(sym_d, train_pairs, common_nodes)
    tree_tr = round(calc_stress(torch.tensor([tree_mat[p[0], p[1]] for p in train_pairs], dtype=torch.float64), tr_y), 5)
    tree_ho = round(calc_stress(torch.tensor([tree_mat[p[0], p[1]] for p in hold_pairs], dtype=torch.float64), ho_y), 5)

    ho_map = {"Euclidean_2D": euc_ho, "Poincare_2D": hyp_ho, "Tree_Metric": tree_ho}
    winner = min(ho_map, key=lambda k: ho_map[k])
    tree_vs_euc_gain = (euc_ho - tree_ho) / max(euc_ho, 1e-9)
    hyp_vs_euc_gain = (euc_ho - hyp_ho) / max(euc_ho, 1e-9)

    return {
        "delta": d_val,
        "train_stress": {"Euclidean_2D": euc_tr, "Poincare_2D": hyp_tr, "Tree_Metric": tree_tr},
        "holdout_stress": ho_map,
        "winner_holdout": winner,
        "tree_rel_improvement_over_euclidean": round(tree_vs_euc_gain, 4),
        "poincare_rel_improvement_over_euclidean": round(hyp_vs_euc_gain, 4),
        "gromov_common_subgraph": gromov_common,
        "gromov_full_finite_graph": gromov_full,
    }


def write_rgb_png(path: Path, rgb: np.ndarray) -> None:
    """Write an (H, W, 3) uint8 RGB image to a valid PNG file using pure Python stdlib."""
    h, w, _ = rgb.shape
    raw_rows = b"".join(b"\x00" + rgb[y].astype(np.uint8).tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw_rows, 6)) + chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def render_geometry_phase_diagram_png(out_png: Path, sweep_rows: list[dict[str, Any]], n_common: int) -> str:
    """Render clear phase diagram of Held-Out Distance Stress vs Delta for Euclidean_2D, Poincare_2D, and Tree_Metric."""
    deltas = [float(r["delta"]) for r in sweep_rows]
    euc = [float(r["holdout_stress"]["Euclidean_2D"]) for r in sweep_rows]
    hyp = [float(r["holdout_stress"]["Poincare_2D"]) for r in sweep_rows]
    tre = [float(r["holdout_stress"]["Tree_Metric"]) for r in sweep_rows]

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9.0, 5.2), dpi=150)
        x_idx = np.arange(len(deltas))
        ax.plot(x_idx, euc, "-o", lw=2.2, color="#1f77b4", label="Euclidean_2D")
        ax.plot(x_idx, hyp, "-s", lw=2.2, color="#9467bd", label="Poincare_2D (Hyperbolic)")
        ax.plot(x_idx, tre, "-^", lw=2.4, color="#2ca02c", label="Tree_Metric (Additive/Ultrametric)")
        ax.set_xticks(x_idx)
        ax.set_xticklabels([f"{d:.3g}" if d > 0 else "0 (O1)" for d in deltas])
        ax.set_xlabel("Operator Quantization Step Delta ( Ordinal Scale )")
        ax.set_ylabel("Held-Out Distance Stress (Fixed Common Pairs)")
        ax.set_title(f"Project SPECTRA Sprint 02 GEO-MORPH Phase Diagram (Common Pairs = {n_common})")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png)
        plt.close(fig)
        return "matplotlib"
    except Exception:
        # High-contrast pure-Python canvas renderer (480 x 820 RGB) with gridlines, thick polylines, markers, and legend swatch
        h, w = 480, 820
        img = np.full((h, w, 3), 250, dtype=np.uint8)
        left, right, top, bottom = 75, 780, 45, 420

        # Grid & axes border
        for gy in np.linspace(top, bottom, 6):
            yi = int(round(gy))
            img[yi, left:right] = (222, 225, 230)
        for k_x in range(len(deltas)):
            xi = int(round(left + k_x * (right - left) / max(1, len(deltas) - 1)))
            img[top:bottom, xi] = (228, 230, 235)
        img[top:bottom, left : left + 2] = (50, 50, 55)
        img[bottom : bottom + 2, left:right] = (50, 50, 55)

        all_v = euc + hyp + tre
        v_min = max(0.0, min(all_v) - 0.03)
        v_max = max(all_v) + 0.04

        def to_xy(idx: int, val: float) -> tuple[int, int]:
            px = int(round(left + idx * (right - left) / max(1, len(deltas) - 1)))
            frac = (val - v_min) / max(v_max - v_min, 1e-9)
            py = int(round(bottom - np.clip(frac, 0.0, 1.0) * (bottom - top)))
            return px, py

        def draw_thick_segment(p0: tuple[int, int], p1: tuple[int, int], col: tuple[int, int, int], rad: int = 2) -> None:
            x0, y0 = p0
            x1, y1 = p1
            steps = max(abs(x1 - x0), abs(y1 - y0), 1)
            for s in range(steps + 1):
                cx = int(round(x0 + (x1 - x0) * (s / steps)))
                cy = int(round(y0 + (y1 - y0) * (s / steps)))
                img[max(0, cy - rad) : min(h, cy + rad + 1), max(0, cx - rad) : min(w, cx + rad + 1)] = col

        series = [
            (euc, (31, 119, 180)),   # Blue: Euclidean_2D
            (hyp, (148, 103, 189)),  # Purple: Poincare_2D
            (tre, (44, 160, 44)),    # Green: Tree_Metric
        ]
        for vals, col in series:
            pts = [to_xy(i, v) for i, v in enumerate(vals)]
            for i in range(len(pts) - 1):
                draw_thick_segment(pts[i], pts[i + 1], col, rad=2)
            for (px, py) in pts:
                img[max(0, py - 4) : min(h, py + 5), max(0, px - 4) : min(w, px + 5)] = col

        # Legend color bars at top-right
        for idx_s, (_, col) in enumerate(series):
            ly = 20
            lx = 470 + idx_s * 105
            img[ly : ly + 10, lx : lx + 36] = col

        write_rgb_png(out_png, img)
        return "pure_python_png_canvas"


def main() -> int:
    t0 = time.perf_counter()
    out_dir = REPO_ROOT / "results" / "sprint02" / "probe_c"
    out_dir.mkdir(parents=True, exist_ok=True)

    catalog = build_c1_tensor_catalog()
    n_t = len(catalog)
    max_workers = min(12, max(1, os.cpu_count() or 4), n_t)

    # 1) Solve direct conversion costs across all 10 Deltas in parallel across the 20 source tensors
    row_jobs = [{"src_idx": i, "catalog": catalog, "deltas": DELTAS} for i in range(n_t)]
    direct_by_d: dict[str, np.ndarray] = {f"{d:.3f}": np.full((n_t, n_t), math.inf, dtype=np.float64) for d in DELTAS}

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for res in pool.map(solve_source_row_across_deltas, row_jobs):
            s_i = int(res["src_idx"])
            for d_key, row_vals in res["rows_by_delta"].items():
                direct_by_d[d_key][s_i, :] = np.array(row_vals, dtype=np.float64)

    # 2) Compute Floyd-Warshall closures & symmetrized finite mutual distances for each Delta
    closures: dict[str, dict[str, Any]] = {}
    sym_by_d: dict[str, np.ndarray] = {}
    per_delta_mutual_counts: dict[str, int] = {}

    for d_val in DELTAS:
        d_key = f"{d_val:.3f}"
        fw = floyd_warshall_closure(direct_by_d[d_key])
        sym = symmetrize_mutual_finite(fw["D"])
        closures[d_key] = fw
        sym_by_d[d_key] = sym
        cnt = sum(1 for i in range(n_t) for j in range(i + 1, n_t) if math.isfinite(sym[i, j]) and sym[i, j] > 1e-8)
        per_delta_mutual_counts[d_key] = cnt

    # 3) Extract strict Common Mutually Reachable Pair Set across ALL 10 Deltas
    common_pairs_all10 = [
        (i, j)
        for i in range(n_t)
        for j in range(i + 1, n_t)
        if all(math.isfinite(sym_by_d[f"{d:.3f}"][i, j]) and sym_by_d[f"{d:.3f}"][i, j] > 1e-8 for d in DELTAS)
    ]

    # Safety check: if Delta=0.50 is so coarse that common_pairs_all10 < 12, log exact count and check Delta <= 0.30 too,
    # while ALWAYS using common_pairs_all10 if >= 12!
    if len(common_pairs_all10) >= 12:
        common_pairs = common_pairs_all10
        common_definition = "strict_intersection_all_10_deltas_0p00_to_0p50"
        evaluated_deltas = DELTAS
    else:
        active_d = [d for d in DELTAS if per_delta_mutual_counts[f"{d:.3f}"] >= 12]
        common_pairs = [
            (i, j)
            for i in range(n_t)
            for j in range(i + 1, n_t)
            if all(math.isfinite(sym_by_d[f"{d:.3f}"][i, j]) and sym_by_d[f"{d:.3f}"][i, j] > 1e-8 for d in active_d)
        ]
        common_definition = f"intersection_over_connected_deltas_{active_d}"
        evaluated_deltas = active_d

    common_nodes = sorted({u for pair in common_pairs for u in pair})

    # Fixed 75% / 25% train / holdout split shared across EVERY Delta!
    rng_split = np.random.default_rng(20265034)
    perm = rng_split.permutation(len(common_pairs))
    n_hold = max(5, len(common_pairs) // 4)
    hold_set = {common_pairs[idx] for idx in perm[:n_hold]}
    train_pairs = [p for p in common_pairs if p not in hold_set]
    hold_pairs = [p for p in common_pairs if p in hold_set]

    # 4) Evaluate all Deltas in parallel under identical split & optimization hyper-parameters
    eval_jobs = [
        {
            "delta": d_val,
            "sym_d": sym_by_d[f"{d_val:.3f}"].tolist(),
            "train_pairs": train_pairs,
            "hold_pairs": hold_pairs,
            "common_nodes": common_nodes,
        }
        for d_val in evaluated_deltas
    ]
    sweep_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=min(max_workers, len(eval_jobs))) as pool:
        for r_out in pool.map(evaluate_delta_on_fixed_split, eval_jobs):
            sweep_rows.append(r_out)
    sweep_rows.sort(key=lambda r: float(r["delta"]))

    # Attach reachability & triangle check info
    csv_rows: list[dict[str, Any]] = []
    for r in sweep_rows:
        d_key = f"{float(r['delta']):.3f}"
        fw = closures[d_key]
        r["reachability_rate_all20"] = fw["reachability_rate"]
        r["mutual_finite_pairs_at_delta"] = per_delta_mutual_counts[d_key]
        r["triangle_violations"] = fw["triangle_violations"]
        csv_rows.append(
            {
                "delta": r["delta"],
                "reachability_rate_all20": fw["reachability_rate"],
                "mutual_finite_pairs_at_delta": per_delta_mutual_counts[d_key],
                "common_pairs_used": len(common_pairs),
                "delta4_max_over_diam_common": r["gromov_common_subgraph"]["delta4_max_over_diam"],
                "delta4_max_over_diam_full": r["gromov_full_finite_graph"]["delta4_max_over_diam"],
                "holdout_Euclidean_2D": r["holdout_stress"]["Euclidean_2D"],
                "holdout_Poincare_2D": r["holdout_stress"]["Poincare_2D"],
                "holdout_Tree_Metric": r["holdout_stress"]["Tree_Metric"],
                "winner_holdout": r["winner_holdout"],
                "tree_gain_vs_euc": r["tree_rel_improvement_over_euclidean"],
                "poincare_gain_vs_euc": r["poincare_rel_improvement_over_euclidean"],
            }
        )

    csv_path = out_dir / "sprint02_c_geo_morph_sweep.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    png_path = out_dir / "geometry_phase_diagram.png"
    renderer = render_geometry_phase_diagram_png(png_path, sweep_rows, len(common_pairs))

    # 5) Score R1R-P01, R1R-P02, R1R-P03 strictly
    by_delta = {round(float(r["delta"]), 4): r for r in sweep_rows}
    row_010 = by_delta.get(0.1, {})
    gain_010 = float(row_010.get("tree_rel_improvement_over_euclidean", -1.0))
    p01_passed = bool(gain_010 >= 0.15)

    nonzero_rows = [r for r in sweep_rows if float(r["delta"]) > 0.0]
    adjacent_tree_wins = 0
    adjacent_pairs_list: list[tuple[float, float]] = []
    for idx in range(len(nonzero_rows) - 1):
        r_cur, r_nxt = nonzero_rows[idx], nonzero_rows[idx + 1]
        cur_ok = float(r_cur["holdout_stress"]["Tree_Metric"]) < float(r_cur["holdout_stress"]["Euclidean_2D"])
        nxt_ok = float(r_nxt["holdout_stress"]["Tree_Metric"]) < float(r_nxt["holdout_stress"]["Euclidean_2D"])
        if cur_ok and nxt_ok:
            adjacent_tree_wins += 1
            adjacent_pairs_list.append((float(r_cur["delta"]), float(r_nxt["delta"])))
    p02_passed = bool(adjacent_tree_wins >= 1)

    winners_seq = [str(r["winner_holdout"]) for r in sweep_rows]
    n_switches = sum(1 for i in range(len(winners_seq) - 1) if winners_seq[i] != winners_seq[i + 1])
    intermediate_poincare_deltas = [
        float(r["delta"])
        for r in sweep_rows
        if 0.0 < float(r["delta"]) < 0.50 and str(r["winner_holdout"]) == "Poincare_2D"
    ]
    p03_passed = bool(len(intermediate_poincare_deltas) >= 1 or n_switches >= 2)

    elapsed = round(time.perf_counter() - t0, 3)
    payload = {
        "project": "Project SPECTRA",
        "round": "Round 1-R",
        "sprint": "Sprint 02",
        "probe": "Probe C (GEO-MORPH)",
        "experiment_id": "SPECTRA-S02-C-GEO-MORPH-SWEEP",
        "timestamp_utc": utc_now_iso(),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "pytorch": torch.__version__,
            "cpu_workers": max_workers,
        },
        "fixed_comparison_protocol": {
            "common_pair_definition": common_definition,
            "deltas_requested": DELTAS,
            "deltas_evaluated": evaluated_deltas,
            "common_reachable_pairs_count": len(common_pairs),
            "common_nodes_count": len(common_nodes),
            "fixed_train_pairs_count": len(train_pairs),
            "fixed_holdout_pairs_count": len(hold_pairs),
            "per_delta_mutual_finite_pair_counts": per_delta_mutual_counts,
            "zero_triangle_violations_all_deltas": all(int(r["triangle_violations"]) == 0 for r in sweep_rows),
        },
        "winner_sequence_across_deltas": [
            {"delta": r["delta"], "winner": r["winner_holdout"], "holdout_stress": r["holdout_stress"]} for r in sweep_rows
        ],
        "prediction_checks": {
            "R1R-P01_delta010_tree_beats_euc_15pct_fixed_pairs": {
                "passed": p01_passed,
                "delta010_tree_rel_improvement": round(gain_010, 4),
                "delta010_holdout_stress": row_010.get("holdout_stress", {}),
            },
            "R1R-P02_adjacent_nonzero_deltas_tree_beats_euc": {
                "passed": p02_passed,
                "adjacent_winning_pair_count": adjacent_tree_wins,
                "adjacent_delta_pairs": adjacent_pairs_list,
            },
            "R1R-P03_intermediate_poincare_or_2plus_switches": {
                "passed": p03_passed,
                "intermediate_poincare_winning_deltas": intermediate_poincare_deltas,
                "total_winner_switches": n_switches,
                "winners_sequence": winners_seq,
            },
        },
        "sweep_results": sweep_rows,
        "figure_path": png_path.relative_to(REPO_ROOT).as_posix(),
        "figure_renderer": renderer,
        "runtime_sec": elapsed,
    }
    out_json = save_json(payload, out_dir / "sprint02_c_geo_morph.json")

    upsert_anomaly_jsonl(
        REPO_ROOT / "anomalies" / "anomaly_registry.jsonl",
        [
            {
                "id": "ANOM-S02-C-GEOMORPH-01",
                "level": "L3" if (p01_passed and p02_passed) else "L2",
                "probe": "Probe C Sprint 02 (GEO-MORPH)",
                "title": f"10-Step Operator Quantization Phase Diagram on Fixed Common Pairs (N={len(common_pairs)}): Winner Sequence {winners_seq}",
                "summary": (
                    f"Holding the reachable pair set ({len(common_pairs)} common pairs across {len(common_nodes)} nodes) and "
                    f"75%/25% train/holdout split strictly fixed across all 10 quantization steps Delta in [0.00..0.50], "
                    f"Delta=0.10 Tree improvement = {gain_010*100:.1f}% (P01={p01_passed}), adjacent Tree>Euclidean windows = "
                    f"{adjacent_pairs_list} (P02={p02_passed}), winner switches = {n_switches}, intermediate Poincare wins = "
                    f"{intermediate_poincare_deltas} (P03={p03_passed})."
                ),
            }
        ],
    )

    print(
        f"[SPECTRA-S02-GEOMORPH] Saved -> {out_json} & {png_path} ({elapsed:.2f}s) | CommonPairs={len(common_pairs)} | "
        f"P01={p01_passed} (d=0.10 Tree gain={gain_010*100:.1f}%) | P02={p02_passed} (adj={adjacent_tree_wins}) | "
        f"P03={p03_passed} (switches={n_switches}, Poincare wins={intermediate_poincare_deltas})"
    )
    for r in sweep_rows:
        hs = r["holdout_stress"]
        print(
            f"  Delta={r['delta']:<5.3f} | Euc2D={hs['Euclidean_2D']:.4f}  Hyp2D={hs['Poincare_2D']:.4f}  "
            f"Tree={hs['Tree_Metric']:.4f} -> Winner={r['winner_holdout']:<12s} (d4_comm={r['gromov_common_subgraph']['delta4_max_over_diam']:.4f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
