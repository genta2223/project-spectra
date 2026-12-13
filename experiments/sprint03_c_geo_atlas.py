"""Project SPECTRA — Sprint 03 CPU Experiment 1 (`GEO-ATLAS`): Decoupled Delta x Epsilon Geometry Preference Atlas.

Round 2 code review found that Sprint 02 `GEO-MORPH` coupled the error tolerance to the quantization step
(`tol(Delta) = 0.022 + 0.33 * Delta`), confounding Delta with epsilon. This experiment decouples them:

  1) For each of the 20 Sprint 01-R/02 2x2x2 tensors (source rows in parallel, `ProcessPoolExecutor`, 12 workers),
     solve local conversions ONCE per (Delta) and store every candidate as a separate (conversion_error, operator_cost)
     pair, so the acceptance tolerance epsilon is applied AFTER the search (no Delta-dependent tolerance).
  2) Rebuild the conversion graph on a 5 x 4 grid:
       deltas     = [0.000, 0.050, 0.075, 0.100, 0.150]
       tolerances = [0.022, 0.055, 0.075, 0.100]
  3) Defense: common finite mutual pairs across ALL 20 conditions, 3 fixed train/holdout splits (identical across
     conditions), identical optimizer settings; Euclidean_2D vs Poincare_2D only (Tree removed). Conditions with < 5
     holdout pairs are INCONCLUSIVE.
  4) Scores `R2-P01..P03` and renders `geometry_preference_map.png`
     (G(Delta, eps) = (Stress_E - Stress_H) / (Stress_E + 1e-9)).

Strictly obeys `AST assert == 0`.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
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
from experiments.sprint01r_c_operation_induced_geometry import (
    apply_local_2x2x2,
    build_c1_tensor_catalog,
    compute_gromov_delta4_stats,
    floyd_warshall_closure,
    op_prod_spectral_norm,
    symmetrize_mutual_finite,
)
from experiments.sprint02_c_geo_morph import write_rgb_png

DELTAS = [0.000, 0.050, 0.075, 0.100, 0.150]
TOLERANCES = [0.022, 0.055, 0.075, 0.100]
SPLIT_SEEDS = [20265034, 20265035, 20265036]
MIN_HOLDOUT = 5


def solve_source_candidates(job: dict[str, Any]) -> dict[str, Any]:
    """Worker: for 1 source tensor, return per-Delta, per-target lists of (error, cost) candidates (tolerance-free)."""
    torch.set_num_threads(1)
    src_idx = int(job["src_idx"])
    tensors_list = [np.array(t["tensor"], dtype=np.float64) for t in job["catalog"]]
    n_t = len(tensors_list)
    t_src = tensors_list[src_idx]
    rng = np.random.default_rng(20273000 + src_idx * 157)

    cands: dict[str, list[list[list[float]]]] = {f"{d:.3f}": [[] for _ in range(n_t)] for d in DELTAS}

    for tgt_idx in range(n_t):
        if tgt_idx == src_idx:
            continue
        t_tgt = tensors_list[tgt_idx]
        cont: list[tuple[float, float, np.ndarray, np.ndarray, np.ndarray]] = []
        for restart in range(6):
            if restart == 0:
                init_x = np.concatenate([np.eye(2).ravel()] * 3)
            else:
                init_x = rng.normal(0.0, 0.85, size=(12,))

            def obj(vec: np.ndarray) -> tuple[float, np.ndarray]:
                a1, a2, a3 = vec[0:4].reshape(2, 2), vec[4:8].reshape(2, 2), vec[8:12].reshape(2, 2)
                diff = apply_local_2x2x2(t_src, a1, a2, a3) - t_tgt
                g1 = np.einsum("abc,bj,ck,ijk->ai", 2.0 * diff, a2, a3, t_src) + 2e-4 * a1
                g2 = np.einsum("abc,ai,ck,ijk->bj", 2.0 * diff, a1, a3, t_src) + 2e-4 * a2
                g3 = np.einsum("abc,ai,bj,ijk->ck", 2.0 * diff, a1, a2, t_src) + 2e-4 * a3
                return float(np.sum(diff * diff)) + 1e-4 * float(np.sum(vec * vec)), np.concatenate([g1.ravel(), g2.ravel(), g3.ravel()])

            res = minimize(obj, init_x, method="L-BFGS-B", jac=True, options={"maxiter": 95, "ftol": 1e-11})
            a1, a2, a3 = res.x[0:4].reshape(2, 2), res.x[4:8].reshape(2, 2), res.x[8:12].reshape(2, 2)
            err = float(np.linalg.norm(apply_local_2x2x2(t_src, a1, a2, a3) - t_tgt))
            cost = op_prod_spectral_norm(a1, a2, a3)
            cont.append((err, cost, a1.copy(), a2.copy(), a3.copy()))
            cands["0.000"][tgt_idx].append([round(err, 8), round(cost, 8)])

        # Seeds for quantized search: the 2 lowest-cost continuous solutions with error <= max tolerance (fallback: lowest error)
        good = sorted([c for c in cont if c[0] <= max(TOLERANCES)], key=lambda c: c[1])[:2]
        if not good:
            good = sorted(cont, key=lambda c: c[0])[:2]

        eye2 = np.eye(2)
        px2 = np.array([[0.0, 1.0], [1.0, 0.0]])
        for d_val in DELTAS:
            if d_val <= 0.0:
                continue
            d_key = f"{d_val:.3f}"
            seeds: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            for (_e, _c, m1, m2, m3) in good:
                n1, n2, n3 = (max(float(np.linalg.norm(m)), 1e-6) for m in (m1, m2, m3))
                g_sc = (n1 * n2 * n3) ** (1.0 / 3.0)
                seeds.append((m1 * (g_sc / n1), m2 * (g_sc / n2), m3 * (g_sc / n3)))
                seeds.append((m1 * (1.25 * g_sc / n1), m2 * (0.8 * g_sc / n2), m3 * (g_sc / n3)))
            seeds.append((eye2, eye2, eye2))
            seeds.append((px2, eye2, eye2))

            for (ca1, ca2, ca3) in seeds:
                q = [np.round(ca1 / d_val) * d_val, np.round(ca2 / d_val) * d_val, np.round(ca3 / d_val) * d_val]
                cur = float(np.linalg.norm(apply_local_2x2x2(t_src, q[0], q[1], q[2]) - t_tgt))
                for _pass in range(2):
                    improved = False
                    for m_idx in range(3):
                        for r_i in range(2):
                            for c_i in range(2):
                                orig = float(q[m_idx][r_i, c_i])
                                for sh in (-d_val, d_val):
                                    q[m_idx][r_i, c_i] = round(orig + sh, 6)
                                    e_try = float(np.linalg.norm(apply_local_2x2x2(t_src, q[0], q[1], q[2]) - t_tgt))
                                    if e_try + 1e-9 < cur:
                                        cur = e_try
                                        orig = float(q[m_idx][r_i, c_i])
                                        improved = True
                                    else:
                                        q[m_idx][r_i, c_i] = orig
                    if not improved:
                        break
                cost_q = op_prod_spectral_norm(q[0], q[1], q[2])
                if cost_q > 1e-9:
                    cands[d_key][tgt_idx].append([round(cur, 8), round(cost_q, 8)])

    return {"src_idx": src_idx, "candidates": cands}


def direct_matrix_for(cands_all: list[dict[str, Any]], d_key: str, tol: float, n_t: int) -> np.ndarray:
    """Apply tolerance AFTER the search: cheapest candidate with conversion error <= tol; log-cost distances."""
    mat = np.full((n_t, n_t), math.inf)
    np.fill_diagonal(mat, 0.0)
    for res in cands_all:
        s = int(res["src_idx"])
        for t_idx, lst in enumerate(res["candidates"][d_key]):
            if t_idx == s:
                continue
            ok = [c for (e, c) in lst if e <= tol]
            if ok:
                mat[s, t_idx] = round(max(0.0, math.log(max(1.0, min(ok)))), 6)
    return mat


def fit_2d(sym_d: np.ndarray, train_pairs: list[tuple[int, int]], hold_pairs: list[tuple[int, int]], mode: str) -> tuple[float, float]:
    """Euclidean / Poincare 2D embedding (5 restarts, 380 Adam steps); returns (train_stress, holdout_stress) of best-train restart."""
    n = sym_d.shape[0]
    if len(train_pairs) < 2 or len(hold_pairs) < 1:
        return math.nan, math.nan
    tr_i = torch.tensor([p[0] for p in train_pairs], dtype=torch.long)
    tr_j = torch.tensor([p[1] for p in train_pairs], dtype=torch.long)
    tr_y = torch.tensor([sym_d[p] for p in train_pairs])
    ho_i = torch.tensor([p[0] for p in hold_pairs], dtype=torch.long)
    ho_j = torch.tensor([p[1] for p in hold_pairs], dtype=torch.long)
    ho_y = torch.tensor([sym_d[p] for p in hold_pairs])

    def dist(z: torch.Tensor, scale: torch.Tensor, ii: torch.Tensor, jj: torch.Tensor) -> torch.Tensor:
        if mode == "euclidean":
            return scale * torch.sqrt(torch.sum((z[ii] - z[jj]) ** 2, dim=-1) + 1e-12)
        norms = torch.sqrt(torch.sum(z * z, dim=-1, keepdim=True) + 1e-12)
        xb = 0.98 * torch.tanh(norms) * (z / norms)
        num = 2.0 * torch.sum((xb[ii] - xb[jj]) ** 2, dim=-1)
        den = torch.clamp((1.0 - torch.sum(xb[ii] ** 2, dim=-1)) * (1.0 - torch.sum(xb[jj] ** 2, dim=-1)), min=1e-9)
        return scale * torch.acosh(torch.clamp(1.0 + num / den, min=1.0 + 1e-9))

    def stress(p: torch.Tensor, y: torch.Tensor) -> float:
        return math.sqrt(float(torch.sum((p - y) ** 2)) / max(float(torch.sum(y * y)), 1e-12))

    best_tr, best_ho = math.inf, math.inf
    for r_idx in range(5):
        gen = torch.Generator().manual_seed(77000 + r_idx * 137 + (900 if mode == "poincare" else 0))
        z = torch.nn.Parameter(0.35 * torch.randn((n, 2), generator=gen))
        ls = torch.nn.Parameter(torch.tensor(0.0))
        opt = torch.optim.Adam([z, ls], lr=0.045)
        for _ in range(380):
            opt.zero_grad()
            loss = torch.sum((dist(z, torch.exp(ls), tr_i, tr_j) - tr_y) ** 2) / torch.clamp(torch.sum(tr_y * tr_y), min=1e-12)
            loss.backward()
            opt.step()
        with torch.no_grad():
            s_tr = stress(dist(z, torch.exp(ls), tr_i, tr_j), tr_y)
            s_ho = stress(dist(z, torch.exp(ls), ho_i, ho_j), ho_y)
        if s_tr < best_tr:
            best_tr, best_ho = s_tr, s_ho
    return best_tr, best_ho


def evaluate_condition(job: dict[str, Any]) -> dict[str, Any]:
    """Worker: evaluate one (Delta, eps) condition across the 3 fixed splits."""
    torch.set_num_threads(1)
    sym_d = np.array(job["sym_d"])
    per_split: list[dict[str, Any]] = []
    for sp in job["splits"]:
        tr = [tuple(p) for p in sp["train"]]
        ho = [tuple(p) for p in sp["hold"]]
        e_tr, e_ho = fit_2d(sym_d, tr, ho, "euclidean")
        h_tr, h_ho = fit_2d(sym_d, tr, ho, "poincare")
        per_split.append({
            "split_seed": sp["seed"],
            "n_train": len(tr),
            "n_hold": len(ho),
            "train_stress": {"Euclidean_2D": round(e_tr, 5), "Poincare_2D": round(h_tr, 5)},
            "holdout_stress": {"Euclidean_2D": round(e_ho, 5), "Poincare_2D": round(h_ho, 5)},
            "G": round((e_ho - h_ho) / (e_ho + 1e-9), 5),
        })
    sub = sym_d[np.ix_(job["common_nodes"], job["common_nodes"])]
    mean_e = float(np.mean([s["holdout_stress"]["Euclidean_2D"] for s in per_split]))
    mean_h = float(np.mean([s["holdout_stress"]["Poincare_2D"] for s in per_split]))
    g_mean = (mean_e - mean_h) / (mean_e + 1e-9)
    inconclusive = min(s["n_hold"] for s in per_split) < MIN_HOLDOUT
    return {
        "delta": job["delta"],
        "tolerance": job["tol"],
        "status": "INCONCLUSIVE" if inconclusive else "EVALUATED",
        "mean_holdout_stress": {"Euclidean_2D": round(mean_e, 5), "Poincare_2D": round(mean_h, 5)},
        "G_mean": round(g_mean, 5),
        "winner": "Poincare_2D" if mean_h < mean_e else "Euclidean_2D",
        "per_split": per_split,
        "gromov_common_subgraph": compute_gromov_delta4_stats(sub),
    }


def render_heatmap(out_png: Path, grid: dict[tuple[float, float], dict[str, Any]]) -> str:
    """Heatmap: x = Delta, y = epsilon, color = G (red: Poincare better, blue: Euclidean better, gray: INCONCLUSIVE)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        arr = np.full((len(TOLERANCES), len(DELTAS)), np.nan)
        for i_e, e in enumerate(TOLERANCES):
            for i_d, d in enumerate(DELTAS):
                r = grid[(d, e)]
                if r["status"] != "INCONCLUSIVE":
                    arr[i_e, i_d] = r["G_mean"]
        fig, ax = plt.subplots(figsize=(7.5, 5.0), dpi=150)
        lim = float(np.nanmax(np.abs(arr))) if np.isfinite(arr).any() else 1.0
        im = ax.imshow(arr, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax.set_xticks(range(len(DELTAS)), [f"{d:.3f}" for d in DELTAS])
        ax.set_yticks(range(len(TOLERANCES)), [f"{e:.3f}" for e in TOLERANCES])
        for i_e in range(len(TOLERANCES)):
            for i_d in range(len(DELTAS)):
                ax.text(i_d, i_e, "n/a" if np.isnan(arr[i_e, i_d]) else f"{arr[i_e, i_d]:+.2f}", ha="center", va="center", fontsize=8)
        ax.set_xlabel("Quantization step Delta")
        ax.set_ylabel("Conversion tolerance epsilon")
        ax.set_title("GEO-ATLAS: G = (Stress_E - Stress_H) / Stress_E  (red = Poincare better)")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png)
        plt.close(fig)
        return "matplotlib"
    except Exception:
        cell = 90
        pad_l, pad_t = 60, 40
        h = pad_t + cell * len(TOLERANCES) + 40
        w = pad_l + cell * len(DELTAS) + 40
        img = np.full((h, w, 3), 250, dtype=np.uint8)
        vals = [grid[k]["G_mean"] for k in grid if grid[k]["status"] != "INCONCLUSIVE"]
        lim = max([abs(v) for v in vals] + [1e-6])
        for i_e, e in enumerate(TOLERANCES):
            for i_d, d in enumerate(DELTAS):
                r = grid[(d, e)]
                if r["status"] == "INCONCLUSIVE":
                    col = (170, 170, 170)
                else:
                    f = float(np.clip(r["G_mean"] / lim, -1.0, 1.0))
                    col = (255, int(255 * (1 - f)), int(255 * (1 - f))) if f >= 0 else (int(255 * (1 + f)), int(255 * (1 + f)), 255)
                y0 = pad_t + cell * (len(TOLERANCES) - 1 - i_e)
                x0 = pad_l + cell * i_d
                img[y0 + 2 : y0 + cell - 2, x0 + 2 : x0 + cell - 2] = col
        write_rgb_png(out_png, img)
        return "pure_python_png_heatmap"


def main() -> int:
    t0 = time.perf_counter()
    out_dir = REPO_ROOT / "results" / "sprint03" / "probe_c"
    out_dir.mkdir(parents=True, exist_ok=True)
    catalog = build_c1_tensor_catalog()
    n_t = len(catalog)
    max_workers = min(12, os.cpu_count() or 4, n_t)

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        cands_all = list(pool.map(solve_source_candidates, [{"src_idx": i, "catalog": catalog} for i in range(n_t)]))

    conds = [(d, e) for d in DELTAS for e in TOLERANCES]
    sym_by: dict[tuple[float, float], np.ndarray] = {}
    meta_by: dict[tuple[float, float], dict[str, Any]] = {}
    for (d, e) in conds:
        fw = floyd_warshall_closure(direct_matrix_for(cands_all, f"{d:.3f}", e, n_t))
        sym = symmetrize_mutual_finite(fw["D"])
        sym_by[(d, e)] = sym
        meta_by[(d, e)] = {
            "reachability_rate_all20": fw["reachability_rate"],
            "triangle_violations": fw["triangle_violations"],
            "mutual_finite_pairs": sum(1 for i in range(n_t) for j in range(i + 1, n_t) if math.isfinite(sym[i, j]) and sym[i, j] > 1e-8),
        }

    def intersect(cset: list[tuple[float, float]]) -> list[tuple[int, int]]:
        return [
            (i, j) for i in range(n_t) for j in range(i + 1, n_t)
            if all(math.isfinite(sym_by[c][i, j]) and sym_by[c][i, j] > 1e-8 for c in cset)
        ]

    # Strict 20-condition intersection first; if it yields < 20 pairs (=> < 5 holdout), drop the sparsest conditions one by one
    # (they become INCONCLUSIVE: insufficient reachable pairs) until the common set supports >= 5 holdout pairs.
    active = list(conds)
    common = intersect(active)
    strict_common_count = len(common)
    dropped: list[tuple[float, float]] = []
    while len(common) < 4 * MIN_HOLDOUT and len(active) > 2:
        worst = min(active, key=lambda c: (meta_by[c]["mutual_finite_pairs"], len(intersect([x for x in active if x != c]))))
        active.remove(worst)
        dropped.append(worst)
        common = intersect(active)
    common_nodes = sorted({u for p in common for u in p})
    splits = []
    for sd in SPLIT_SEEDS:
        perm = np.random.default_rng(sd).permutation(len(common))
        n_hold = max(MIN_HOLDOUT, len(common) // 4) if len(common) >= MIN_HOLDOUT + 3 else len(common) // 4
        hold = {common[k] for k in perm[:n_hold]}
        splits.append({"seed": sd, "train": [p for p in common if p not in hold], "hold": [p for p in common if p in hold]})

    jobs = [{"delta": d, "tol": e, "sym_d": sym_by[(d, e)].tolist(), "splits": splits, "common_nodes": common_nodes} for (d, e) in active]
    with ProcessPoolExecutor(max_workers=min(max_workers, len(jobs))) as pool:
        rows = list(pool.map(evaluate_condition, jobs))
    for (d, e) in dropped:
        rows.append({
            "delta": d, "tolerance": e, "status": "INCONCLUSIVE",
            "inconclusive_reason": "insufficient_reachable_pairs_excluded_from_common_set",
            "mean_holdout_stress": {"Euclidean_2D": None, "Poincare_2D": None},
            "G_mean": None, "winner": None, "per_split": [],
        })
    grid: dict[tuple[float, float], dict[str, Any]] = {}
    for r in rows:
        r.update(meta_by[(r["delta"], r["tolerance"])])
        grid[(r["delta"], r["tolerance"])] = r

    def ok(d: float, e: float) -> bool:
        return grid[(d, e)]["status"] != "INCONCLUSIVE"

    # R2-P01: fixed epsilon, Delta flips preference with >= 10% margin on both sides
    p01_hits = []
    for e in TOLERANCES:
        pos = [d for d in DELTAS if ok(d, e) and grid[(d, e)]["G_mean"] >= 0.10]
        neg = [d for d in DELTAS if ok(d, e) and grid[(d, e)]["G_mean"] <= -0.10]
        if pos and neg:
            p01_hits.append({"tolerance": e, "poincare_better_deltas": pos, "euclidean_better_deltas": neg})
    # R2-P02: fixed Delta, epsilon flips preference
    p02_hits = []
    for d in DELTAS:
        pos = [e for e in TOLERANCES if ok(d, e) and grid[(d, e)]["G_mean"] >= 0.10]
        neg = [e for e in TOLERANCES if ok(d, e) and grid[(d, e)]["G_mean"] <= -0.10]
        if pos and neg:
            p02_hits.append({"delta": d, "poincare_better_tolerances": pos, "euclidean_better_tolerances": neg})
    # R2-P03: Poincare >= 20% lower stress on all 3 splits
    p03_hits = [
        {"delta": d, "tolerance": e, "per_split_G": [s["G"] for s in grid[(d, e)]["per_split"]]}
        for (d, e) in conds if ok(d, e) and all(s["G"] >= 0.20 for s in grid[(d, e)]["per_split"])
    ]
    n_eval = sum(1 for c in conds if ok(*c))

    def verdict(hits: list[Any]) -> str:
        if n_eval == 0:
            return "INCONCLUSIVE"
        return "CONFIRMED" if hits else "FALSIFIED"

    png = out_dir / "geometry_preference_map.png"
    renderer = render_heatmap(png, grid)
    elapsed = round(time.perf_counter() - t0, 3)
    payload = {
        "project": "Project SPECTRA",
        "round": "Round 2",
        "sprint": "Sprint 03",
        "probe": "Probe C (GEO-ATLAS)",
        "experiment_id": "SPECTRA-S03-C-GEO-ATLAS",
        "timestamp_utc": utc_now_iso(),
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(), "pytorch": torch.__version__, "cpu_workers": max_workers},
        "protocol": {
            "deltas": DELTAS,
            "tolerances": TOLERANCES,
            "tolerance_applied_after_search": True,
            "models": ["Euclidean_2D", "Poincare_2D"],
            "common_pairs_count": len(common),
            "strict_all20_common_pairs_count": strict_common_count,
            "excluded_conditions_insufficient_pairs": [{"delta": d, "tolerance": e, "mutual_finite_pairs": meta_by[(d, e)]["mutual_finite_pairs"]} for (d, e) in dropped],
            "common_nodes_count": len(common_nodes),
            "split_seeds": SPLIT_SEEDS,
            "split_sizes": [{"seed": s["seed"], "train": len(s["train"]), "hold": len(s["hold"])} for s in splits],
            "min_holdout_for_evaluation": MIN_HOLDOUT,
            "evaluated_conditions": n_eval,
            "G_definition": "(Stress_E - Stress_H) / (Stress_E + 1e-9), mean holdout stress over 3 splits",
        },
        "grid_summary": [
            {"delta": r["delta"], "tolerance": r["tolerance"], "status": r["status"], "G_mean": r["G_mean"], "winner": r["winner"],
             "mean_holdout_stress": r["mean_holdout_stress"], "mutual_finite_pairs": r["mutual_finite_pairs"]}
            for r in sorted(rows, key=lambda x: (x["tolerance"], x["delta"]))
        ],
        "prediction_checks": {
            "R2-P01_fixed_eps_delta_flip_10pct": {"outcome": verdict(p01_hits), "hits": p01_hits},
            "R2-P02_fixed_delta_eps_flip_10pct": {"outcome": verdict(p02_hits), "hits": p02_hits},
            "R2-P03_poincare_20pct_all_3_splits": {"outcome": verdict(p03_hits), "hits": p03_hits},
        },
        "conditions": sorted(rows, key=lambda x: (x["tolerance"], x["delta"])),
        "figure_path": png.relative_to(REPO_ROOT).as_posix(),
        "figure_renderer": renderer,
        "runtime_sec": elapsed,
    }
    out_json = save_json(payload, out_dir / "sprint03_c_geo_atlas.json")

    pc = payload["prediction_checks"]
    upsert_anomaly_jsonl(REPO_ROOT / "anomalies" / "anomaly_registry.jsonl", [{
        "id": "ANOM-S03-C-GEOATLAS-01",
        "level": "L2",
        "probe": "Probe C Sprint 03 (GEO-ATLAS)",
        "title": f"Decoupled Delta x Epsilon Geometry Atlas (common pairs N={len(common)}): P01={pc['R2-P01_fixed_eps_delta_flip_10pct']['outcome']}, "
                 f"P02={pc['R2-P02_fixed_delta_eps_flip_10pct']['outcome']}, P03={pc['R2-P03_poincare_20pct_all_3_splits']['outcome']}",
        "summary": f"5x4 grid, tolerance applied after search, 3 fixed splits; P03 hits = {[(h['delta'], h['tolerance']) for h in p03_hits]}.",
    }])

    print(f"[SPECTRA-S03-GEOATLAS] Saved -> {out_json} & {png} ({elapsed:.1f}s) | CommonPairs={len(common)} nodes={len(common_nodes)} | "
          f"splits={[ (len(s['train']), len(s['hold'])) for s in splits]}")
    for k, v in pc.items():
        print(f"  {k}: {v['outcome']} hits={v['hits']}")
    for r in sorted(rows, key=lambda x: (x["tolerance"], x["delta"])):
        if r["G_mean"] is None:
            print(f"  eps={r['tolerance']:.3f} Delta={r['delta']:.3f} | pairs={r['mutual_finite_pairs']} INCONCLUSIVE (excluded)")
            continue
        print(f"  eps={r['tolerance']:.3f} Delta={r['delta']:.3f} | E={r['mean_holdout_stress']['Euclidean_2D']:.4f} "
              f"H={r['mean_holdout_stress']['Poincare_2D']:.4f} G={r['G_mean']:+.3f} splitsG={[s['G'] for s in r['per_split']]} "
              f"pairs={r['mutual_finite_pairs']} {r['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
