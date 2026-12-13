"""Project SPECTRA — Sprint 04 CPU Experiment 1 (`ALGEBRA-TWINS`): Finite-Group Multiplication Tensors vs Diagonal Unit Tensor.

For groups of order 6 (C6, S3) and 8 (C8, D4), the normalized multiplication tensor
    T_G(a, b, c) = (1/n) * 1[a*b = c]          (complex128, ||T_G||_F = 1)
is converted toward the normalized diagonal tensor
    D_n = (1/sqrt(n)) * sum_i e_i (x) e_i (x) e_i
under a finite operator budget:
    E_B(G) = min_{prod_i ||A_i||_op <= B} || (A_1 (x) A_2 (x) A_3) T_G - D_n ||_F,   B in {1, 2, 4, 8}.

Budget is enforced exactly by the balanced projection A_i = M_i / max(1, ||M_i||_op / B^(1/3)) (scale gauge makes this
WLOG). Inits: identity, size-n DFT, random unitaries, random Gaussians (>= 8 restarts); for abelian groups the explicit
DFT calibration solution (A_1 = A_2 = F, A_3 = conj(F)) is also evaluated exactly.

Defense: all mode-unfolding singular values must equal 1/sqrt(n) (1e-10) and every reported solution must satisfy
prod ||A_i||_op <= B + 1e-7. Scores R3-P01..P03 and renders `algebraic_conversion_frontier.png`.

Strictly obeys `AST assert == 0`.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
import math
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.spectra_audit import save_json, upsert_anomaly_jsonl, utc_now_iso
from experiments.sprint02_c_geo_morph import write_rgb_png

BUDGETS = [1.0, 2.0, 4.0, 8.0]
RESTARTS = 8
STEPS = 2500
GROUPS = ["C6", "S3", "C8", "D4"]
ABELIAN = {"C6": True, "S3": False, "C8": True, "D4": False}


def group_table(name: str) -> np.ndarray:
    """Return the n x n multiplication table (indices 0..n-1)."""
    if name in ("C6", "C8"):
        n = int(name[1:])
        return np.array([[(a + b) % n for b in range(n)] for a in range(n)], dtype=np.int64)
    if name == "S3":
        elems = sorted(permutations(range(3)))
    else:  # D4 as permutations of the square's vertices, closure of r=(1,2,3,0), s=(0,3,2,1)
        gens = [(1, 2, 3, 0), (0, 3, 2, 1)]
        elems_set = {(0, 1, 2, 3)}
        frontier = list(elems_set)
        while frontier:
            new = []
            for p in frontier:
                for g in gens:
                    q = tuple(p[g[i]] for i in range(4))
                    if q not in elems_set:
                        elems_set.add(q)
                        new.append(q)
            frontier = new
        elems = sorted(elems_set)
    idx = {p: i for i, p in enumerate(elems)}
    k = len(elems[0])
    return np.array([[idx[tuple(p[q[i]] for i in range(k))] for q in elems] for p in elems], dtype=np.int64)


def mult_tensor(table: np.ndarray) -> np.ndarray:
    n = table.shape[0]
    t = np.zeros((n, n, n), dtype=np.complex128)
    for a in range(n):
        for b in range(n):
            t[a, b, table[a, b]] = 1.0 / n
    return t


def diag_tensor(n: int) -> np.ndarray:
    d = np.zeros((n, n, n), dtype=np.complex128)
    for i in range(n):
        d[i, i, i] = 1.0 / math.sqrt(n)
    return d


def apply3(t: np.ndarray, a1: np.ndarray, a2: np.ndarray, a3: np.ndarray) -> np.ndarray:
    return np.einsum("ia,jb,kc,abc->ijk", a1, a2, a3, t)


def mode_singular_values(t: np.ndarray) -> list[np.ndarray]:
    n = t.shape[0]
    return [np.linalg.svd(np.moveaxis(t, m, 0).reshape(n, -1), compute_uv=False) for m in range(3)]


def dft(n: int) -> np.ndarray:
    w = np.exp(-2j * np.pi / n)
    return np.array([[w ** (j * k) for k in range(n)] for j in range(n)], dtype=np.complex128) / math.sqrt(n)


def optimize_job(job: dict[str, Any]) -> dict[str, Any]:
    """Worker: multi-restart Adam over complex A_i with exact balanced budget projection."""
    torch.set_num_threads(1)
    name, budget = job["group"], float(job["budget"])
    t_np = mult_tensor(group_table(name))
    n = t_np.shape[0]
    t = torch.tensor(t_np)
    d = torch.tensor(diag_tensor(n))
    cap = budget ** (1.0 / 3.0)
    rng = np.random.default_rng(4040 + 17 * GROUPS.index(name) + int(budget * 10))

    def project(m: torch.Tensor) -> torch.Tensor:
        nrm = torch.linalg.matrix_norm(m, ord=2)
        return m / torch.clamp(nrm / cap, min=1.0)

    inits: list[tuple[str, list[np.ndarray]]] = [("identity", [np.eye(n, dtype=np.complex128)] * 3),
                                                 ("dft", [dft(n), dft(n), dft(n).conj()])]
    for r in range(RESTARTS - 2):
        if r % 2 == 0:
            mats = [np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))[0] for _ in range(3)]
            inits.append((f"random_unitary_{r}", mats))
        else:
            mats = [(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / math.sqrt(2 * n) for _ in range(3)]
            inits.append((f"random_gaussian_{r}", mats))

    restarts = []
    best: dict[str, Any] = {"error": math.inf}
    for label, mats in inits:
        ms = [torch.nn.Parameter(torch.tensor(m.copy())) for m in mats]
        opt = torch.optim.Adam(ms, lr=0.02)
        for _ in range(STEPS):
            opt.zero_grad()
            a = [project(m) for m in ms]
            out = torch.einsum("ia,jb,kc,abc->ijk", a[0], a[1], a[2], t)
            loss = torch.sum(torch.abs(out - d) ** 2)
            loss.backward()
            opt.step()
        with torch.no_grad():
            a = [project(m).numpy() for m in ms]
        err = float(np.linalg.norm(apply3(t_np, *a) - diag_tensor(n)))
        eff = float(np.prod([np.linalg.norm(x, 2) for x in a]))
        restarts.append({"init": label, "error": round(err, 12), "effective_budget": round(eff, 10)})
        if err < best["error"]:
            best = {"error": err, "init": label, "effective_budget": eff}
    return {"group": name, "budget": budget, "best_error": best["error"], "best_init": best["init"],
            "best_effective_budget": best["effective_budget"], "restarts": restarts}


def render_frontier(out_png: Path, res: dict[str, dict[float, float]]) -> str:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.5, 5.0), dpi=150)
        for g in GROUPS:
            ax.plot(BUDGETS, [max(res[g][b], 1e-16) for b in BUDGETS], "-o", label=g)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("Operator budget B")
        ax.set_ylabel("Conversion error E_B(G)")
        ax.set_title("ALGEBRA-TWINS: T_G -> D_n conversion frontier")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_png)
        plt.close(fig)
        return "matplotlib"
    except Exception:
        h, w = 420, 640
        img = np.full((h, w, 3), 250, dtype=np.uint8)
        cols = [(31, 119, 180), (214, 39, 40), (44, 160, 44), (148, 103, 189)]
        lo, hi = -16.0, 0.5
        for gi, g in enumerate(GROUPS):
            pts = []
            for bi, b in enumerate(BUDGETS):
                y = math.log10(max(res[g][b], 1e-16))
                pts.append((int(60 + bi * (w - 120) / 3), int(h - 40 - (y - lo) / (hi - lo) * (h - 80))))
            for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
                for s in range(101):
                    x = int(x0 + (x1 - x0) * s / 100)
                    y = int(y0 + (y1 - y0) * s / 100)
                    img[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2] = cols[gi]
            for x, y in pts:
                img[max(0, y - 4) : y + 5, max(0, x - 4) : x + 5] = cols[gi]
        write_rgb_png(out_png, img)
        return "pure_python_png_lines"


def main() -> int:
    t0 = time.perf_counter()
    out_dir = REPO_ROOT / "results" / "sprint04" / "probe_b"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Calibration: singular values and abelian DFT solutions
    calib: dict[str, Any] = {}
    for g in GROUPS:
        tab = group_table(g)
        n = tab.shape[0]
        is_group = all(sorted(row) == list(range(n)) for row in tab) and all(sorted(col) == list(range(n)) for col in tab.T)
        commutative = bool(np.array_equal(tab, tab.T))
        if commutative != ABELIAN[g] or not is_group:
            raise RuntimeError(f"Group table check failed for {g}")
        t = mult_tensor(tab)
        svs = mode_singular_values(t)
        sv_err = max(float(np.max(np.abs(s - 1.0 / math.sqrt(n)))) for s in svs)
        entry: dict[str, Any] = {"order": n, "abelian": commutative, "frobenius_norm": round(float(np.linalg.norm(t)), 15),
                                 "max_singular_value_error_vs_1_over_sqrt_n": float(f"{sv_err:.3e}")}
        if commutative:
            f = dft(n)
            err = float(np.linalg.norm(apply3(t, f, f, f.conj()) - diag_tensor(n)))
            entry["explicit_dft_error"] = float(f"{err:.3e}")
            entry["explicit_dft_effective_budget"] = round(float(np.prod([np.linalg.norm(x, 2) for x in (f, f, f.conj())])), 12)
        calib[g] = entry

    jobs = [{"group": g, "budget": b} for g in GROUPS for b in BUDGETS]
    with ProcessPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as pool:
        opt_rows = list(pool.map(optimize_job, jobs))

    budget_violations = [r for r in opt_rows if r["best_effective_budget"] > r["budget"] + 1e-7]
    if budget_violations:
        raise RuntimeError(f"Budget violation: {budget_violations}")

    res: dict[str, dict[float, float]] = {g: {} for g in GROUPS}
    for r in opt_rows:
        e = r["best_error"]
        if ABELIAN[r["group"]] and calib[r["group"]]["explicit_dft_effective_budget"] <= r["budget"] + 1e-7:
            e = min(e, calib[r["group"]]["explicit_dft_error"])
        r["reported_error"] = e
        res[r["group"]][r["budget"]] = e

    p01 = all(calib[g]["max_singular_value_error_vs_1_over_sqrt_n"] <= 1e-10 for g in GROUPS)
    p02_ab = all(res[g][1.0] <= 1e-8 for g in GROUPS if ABELIAN[g])
    p02_na = all(res[g][1.0] >= 0.05 for g in GROUPS if not ABELIAN[g])
    reductions = {g: round(1.0 - res[g][8.0] / max(res[g][1.0], 1e-30), 5) for g in GROUPS if not ABELIAN[g]}
    p03 = any(v >= 0.30 for v in reductions.values())

    png = out_dir / "algebraic_conversion_frontier.png"
    renderer = render_frontier(png, res)
    elapsed = round(time.perf_counter() - t0, 2)
    payload = {
        "project": "Project SPECTRA",
        "round": "Round 3",
        "sprint": "Sprint 04",
        "probe": "Probe B (ALGEBRA-TWINS)",
        "timestamp_utc": utc_now_iso(),
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(), "pytorch": torch.__version__},
        "protocol": {"budgets": BUDGETS, "restarts": RESTARTS, "adam_steps": STEPS, "dtype": "complex128",
                     "budget_projection": "A_i = M_i / max(1, ||M_i||_op / B^(1/3))",
                     "inits": ["identity", "dft", "random_unitary x3", "random_gaussian x3"],
                     "note": "Explicit irrep block-diagonalization init for non-abelian groups not implemented; DFT/random inits used."},
        "calibration": calib,
        "error_table": {g: {f"{b:g}": float(f"{res[g][b]:.6e}") for b in BUDGETS} for g in GROUPS},
        "nonabelian_reduction_B1_to_B8": reductions,
        "prediction_checks": {
            "R3-P01_singular_values_1_over_sqrt_n": {"outcome": "CONFIRMED" if p01 else "FALSIFIED"},
            "R3-P02_abelian_exact_nonabelian_ge_0p05": {"outcome": "CONFIRMED" if (p02_ab and p02_na) else "FALSIFIED",
                                                        "abelian_ok": p02_ab, "nonabelian_ok": p02_na},
            "R3-P03_nonabelian_30pct_reduction_B1_to_B8": {"outcome": "CONFIRMED" if p03 else "FALSIFIED", "reductions": reductions},
        },
        "optimization_runs": opt_rows,
        "figure_path": png.relative_to(REPO_ROOT).as_posix(),
        "figure_renderer": renderer,
        "runtime_sec": elapsed,
    }
    out_json = save_json(payload, out_dir / "sprint04_b_algebra_twins.json")
    pc = payload["prediction_checks"]
    upsert_anomaly_jsonl(REPO_ROOT / "anomalies" / "anomaly_registry.jsonl", [{
        "id": "ANOM-S04-B-ALGEBRATWINS-01",
        "level": "L2",
        "probe": "Probe B Sprint 04 (ALGEBRA-TWINS)",
        "title": "Same-Spectrum Group Tensors Split by Commutativity in Budgeted Conversion to Diagonal",
        "summary": f"Error table {payload['error_table']}; non-abelian B1->B8 reduction {reductions}; "
                   f"P01={pc['R3-P01_singular_values_1_over_sqrt_n']['outcome']}, P02={pc['R3-P02_abelian_exact_nonabelian_ge_0p05']['outcome']}, "
                   f"P03={pc['R3-P03_nonabelian_30pct_reduction_B1_to_B8']['outcome']}.",
    }])
    print(f"[SPECTRA-S04-ALGEBRATWINS] Saved -> {out_json} & {png} ({elapsed}s, renderer={renderer})")
    for g in GROUPS:
        print(f"  {g}: calib={calib[g]} | errors={payload['error_table'][g]}")
    for k, v in pc.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
