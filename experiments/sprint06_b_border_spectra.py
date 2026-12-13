"""Project SPECTRA — Sprint 06 CPU Experiment 1 (`BORDER-SPECTRA`): M_2 B^-4 law and the M_3 sqrt(3) wall.

Part 1 (R5-P01): M_2 (U_2 = M_2/sqrt(2) -> I_4). Sprint 05 gave F_2(B) for B in {1,2,4,8}. Here B in {8, 12, 16} are
  re-optimized (complex128; Adam + L-BFGS polish; warm start rescaled from the previous budget + random restarts), and
  g_2(B) = F_2(B)^2 - 1 and B^4 g_2(B) are computed (hypothesis: g_2 ~ 4 / B^4).
Part 2 (R5-P02/P03): M_3 (U_3 = M_3/sqrt(3) -> I_9). The task asks for the KNOWN explicit border-subrank-7 degeneration
  to (I_7 + 0_2). No literature construction is implemented here, and none was exactly verified, so R5-P02/P03 are
  scored NOT_TESTED (no random-search substitute is scored). As clearly separated SUPPLEMENTARY evidence, an exact
  restriction I_7 <= M_3 is searched numerically (least squares on 7x9 maps, real float64); if the residual reaches ~1e-12
  the solution is padded to 9x9 maps, rescaled for U_3, and (A1,A2,A3) are re-verified directly in complex128
  (error to I_9 and prod ||A_i||_op recomputed from the matrices themselves).

Strictly obeys `AST assert == 0`.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any

import numpy as np
from scipy.optimize import least_squares
import torch

torch.set_default_dtype(torch.float64)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.spectra_audit import save_json, upsert_anomaly_jsonl, utc_now_iso
from experiments.sprint02_c_geo_morph import write_rgb_png
from experiments.sprint05_b_block_spectra import matmul_tensor, unit_tensor

NEW_BUDGETS = [8.0, 12.0, 16.0]


def verify(t: np.ndarray, target: np.ndarray, a: list[np.ndarray]) -> tuple[float, float]:
    """Direct recomputation from the three matrices: (Frobenius error, operator-norm product)."""
    out = np.einsum("ia,jb,kc,abc->ijk", a[0], a[1], a[2], t)
    return float(np.linalg.norm(out - target)), float(np.prod([np.linalg.norm(x, 2) for x in a]))


def make_params(init: list[np.ndarray]) -> list[torch.nn.Parameter]:
    return [torch.nn.Parameter(torch.tensor(np.stack([x.real, x.imag]))) for x in init]


def to_ops(ps: list[torch.nn.Parameter], cap: float) -> list[torch.Tensor]:
    ms = [torch.complex(p[0], p[1]) for p in ps]
    return [m / torch.clamp(torch.linalg.matrix_norm(m, ord=2) / cap, min=1.0) for m in ms]


def opt_m2(args: tuple[Any, ...]) -> tuple[str, float, list[list[list[complex]]]]:
    """One restart: Adam then L-BFGS polish; returns (label, error, ops)."""
    torch.set_num_threads(1)
    label, budget, init = args
    t = torch.tensor(matmul_tensor(2))
    tg = torch.tensor(unit_tensor(4))
    cap = budget ** (1.0 / 3.0)
    ps = make_params([np.array(x) for x in init])

    def loss_fn() -> torch.Tensor:
        a = to_ops(ps, cap)
        return torch.sum(torch.abs(torch.einsum("ia,jb,kc,abc->ijk", a[0], a[1], a[2], t) - tg) ** 2)

    opt = torch.optim.Adam(ps, lr=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2500, eta_min=1e-5)
    for _ in range(2500):
        opt.zero_grad()
        loss_fn().backward()
        opt.step()
        sched.step()
    lb = torch.optim.LBFGS(ps, lr=1.0, max_iter=400, tolerance_grad=1e-15, tolerance_change=1e-18, history_size=50, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        lb.zero_grad()
        l = loss_fn()
        l.backward()
        return l

    for _ in range(3):
        lb.step(closure)
    with torch.no_grad():
        a = [x.numpy() for x in to_ops(ps, cap)]
    err, _ = verify(matmul_tensor(2), unit_tensor(4), a)
    return label, err, [x.tolist() for x in a]


def exact_restriction_search(seed: int) -> dict[str, Any]:
    """Least-squares search for real 7x9 maps with sum A_ia B_jb C_kc M3(a,b,c) = delta_ijk (exact restriction I_7 <= M_3)."""
    rng = np.random.default_rng(seed)
    m3 = np.real(matmul_tensor(3)) * math.sqrt(3.0)
    tgt = np.zeros((7, 7, 7))
    for i in range(7):
        tgt[i, i, i] = 1.0

    def res(x: np.ndarray) -> np.ndarray:
        a, b, c = x[:63].reshape(7, 9), x[63:126].reshape(7, 9), x[126:].reshape(7, 9)
        return (np.einsum("ia,jb,kc,abc->ijk", a, b, c, m3) - tgt).ravel()

    best = (math.inf, None)
    for _ in range(2):
        x0 = rng.normal(0, 0.6, 189)
        sol = least_squares(res, x0, method="lm", max_nfev=400, xtol=1e-12, ftol=1e-12, gtol=1e-12)
        r = float(np.linalg.norm(sol.fun))
        if r < best[0]:
            best = (r, sol.x)
        if r < 1e-12:
            break
    return {"seed": seed, "residual": best[0], "x": None if best[1] is None else best[1].tolist()}


def padded_ops_from_restriction(x: np.ndarray) -> list[np.ndarray]:
    """Embed 7x9 maps into 9x9 (rows 7,8 zero); absorb the 1/sqrt(3) of U_3 by scaling A1 by sqrt(3)."""
    a, b, c = x[:63].reshape(7, 9), x[63:126].reshape(7, 9), x[126:].reshape(7, 9)
    pad = lambda m: np.vstack([m, np.zeros((2, 9))]).astype(np.complex128)
    return [pad(a) * math.sqrt(3.0), pad(b), pad(c)]


def reduce_budget(ops: list[np.ndarray], iters: int = 400) -> list[np.ndarray]:
    """Shrink prod ||A_i||_op while keeping the (exactly verified) restriction: penalty L-BFGS then re-verified by the caller."""
    t = torch.tensor(matmul_tensor(3))
    tg = torch.tensor(np.diag([1.0] * 7 + [0.0, 0.0]).astype(np.complex128)[:, :, None] * 0)  # placeholder, replaced below
    target = np.zeros((9, 9, 9), dtype=np.complex128)
    for i in range(7):
        target[i, i, i] = 1.0
    tg = torch.tensor(target)
    ps = make_params(ops)
    lb = torch.optim.LBFGS(ps, lr=0.5, max_iter=iters, tolerance_grad=1e-14, tolerance_change=1e-16, history_size=40, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        lb.zero_grad()
        ms = [torch.complex(p[0], p[1]) for p in ps]
        resid = torch.sum(torch.abs(torch.einsum("ia,jb,kc,abc->ijk", ms[0], ms[1], ms[2], t) - tg) ** 2)
        prod = torch.prod(torch.stack([torch.linalg.matrix_norm(m, ord=2) for m in ms]))
        loss = torch.log(prod) + 1e4 * resid
        loss.backward()
        return loss

    for _ in range(3):
        lb.step(closure)
    with torch.no_grad():
        return [torch.complex(p[0], p[1]).numpy().copy() for p in ps]


def render(out_png: Path, series: dict[str, list[tuple[float, float]]]) -> str:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.5, 5), dpi=150)
        for k, pts in series.items():
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", label=k)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("budget B")
        ax.set_ylabel("g(B) = F(B)^2 - const")
        ax.set_title("BORDER-SPECTRA: M_2 g_2(B) vs 4/B^4")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_png)
        plt.close(fig)
        return "matplotlib"
    except Exception:
        h, w = 400, 600
        img = np.full((h, w, 3), 250, dtype=np.uint8)
        cols = [(31, 119, 180), (214, 39, 40), (44, 160, 44)]
        allp = [p for pts in series.values() for p in pts if p[1] > 0]
        if allp:
            lx = [math.log2(p[0]) for p in allp]
            ly = [math.log10(p[1]) for p in allp]
            for ci, pts in enumerate(series.values()):
                for (b, g) in pts:
                    if g <= 0:
                        continue
                    x = int(40 + (math.log2(b) - min(lx)) / max(max(lx) - min(lx), 1e-9) * (w - 80))
                    y = int(h - 40 - (math.log10(g) - min(ly)) / max(max(ly) - min(ly), 1e-9) * (h - 80))
                    img[max(0, y - 3) : y + 4, max(0, x - 3) : x + 4] = cols[ci % 3]
        write_rgb_png(out_png, img)
        return "pure_python_png_scatter"


def main() -> int:
    t0 = time.perf_counter()
    out_dir = REPO_ROOT / "results" / "sprint06" / "probe_b"
    out_dir.mkdir(parents=True, exist_ok=True)
    s05 = json.loads((REPO_ROOT / "results/sprint05/probe_b/sprint05_b_block_spectra.json").read_text(encoding="utf-8"))
    f2_s05 = {1.0: s05["raw"]["F2"][0], 2.0: s05["raw"]["F2"][1], 4.0: s05["raw"]["F2"][2], 8.0: s05["raw"]["F2"][3]}
    rng = np.random.default_rng(6061)
    pool = ProcessPoolExecutor(max_workers=min(12, os.cpu_count() or 4))

    # ---- Part 1: M_2 at B = 8, 12, 16
    prev: list[np.ndarray] | None = None
    prev_b = 0.0
    m2_rows = []
    u2, i4 = matmul_tensor(2), unit_tensor(4)
    for b in NEW_BUDGETS:
        inits = []
        if prev is not None:
            sc = (b / prev_b) ** (1.0 / 3.0)
            inits.append(("warm_start_rescaled", [(x * sc).tolist() for x in prev]))
        for r in range(7):
            mats = [(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))) / math.sqrt(8) for _ in range(3)]
            inits.append((f"random_gaussian_{r}", [m.tolist() for m in mats]))
        results = list(pool.map(opt_m2, [(lab, b, init) for lab, init in inits]))
        lab, e, ops = min(results, key=lambda r: r[1])
        ops_np = [np.array(x) for x in ops]
        e_chk, eff = verify(u2, i4, ops_np)
        if eff > b + 1e-7:
            raise RuntimeError(f"Budget violation M2 B={b}: {eff}")
        g = e_chk ** 2 - 1.0
        m2_rows.append({"budget": b, "error": e_chk, "g2": g, "B4_g2": b ** 4 * g, "best_init": lab, "effective_budget": eff,
                        "restart_errors": [round(r[1], 12) for r in results]})
        prev, prev_b = ops_np, b
        print(f"  [M2] B={b:g}: F2={e_chk:.9f} g2={g:.4e} B^4 g2={b ** 4 * g:.4f} ({lab})", flush=True)
    for b in (1.0, 2.0, 4.0):
        g = f2_s05[b] ** 2 - 1.0
        m2_rows.insert(0, {"budget": b, "error": f2_s05[b], "g2": g, "B4_g2": b ** 4 * g, "source": "sprint05"}) if False else None
    sprint05_rows = [{"budget": b, "error": f2_s05[b], "g2": f2_s05[b] ** 2 - 1.0, "B4_g2": b ** 4 * (f2_s05[b] ** 2 - 1.0), "source": "sprint05"} for b in (1.0, 2.0, 4.0, 8.0)]

    # ---- Part 2: supplementary exact-restriction search for I_7 <= M_3
    searches = list(pool.map(exact_restriction_search, [7001 + 13 * i for i in range(6)]))
    pool.shutdown()
    searches.sort(key=lambda s: s["residual"])
    best = searches[0]
    supp: dict[str, Any] = {"searches": [{"seed": s["seed"], "residual": s["residual"]} for s in searches]}
    u3, i9 = matmul_tensor(3), unit_tensor(9)
    if best["residual"] < 1e-10:
        ops = padded_ops_from_restriction(np.array(best["x"]))
        e0, b0 = verify(u3, i9, ops)
        reduced = reduce_budget(ops)
        e1, b1 = verify(u3, i9, reduced)
        chosen = (reduced, e1, b1) if abs(e1 - math.sqrt(2)) < 1e-6 else (ops, e0, b0)
        supp.update({
            "exact_restriction_found": True, "restriction_residual_7x9": best["residual"],
            "padded_error_to_I9": e0, "padded_budget": b0, "budget_reduced_error_to_I9": e1, "budget_reduced_budget": b1,
            "reported_error": chosen[1], "reported_budget": chosen[2], "sqrt2": math.sqrt(2),
            "provenance": "numerical least-squares search for I_7 <= M_3; NOT the literature border-subrank construction; directly re-verified in complex128",
        })
    else:
        supp.update({"exact_restriction_found": False, "best_residual": best["residual"]})

    # ---- Scoring
    ok16 = {r["budget"]: r["B4_g2"] for r in m2_rows if r["budget"] in (12.0, 16.0)}
    p01 = all(3.2 <= v <= 4.8 for v in ok16.values())
    p23_note = ("No literature border-subrank-7 construction was implemented/verified; random/numerical search results are reported "
                "only as supplementary evidence and are NOT scored here.")
    checks = {
        "R5-P01_M2_B4_g2_in_3p2_4p8_at_B12_B16": {"outcome": "CONFIRMED" if p01 else "FALSIFIED", "B4_g2": ok16},
        "R5-P02_M3_below_1p60_via_explicit_7slot": {"outcome": "NOT_TESTED", "note": p23_note},
        "R5-P03_M3_7slot_reaches_sqrt2_plus_0p05": {"outcome": "NOT_TESTED", "note": p23_note},
    }
    series = {"M2 g_2(B)": [(r["budget"], r["g2"]) for r in sprint05_rows[:3] + m2_rows],
              "4/B^4": [(b, 4.0 / b ** 4) for b in (1.0, 2.0, 4.0, 8.0, 12.0, 16.0)]}
    png = out_dir / "border_scaling_spectrum.png"
    renderer = render(png, series)
    elapsed = round(time.perf_counter() - t0, 2)
    payload = {
        "project": "Project SPECTRA", "round": "Round 5", "sprint": "Sprint 06", "probe": "Probe B (BORDER-SPECTRA)",
        "timestamp_utc": utc_now_iso(),
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(), "pytorch": torch.__version__},
        "m2_new_budgets": m2_rows, "m2_sprint05_budgets": sprint05_rows,
        "m3_supplementary_exact_restriction": supp,
        "prediction_checks": checks,
        "figure_path": png.relative_to(REPO_ROOT).as_posix(), "figure_renderer": renderer, "runtime_sec": elapsed,
    }
    out = save_json(payload, out_dir / "sprint06_b_border_spectra.json")
    upsert_anomaly_jsonl(REPO_ROOT / "anomalies" / "anomaly_registry.jsonl", [{
        "id": "ANOM-S06-B-BORDERSPECTRA-01", "level": "L2", "probe": "Probe B Sprint 06 (BORDER-SPECTRA)",
        "title": f"M_2 B^4 g_2 at B=8/12/16 = {[round(r['B4_g2'], 4) for r in m2_rows]}; M_3 exact I_7 restriction found = {supp.get('exact_restriction_found')}",
        "summary": json.dumps({k: v for k, v in supp.items() if k != 'searches'}),
    }])
    print(f"[SPECTRA-S06-BORDERSPECTRA] Saved -> {out} ({elapsed}s, renderer={renderer})")
    for k, v in checks.items():
        print(f"  {k}: {v['outcome']}")
    print("  M3 supplementary:", json.dumps({k: v for k, v in supp.items() if k != "searches"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
