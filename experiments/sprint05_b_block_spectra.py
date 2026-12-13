"""Project SPECTRA — Sprint 05 CPU Experiment 1 (`BLOCK-SPECTRA`): Matrix-Multiplication Blocks vs Diagonal Targets.

Directly tests the Sprint 04 hypothesis that the non-abelian S3 / D4 saturation (sqrt(n) E_B -> 1) is carried by the
M_2(C) block. Over complex128:
    U_d = (1/sqrt(d)) * M_d      (M_d(ij, jk, ki) = 1; d=2 -> 4x4x4, d=3 -> 9x9x9; ||U_d||_F = d = ||I_{d^2}||_F)
    U_2 (+) U_2                  (8x8x8 block-diagonal; target I_8)
    F(B) = min_{prod ||A_i||_op <= B} || (A_1 (x) A_2 (x) A_3) U - I ||_F,   B in {1, 2, 4, 8}.

Budget enforced exactly by the balanced projection A_i = M_i / max(1, ||M_i||_op / B^(1/3)).
Each budget: >= 4 random/identity restarts + warm start from the previous budget's best feasible solution.

Defense:
  - Copy control: best M_2 operators duplicated block-diagonally -> F_copy(B) = sqrt(2) F_2(B) exactly (evaluated).
  - Mixed (unrestricted local maps on 8 dims) always includes a warm start from the copy solution, and the reported
    mixed value is min(mixed search, copy) so it is never worse than the copy control.
  - Sprint 04 sqrt(6) E_B(S3), sqrt(8) E_B(D4) loaded for comparison; prod ||A_i||_op <= B + 1e-7 verified.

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
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.spectra_audit import save_json, upsert_anomaly_jsonl, utc_now_iso
from experiments.sprint02_c_geo_morph import write_rgb_png

BUDGETS = [1.0, 2.0, 4.0, 8.0]
RANDOM_RESTARTS = 4
STEPS = 3000


def matmul_tensor(d: int) -> np.ndarray:
    t = np.zeros((d * d, d * d, d * d), dtype=np.complex128)
    for i in range(d):
        for j in range(d):
            for k in range(d):
                t[i * d + j, j * d + k, k * d + i] = 1.0 / math.sqrt(d)
    return t


def direct_sum(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    n1, n2 = a.shape[0], b.shape[0]
    t = np.zeros((n1 + n2,) * 3, dtype=np.complex128)
    t[:n1, :n1, :n1] = a
    t[n1:, n1:, n1:] = b
    return t


def unit_tensor(n: int) -> np.ndarray:
    t = np.zeros((n, n, n), dtype=np.complex128)
    for i in range(n):
        t[i, i, i] = 1.0
    return t


def apply3(t: np.ndarray, a: list[np.ndarray]) -> np.ndarray:
    return np.einsum("ia,jb,kc,abc->ijk", a[0], a[1], a[2], t)


def err_and_budget(t: np.ndarray, target: np.ndarray, a: list[np.ndarray]) -> tuple[float, float]:
    return float(np.linalg.norm(apply3(t, a) - target)), float(np.prod([np.linalg.norm(x, 2) for x in a]))


def optimize_once(t_np: np.ndarray, target_np: np.ndarray, budget: float, init: list[np.ndarray]) -> tuple[float, list[np.ndarray]]:
    t = torch.tensor(t_np)
    tg = torch.tensor(target_np)
    cap = budget ** (1.0 / 3.0)

    def project(m: torch.Tensor) -> torch.Tensor:
        return m / torch.clamp(torch.linalg.matrix_norm(m, ord=2) / cap, min=1.0)

    ms = [torch.nn.Parameter(torch.tensor(x.copy())) for x in init]
    opt = torch.optim.Adam(ms, lr=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=1e-4)
    for _ in range(STEPS):
        opt.zero_grad()
        a = [project(m) for m in ms]
        loss = torch.sum(torch.abs(torch.einsum("ia,jb,kc,abc->ijk", a[0], a[1], a[2], t) - tg) ** 2)
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        a = [project(m).numpy().copy() for m in ms]
    e, _ = err_and_budget(t_np, target_np, a)
    return e, a


def random_inits(n: int, rng: np.random.Generator, k: int) -> list[tuple[str, list[np.ndarray]]]:
    out: list[tuple[str, list[np.ndarray]]] = [("identity", [np.eye(n, dtype=np.complex128)] * 3)]
    for r in range(k - 1):
        if r % 2 == 0:
            out.append((f"random_unitary_{r}", [np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))[0] for _ in range(3)]))
        else:
            out.append((f"random_gaussian_{r}", [(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / math.sqrt(2 * n) for _ in range(3)]))
    return out


def opt_task(args: tuple[Any, ...]) -> tuple[str, float, list[np.ndarray]]:
    """Worker: one optimization (process-level parallelism over restarts within a budget)."""
    torch.set_num_threads(1)
    label, t_np, target, b, init, steps = args
    global STEPS
    STEPS = steps
    e, a = optimize_once(t_np, target, b, init)
    return label, e, a


def budget_sweep(job: dict[str, Any], pool: ProcessPoolExecutor) -> dict[str, Any]:
    """Sweep budgets sequentially (warm start from previous best); restarts within a budget run in parallel."""
    name = job["name"]
    t_np = np.array(job["tensor"])
    target = np.array(job["target"])
    n = t_np.shape[0]
    steps = int(job.get("steps", STEPS))
    rng = np.random.default_rng(job["seed"])
    rows = []
    prev: list[np.ndarray] | None = None
    for b in BUDGETS:
        t_b = time.perf_counter()
        inits = random_inits(n, rng, int(job.get("random_restarts", RANDOM_RESTARTS)))
        if prev is not None:
            inits.append(("warm_start_prev_budget", prev))
        for extra in job.get("extra_inits", {}).get(f"{b:g}", []):
            inits.append(("copy_warm_start", [np.array(x) for x in extra]))
        results = list(pool.map(opt_task, [(lab, t_np, target, b, init, steps) for lab, init in inits]))
        best = (math.inf, None, "")
        restarts = []
        for label, e, a in results:
            _, eff = err_and_budget(t_np, target, a)
            restarts.append({"init": label, "error": round(e, 10), "effective_budget": round(eff, 10)})
            if e < best[0]:
                best = (e, a, label)
        prev = best[1]
        e, eff = err_and_budget(t_np, target, best[1])
        rows.append({"budget": b, "best_error": e, "best_init": best[2], "effective_budget": eff, "restarts": restarts,
                     "steps": steps, "best_ops": [x.tolist() for x in best[1]]})
        print(f"  [{name}] B={b:g}: best={e:.6f} ({best[2]}) {time.perf_counter() - t_b:.1f}s", flush=True)
    return {"name": name, "rows": rows}


def to_json_complex(x: Any) -> Any:
    return [[complex(v) for v in row] for row in x]


def render(out_png: Path, curves: dict[str, list[float]]) -> str:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
        for k, v in curves.items():
            ax.plot(BUDGETS, v, "-o", label=k)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Operator budget B")
        ax.set_ylabel("Normalized error")
        ax.set_title("BLOCK-SPECTRA: block scaling frontier")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_png)
        plt.close(fig)
        return "matplotlib"
    except Exception:
        h, w = 420, 640
        img = np.full((h, w, 3), 250, dtype=np.uint8)
        cols = [(31, 119, 180), (214, 39, 40), (44, 160, 44), (148, 103, 189), (255, 127, 14), (23, 190, 207)]
        allv = [x for v in curves.values() for x in v]
        lo, hi = min(allv) - 0.05, max(allv) + 0.05
        for ci, v in enumerate(curves.values()):
            pts = [(int(60 + i * (w - 120) / 3), int(h - 40 - (y - lo) / (hi - lo) * (h - 80))) for i, y in enumerate(v)]
            for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
                for s in range(101):
                    x, y = int(x0 + (x1 - x0) * s / 100), int(y0 + (y1 - y0) * s / 100)
                    img[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2] = cols[ci % 6]
            for x, y in pts:
                img[max(0, y - 4) : y + 5, max(0, x - 4) : x + 5] = cols[ci % 6]
        write_rgb_png(out_png, img)
        return "pure_python_png_lines"


def main() -> int:
    t0 = time.perf_counter()
    out_dir = REPO_ROOT / "results" / "sprint05" / "probe_b"
    out_dir.mkdir(parents=True, exist_ok=True)
    u2, u3 = matmul_tensor(2), matmul_tensor(3)
    u22 = direct_sum(u2, u2)
    calib = {
        "U2_frobenius": round(float(np.linalg.norm(u2)), 12), "I4_frobenius": 2.0,
        "U3_frobenius": round(float(np.linalg.norm(u3)), 12), "I9_frobenius": 3.0,
        "U2pU2_frobenius": round(float(np.linalg.norm(u22)), 12), "I8_frobenius": round(math.sqrt(8), 12),
    }

    jobs = [
        {"name": "M2", "tensor": u2, "target": unit_tensor(4), "seed": 5051},
        {"name": "M3", "tensor": u3, "target": unit_tensor(9), "seed": 5052, "steps": 2000},
    ]
    pool = ProcessPoolExecutor(max_workers=min(12, os.cpu_count() or 2))
    stage1 = {j["name"]: budget_sweep(j, pool) for j in jobs}

    # Copy control from best M2 operators
    copy_rows = []
    extra: dict[str, list[list[np.ndarray]]] = {}
    for row in stage1["M2"]["rows"]:
        a = [np.array(x, dtype=np.complex128) for x in row["best_ops"]]
        blk = [np.block([[x, np.zeros_like(x)], [np.zeros_like(x), x]]) for x in a]
        e, eff = err_and_budget(u22, unit_tensor(8), blk)
        copy_rows.append({"budget": row["budget"], "error": e, "effective_budget": eff,
                          "sqrt2_times_F2": math.sqrt(2) * row["best_error"]})
        extra[f"{row['budget']:g}"] = [blk]

    mixed = budget_sweep({"name": "M2pM2_mixed", "tensor": u22, "target": unit_tensor(8), "seed": 5053, "extra_inits": extra}, pool)
    pool.shutdown()

    for res in list(stage1.values()) + [mixed]:
        for row in res["rows"]:
            if row["effective_budget"] > row["budget"] + 1e-7:
                raise RuntimeError(f"Budget violation {res['name']} {row}")
            row.pop("best_ops", None)
    for row in copy_rows:
        if row["effective_budget"] > row["budget"] + 1e-7:
            raise RuntimeError(f"Budget violation copy {row}")

    f2 = [r["best_error"] for r in stage1["M2"]["rows"]]
    f3 = [r["best_error"] for r in stage1["M3"]["rows"]]
    fcopy = [r["error"] for r in copy_rows]
    fmix_raw = [r["best_error"] for r in mixed["rows"]]
    fmix = [min(a, b) for a, b in zip(fmix_raw, fcopy)]
    s04 = json.loads((REPO_ROOT / "results/sprint04/probe_b/sprint04_b_algebra_twins.json").read_text(encoding="utf-8"))
    s3 = [math.sqrt(6) * float(s04["error_table"]["S3"][f"{b:g}"]) for b in BUDGETS]
    d4 = [math.sqrt(8) * float(s04["error_table"]["D4"][f"{b:g}"]) for b in BUDGETS]

    p01_diffs = [max(abs(a - b), abs(a - c)) for a, b, c in zip(f2, s3, d4)]
    p01 = all(x <= 0.03 for x in p01_diffs)
    mix_rel = [1.0 - (m / math.sqrt(2)) / max(f, 1e-30) for m, f in zip(fmix, f2)]
    p02 = any(x >= 0.05 for x in mix_rel)
    p03_ratio = f3[-1] / max(f2[-1], 1e-30)
    p03 = p03_ratio >= 1.5

    curves = {"S3 sqrt(6)E_B": s3, "D4 sqrt(8)E_B": d4, "M2 F_2": f2, "M2+M2 copy /sqrt2": [x / math.sqrt(2) for x in fcopy],
              "M2+M2 mixed /sqrt2": [x / math.sqrt(2) for x in fmix], "M3 F_3": f3}
    png = out_dir / "block_scaling_frontier.png"
    renderer = render(png, curves)
    elapsed = round(time.perf_counter() - t0, 2)
    payload = {
        "project": "Project SPECTRA", "round": "Round 4", "sprint": "Sprint 05", "probe": "Probe B (BLOCK-SPECTRA)",
        "timestamp_utc": utc_now_iso(),
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(), "pytorch": torch.__version__},
        "protocol": {"budgets": BUDGETS, "random_restarts_per_budget": RANDOM_RESTARTS, "adam_steps": STEPS, "adam_steps_M3": 2000, "warm_start": True,
                     "dtype": "complex128", "budget_projection": "A_i = M_i / max(1, ||M_i||_op / B^(1/3))"},
        "calibration_norms": calib,
        "curves_normalized": {k: [round(x, 6) for x in v] for k, v in curves.items()},
        "raw": {"F2": f2, "F3": f3, "F2p2_copy": fcopy, "F2p2_mixed_search": fmix_raw, "F2p2_mixed_reported": fmix},
        "copy_control": copy_rows,
        "prediction_checks": {
            "R4-P01_M2_matches_S3_D4_within_0p03": {"outcome": "CONFIRMED" if p01 else "FALSIFIED", "max_abs_diff_per_budget": [round(x, 5) for x in p01_diffs]},
            "R4-P02_mixed_beats_M2_by_5pct": {"outcome": "CONFIRMED" if p02 else "FALSIFIED", "relative_improvement_per_budget": [round(x, 5) for x in mix_rel]},
            "R4-P03_M3_over_M2_at_B8_ge_1p5": {"outcome": "CONFIRMED" if p03 else "FALSIFIED", "ratio": round(p03_ratio, 5)},
        },
        "runs": {"M2": stage1["M2"]["rows"], "M3": stage1["M3"]["rows"], "M2pM2_mixed": mixed["rows"]},
        "figure_path": png.relative_to(REPO_ROOT).as_posix(), "figure_renderer": renderer, "runtime_sec": elapsed,
    }
    out = save_json(payload, out_dir / "sprint05_b_block_spectra.json")
    pc = payload["prediction_checks"]
    upsert_anomaly_jsonl(REPO_ROOT / "anomalies" / "anomaly_registry.jsonl", [{
        "id": "ANOM-S05-B-BLOCKSPECTRA-01", "level": "L2", "probe": "Probe B Sprint 05 (BLOCK-SPECTRA)",
        "title": f"M_2 block curve vs S3/D4 (P01={pc['R4-P01_M2_matches_S3_D4_within_0p03']['outcome']}), mixed M2+M2 (P02={pc['R4-P02_mixed_beats_M2_by_5pct']['outcome']}), M3/M2 at B=8 = {p03_ratio:.3f}",
        "summary": f"Normalized curves: {payload['curves_normalized']}.",
    }])
    print(f"[SPECTRA-S05-BLOCKSPECTRA] Saved -> {out} ({elapsed}s, renderer={renderer})")
    for k, v in curves.items():
        print(f"  {k:22s}: " + "  ".join(f"{x:.5f}" for x in v))
    for k, v in pc.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
