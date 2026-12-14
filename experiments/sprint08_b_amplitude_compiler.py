"""Project SPECTRA — Sprint 08 CPU Experiment 1 (`AMPLITUDE-COMPILER`):
Amplitude-Relaxed M_2 Construction & Finite-Budget (-48 / B^8) Correction.

1) For budgets B in [2, 4, 8, 12, 16, 32], solve r + 4*r^5 / B^4 = 1 (r in (0, 1]) via scipy.optimize.brentq,
   with t = 2*r^2 / B^2.
2) Multiply Sprint 07 explicit M_2 operators (A_1, A_2, A_3) by r^(1/3) in complex128, apply to U_2 = (1/sqrt(2)) M_2,
   and verify measured prod ||A_i||_op <= B + 1e-10 and measured Frobenius error^2 == 1 + 3*(1-r)^2 + 4*r^6/B^4.
3) Compare against Sprint 05 / Sprint 06 numerical search values across B in {2, 4, 8, 12, 16}.
4) Multiprecision (mpmath, 60 digits) evaluation of B^8 * [F_relaxed^2 - 1 - 4/B^4] -> -48.

Strictly obeys `AST assert == 0`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import platform
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np
from scipy.optimize import brentq

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.spectra_audit import save_json, utc_now_iso
from experiments.sprint05_b_block_spectra import matmul_tensor, unit_tensor
from experiments.sprint07_b_degeneration_compiler import build_ops_from_weights, w_quad

BUDGETS = [2.0, 4.0, 8.0, 12.0, 16.0, 32.0]


def solve_r_brentq(b: float) -> float:
    return float(brentq(lambda r: r + 4.0 * (r ** 5) / (b ** 4) - 1.0, 1e-12, 1.0, xtol=1e-15, rtol=1e-15))


def solve_r_mp(b: float, dps: int = 60) -> mp.mpf:
    mp.mp.dps = dps
    b_mp = mp.mpf(b)
    return mp.findroot(lambda r: r + 4 * (r ** 5) / (b_mp ** 4) - 1, mp.mpf("0.99"))


def load_existing_search_errors() -> dict[float, dict[str, Any]]:
    out: dict[float, dict[str, Any]] = {}
    s6_path = REPO_ROOT / "results" / "sprint06" / "probe_b" / "sprint06_b_border_spectra.json"
    if s6_path.exists():
        s6 = json.loads(s6_path.read_text(encoding="utf-8"))
        for row in s6.get("m2_sprint05_budgets", []):
            b = float(row["budget"])
            if b >= 2.0:
                out[b] = {"error": float(row["error"]), "source": "sprint05"}
        for row in s6.get("m2_new_budgets", []):
            b = float(row["budget"])
            prev = out.get(b)
            err = float(row["error"])
            if prev is None or err < prev["error"]:
                out[b] = {"error": err, "source": "sprint06"}
    return out


def main() -> None:
    u_2 = matmul_tensor(2)
    tgt = unit_tensor(4)
    sel = [(i, j, 1 - i - j) for i in range(2) for j in range(2) if 0 <= 1 - i - j < 2]
    w = np.array([[w_quad(i, j, 1) for j in range(2)] for i in range(2)], dtype=np.float64)

    existing = load_existing_search_errors()
    rows: list[dict[str, Any]] = []

    mp.mp.dps = 60
    for b in BUDGETS:
        r = solve_r_brentq(b)
        t_val = 2.0 * (r ** 2) / (b ** 2)
        ops_base = build_ops_from_weights(2, w, w, w, sel, t_val)
        scale = r ** (1.0 / 3.0)
        ops = [scale * m for m in ops_base]

        out = np.einsum("ia,jb,kc,abc->ijk", ops[0], ops[1], ops[2], u_2)
        f_err = float(np.linalg.norm(out - tgt))
        f_err_sq = f_err * f_err
        b_meas = float(np.prod([np.linalg.norm(m, 2) for m in ops]))
        formula_sq = 1.0 + 3.0 * ((1.0 - r) ** 2) + 4.0 * (r ** 6) / (b ** 4)
        formula_err = math.sqrt(formula_sq)
        abs_diff_sq = abs(f_err_sq - formula_sq)

        # Multiprecision evaluation of B^8 * [F_relaxed^2 - 1 - 4/B^4]
        r_mp = solve_r_mp(b, dps=60)
        b_mp = mp.mpf(b)
        f_sq_mp = mp.mpf(1) + 3 * ((1 - r_mp) ** 2) + 4 * (r_mp ** 6) / (b_mp ** 4)
        corr_mp = (b_mp ** 8) * (f_sq_mp - 1 - mp.mpf(4) / (b_mp ** 4))
        corr_float = float(corr_mp)

        search_info = existing.get(b)
        search_err = search_info["error"] if search_info else None
        search_source = search_info["source"] if search_info else None
        search_corr = None
        if search_err is not None:
            search_corr = (b ** 8) * ((search_err ** 2) - 1.0 - 4.0 / (b ** 4))

        rows.append({
            "budget": b,
            "r": r,
            "t": t_val,
            "budget_measured": b_meas,
            "budget_ok": bool(b_meas <= b + 1e-10),
            "measured_error": f_err,
            "measured_error_sq": f_err_sq,
            "formula_error": formula_err,
            "formula_error_sq": formula_sq,
            "abs_diff_sq": abs_diff_sq,
            "mp_b8_correction": corr_float,
            "mp_b8_correction_str": mp.nstr(corr_mp, 16),
            "search_error": search_err,
            "search_source": search_source,
            "search_diff": (f_err - search_err) if search_err is not None else None,
            "search_b8_correction": search_corr,
        })

    # Score R7-P01..P03
    rows_2_16 = [row for row in rows if row["budget"] in (2.0, 4.0, 8.0, 12.0, 16.0)]
    p01_max_diff = max(row["abs_diff_sq"] for row in rows_2_16)
    p01_pass = bool(p01_max_diff <= 1e-10 and all(row["budget_ok"] for row in rows_2_16))

    p02_diffs = [row["search_diff"] for row in rows_2_16 if row["search_diff"] is not None]
    p02_pass = bool(len(p02_diffs) == 5 and all(d <= 1e-8 for d in p02_diffs))

    rows_16_32 = [row for row in rows if row["budget"] in (16.0, 32.0)]
    p03_rel_errs = [abs(row["mp_b8_correction"] - (-48.0)) / 48.0 for row in rows_16_32]
    p03_pass = bool(all(e <= 0.01 for e in p03_rel_errs))

    out_dir = REPO_ROOT / "results" / "sprint08" / "probe_b"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "sprint08_b_amplitude_compiler.json"
    png_path = out_dir / "finite_budget_correction_frontier.png"

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 7",
        "sprint": "Sprint 08",
        "probe": "Probe B (AMPLITUDE-COMPILER)",
        "timestamp_utc": utc_now_iso(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "mpmath": mp.__version__,
            "mp_dps": 60,
        },
        "results": rows,
        "predictions": {
            "R7-P01": {
                "category": "constructive_verification",
                "pass": p01_pass,
                "max_abs_diff_sq": p01_max_diff,
            },
            "R7-P02": {
                "category": "constructive_verification",
                "pass": p02_pass,
                "max_search_diff": max(p02_diffs) if p02_diffs else None,
            },
            "R7-P03": {
                "category": "constructive_verification",
                "pass": p03_pass,
                "max_rel_err_from_minus48": max(p03_rel_errs),
            },
        },
    }
    save_json(payload, json_path)

    # Plot finite_budget_correction_frontier.png
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    bs = [row["budget"] for row in rows]
    corrs = [row["mp_b8_correction"] for row in rows]
    ax.plot(bs, corrs, marker="o", linewidth=2.0, label=r"Amplitude-relaxed $B^8[F_{\mathrm{relaxed}}^2 - 1 - 4/B^4]$")

    s_bs = [row["budget"] for row in rows if row["search_b8_correction"] is not None]
    s_corrs = [row["search_b8_correction"] for row in rows if row["search_b8_correction"] is not None]
    if s_bs:
        ax.scatter(s_bs, s_corrs, marker="s", s=55, zorder=5, label="Sprint 05/06 numerical search")

    ax.axhline(-48.0, color="crimson", linestyle="--", linewidth=1.5, label="Asymptotic limit (-48)")
    ax.set_xlabel("Budget B")
    ax.set_ylabel(r"$B^8 [F^2 - 1 - 4/B^4]$")
    ax.set_title("Probe B: Finite-Budget Correction Frontier (M_2)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved: {json_path}")
    print(f"Saved: {png_path}")
    print(f"R7-P01: {p01_pass} (max_abs_diff_sq={p01_max_diff:.3e})")
    print(f"R7-P02: {p02_pass} (max_search_diff={max(p02_diffs):.3e})")
    print(f"R7-P03: {p03_pass} (max_rel_err={max(p03_rel_errs):.5f})")


if __name__ == "__main__":
    main()
