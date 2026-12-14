"""Project SPECTRA — Sprint 13 CPU Experiment 1 (`RESPONSE-TWINS`):
Reverse-Direction Unidentifiability — Identical Coalition Family with Tunable Response Spectrum.

1) On 8 components (256 masks), weights w = [2,2,2,2,1,1,1,1], baseline score s_0(m) = sum w_i m_i - 1.5,
   and positive parity modulation g_lambda(m) = 1 + lambda * prod_i (2*m_i - 1), evaluates
   s_lambda(m) = g_lambda(m) * s_0(m) across lambda in [0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99]
   using exact rational arithmetic (`fractions.Fraction`) and float64 verification.
2) Verifies exact coalition invariance (k_min=1, N_min=10, R_1=0.5, R_2=1.0, D_hole=0.0),
   exact Walsh P_{>=2}(lambda) == 25.25*lambda^2 / (5 + 25.25*lambda^2),
   and empty-set-anchored 1st-, 2nd-, and 8th-order Mobius reconstructions.

Strictly obeys `AST assert == 0`.
"""

from __future__ import annotations

from fractions import Fraction
import math
from pathlib import Path
import platform
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.spectra_audit import save_json, utc_now_iso

LAMBDAS = [
    Fraction(0, 1),
    Fraction(1, 10),
    Fraction(1, 4),
    Fraction(1, 2),
    Fraction(3, 4),
    Fraction(9, 10),
    Fraction(99, 100),
]
WEIGHTS = [2, 2, 2, 2, 1, 1, 1, 1]
POPCOUNT_8 = [bin(i).count("1") for i in range(256)]
COMB_8 = [math.comb(8, k) for k in range(9)]


def fwht_exact_fraction(vals: list[Fraction]) -> list[Fraction]:
    """Unnormalized exact integer/rational Walsh-Hadamard transform on 256 states."""
    arr = list(vals)
    h = 1
    while h < 256:
        for i in range(0, 256, h * 2):
            for j in range(i, i + h):
                a = arr[j]
                b = arr[j + h]
                arr[j] = a + b
                arr[j + h] = a - b
        h *= 2
    return arr


def mobius_transform_exact(vals: list[Fraction]) -> list[Fraction]:
    r"""Fast Mobius transform on 8-bit Boolean lattice: mu(T) = sum_{U <= T} (-1)^{|T\U|} f(U)."""
    mu = list(vals)
    for bit in range(8):
        step = 1 << bit
        for m in range(256):
            if m & step:
                mu[m] = mu[m] - mu[m ^ step]
    return mu


def mobius_reconstruct_exact(mu: list[Fraction], max_order: int) -> list[Fraction]:
    """Fast Zeta transform of truncated Mobius coefficients (|T| <= max_order)."""
    rec = [mu[m] if POPCOUNT_8[m] <= max_order else Fraction(0, 1) for m in range(256)]
    for bit in range(8):
        step = 1 << bit
        for m in range(256):
            if m & step:
                rec[m] = rec[m] + rec[m ^ step]
    return rec


def coalition_stats_from_bool(suff: list[bool]) -> dict[str, Any]:
    min_masks: list[int] = []
    for s in range(256):
        if not suff[s]:
            continue
        is_min = True
        if s > 0:
            t = (s - 1) & s
            while True:
                if suff[t]:
                    is_min = False
                    break
                if t == 0:
                    break
                t = (t - 1) & s
        if is_min:
            min_masks.append(s)

    up_m = [any((s & m) == m for m in min_masks) for s in range(256)]
    hole_count = sum(1 for s in range(256) if up_m[s] and not suff[s])
    up_count = sum(1 for u in up_m if u)
    d_hole = float(hole_count / up_count) if up_count > 0 else 0.0
    r_k = [
        sum(1 for s in range(256) if POPCOUNT_8[s] == k and suff[s]) / COMB_8[k]
        for k in range(9)
    ]
    return {
        "k_min": min((POPCOUNT_8[m] for m in min_masks), default=None),
        "N_min": len(min_masks),
        "R_1": r_k[1],
        "R_2": r_k[2],
        "D_hole": d_hole,
        "F_size": sum(1 for x in suff if x),
    }


def jaccard_and_acc(pred: list[bool], truth: list[bool], mask_filter: list[int]) -> tuple[float, float]:
    inter = sum(1 for m in mask_filter if pred[m] and truth[m])
    union = sum(1 for m in mask_filter if pred[m] or truth[m])
    agree = sum(1 for m in mask_filter if pred[m] == truth[m])
    jacc = float(inter / union) if union > 0 else 1.0
    acc = float(agree / len(mask_filter)) if mask_filter else 1.0
    return jacc, acc


def main() -> None:
    s0 = [
        Fraction(sum(WEIGHTS[i] for i in range(8) if (m >> i) & 1), 1) - Fraction(3, 2)
        for m in range(256)
    ]
    parity = [1 if (POPCOUNT_8[m] % 2 == 0) else -1 for m in range(256)]
    # Note: prod_i (2*m_i - 1) = (-1)^{8 - popcount(m)} = (-1)^{popcount(m)} = parity[m]

    ref_suff = [v > 0 for v in s0]
    all_masks = list(range(256))
    masks_ge2 = [m for m in range(256) if POPCOUNT_8[m] >= 2]
    masks_ge3 = [m for m in range(256) if POPCOUNT_8[m] >= 3]

    rows: list[dict[str, Any]] = []
    for lam in LAMBDAS:
        s_lam = [(Fraction(1, 1) + lam * parity[m]) * s0[m] for m in range(256)]
        suff = [v > 0 for v in s_lam]
        cstats = coalition_stats_from_bool(suff)
        exact_family_match = (suff == ref_suff)

        # Exact Walsh spectrum
        w_hat = fwht_exact_fraction(s_lam)
        e_by_q = [Fraction(0, 1) for _ in range(9)]
        for idx in range(256):
            # Normalized energy = (w_hat[idx] / 256)^2
            e_by_q[POPCOUNT_8[idx]] += (w_hat[idx] * w_hat[idx]) / Fraction(256 * 256, 1)

        nonconst = sum(e_by_q[1:], Fraction(0, 1))
        p_ge2_exact = sum(e_by_q[2:], Fraction(0, 1)) / nonconst
        lam2 = lam * lam
        p_ge2_analytic = (Fraction(101, 4) * lam2) / (Fraction(5, 1) + Fraction(101, 4) * lam2)
        analytic_diff = float(abs(p_ge2_exact - p_ge2_analytic))

        # Exact Mobius transform & reconstructions
        mu = mobius_transform_exact(s_lam)
        rec1 = mobius_reconstruct_exact(mu, 1)
        rec2 = mobius_reconstruct_exact(mu, 2)
        rec8 = mobius_reconstruct_exact(mu, 8)

        s_np = np.array([float(v) for v in s_lam], dtype=np.float64)
        r1_np = np.array([float(v) for v in rec1], dtype=np.float64)
        r2_np = np.array([float(v) for v in rec2], dtype=np.float64)
        r8_max_err = max(float(abs(rec8[m] - s_lam[m])) for m in range(256))

        norm_s = float(np.linalg.norm(s_np))
        err1 = float(np.linalg.norm(r1_np - s_np) / norm_s)
        err2 = float(np.linalg.norm(r2_np - s_np) / norm_s)

        suff1 = [v > 0 for v in rec1]
        suff2 = [v > 0 for v in rec2]
        j1_all, acc1_all = jaccard_and_acc(suff1, suff, all_masks)
        j2_all, acc2_all = jaccard_and_acc(suff2, suff, all_masks)
        j1_ge2, _ = jaccard_and_acc(suff1, suff, masks_ge2)
        j1_ge3, _ = jaccard_and_acc(suff1, suff, masks_ge3)
        j2_ge3, _ = jaccard_and_acc(suff2, suff, masks_ge3)

        rows.append({
            "lambda": float(lam),
            "exact_family_match": exact_family_match,
            **cstats,
            "P_ge2": float(p_ge2_exact),
            "P_ge2_analytic": float(p_ge2_analytic),
            "P_ge2_analytic_abs_diff": analytic_diff,
            "walsh_energy_by_q": [float(e) for e in e_by_q],
            "mobius8_max_abs_err": r8_max_err,
            "rel_err_mobius1": err1,
            "rel_err_mobius2": err2,
            "jaccard1_all": j1_all,
            "acc1_all": acc1_all,
            "jaccard2_all": j2_all,
            "acc2_all": acc2_all,
            "jaccard1_ge2": j1_ge2,
            "jaccard1_ge3": j1_ge3,
            "jaccard2_ge3": j2_ge3,
        })

    # Score R12-P01, R12-P02
    p01_pass = bool(all(
        row["exact_family_match"]
        and row["k_min"] == 1
        and row["N_min"] == 10
        and abs(row["R_1"] - 0.5) < 1e-12
        and abs(row["R_2"] - 1.0) < 1e-12
        and abs(row["D_hole"] - 0.0) < 1e-12
        for row in rows
    ))
    row_00 = next(r for r in rows if r["lambda"] == 0.0)
    row_90 = next(r for r in rows if abs(r["lambda"] - 0.90) < 1e-9)
    max_m8 = max(r["mobius8_max_abs_err"] for r in rows)
    p02_pass = bool(
        row_90["P_ge2"] >= 0.80
        and row_00["P_ge2"] == 0.0
        and max_m8 <= 1e-12
        and max(r["P_ge2_analytic_abs_diff"] for r in rows) <= 1e-12
    )

    out_dir = REPO_ROOT / "results" / "sprint13" / "probe_d"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "sprint13_d_response_twins.json"
    png_path = out_dir / "identical_coalitions_response_geometry.png"

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 12",
        "sprint": "Sprint 13",
        "probe": "Probe D (RESPONSE-TWINS)",
        "timestamp_utc": utc_now_iso(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "rows": rows,
        "predictions": {
            "R12-P01": {"category": "calibration", "pass": p01_pass},
            "R12-P02": {
                "category": "calibration",
                "pass": p02_pass,
                "P_ge2_at_090": row_90["P_ge2"],
                "P_ge2_at_000": row_00["P_ge2"],
                "max_mobius8_err": max_m8,
            },
        },
    }
    save_json(payload, json_path)

    # Plot identical_coalitions_response_geometry.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.5), dpi=150)
    lams = [r["lambda"] for r in rows]

    ax1.plot(lams, [r["P_ge2"] for r in rows], marker="o", linewidth=2.0, label=r"$P_{\geq 2}(\lambda)$ (exact)")
    ax1.plot(lams, [r["rel_err_mobius1"] for r in rows], marker="s", linestyle="--", linewidth=1.8, label="1st-order Mobius rel err")
    ax1.plot(lams, [r["rel_err_mobius2"] for r in rows], marker="^", linestyle=":", linewidth=1.8, label="2nd-order Mobius rel err")
    ax1.set_xlabel(r"Modulation Parameter $\lambda$")
    ax1.set_ylabel("Spectral Nonlinearity / Reconstruction Error")
    ax1.set_title("Identical Coalitions (k_min=1, N_min=10) with Varying Spectrum")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.plot(lams, [r["acc1_all"] for r in rows], marker="s", linewidth=2.0, label="1st-order coalition agreement")
    ax2.plot(lams, [r["acc2_all"] for r in rows], marker="^", linestyle="--", linewidth=2.0, label="2nd-order coalition agreement")
    ax2.plot(lams, [r["jaccard1_ge2"] for r in rows], marker="o", linestyle=":", linewidth=1.8, label="1st-order Jaccard (|S|>=2)")
    ax2.set_xlabel(r"Modulation Parameter $\lambda$")
    ax2.set_ylabel("Coalition Recovery Rate / Jaccard")
    ax2.set_ylim(-0.05, 1.05)
    ax2.set_title("Coalition Recovery under 1st/2nd-Order Mobius Reconstruction")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved: {json_path}")
    print(f"Saved: {png_path}")
    print(f"R12-P01={p01_pass}, R12-P02={p02_pass} (P_ge2@0.90={row_90['P_ge2']:.6f}, max_m8={max_m8:.3e})")


if __name__ == "__main__":
    main()
