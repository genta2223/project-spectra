"""Project SPECTRA — Sprint 12 CPU Experiment 1 (`DECODER-COMPILER`):
Exact Expressivity Boundary of Additive Scalar vs Joint 4-Class Decoding on (a_0, b_0, b_1).

1) Enumerates all 256 binary functions f(a_0, b_0, b_1) on 8 effective states.
2) Additive scalar decoding l(a_0, b) = g(a_0) + h(b):
   - Verifies exact equivalence between set-inclusion criterion (A_0 <= A_1 or A_1 <= A_0)
     and LP feasibility (`scipy.optimize.linprog`) across all 256 functions (146/256).
   - Computes exact maximum achievable accuracy 1 - d_min/8 for every function via minimum
     Hamming distance to the 146 realizable functions; confirms Task R max acc == 7/8 = 0.875.
3) Joint 4-class decoding z_{ij}(a_0, b) = M*1[i==a_0] + 1[j==f(i, b)] (M=10):
   - Directly verifies 100% accuracy and zero cross-token Walsh mixing (< 1e-12) for all 256/256 functions.

Strictly obeys `AST assert == 0`.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import platform
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linprog

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.spectra_audit import save_json, utc_now_iso


def fwht_3bit(arr: np.ndarray) -> np.ndarray:
    """Normalized 3-bit Walsh-Hadamard transform along axis 0 (length 8)."""
    out = arr.astype(np.float64, copy=True)
    h = 1
    while h < 8:
        out = out.reshape(-1, 2, h, *out.shape[1:])
        a = out[:, 0].copy()
        b = out[:, 1].copy()
        out[:, 0] = a + b
        out[:, 1] = a - b
        out = out.reshape(8, *arr.shape[1:])
        h *= 2
    return out / math.sqrt(8.0)


import math

# Effective 3-bit indexing: x = 4*a0 + 2*b1 + b0 (a0 is bit 2, b is bits 0..1)
CROSS_TOKEN_3BIT = np.array([((x & 4) != 0) and ((x & 3) != 0) for x in range(8)], dtype=bool)


def is_inclusion_realizable(tt: int) -> bool:
    a0_mask = tt & 0x0F         # b in 0..3 when a0=0
    a1_mask = (tt >> 4) & 0x0F  # b in 0..3 when a0=1
    return ((a0_mask & a1_mask) == a0_mask) or ((a0_mask & a1_mask) == a1_mask)


def is_lp_realizable(tt: int) -> bool:
    """Check if there exist g_0, g_1, h_0..h_3 s.t. (2*f(x)-1)*(g_{a0} + h_b) >= 1."""
    # Variables: [g0, g1, h0, h1, h2, h3] (6 vars, unbounded)
    a_ub = np.zeros((8, 6), dtype=np.float64)
    b_ub = -np.ones(8, dtype=np.float64)
    for x in range(8):
        a0 = (x >> 2) & 1
        b = x & 3
        sign = 1.0 if ((tt >> x) & 1) == 1 else -1.0
        a_ub[x, a0] = -sign
        a_ub[x, 2 + b] = -sign
    res = linprog(np.zeros(6), A_ub=a_ub, b_ub=b_ub, bounds=(None, None), method="highs")
    return bool(res.success)


def verify_joint_4class(tt: int, margin: float = 10.0) -> tuple[bool, float]:
    """Explicit additive 4-class logits z_{ij}(a0, b) = M*1[i==a0] + 1[j==f(i,b)]."""
    logits = np.zeros((8, 4), dtype=np.float64)
    correct = 0
    for x in range(8):
        a0 = (x >> 2) & 1
        b = x & 3
        f_a0_b = (tt >> x) & 1
        for i in range(2):
            f_i_b = (tt >> (4 * i + b)) & 1
            for j in range(2):
                cls = 2 * i + j
                logits[x, cls] = (margin if i == a0 else 0.0) + (1.0 if j == f_i_b else 0.0)
        pred = int(np.argmax(logits[x]))
        target = 2 * a0 + f_a0_b
        if pred == target:
            correct += 1

    centered = logits - logits.mean(axis=1, keepdims=True)
    w = fwht_3bit(centered)
    sq = np.sum(w ** 2, axis=1)
    cross_e = float(np.sum(sq[CROSS_TOKEN_3BIT]))
    return (correct == 8), cross_e


def main() -> None:
    realizable_tts: list[int] = []
    lp_match_all = True
    joint_ok_count = 0
    joint_max_cross_e = 0.0

    for tt in range(256):
        inc = is_inclusion_realizable(tt)
        lp = is_lp_realizable(tt)
        if inc != lp:
            lp_match_all = False
        if inc:
            realizable_tts.append(tt)

        j_ok, cross_e = verify_joint_4class(tt)
        if j_ok:
            joint_ok_count += 1
        if cross_e > joint_max_cross_e:
            joint_max_cross_e = cross_e

    # Exact max accuracy for all 256 functions under additive scalar decoding
    max_accs: list[float] = []
    acc_hist: Counter[float] = Counter()
    for tt in range(256):
        d_min = min(bin(tt ^ r).count("1") for r in realizable_tts)
        acc = 1.0 - d_min / 8.0
        max_accs.append(acc)
        acc_hist[acc] += 1

    # Task R truth table: x = 4*a0 + 2*b1 + b0 -> f(x) = b0 if a0==0 else b1
    tt_task_r = 0
    for x in range(8):
        a0 = (x >> 2) & 1
        b0 = x & 1
        b1 = (x >> 1) & 1
        val = b0 if a0 == 0 else b1
        if val:
            tt_task_r |= 1 << x
    task_r_max_acc = max_accs[tt_task_r]

    p01_pass = bool(
        lp_match_all
        and len(realizable_tts) == 146
        and joint_ok_count == 256
        and joint_max_cross_e < 1e-12
    )
    p02_pass = bool(abs(task_r_max_acc - 0.875) < 1e-12)

    out_dir = REPO_ROOT / "results" / "sprint12" / "probe_d"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "sprint12_d_decoder_compiler.json"
    png_path = out_dir / "decoder_expressivity_landscape.png"

    acc_dist = {f"{k:.3f}": int(v) for k, v in sorted(acc_hist.items())}
    payload = {
        "project": "Project SPECTRA",
        "round": "Round 11",
        "sprint": "Sprint 12",
        "probe": "Probe D (DECODER-COMPILER)",
        "timestamp_utc": utc_now_iso(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "additive_scalar": {
            "total_functions": 256,
            "realizable_count": len(realizable_tts),
            "inclusion_vs_lp_exact_match": lp_match_all,
            "max_accuracy_distribution": acc_dist,
            "task_r_tt_int": tt_task_r,
            "task_r_max_acc": task_r_max_acc,
        },
        "joint_four_class": {
            "realizable_count": joint_ok_count,
            "max_cross_token_walsh_energy": joint_max_cross_e,
        },
        "predictions": {
            "R11-P01": {
                "category": "calibration",
                "pass": p01_pass,
                "additive_scalar_realizable": len(realizable_tts),
                "joint_4class_realizable": joint_ok_count,
                "lp_exact_match": lp_match_all,
                "joint_max_cross_e": joint_max_cross_e,
            },
            "R11-P02": {
                "category": "calibration",
                "pass": p02_pass,
                "task_r_max_acc": task_r_max_acc,
            },
        },
    }
    save_json(payload, json_path)

    # Plot decoder_expressivity_landscape.png
    fig, ax = plt.subplots(figsize=(7.8, 4.6), dpi=150)
    xs = sorted(acc_hist.keys())
    ys = [acc_hist[x] for x in xs]
    bars = ax.bar([f"{x:.3f}\n({int(round(x*8))}/8)" for x in xs], ys, color=["#4C78A8", "#F58518", "#54A24B"][:len(xs)], width=0.55)
    for bar, y in zip(bars, ys):
        ax.text(bar.get_x() + bar.get_width() / 2.0, y + 3, str(y), ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xlabel("Max Achievable Accuracy under Additive Scalar Decoding")
    ax.set_ylabel("Number of Binary Functions (out of 256)")
    ax.set_title(
        "DECODER-COMPILER: Expressivity Boundary on (a_0, b_0, b_1)\n"
        "Additive Scalar: 146/256 realizable (Task R capped at 0.875 = 7/8) | Joint 4-Class: 256/256 (100%)",
        fontsize=9.5,
    )
    ax.set_ylim(0, max(ys) + 28)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved: {json_path}")
    print(f"Saved: {png_path}")
    print(f"Additive scalar realizable={len(realizable_tts)}/256 (LP match={lp_match_all}), acc_dist={acc_dist}")
    print(f"Task R max_acc={task_r_max_acc:.4f}, Joint 4-class={joint_ok_count}/256 (max_cross_e={joint_max_cross_e:.3e})")
    print(f"R11-P01={p01_pass}, R11-P02={p02_pass}")


if __name__ == "__main__":
    main()
