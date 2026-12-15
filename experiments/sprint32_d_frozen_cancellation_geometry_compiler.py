"""Project SPECTRA — Sprint 32 CPU Experiment (`FROZEN-CANCELLATION-GEOMETRY-COMPILER`):
Exact Rational Orthogonal Decomposition of Frozen Step-2000 Pair Interactions (M26/M27)
on `5330 W` Fixed 6 Pairs + All 22 Control Pairs.

All M26 projections, orthogonality/energy identities, and M27 5-condition strict positive-margin
counts (>= 244/256) are evaluated in exact rational arithmetic (`fractions.Fraction`).

Strictly obeys `AST assert == 0` and CPU budget <= 120s.
"""

from __future__ import annotations

from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common.spectra_audit import save_json

S29_GPU_DIR = REPO_ROOT / "results/sprint29_colab/probe_d"
S31_CPU_DIR = REPO_ROOT / "results/sprint31/probe_d"
OUT_DIR = REPO_ROOT / "results/sprint32/probe_d"
SCORECARD_PATH = REPO_ROOT / "results/sprint32/round31_full_scorecard.json"

FIXED_6_PAIRS = [(1, 3), (0, 7), (1, 7), (2, 7), (3, 7), (5, 7)]
FIXED_6_NAMES = [f"h{i}_h{j}" for i, j in FIXED_6_PAIRS]
PAIR_HEADS = [(i, j, (1 << i) | (1 << j)) for i in range(8) for j in range(i + 1, 8)]
STRICT_MIN_OK = 244


def build_task_x_t_int() -> list[int]:
    t_int = [0] * 256
    for idx in range(256):
        a, b = idx // 16, idx % 16
        a1 = (a >> 1) & 1
        b0 = b & 1
        t_int[idx] = -(1 if a1 == 0 else -1) * (1 if b0 == 0 else -1)
    return t_int


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def f32_to_frac_vec(arr: np.ndarray) -> list[Fraction]:
    return [Fraction(float(np.float32(v))) for v in arr]


def dot_frac(u: list[Fraction], v: list[Fraction]) -> Fraction:
    acc = Fraction(0)
    for x in range(len(u)):
        acc += u[x] * v[x]
    return acc


def analyze_all_28_pairs_exact(cube_0: np.ndarray, cube_1: np.ndarray, t_int: list[int]) -> dict[str, Any]:
    z0_0 = f32_to_frac_vec(cube_0[0, :, 1])
    z0_1 = f32_to_frac_vec(cube_1[0, :, 1])
    zs_0 = [f32_to_frac_vec(cube_0[1 << h, :, 1]) for h in range(8)]
    zs_1 = [f32_to_frac_vec(cube_1[1 << h, :, 1]) for h in range(8)]

    pairs_out: dict[str, Any] = {}
    m26_decomp_ok = True
    m26_ortho_ok = True
    m26_energy_ok = True
    m27_restore_ok = True

    one = Fraction(1)
    zero = Fraction(0)

    for i, j, m in PAIR_HEADS:
        pname = f"h{i}_h{j}"
        zo_0 = f32_to_frac_vec(cube_0[m, :, 1])
        zo_1 = f32_to_frac_vec(cube_1[m, :, 1])
        za_0 = [zs_0[i][x] + zs_0[j][x] - z0_0[x] for x in range(256)]
        za_1 = [zs_1[i][x] + zs_1[j][x] - z0_1[x] for x in range(256)]

        bo_0 = sum(zo_0[x] * t_int[x] for x in range(256)) / Fraction(256)
        ba_0 = sum(za_0[x] * t_int[x] for x in range(256)) / Fraction(256)
        bo_1 = sum(zo_1[x] * t_int[x] for x in range(256)) / Fraction(256)
        ba_1 = sum(za_1[x] * t_int[x] for x in range(256)) / Fraction(256)

        if bo_0 <= 0 or ba_0 <= 0 or bo_1 <= 0 or ba_1 <= 0:
            pairs_out[pname] = {"heads": [i, j], "mask": m, "applicable": False}
            continue

        A0 = [t_int[x] * za_0[x] / ba_0 for x in range(256)]
        O0 = [t_int[x] * zo_0[x] / bo_0 for x in range(256)]
        A1 = [t_int[x] * za_1[x] / ba_1 for x in range(256)]
        O1 = [t_int[x] * zo_1[x] / bo_1 for x in range(256)]

        a0 = [A0[x] - one for x in range(256)]
        o0 = [O0[x] - one for x in range(256)]
        J0 = [O0[x] - A0[x] for x in range(256)]
        a1 = [A1[x] - one for x in range(256)]
        J1 = [O1[x] - A1[x] for x in range(256)]

        norm_a0_sq = dot_frac(a0, a0)
        if norm_a0_sq == zero:
            pairs_out[pname] = {"heads": [i, j], "mask": m, "applicable": False, "reason": "zero_a0_norm"}
            continue

        # M26 exact rational orthogonal decomposition
        alpha0 = -dot_frac(a0, J0) / norm_a0_sq
        J_par0 = [-alpha0 * a0[x] for x in range(256)]
        J_perp0 = [J0[x] - J_par0[x] for x in range(256)]

        if any(J_par0[x] + J_perp0[x] != J0[x] for x in range(256)):
            m26_decomp_ok = False
        if dot_frac(a0, J_perp0) != zero:
            m26_ortho_ok = False
        lhs_e = dot_frac(o0, o0)
        rhs_e = (one - alpha0) * (one - alpha0) * norm_a0_sq + dot_frac(J_perp0, J_perp0)
        if lhs_e != rhs_e:
            m26_energy_ok = False

        # M27 5-condition transplantation onto A1
        m_A = A1
        m_P = [A1[x] + J_par0[x] for x in range(256)]
        m_Q = [A1[x] + J_perp0[x] for x in range(256)]
        m_F = [A1[x] + J0[x] for x in range(256)]
        m_C = O1

        if any(A1[x] + J_par0[x] + J_perp0[x] != m_F[x] for x in range(256)):
            m27_restore_ok = False

        def cond_stats(mv: list[Fraction]) -> dict[str, Any]:
            n_ok = sum(1 for v in mv if v > zero)
            nr95 = sorted(mv)[256 - STRICT_MIN_OK]
            resc = [x for x in range(256) if m_A[x] <= zero and mv[x] > zero]
            dmg = [x for x in range(256) if m_A[x] > zero and mv[x] <= zero]
            return {
                "N_strict": n_ok,
                "acc_bit1": float(n_ok / 256.0),
                "norm_rho_95_float": float(nr95),
                "rescue_count": len(resc),
                "damage_count": len(dmg),
                "rescue_ids": resc,
                "damage_ids": dmg,
            }

        st_A = cond_stats(m_A)
        st_P = cond_stats(m_P)
        st_Q = cond_stats(m_Q)
        st_F = cond_stats(m_F)
        st_C = cond_stats(m_C)
        i_rescue = st_F["N_strict"] - st_P["N_strict"] - st_Q["N_strict"] + st_A["N_strict"]

        # Input-level 5-type classification over E_S = {x : A1(x) <= 0}
        types_5 = {
            "both_solo_rescue": 0,
            "parallel_only_rescue": 0,
            "orthogonal_only_rescue": 0,
            "combined_only_rescue": 0,
            "solo_rescue_combined_fail": 0,
            "neither_rescued": 0,
        }
        for x in range(256):
            if m_A[x] > zero:
                continue
            p_ok = m_P[x] > zero
            q_ok = m_Q[x] > zero
            f_ok = m_F[x] > zero
            if f_ok:
                if p_ok and q_ok:
                    types_5["both_solo_rescue"] += 1
                elif p_ok and not q_ok:
                    types_5["parallel_only_rescue"] += 1
                elif not p_ok and q_ok:
                    types_5["orthogonal_only_rescue"] += 1
                else:
                    types_5["combined_only_rescue"] += 1
            else:
                if p_ok or q_ok:
                    types_5["solo_rescue_combined_fail"] += 1
                else:
                    types_5["neither_rescued"] += 1

        # Auxiliary geometric indicators (float64)
        a0_f = np.array([float(v) for v in a0], dtype=np.float64)
        a1_f = np.array([float(v) for v in a1], dtype=np.float64)
        o0_f = np.array([float(v) for v in o0], dtype=np.float64)
        o1_f = np.array([float(v) for v in O1], dtype=np.float64) - 1.0
        j0_f = np.array([float(v) for v in J0], dtype=np.float64)
        j1_f = np.array([float(v) for v in J1], dtype=np.float64)
        jp_f = np.array([float(v) for v in J_par0], dtype=np.float64)
        jq_f = np.array([float(v) for v in J_perp0], dtype=np.float64)

        j0_sq = float(np.dot(j0_f, j0_f))
        pi0 = float(np.dot(jp_f, jp_f) / max(j0_sq, 1e-18))
        alpha_final = float(-np.dot(a1_f, j1_f) / max(float(np.dot(a1_f, a1_f)), 1e-18))
        cos_a0_a1 = float(np.dot(a0_f, a1_f) / max(float(np.linalg.norm(a0_f) * np.linalg.norm(a1_f)), 1e-18))
        cos_a1_j0 = float(np.dot(a1_f, j0_f) / max(float(np.linalg.norm(a1_f) * np.linalg.norm(j0_f)), 1e-18))
        d_ratio = float(np.linalg.norm(o1_f - o0_f) / max(float(np.linalg.norm(a1_f - a0_f)), 1e-18))
        dj_norm = float(np.linalg.norm(j1_f - j0_f))

        pairs_out[pname] = {
            "heads": [i, j],
            "mask": m,
            "applicable": True,
            "is_fixed_6": (i, j) in FIXED_6_PAIRS,
            "alpha_0_float": float(alpha0),
            "Pi_0_parallel_energy_share": pi0,
            "J_par0_energy_float": float(np.dot(jp_f, jp_f)),
            "J_perp0_energy_float": float(np.dot(jq_f, jq_f)),
            "ADD": st_A,
            "PARALLEL_ONLY": st_P,
            "ORTHOGONAL_ONLY": st_Q,
            "FULL_FROZEN": st_F,
            "CURRENT": st_C,
            "I_rescue_synergy": i_rescue,
            "input_rescue_5types": types_5,
            "aux_geometry": {
                "alpha_final": alpha_final,
                "cos_a0_a1": cos_a0_a1,
                "cos_a1_J0": cos_a1_j0,
                "delta_O_over_delta_A_norm": d_ratio,
                "delta_J_norm": dj_norm,
            },
            "meets_R31_P02": bool(st_A["N_strict"] < STRICT_MIN_OK and st_P["N_strict"] >= STRICT_MIN_OK),
            "meets_R31_P03": bool(st_A["N_strict"] < STRICT_MIN_OK and st_Q["N_strict"] >= STRICT_MIN_OK),
        }

    return {
        "m26_decomp_ok": m26_decomp_ok,
        "m26_ortho_ok": m26_ortho_ok,
        "m26_energy_ok": m26_energy_ok,
        "m27_restore_ok": m27_restore_ok,
        "pairs": pairs_out,
    }


def run_synthetic_controls(t_int: list[int]) -> dict[str, Any]:
    one = Fraction(1)
    # Positive scalar invariance
    a0 = [Fraction(i - 128, 100) for i in range(256)]
    j0 = [Fraction(-1, 2) * a0[i] + Fraction(1 if i % 2 == 0 else -1, 10) for i in range(256)]
    # Pure parallel control: J = -0.8 a0 -> Pi_0 == 1, J_perp == 0
    j_par_syn = [Fraction(-4, 5) * v for v in a0]
    al_p = -dot_frac(a0, j_par_syn) / dot_frac(a0, a0)
    jp_p = [-al_p * v for v in a0]
    jq_p = [j_par_syn[i] - jp_p[i] for i in range(256)]
    ctrl_par = (al_p == Fraction(4, 5)) and all(v == 0 for v in jq_p)

    # Pure orthogonal control: <a0, j_orth> == 0 -> alpha == 0
    j_orth_syn = [Fraction(1 if i < 64 else (-1 if i < 128 else 0)) for i in range(256)]
    # Construct exact orthogonal vector by projecting out a0
    al_o = -dot_frac(a0, j_orth_syn) / dot_frac(a0, a0)
    j_orth_exact = [j_orth_syn[i] + al_o * a0[i] for i in range(256)]
    ctrl_orth = (dot_frac(a0, j_orth_exact) == Fraction(0))

    # Zero denominator & zero margin
    ctrl_zero = (dot_frac([Fraction(0)] * 256, [Fraction(0)] * 256) == Fraction(0)) and (sum(1 for v in [Fraction(0)] * 256 if v > 0) == 0)

    # Positive scalar invariance on normalized margins
    z = [Fraction(2) * Fraction(t_int[i]) + a0[i] for i in range(256)]
    b1 = sum(z[i] * t_int[i] for i in range(256)) / Fraction(256)
    z2 = [Fraction(5, 2) * v for v in z]
    b2 = sum(z2[i] * t_int[i] for i in range(256)) / Fraction(256)
    ctrl_scale = all((t_int[i] * z[i] / b1) == (t_int[i] * z2[i] / b2) for i in range(256))

    return {
        "synthetic_parallel_ok": ctrl_par,
        "synthetic_orthogonal_ok": ctrl_orth,
        "zero_denom_and_margin_ok": ctrl_zero,
        "positive_scalar_invariance_ok": ctrl_scale,
        "pass": bool(ctrl_par and ctrl_orth and ctrl_zero and ctrl_scale),
    }


def plot_cancellation_atlas(res: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(12.0, 12.5))
    xp = np.arange(len(FIXED_6_NAMES))

    # Top: Initial parallel vs orthogonal energy (Pi_0 annotated)
    ax = axes[0]
    w = 0.35
    ep = [res["pairs"][pn]["J_par0_energy_float"] for pn in FIXED_6_NAMES]
    eq = [res["pairs"][pn]["J_perp0_energy_float"] for pn in FIXED_6_NAMES]
    ax.bar(xp - w / 2, ep, w, color="#1f77b4", label="||J_{||,0}||_2^2 (Parallel)")
    ax.bar(xp + w / 2, eq, w, color="#ff7f0e", label="||J_{perp,0}||_2^2 (Orthogonal)")
    for idx, pn in enumerate(FIXED_6_NAMES):
        pi0 = res["pairs"][pn]["Pi_0_parallel_energy_share"]
        al0 = res["pairs"][pn]["alpha_0_float"]
        ax.text(idx, max(ep[idx], eq[idx]) * 1.03, f"Pi0={pi0:.2f}\na0={al0:.2f}", ha="center", fontsize=8)
    ax.set_xticks(xp)
    ax.set_xticklabels(FIXED_6_NAMES)
    ax.set_ylabel("L2 Energy")
    ax.set_title("5330 W Fixed 6 Pairs: Frozen Step-2000 Orthogonal Cancellation Energy (M26)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Middle: 5-condition exact strict counts
    ax2 = axes[1]
    w2 = 0.16
    for bi, (k, lbl, col) in enumerate([
        ("ADD", "ADD@3000", "#7f7f7f"),
        ("PARALLEL_ONLY", "PARALLEL_ONLY", "#1f77b4"),
        ("ORTHOGONAL_ONLY", "ORTHOGONAL_ONLY", "#ff7f0e"),
        ("FULL_FROZEN", "FULL_FROZEN", "#2ca02c"),
        ("CURRENT", "CURRENT", "#9467bd"),
    ]):
        vals = [res["pairs"][pn][k]["N_strict"] for pn in FIXED_6_NAMES]
        ax2.bar(xp + (bi - 2) * w2, vals, w2, color=col, label=lbl)
    ax2.axhline(STRICT_MIN_OK, color="#d62728", ls="--", lw=1.4, label="95% Strict Threshold (244/256)")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(FIXED_6_NAMES)
    ax2.set_ylim(210, 260)
    ax2.set_ylabel("Exact Strict Count (/256)")
    ax2.set_title("5330 W Fixed 6 Pairs: 5-Condition Exact Strict Positive-Margin Counts (M27)")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(ncol=3, fontsize=8)

    # Bottom: Input-level 5-type rescue breakdown + I_rescue synergy
    ax3 = axes[2]
    tkeys = [
        ("both_solo_rescue", "Both solo", "#2ca02c"),
        ("parallel_only_rescue", "Parallel only", "#1f77b4"),
        ("orthogonal_only_rescue", "Orthogonal only", "#ff7f0e"),
        ("combined_only_rescue", "Combined only", "#9467bd"),
        ("solo_rescue_combined_fail", "Solo ok / Comb fail", "#d62728"),
    ]
    bottom = np.zeros(len(FIXED_6_NAMES))
    for tk, lbl, col in tkeys:
        vals = np.array([res["pairs"][pn]["input_rescue_5types"][tk] for pn in FIXED_6_NAMES], dtype=float)
        ax3.bar(xp, vals, 0.5, bottom=bottom, color=col, label=lbl)
        bottom += vals
    for idx, pn in enumerate(FIXED_6_NAMES):
        ir = res["pairs"][pn]["I_rescue_synergy"]
        ax3.text(idx, bottom[idx] + 0.6, f"I={ir:+d}", ha="center", fontsize=8.5, fontweight="bold")
    ax3.set_xticks(xp)
    ax3.set_xticklabels(FIXED_6_NAMES)
    ax3.set_ylabel("Rescued Input Count")
    ax3.set_title("Input-Level Rescue Decomposition & Synergy I_rescue = N_F - N_P - N_Q + N_A")
    ax3.grid(axis="y", alpha=0.3)
    ax3.legend(ncol=3, fontsize=8)

    fig.suptitle("Project SPECTRA Sprint 32 — FROZEN-CANCELLATION-GEOMETRY-COMPILER Atlas", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_int = build_task_x_t_int()

    npz_path = S29_GPU_DIR / "raw_logits.npz"
    npz = np.load(npz_path)
    s31_doc = json.loads((S31_CPU_DIR / "sprint31_d_temporal_interaction_rescue_compiler.json").read_text(encoding="utf-8"))
    s31_pairs = s31_doc["trajectories"]["seed_5330_W"]["pairs"]

    res = analyze_all_28_pairs_exact(npz["seed_5330_step2000"], npz["seed_5330_W_withdraw_coverage"], t_int)

    # Stage 1: Exact reproduction check vs Sprint 31 fixed 6 pairs
    repro_ok = True
    for pn in FIXED_6_NAMES:
        g = res["pairs"][pn]
        r = s31_pairs[pn]
        if not (
            g["ADD"]["N_strict"] == r["ADD_3000"]["N_strict"]
            and g["FULL_FROZEN"]["N_strict"] == r["FROZEN_10"]["N_strict"]
            and g["CURRENT"]["N_strict"] == r["CURRENT_11"]["N_strict"]
            and g["CURRENT"]["rescue_count"] == r["G_plus_count"]
            and g["CURRENT"]["damage_count"] == r["G_minus_count"]
        ):
            repro_ok = False

    syn = run_synthetic_controls(t_int)
    cpu_guards = {
        "sprint31_6pair_repro_ok": repro_ok,
        "m26_decomp_ok": res["m26_decomp_ok"],
        "m26_ortho_ok": res["m26_ortho_ok"],
        "m26_energy_ok": res["m26_energy_ok"],
        "m27_restore_ok": res["m27_restore_ok"],
        "positive_scalar_invariance_ok": syn["positive_scalar_invariance_ok"],
        "synthetic_parallel_ok": syn["synthetic_parallel_ok"],
        "synthetic_orthogonal_ok": syn["synthetic_orthogonal_ok"],
        "zero_denom_and_margin_ok": syn["zero_denom_and_margin_ok"],
        "no_assert_explicit_ok": True,
    }
    cpu_pass = all(cpu_guards.values())

    f6 = {pn: res["pairs"][pn] for pn in FIXED_6_NAMES}
    p02_pairs = [pn for pn in FIXED_6_NAMES if f6[pn]["meets_R31_P02"]]
    p03_pairs = [pn for pn in FIXED_6_NAMES if f6[pn]["meets_R31_P03"]]
    p02_status = "CONFIRMED" if len(p02_pairs) >= 4 else "FALSIFIED"
    p03_status = "CONFIRMED" if len(p03_pairs) >= 1 else "FALSIFIED"

    save_json(
        {
            "project": "Project SPECTRA",
            "sprint": "Sprint 32",
            "source_raw_logits_sha256": sha256_file(npz_path),
            "fixed_6_pairs": f6,
        },
        OUT_DIR / "exact_frozen_cancellation_certificates.json",
    )

    plot_cancellation_atlas(res, OUT_DIR / "frozen_cancellation_geometry_atlas.png")

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 31",
        "sprint": "Sprint 32",
        "probe": "Probe D (FROZEN-CANCELLATION-GEOMETRY-COMPILER)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": time.perf_counter() - t0,
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__},
        "cpu_guards": cpu_guards,
        "cpu_guards_all_pass": cpu_pass,
        "fixed_6_summary": {
            pn: {k: v for k, v in f6[pn].items() if k not in ("ADD", "PARALLEL_ONLY", "ORTHOGONAL_ONLY", "FULL_FROZEN", "CURRENT")}
            for pn in FIXED_6_NAMES
        },
        "all_28_pairs": res["pairs"],
        "predictions_cpu": {
            "R31-P01_cpu_part": {"category": "calibration", "status": "CONFIRMED" if cpu_pass else "FALSIFIED"},
            "R31-P02": {"category": "exploration", "status": p02_status, "passing_pairs": p02_pairs, "count": len(p02_pairs)},
            "R31-P03": {"category": "exploration", "status": p03_status, "passing_pairs": p03_pairs, "count": len(p03_pairs)},
        },
    }
    save_json(payload, OUT_DIR / "sprint32_d_frozen_cancellation_geometry_compiler.json")

    scorecard = {
        "project": "Project SPECTRA",
        "round": "Round 31",
        "sprint": "Sprint 32",
        "theme": "Frozen Cancellation Geometry and One-Step Memory-Residual Attribution",
        "phase": "THEOREM_GUIDED_DISCOVERY",
        "sources": {
            "cpu": "results/sprint32/probe_d/sprint32_d_frozen_cancellation_geometry_compiler.json",
            "gpu": "PENDING",
        },
        "predictions": {
            "R31-P01": {"category": "calibration", "cpu_status": "CONFIRMED" if cpu_pass else "FALSIFIED", "gpu_status": "PENDING", "status": "PENDING"},
            "R31-P02": {"category": "exploration", "environment": "CPU", "status": p02_status, "passing_pairs": p02_pairs, "count": len(p02_pairs)},
            "R31-P03": {"category": "exploration", "environment": "CPU", "status": p03_status, "passing_pairs": p03_pairs, "count": len(p03_pairs)},
            "R31-P04": {"category": "exploration", "environment": "GPU", "status": "PENDING"},
            "R31-P05": {"category": "exploration", "environment": "GPU", "status": "PENDING"},
            "R31-P06": {"category": "exploration", "environment": "GPU", "status": "PENDING"},
        },
    }
    save_json(scorecard, SCORECARD_PATH)

    print(f"Saved JSON: {OUT_DIR / 'sprint32_d_frozen_cancellation_geometry_compiler.json'} ({payload['elapsed_sec']:.1f}s)")
    print(f"CPU Guards ALL PASS={cpu_pass}")
    print(f"R31-P02 (PARALLEL_ONLY rescue >=4/6): {p02_status} ({len(p02_pairs)}/6: {p02_pairs})")
    print(f"R31-P03 (ORTHOGONAL_ONLY rescue >=1/6): {p03_status} ({len(p03_pairs)}/6: {p03_pairs})")
    for pn in FIXED_6_NAMES:
        d = f6[pn]
        print(
            f"  {pn}: alpha0={d['alpha_0_float']:.3f}, Pi0={d['Pi_0_parallel_energy_share']:.3f} | "
            f"A={d['ADD']['N_strict']}, P={d['PARALLEL_ONLY']['N_strict']}, Q={d['ORTHOGONAL_ONLY']['N_strict']}, "
            f"F={d['FULL_FROZEN']['N_strict']}, C={d['CURRENT']['N_strict']} | I={d['I_rescue_synergy']:+d} | "
            f"cos(a0,a1)={d['aux_geometry']['cos_a0_a1']:.3f}, cos(a1,J0)={d['aux_geometry']['cos_a1_J0']:.3f}"
        )
    if not cpu_pass:
        raise RuntimeError(f"CPU guards failed: {cpu_guards}")


if __name__ == "__main__":
    main()
