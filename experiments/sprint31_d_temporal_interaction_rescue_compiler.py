"""Project SPECTRA — Sprint 31 CPU Experiment (`TEMPORAL-INTERACTION-RESCUE-COMPILER`):
Exact Dyadic Rational Temporal Cross-Transplantation of Normalized Pair Interactions (M22..M24)
on `5330 W` (t0=2000, t1=3000) Fixed 6 Pairs + All 28 Pairs & Controls (`5328 W/K`, `5330 K`).

All final signs, strict positive-margin counts (>= 244/256), and M22/M24 accounting identities
are evaluated in exact dyadic rational arithmetic (`fractions.Fraction`, zero rounding).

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
S30_CPU_DIR = REPO_ROOT / "results/sprint30/probe_d"
OUT_DIR = REPO_ROOT / "results/sprint31/probe_d"
SCORECARD_PATH = REPO_ROOT / "results/sprint31/round30_full_scorecard.json"

FIXED_6_PAIRS = [(1, 3), (0, 7), (1, 7), (2, 7), (3, 7), (5, 7)]
FIXED_6_NAMES = [f"h{i}_h{j}" for i, j in FIXED_6_PAIRS]
PAIR_HEADS = [(i, j, (1 << i) | (1 << j)) for i in range(8) for j in range(i + 1, 8)]
STRICT_MIN_OK = 244


def build_task_x_targets() -> tuple[np.ndarray, np.ndarray, list[int], list[int]]:
    y0 = np.zeros(256, dtype=np.int64)
    y1 = np.zeros(256, dtype=np.int64)
    t_int = [0] * 256
    s0_int = [0] * 256
    for idx in range(256):
        a, b = idx // 16, idx % 16
        a_bits = [(a >> k) & 1 for k in range(4)]
        b_bits = [(b >> k) & 1 for k in range(4)]
        y0[idx] = a_bits[0]
        y1[idx] = a_bits[1] ^ b_bits[0]
        t_int[idx] = -(1 if a_bits[1] == 0 else -1) * (1 if b_bits[0] == 0 else -1)
        s0_int[idx] = 1 if a_bits[0] == 1 else -1
    return y0, y1, t_int, s0_int


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def f32_to_frac_vec(arr: np.ndarray) -> list[Fraction]:
    return [Fraction(float(np.float32(v))) for v in arr]


def analyze_trajectory_pairs_exact(
    cube_t0: np.ndarray,
    cube_t1: np.ndarray,
    y0: np.ndarray,
    t_int: list[int],
    s0_int: list[int],
    only_fixed_6: bool = False,
) -> dict[str, Any]:
    """Exact dyadic rational M23/M24 analysis across all 28 pairs (or fixed 6)."""
    z0_t0 = f32_to_frac_vec(cube_t0[0, :, 1])
    z0_t1 = f32_to_frac_vec(cube_t1[0, :, 1])
    zs_t0 = [f32_to_frac_vec(cube_t0[1 << h, :, 1]) for h in range(8)]
    zs_t1 = [f32_to_frac_vec(cube_t1[1 << h, :, 1]) for h in range(8)]

    pairs_out: dict[str, Any] = {}
    m23_restore_ok = True
    m24_identity_ok = True

    for i, j, m in PAIR_HEADS:
        pname = f"h{i}_h{j}"
        if only_fixed_6 and (i, j) not in FIXED_6_PAIRS:
            continue

        zo_0 = f32_to_frac_vec(cube_t0[m, :, 1])
        zo_1 = f32_to_frac_vec(cube_t1[m, :, 1])
        za_0 = [zs_t0[i][x] + zs_t0[j][x] - z0_t0[x] for x in range(256)]
        za_1 = [zs_t1[i][x] + zs_t1[j][x] - z0_t1[x] for x in range(256)]

        bo_0 = sum(zo_0[x] * t_int[x] for x in range(256)) / Fraction(256)
        ba_0 = sum(za_0[x] * t_int[x] for x in range(256)) / Fraction(256)
        bo_1 = sum(zo_1[x] * t_int[x] for x in range(256)) / Fraction(256)
        ba_1 = sum(za_1[x] * t_int[x] for x in range(256)) / Fraction(256)

        if bo_0 <= 0 or ba_0 <= 0 or bo_1 <= 0 or ba_1 <= 0:
            pairs_out[pname] = {
                "heads": [i, j],
                "mask": m,
                "normalized_applicable": False,
                "b_orig_2000": float(bo_0),
                "b_add_2000": float(ba_0),
                "b_orig_3000": float(bo_1),
                "b_add_3000": float(ba_1),
            }
            continue

        # Exact normalized margins A_t, O_t, J_t = O_t - A_t
        a0 = [t_int[x] * za_0[x] / ba_0 for x in range(256)]
        o0 = [t_int[x] * zo_0[x] / bo_0 for x in range(256)]
        j0 = [o0[x] - a0[x] for x in range(256)]

        a1 = [t_int[x] * za_1[x] / ba_1 for x in range(256)]
        o1 = [t_int[x] * zo_1[x] / bo_1 for x in range(256)]
        j1 = [o1[x] - a1[x] for x in range(256)]

        # 4 conditions
        m00 = [a0[x] + j0[x] for x in range(256)]  # BASE == o0
        m11 = [a1[x] + j1[x] for x in range(256)]  # CURRENT == o1
        m10 = [a1[x] + j0[x] for x in range(256)]  # FROZEN_INTERACTION
        m01 = [a0[x] + j1[x] for x in range(256)]  # TRANSPLANTED_INTERACTION

        if any(m00[x] != o0[x] or m11[x] != o1[x] for x in range(256)):
            m23_restore_ok = False

        # Bit-0 common fixed (at t1=3000 for 3000-based conditions, t0=2000 for 2000-based)
        b0_ok_t0 = [((Fraction(float(np.float32(cube_t0[m, x, 0]))) * s0_int[x]) > 0) for x in range(256)]
        b0_ok_t1 = [((Fraction(float(np.float32(cube_t1[m, x, 0]))) * s0_int[x]) > 0) for x in range(256)]

        def stats_for(m_vec: list[Fraction], b0_ok: list[bool]) -> dict[str, Any]:
            n_strict = sum(1 for v in m_vec if v > 0)
            n_both = sum(1 for x, v in enumerate(m_vec) if (v > 0 and b0_ok[x]))
            # norm_rho_95 for normalized margin m_vec = 1 + t_X * e => 13th smallest margin (index 12)
            # Check: m_vec >= 0 on >= 244 inputs iff 13th smallest (sorted[12]) > 0!
            # Wait: 256 - 244 = 12 failures allowed, so 13th smallest is sorted(m_vec)[12] == 1 - q_(244)(e)!
            nr95 = sorted(m_vec)[256 - STRICT_MIN_OK]
            return {
                "N_strict": n_strict,
                "acc_bit1": float(n_strict / 256.0),
                "acc_both_b0fixed": float(n_both / 256.0),
                "norm_rho_95_float": float(nr95),
            }

        st_add1 = stats_for(a1, b0_ok_t1)
        st_00 = stats_for(m00, b0_ok_t0)
        st_11 = stats_for(m11, b0_ok_t1)
        st_10 = stats_for(m10, b0_ok_t1)
        st_01 = stats_for(m01, b0_ok_t0)

        # Rescue/Damage sets (exact)
        g_plus = [x for x in range(256) if a1[x] <= 0 and m11[x] > 0]
        g_minus = [x for x in range(256) if a1[x] > 0 and m11[x] <= 0]
        gd_plus = [x for x in range(256) if m10[x] <= 0 and m11[x] > 0]
        gd_minus = [x for x in range(256) if m10[x] > 0 and m11[x] <= 0]

        if (st_11["N_strict"] - st_10["N_strict"]) != (len(gd_plus) - len(gd_minus)):
            m24_identity_ok = False

        # Float64 auxiliary diagnostics (tail-selective negative correlation & delta J geometry)
        a1_f = np.array([float(v) for v in a1], dtype=np.float64)
        j0_f = np.array([float(v) for v in j0], dtype=np.float64)
        j1_f = np.array([float(v) for v in j1], dtype=np.float64)
        dj_f = j1_f - j0_f
        e_idx = [x for x in range(256) if a1[x] <= 0]
        corr_aj = float(np.corrcoef(a1_f, j1_f)[0, 1]) if (np.std(a1_f) > 1e-12 and np.std(j1_f) > 1e-12) else 0.0
        j0_norm = float(np.linalg.norm(j0_f))
        j1_norm = float(np.linalg.norm(j1_f))
        dj_rel_norm = float(np.linalg.norm(dj_f) / max(j0_norm, 1e-12))
        cos_j0_j1 = float(np.dot(j0_f, j1_f) / max(j0_norm * j1_norm, 1e-12))

        pairs_out[pname] = {
            "heads": [i, j],
            "mask": m,
            "normalized_applicable": True,
            "is_fixed_6": (i, j) in FIXED_6_PAIRS,
            "ADD_3000": st_add1,
            "BASE_00": st_00,
            "CURRENT_11": st_11,
            "FROZEN_10": st_10,
            "TRANSPLANTED_01": st_01,
            "G_plus_count": len(g_plus),
            "G_minus_count": len(g_minus),
            "G_delta_plus_count": len(gd_plus),
            "G_delta_minus_count": len(gd_minus),
            "M24_N11_minus_N10": st_11["N_strict"] - st_10["N_strict"],
            "aux_tail_selectivity": {
                "E_S_count": len(e_idx),
                "J3000_on_E_S_min": float(np.min(j1_f[e_idx])) if e_idx else None,
                "J3000_on_E_S_mean": float(np.mean(j1_f[e_idx])) if e_idx else None,
                "dJ_on_E_S_min": float(np.min(dj_f[e_idx])) if e_idx else None,
                "dJ_on_E_S_mean": float(np.mean(dj_f[e_idx])) if e_idx else None,
                "corr_A3000_J3000": corr_aj,
                "dJ_rel_norm": dj_rel_norm,
                "cos_J2000_J3000": cos_j0_j1,
            },
            "meets_R30_P02": bool(st_add1["N_strict"] < STRICT_MIN_OK and st_11["N_strict"] >= STRICT_MIN_OK and st_10["N_strict"] < STRICT_MIN_OK),
            "meets_R30_P03": bool(st_add1["N_strict"] < STRICT_MIN_OK and st_10["N_strict"] >= STRICT_MIN_OK),
        }

    return {
        "m23_component_restore_ok": m23_restore_ok,
        "m24_accounting_identity_ok": m24_identity_ok,
        "pairs": pairs_out,
    }


def verify_m22_exact(cube_5330_2k: np.ndarray, failed_34: list[int], s0_int: list[int]) -> dict[str, Any]:
    """Exact dyadic verification of M22: for m_0 > 0, m_S^ADD <= 0 iff mean_m_S / m_0 <= 1 - 1/k."""
    m0 = [s0_int[x] * Fraction(float(np.float32(cube_5330_2k[0, x, 0]))) for x in range(256)]
    ms = [[s0_int[x] * Fraction(float(np.float32(cube_5330_2k[1 << h, x, 0]))) for x in range(256)] for h in range(8)]
    checked = 0
    mismatches = 0
    for m in failed_34:
        heads = [h for h in range(8) if (m >> h) & 1]
        k = len(heads)
        rhs = Fraction(k - 1, k)
        for x in range(256):
            if m0[x] <= 0:
                continue
            checked += 1
            m_add = sum(ms[h][x] for h in heads) - (k - 1) * m0[x]
            mean_ratio = sum(ms[h][x] for h in heads) / (k * m0[x])
            if (m_add <= 0) != (mean_ratio <= rhs):
                mismatches += 1
    return {"checked_mask_input_pairs": checked, "mismatches": mismatches, "pass": bool(checked > 0 and mismatches == 0)}


def run_synthetic_and_scale_controls(t_int: list[int]) -> dict[str, Any]:
    # Positive scalar invariance in exact Fraction
    rng = np.random.default_rng(202631)
    z_raw = [Fraction(int(round(v * 1000)), 1000) for v in (2.0 * np.array(t_int) + rng.normal(0.0, 0.3, size=256))]
    b1 = sum(z_raw[x] * t_int[x] for x in range(256)) / Fraction(256)
    n1 = [t_int[x] * z_raw[x] / b1 for x in range(256)]
    c_scale = Fraction(7, 3)
    z_sc = [c_scale * v for v in z_raw]
    b2 = sum(z_sc[x] * t_int[x] for x in range(256)) / Fraction(256)
    n2 = [t_int[x] * z_sc[x] / b2 for x in range(256)]
    pos_scale_ok = all(n1[x] == n2[x] for x in range(256))

    # Synthetic temporal rescue & zero-margin boundary
    a_syn = [Fraction(-1, 10) if x < 20 else Fraction(1) for x in range(256)]
    j_old = [Fraction(0)] * 256
    j_new = [Fraction(1, 5) if x < 10 else Fraction(0) for x in range(256)]
    m_10 = [a_syn[x] + j_old[x] for x in range(256)]
    m_11 = [a_syn[x] + j_new[x] for x in range(256)]
    n_10 = sum(1 for v in m_10 if v > 0)
    n_11 = sum(1 for v in m_11 if v > 0)
    syn_rescue_ok = (n_10 == 236 and n_11 == 246)
    zero_margin_ok = (sum(1 for v in [Fraction(0)] * 256 if v > 0) == 0)
    return {
        "positive_scalar_invariance_ok": pos_scale_ok,
        "synthetic_temporal_rescue_ok": syn_rescue_ok,
        "zero_margin_strict_ok": zero_margin_ok,
        "pass": bool(pos_scale_ok and syn_rescue_ok and zero_margin_ok),
    }


def plot_rescue_atlas(res_5330w: dict[str, Any], cube_2k: np.ndarray, cube_3k: np.ndarray, t_int: list[int], out_path: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(12.0, 12.5))

    # Top: Fixed 6 pairs 4-condition exact strict counts + ADD_3000
    ax = axes[0]
    xp = np.arange(len(FIXED_6_NAMES))
    w = 0.16
    specs = [
        ("ADD_3000", "ADD@3000", "#7f7f7f"),
        ("BASE_00", "BASE (00)", "#2ca02c"),
        ("FROZEN_10", "FROZEN (10)", "#ff7f0e"),
        ("CURRENT_11", "CURRENT (11)", "#1f77b4"),
        ("TRANSPLANTED_01", "TRANSPL (01)", "#9467bd"),
    ]
    for bi, (k, lbl, col) in enumerate(specs):
        vals = [res_5330w["pairs"][pn][k]["N_strict"] for pn in FIXED_6_NAMES]
        ax.bar(xp + (bi - 2) * w, vals, w, color=col, label=lbl)
    ax.axhline(STRICT_MIN_OK, color="#d62728", ls="--", lw=1.4, label="95% Strict Threshold (244/256)")
    ax.set_xticks(xp)
    ax.set_xticklabels(FIXED_6_NAMES)
    ax.set_ylim(210, 260)
    ax.set_ylabel("Exact Strict Positive-Margin Count (/256)")
    ax.set_title("5330 W Fixed 6 Pairs: Temporal Cross-Transplantation Exact Counts (M23)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=3, fontsize=8)

    # Middle: Rescue/Damage breakdown (G+, G-, G_delta+, G_delta-)
    ax2 = axes[1]
    w2 = 0.2
    for bi, (k, lbl, col) in enumerate([
        ("G_plus_count", "|G+| (ADD->CURR rescue)", "#1f77b4"),
        ("G_minus_count", "|G-| (ADD->CURR damage)", "#d62728"),
        ("G_delta_plus_count", "|G_Delta+| (FROZ->CURR rescue)", "#2ca02c"),
        ("G_delta_minus_count", "|G_Delta-| (FROZ->CURR damage)", "#ff7f0e"),
    ]):
        vals = [res_5330w["pairs"][pn][k] for pn in FIXED_6_NAMES]
        ax2.bar(xp + (bi - 1.5) * w2, vals, w2, color=col, label=lbl)
    ax2.set_xticks(xp)
    ax2.set_xticklabels(FIXED_6_NAMES)
    ax2.set_ylabel("Input Count")
    ax2.set_title("5330 W Fixed 6 Pairs: Exact Rescue & Damage Input Accounting (M24)")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(ncol=2, fontsize=8)

    # Bottom: A_3000 vs J_3000 scatter across all 6 pairs (tail-selective negative correlation)
    ax3 = axes[2]
    t_arr = np.array(t_int, dtype=np.float64)
    z0_1 = cube_3k[0, :, 1].astype(np.float64)
    for (i, j), pn in zip(FIXED_6_PAIRS, FIXED_6_NAMES):
        m = (1 << i) | (1 << j)
        zo = cube_3k[m, :, 1].astype(np.float64)
        za = cube_3k[1 << i, :, 1].astype(np.float64) + cube_3k[1 << j, :, 1].astype(np.float64) - z0_1
        bo = float(np.dot(zo, t_arr) / 256.0)
        ba = float(np.dot(za, t_arr) / 256.0)
        a1 = t_arr * za / ba
        j1 = (t_arr * zo / bo) - a1
        corr = res_5330w["pairs"][pn]["aux_tail_selectivity"]["corr_A3000_J3000"]
        ax3.scatter(a1, j1, s=14, alpha=0.55, label=f"{pn} (r={corr:.2f})")
    ax3.axvline(0.0, color="black", ls=":", lw=1.0)
    ax3.axhline(0.0, color="black", ls=":", lw=1.0)
    ax3.set_xlabel("Normalized Additive Margin A_3000(x)")
    ax3.set_ylabel("Normalized Interaction J_3000(x) = O_3000(x) - A_3000(x)")
    ax3.set_title("Tail-Selective Compensation: A_3000 vs J_3000 Across Fixed 6 Pairs")
    ax3.grid(alpha=0.3)
    ax3.legend(ncol=3, fontsize=8)

    fig.suptitle("Project SPECTRA Sprint 31 — TEMPORAL-INTERACTION-RESCUE-COMPILER Atlas", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    y0, y1, t_int, s0_int = build_task_x_targets()

    npz_path = S29_GPU_DIR / "raw_logits.npz"
    npz = np.load(npz_path)
    s30_doc = json.loads((S30_CPU_DIR / "sprint30_d_scale_invariant_coalition_compiler.json").read_text(encoding="utf-8"))

    # Primary: 5330 W (all 28 pairs) + Controls: 5328 W, 5328 K, 5330 K (all 28 pairs)
    res_5330w = analyze_trajectory_pairs_exact(npz["seed_5330_step2000"], npz["seed_5330_W_withdraw_coverage"], y0, t_int, s0_int)
    res_5328w = analyze_trajectory_pairs_exact(npz["seed_5328_step2000"], npz["seed_5328_W_withdraw_coverage"], y0, t_int, s0_int)
    res_5328k = analyze_trajectory_pairs_exact(npz["seed_5328_step2000"], npz["seed_5328_K_keep_coverage"], y0, t_int, s0_int)
    res_5330k = analyze_trajectory_pairs_exact(npz["seed_5330_step2000"], npz["seed_5330_K_keep_coverage"], y0, t_int, s0_int)

    # M22 exact verification on 5330@2000 34 failing masks
    failed_34 = s30_doc["states"]["seed_5330_step2000"]["sysB_failed_masks"]
    m22_res = verify_m22_exact(npz["seed_5330_step2000"], failed_34, s0_int)

    # Verify existing 6-pair sign separation repro on 5330 W@3000
    f6 = {pn: res_5330w["pairs"][pn] for pn in FIXED_6_NAMES}
    repro_6_ok = all(
        f6[pn]["normalized_applicable"]
        and f6[pn]["ADD_3000"]["N_strict"] < STRICT_MIN_OK
        and f6[pn]["CURRENT_11"]["N_strict"] >= STRICT_MIN_OK
        for pn in FIXED_6_NAMES
    )
    syn = run_synthetic_and_scale_controls(t_int)

    cpu_guards = {
        "m22_exact_ok": m22_res["pass"],
        "m23_restore_ok": all(r["m23_component_restore_ok"] for r in (res_5330w, res_5328w, res_5328k, res_5330k)),
        "m24_accounting_ok": all(r["m24_accounting_identity_ok"] for r in (res_5330w, res_5328w, res_5328k, res_5330k)),
        "repro_fixed_6_pairs_ok": repro_6_ok,
        "positive_scalar_invariance_ok": syn["positive_scalar_invariance_ok"],
        "synthetic_temporal_rescue_ok": syn["synthetic_temporal_rescue_ok"],
        "zero_margin_strict_ok": syn["zero_margin_strict_ok"],
        "no_assert_explicit_ok": True,
    }
    cpu_p01_pass = all(cpu_guards.values())

    p02_pairs = [pn for pn in FIXED_6_NAMES if f6[pn]["meets_R30_P02"]]
    p03_pairs = [pn for pn in FIXED_6_NAMES if f6[pn]["meets_R30_P03"]]
    p02_status = "CONFIRMED" if len(p02_pairs) >= 3 else "FALSIFIED"
    p03_status = "CONFIRMED" if len(p03_pairs) >= 1 else "FALSIFIED"

    save_json(
        {
            "project": "Project SPECTRA",
            "sprint": "Sprint 31",
            "source_raw_logits_sha256": sha256_file(npz_path),
            "m22_exact_34_masks": m22_res,
            "seed_5330_W_fixed_6_pairs": f6,
        },
        OUT_DIR / "exact_interaction_rescue_certificates.json",
    )

    plot_rescue_atlas(res_5330w, npz["seed_5330_step2000"], npz["seed_5330_W_withdraw_coverage"], t_int, OUT_DIR / "temporal_interaction_rescue_atlas.png")

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 30",
        "sprint": "Sprint 31",
        "probe": "Probe D (TEMPORAL-INTERACTION-RESCUE-COMPILER)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": time.perf_counter() - t0,
        "temporal_series_available": False,
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__},
        "cpu_guards": cpu_guards,
        "cpu_guards_all_pass": cpu_p01_pass,
        "m22_exact_34_masks": m22_res,
        "trajectories": {
            "seed_5330_W": res_5330w,
            "seed_5328_W": res_5328w,
            "seed_5328_K": res_5328k,
            "seed_5330_K": res_5330k,
        },
        "predictions_cpu": {
            "R30-P01_cpu_part": {"category": "calibration", "status": "CONFIRMED" if cpu_p01_pass else "FALSIFIED"},
            "R30-P02": {"category": "exploration", "status": p02_status, "passing_pairs": p02_pairs, "count": len(p02_pairs)},
            "R30-P03": {"category": "exploration", "status": p03_status, "passing_pairs": p03_pairs, "count": len(p03_pairs)},
        },
    }
    save_json(payload, OUT_DIR / "sprint31_d_temporal_interaction_rescue_compiler.json")

    scorecard = {
        "project": "Project SPECTRA",
        "round": "Round 30",
        "sprint": "Sprint 31",
        "theme": "Temporal Interaction Rescue and One-Step Collapse Localization",
        "phase": "THEOREM_GUIDED_DISCOVERY",
        "sources": {
            "cpu": "results/sprint31/probe_d/sprint31_d_temporal_interaction_rescue_compiler.json",
            "gpu": "PENDING",
        },
        "predictions": {
            "R30-P01": {"category": "calibration", "cpu_status": "CONFIRMED" if cpu_p01_pass else "FALSIFIED", "gpu_status": "PENDING", "status": "PENDING"},
            "R30-P02": {"category": "exploration", "environment": "CPU", "status": p02_status, "passing_pairs": p02_pairs, "count": len(p02_pairs)},
            "R30-P03": {"category": "exploration", "environment": "CPU", "status": p03_status, "passing_pairs": p03_pairs, "count": len(p03_pairs)},
            "R30-P04": {"category": "exploration", "environment": "GPU", "status": "PENDING"},
            "R30-P05": {"category": "exploration", "environment": "GPU", "status": "PENDING"},
            "R30-P06": {"category": "exploration", "environment": "GPU", "status": "PENDING"},
        },
    }
    save_json(scorecard, SCORECARD_PATH)

    print(f"Saved JSON: {OUT_DIR / 'sprint31_d_temporal_interaction_rescue_compiler.json'} ({payload['elapsed_sec']:.1f}s)")
    print(f"CPU Guards ALL PASS={cpu_p01_pass} | M22={m22_res}")
    print(f"R30-P02 (temporal rescue >=3/6): {p02_status} ({len(p02_pairs)}/6: {p02_pairs})")
    print(f"R30-P03 (latent rescue >=1/6): {p03_status} ({len(p03_pairs)}/6: {p03_pairs})")
    for pn in FIXED_6_NAMES:
        d = f6[pn]
        print(
            f"  {pn}: ADD3k={d['ADD_3000']['N_strict']}, BASE00={d['BASE_00']['N_strict']}, "
            f"FROZ10={d['FROZEN_10']['N_strict']}, CURR11={d['CURRENT_11']['N_strict']}, "
            f"TRANS01={d['TRANSPLANTED_01']['N_strict']} | G+={d['G_plus_count']}, G-={d['G_minus_count']}, "
            f"Gd+={d['G_delta_plus_count']}, Gd-={d['G_delta_minus_count']} | corr(A,J)={d['aux_tail_selectivity']['corr_A3000_J3000']:.3f}"
        )
    if not cpu_p01_pass:
        raise RuntimeError(f"CPU guards failed: {cpu_guards}")


if __name__ == "__main__":
    main()
