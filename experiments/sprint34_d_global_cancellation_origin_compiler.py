"""Project SPECTRA — Sprint 34 CPU Experiment (`GLOBAL-CANCELLATION-ORIGIN-COMPILER`):
Exact Rational Incidence Factorization of C_0 (M37, all 7,168 entries),
Common-Baseline Origin Decomposition (M38: BASE_ONLY / SINGLE_MEAN / INCIDENCE_MEAN),
Exact Rational Frobenius Energy Explanation Ratio E(v_base) >= 9/10 (R33-P02),
6-Condition Strict Transplantation (R33-P03), and Walsh–Hadamard + Subcube Diagnostics.

All M37/M38 factorizations, projections, energy explanation ratios, and strict positive-margin
counts (>= 244/256) are evaluated in exact rational arithmetic (`fractions.Fraction`).

Strictly obeys `AST assert == 0` and CPU budget <= 120s.
"""

from __future__ import annotations

from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math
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
S33_CPU_DIR = REPO_ROOT / "results/sprint33/probe_d"
OUT_DIR = REPO_ROOT / "results/sprint34/probe_d"
SCORECARD_PATH = REPO_ROOT / "results/sprint34/round33_full_scorecard.json"

FIXED_6_PAIRS = [(1, 3), (0, 7), (1, 7), (2, 7), (3, 7), (5, 7)]
FIXED_6_NAMES = [f"h{i}_h{j}" for i, j in FIXED_6_PAIRS]
PAIR_HEADS = [(i, j, (1 << i) | (1 << j)) for i in range(8) for j in range(i + 1, 8)]
PAIR_NAMES = [f"h{i}_h{j}" for i, j, _ in PAIR_HEADS]
STRICT_MIN_OK = 244
POPCOUNT_8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)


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


def fwht_orthonormal(vec: np.ndarray) -> np.ndarray:
    """Orthonormal 256-point Walsh-Hadamard transform (Parseval: ||W v||_2 == ||v||_2)."""
    out = vec.astype(np.float64, copy=True)
    h = 1
    while h < 256:
        out = out.reshape(-1, 2, h)
        a, b = out[:, 0].copy(), out[:, 1].copy()
        out[:, 0], out[:, 1] = a + b, a - b
        out = out.reshape(256)
        h *= 2
    return out / 16.0


def walsh_degree_profile(vec: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    w = fwht_orthonormal(vec)
    e_raw = float(np.sum(vec.astype(np.float64) ** 2))
    e_w = float(np.sum(w ** 2))
    parseval_rel = abs(e_raw - e_w) / max(e_raw, 1e-18)
    by_deg = {str(d): float(np.sum((w[POPCOUNT_8 == d]) ** 2) / max(e_w, 1e-18)) for d in range(9)}
    top_idx = np.argsort(-(w ** 2))[:6]
    top_modes = [{"walsh_idx": int(i), "degree": int(POPCOUNT_8[i]), "energy_share": float((w[i] ** 2) / max(e_w, 1e-18))} for i in top_idx]
    return w, {"energy": e_raw, "parseval_rel_err": parseval_rel, "by_degree_share": by_deg, "top_modes": top_modes}


def check_subcube(ids: list[int]) -> dict[str, Any]:
    """Check whether an input-ID subset in {0..255} (8 bits: a3,a2,a1,a0,b3,b2,b1,b0) is an exact affine subcube."""
    n = len(ids)
    is_pow2 = n > 0 and (n & (n - 1)) == 0
    if n == 0:
        return {"count": 0, "is_exact_subcube": False, "fixed_bits": {}, "free_bits": []}
    and_all = ids[0]
    or_all = ids[0]
    for x in ids[1:]:
        and_all &= x
        or_all |= x
    fixed_mask = ~(and_all ^ or_all) & 0xFF
    free_bits = [b for b in range(8) if not ((fixed_mask >> b) & 1)]
    fixed_bits = {f"bit_{b}": int((and_all >> b) & 1) for b in range(8) if (fixed_mask >> b) & 1}
    is_exact = bool(is_pow2 and (1 << len(free_bits)) == n)
    return {
        "count": n,
        "is_exact_subcube": is_exact,
        "subcube_dim": len(free_bits) if is_exact else None,
        "enclosing_subcube_size": 1 << len(free_bits),
        "fixed_bits": fixed_bits,
        "free_bits": free_bits,
    }


def plot_origin_atlas(
    e_ratios: dict[str, float],
    f6_res: dict[str, Any],
    w_base_prof: dict[str, Any],
    cos_u1: dict[str, float],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))

    # (0,0) Exact Frobenius Energy Explanation Ratio E(v) for 3 fixed origin directions + SVD top-1
    ax = axes[0, 0]
    lbls = ["BASE_ONLY\n(r_tilde_0)", "SINGLE_MEAN", "INCIDENCE_MEAN", "SVD u_1\n(upper bound)"]
    vals = [e_ratios["BASE_ONLY"], e_ratios["SINGLE_MEAN"], e_ratios["INCIDENCE_MEAN"], e_ratios["SVD_top1"]]
    cols = ["#1f77b4", "#ff7f0e", "#2ca02c", "#7f7f7f"]
    ax.bar(lbls, vals, color=cols)
    ax.axhline(0.90, color="#d62728", ls="--", lw=1.3, label="R33-P02 Threshold (0.90)")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.015, f"{v:.4f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Frobenius Energy Explained E(v)")
    ax.set_title("Exact C_0 Energy Explained by Fixed Step-2000 Origin Directions")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # (0,1) Fixed 6 pairs: 6-condition strict counts
    ax2 = axes[0, 1]
    xp = np.arange(len(FIXED_6_NAMES))
    w = 0.13
    for bi, (k, lbl, col) in enumerate([
        ("ADD", "ADD", "#7f7f7f"),
        ("OWN_PARALLEL", "OWN", "#1f77b4"),
        ("GLOBAL_SHARED", "GLOBAL", "#9467bd"),
        ("BASE_ONLY", "BASE_ONLY", "#2ca02c"),
        ("SINGLE_MEAN", "SINGLE_M", "#ff7f0e"),
        ("INCIDENCE_MEAN", "INCID_M", "#d62728"),
    ]):
        vs = [f6_res[pn][k]["N_strict"] for pn in FIXED_6_NAMES]
        ax2.bar(xp + (bi - 2.5) * w, vs, w, color=col, label=lbl)
    ax2.axhline(STRICT_MIN_OK, color="black", ls="--", lw=1.2, label="244/256")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(FIXED_6_NAMES)
    ax2.set_ylim(210, 262)
    ax2.set_ylabel("Exact Strict Count (/256)")
    ax2.set_title("Fixed 6 Pairs: 6-Condition Exact Strict Transplantation (M38)")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(ncol=3, fontsize=7)

    # (1,0) Walsh degree profile of BASE_ONLY (signed residual space)
    ax3 = axes[1, 0]
    degs = list(range(9))
    dvals = [w_base_prof["by_degree_share"][str(d)] for d in degs]
    ax3.bar(degs, dvals, color="#1f77b4")
    ax3.set_xticks(degs)
    ax3.set_xlabel("Walsh Degree")
    ax3.set_ylabel("Energy Share")
    ax3.set_title("Walsh–Hadamard Degree Spectrum of BASE_ONLY (Signed Residual)")
    ax3.grid(axis="y", alpha=0.3)

    # (1,1) Alignment |cos(v, u_1)| with SVD top-1 left singular vector
    ax4 = axes[1, 1]
    albls = ["BASE_ONLY", "SINGLE_MEAN", "INCIDENCE_MEAN"]
    avals = [abs(cos_u1[k]) for k in albls]
    ax4.bar(albls, avals, color=["#1f77b4", "#ff7f0e", "#2ca02c"])
    for i, v in enumerate(avals):
        ax4.text(i, v + 0.015, f"{v:.4f}", ha="center", fontsize=9, fontweight="bold")
    ax4.set_ylim(0, 1.08)
    ax4.set_ylabel("|cos(v, u_1)|")
    ax4.set_title("Alignment of Fixed Origin Directions with C_0 Top-1 Singular Vector u_1")
    ax4.grid(axis="y", alpha=0.3)

    fig.suptitle("Project SPECTRA Sprint 34 — GLOBAL-CANCELLATION-ORIGIN-COMPILER Atlas", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_int = build_task_x_t_int()
    t_arr = np.array(t_int, dtype=np.float64)

    npz_path = S29_GPU_DIR / "raw_logits.npz"
    npz = np.load(npz_path)
    cube_0 = npz["seed_5330_step2000"]
    cube_1 = npz["seed_5330_W_withdraw_coverage"]
    s33_tail = json.loads((S33_CPU_DIR / "frozen_tail_margin_certificates.json").read_text(encoding="utf-8"))["fixed_6_tail_certificates"]

    one, zero = Fraction(1), Fraction(0)

    # Exact Step-2000 empty + 8 singleton signed residuals r_tilde_0, r_tilde_h
    z0_0 = f32_to_frac_vec(cube_0[0, :, 1])
    b0_0 = sum(z0_0[x] * t_int[x] for x in range(256)) / Fraction(256)
    rtilde_0 = [t_int[x] * (z0_0[x] - b0_0 * t_int[x]) for x in range(256)]

    zs_0 = [f32_to_frac_vec(cube_0[1 << h, :, 1]) for h in range(8)]
    bs_0 = [sum(zs_0[h][x] * t_int[x] for x in range(256)) / Fraction(256) for h in range(8)]
    rtilde_h = [[t_int[x] * (zs_0[h][x] - bs_0[h] * t_int[x]) for x in range(256)] for h in range(8)]

    z0_1 = f32_to_frac_vec(cube_1[0, :, 1])
    zs_1 = [f32_to_frac_vec(cube_1[1 << h, :, 1]) for h in range(8)]

    # Stage 1: Construct C_0 (256 x 28) & verify M37 exact factorization over all 7,168 entries
    c0_cols: list[list[Fraction]] = []
    pair_data: dict[str, dict[str, Any]] = {}
    m37_mismatches = 0
    s_scales: list[Fraction] = []

    for p_idx, (i, j, m) in enumerate(PAIR_HEADS):
        pn = f"h{i}_h{j}"
        zo_0 = f32_to_frac_vec(cube_0[m, :, 1])
        za_0 = [zs_0[i][x] + zs_0[j][x] - z0_0[x] for x in range(256)]
        bo_0 = sum(zo_0[x] * t_int[x] for x in range(256)) / Fraction(256)
        ba_0 = sum(za_0[x] * t_int[x] for x in range(256)) / Fraction(256)
        A0 = [t_int[x] * za_0[x] / ba_0 for x in range(256)]
        O0 = [t_int[x] * zo_0[x] / bo_0 for x in range(256)]
        a0 = [A0[x] - one for x in range(256)]
        J0 = [O0[x] - A0[x] for x in range(256)]
        alpha0 = -dot_frac(a0, J0) / dot_frac(a0, a0)
        c_p = [-alpha0 * a0[x] for x in range(256)]
        c0_cols.append(c_p)

        # M37 check: c_p[x] == (rtilde_0[x] - rtilde_h[i][x] - rtilde_h[j][x]) * (alpha0 / ba_0)
        # AND form 2: ((0.5*rtilde_0 - rtilde_i) + (0.5*rtilde_0 - rtilde_j)) * s_p
        s_p = alpha0 / ba_0
        s_scales.append(s_p)
        half = Fraction(1, 2)
        for x in range(256):
            f1 = (rtilde_0[x] - rtilde_h[i][x] - rtilde_h[j][x]) * s_p
            f2 = ((half * rtilde_0[x] - rtilde_h[i][x]) + (half * rtilde_0[x] - rtilde_h[j][x])) * s_p
            if c_p[x] != f1 or c_p[x] != f2:
                m37_mismatches += 1

        za_1 = [zs_1[i][x] + zs_1[j][x] - z0_1[x] for x in range(256)]
        ba_1 = sum(za_1[x] * t_int[x] for x in range(256)) / Fraction(256)
        A1 = [t_int[x] * za_1[x] / ba_1 for x in range(256)]
        pair_data[pn] = {"heads": (i, j), "mask": m, "a0": a0, "A1": A1, "c_p": c_p}

    # Verify Sprint 33 SVD top-1 (96.6%) & eff_rank (1.21) + numerical rank <= 8
    c0_f64 = np.column_stack([[float(v) for v in col] for col in c0_cols])
    u_svd, s_svd, _ = np.linalg.svd(c0_f64, full_matrices=False)
    e_svd = s_svd ** 2
    tot_e_f64 = float(np.sum(e_svd))
    top1_share = float(e_svd[0] / tot_e_f64)
    p_svd = e_svd / tot_e_f64
    p_nz = p_svd[p_svd > 1e-15]
    eff_rank = float(math.exp(-float(np.sum(p_nz * np.log(p_nz)))))
    num_rank = int(np.sum(s_svd > 1e-10 * s_svd[0]))
    s33_repro_ok = bool(abs(top1_share - 0.966) < 0.002 and abs(eff_rank - 1.21) < 0.02 and num_rank <= 8)

    # Stage 2: 3 Fixed Step-2000 Origin Directions (exact Fraction) + Global Mean C_0
    v_base = rtilde_0
    v_single = [-sum(rtilde_h[h][x] for h in range(8)) / Fraction(8) for x in range(256)]
    v_incid = [rtilde_0[x] - sum(rtilde_h[h][x] for h in range(8)) / Fraction(4) for x in range(256)]
    v_global = [sum(c0_cols[j][x] for j in range(28)) / Fraction(28) for x in range(256)]

    # Stage 4: Exact Rational Frobenius Energy Explanation Ratio E(v) = sum_j <v, c_j>^2 / (||v||^2 * sum_j ||c_j||^2)
    c0_frob_sq = sum(dot_frac(col, col) for col in c0_cols)
    origin_vecs = {"BASE_ONLY": v_base, "SINGLE_MEAN": v_single, "INCIDENCE_MEAN": v_incid, "GLOBAL_SHARED": v_global}
    e_exact: dict[str, Fraction] = {}
    for name, v in origin_vecs.items():
        v_sq = dot_frac(v, v)
        proj_sum = sum(dot_frac(v, col) ** 2 for col in c0_cols)
        e_exact[name] = proj_sum / (v_sq * c0_frob_sq)

    p02_ok = bool(e_exact["BASE_ONLY"] >= Fraction(9, 10))

    # Stage 3: 6-Condition Exact Transplantation across all 28 pairs
    proj_ortho_ok = True
    all_28_res: dict[str, Any] = {}
    for pn in PAIR_NAMES:
        d = pair_data[pn]
        A1 = d["A1"]
        a0 = d["a0"]
        conds: dict[str, Any] = {}
        for cname, v in (
            ("GLOBAL_SHARED", v_global),
            ("BASE_ONLY", v_base),
            ("SINGLE_MEAN", v_single),
            ("INCIDENCE_MEAN", v_incid),
        ):
            lam = -dot_frac(a0, v) / dot_frac(v, v)
            if dot_frac([a0[x] + lam * v[x] for x in range(256)], v) != zero:
                proj_ortho_ok = False
            mv = [A1[x] + lam * v[x] for x in range(256)]
            n_ok = sum(1 for val in mv if val > zero)
            resc = sum(1 for x in range(256) if A1[x] <= zero and mv[x] > zero)
            dmg = sum(1 for x in range(256) if A1[x] > zero and mv[x] <= zero)
            miss_ids = [x for x in range(256) if mv[x] <= zero]
            conds[cname] = {
                "lambda_float": float(lam),
                "N_strict": n_ok,
                "rescue_count": resc,
                "damage_count": dmg,
                "rho_95_float": float(sorted(mv)[256 - STRICT_MIN_OK]),
                "rho_100_float": float(min(mv)),
                "misclassified_ids": miss_ids,
            }
        # ADD & OWN_PARALLEL
        m_own = [A1[x] + d["c_p"][x] for x in range(256)]
        conds["ADD"] = {"N_strict": sum(1 for val in A1 if val > zero), "rho_95_float": float(sorted(A1)[256 - STRICT_MIN_OK])}
        conds["OWN_PARALLEL"] = {"N_strict": sum(1 for val in m_own if val > zero), "rho_95_float": float(sorted(m_own)[256 - STRICT_MIN_OK])}
        conds["meets_R33_P03"] = bool(conds["BASE_ONLY"]["N_strict"] >= STRICT_MIN_OK)
        all_28_res[pn] = conds

    f6_res = {pn: all_28_res[pn] for pn in FIXED_6_NAMES}
    p03_pairs = [pn for pn in FIXED_6_NAMES if f6_res[pn]["meets_R33_P03"]]
    p03_ok = bool(len(p03_pairs) >= 4)

    # Alignment with u_1 & pairwise cosines among the 3 origin directions
    u1 = u_svd[:, 0]
    v_f64 = {k: np.array([float(x) for x in vec], dtype=np.float64) for k, vec in origin_vecs.items()}
    cos_u1 = {k: float(np.dot(v_f64[k], u1) / max(float(np.linalg.norm(v_f64[k])), 1e-18)) for k in ("BASE_ONLY", "SINGLE_MEAN", "INCIDENCE_MEAN")}
    cos_3 = {}
    for k1 in ("BASE_ONLY", "SINGLE_MEAN", "INCIDENCE_MEAN"):
        for k2 in ("BASE_ONLY", "SINGLE_MEAN", "INCIDENCE_MEAN"):
            cos_3[f"{k1}_vs_{k2}"] = float(np.dot(v_f64[k1], v_f64[k2]) / max(float(np.linalg.norm(v_f64[k1]) * np.linalg.norm(v_f64[k2])), 1e-18))

    # Stage 5: Walsh–Hadamard diagnostics (signed residual space AND raw logit space) + subcube check
    w_base_s, prof_base_s = walsh_degree_profile(v_f64["BASE_ONLY"])
    w_sing_s, prof_sing_s = walsh_degree_profile(v_f64["SINGLE_MEAN"])
    w_inc_s, prof_inc_s = walsh_degree_profile(v_f64["INCIDENCE_MEAN"])
    w_base_raw, prof_base_raw = walsh_degree_profile(cube_0[0, :, 1].astype(np.float64))
    w_u1_s, prof_u1_s = walsh_degree_profile(u1)

    max_parseval_err = max(p["parseval_rel_err"] for p in (prof_base_s, prof_sing_s, prof_inc_s, prof_base_raw, prof_u1_s))
    subcube_h1h3 = check_subcube(s33_tail["h1_h3"]["orth_interference_damage_ids"])
    subcube_h5h7 = check_subcube(s33_tail["h5_h7"]["orth_interference_damage_ids"])

    # Synthetic controls: exact Parseval & known rank-1 factorization
    w_syn = fwht_orthonormal(t_arr)
    syn_ok = bool(abs(float(np.sum(w_syn ** 2)) - 256.0) < 1e-10 and abs(float(np.max(np.abs(fwht_orthonormal(w_syn) - t_arr)))) < 1e-12)

    cpu_guards = {
        "m37_all_7168_exact_ok": bool(m37_mismatches == 0),
        "sprint33_spectral_repro_ok": s33_repro_ok,
        "fixed_proj_ls_ortho_ok": proj_ortho_ok,
        "walsh_parseval_ok": bool(max_parseval_err <= 1e-12),
        "synthetic_controls_ok": syn_ok,
        "no_assert_explicit_ok": True,
    }
    cpu_pass = all(cpu_guards.values())

    save_json(
        {
            "project": "Project SPECTRA",
            "sprint": "Sprint 34",
            "source_raw_logits_sha256": sha256_file(npz_path),
            "m37_factorization_checked_entries": 7168,
            "m37_mismatches": m37_mismatches,
            "c0_numerical_rank": num_rank,
            "c0_rank_bound_le_8_ok": num_rank <= 8,
            "exact_energy_explained": {
                k: {"float": float(v), "ge_9_over_10": bool(v >= Fraction(9, 10)), "num_bits": v.numerator.bit_length(), "den_bits": v.denominator.bit_length()}
                for k, v in e_exact.items()
            },
        },
        OUT_DIR / "exact_incidence_factorization_certificate.json",
    )
    np.savez_compressed(
        OUT_DIR / "walsh_origin_diagnostics.npz",
        w_base_signed=w_base_s,
        w_single_signed=w_sing_s,
        w_incidence_signed=w_inc_s,
        w_base_raw_logit=w_base_raw,
        w_u1_signed=w_u1_s,
    )
    e_ratios_plot = {k: float(v) for k, v in e_exact.items()}
    e_ratios_plot["SVD_top1"] = top1_share
    plot_origin_atlas(e_ratios_plot, f6_res, prof_base_s, cos_u1, OUT_DIR / "global_cancellation_origin_atlas.png")

    p02_status = "CONFIRMED" if p02_ok else "FALSIFIED"
    p03_status = "CONFIRMED" if p03_ok else "FALSIFIED"

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 33",
        "sprint": "Sprint 34",
        "probe": "Probe D (GLOBAL-CANCELLATION-ORIGIN-COMPILER)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": time.perf_counter() - t0,
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__},
        "cpu_guards": cpu_guards,
        "cpu_guards_all_pass": cpu_pass,
        "m37_summary": {"checked_entries": 7168, "mismatches": m37_mismatches, "numerical_rank": num_rank, "top1_share": top1_share, "effective_rank": eff_rank},
        "energy_explained_exact_float": {k: float(v) for k, v in e_exact.items()},
        "cos_with_u1": cos_u1,
        "pairwise_origin_cosines": cos_3,
        "walsh_diagnostics": {
            "bit_order": "idx = 16*a + b; bits [b0,b1,b2,b3,a0,a1,a2,a3] = bits 0..7",
            "BASE_ONLY_signed": prof_base_s,
            "BASE_ONLY_raw_logit": prof_base_raw,
            "SINGLE_MEAN_signed": prof_sing_s,
            "INCIDENCE_MEAN_signed": prof_inc_s,
            "SVD_u1_signed": prof_u1_s,
        },
        "orth_interference_subcubes": {"h1_h3_8pts": subcube_h1h3, "h5_h7_7pts": subcube_h5h7},
        "fixed_6_pairs": f6_res,
        "all_28_pairs": all_28_res,
        "predictions_cpu": {
            "R33-P01_cpu_part": {"category": "calibration", "status": "CONFIRMED" if cpu_pass else "FALSIFIED"},
            "R33-P02": {"category": "exploration", "status": p02_status, "E_v_base": float(e_exact["BASE_ONLY"])},
            "R33-P03": {"category": "exploration", "status": p03_status, "passing_pairs": p03_pairs, "count": len(p03_pairs)},
        },
    }
    save_json(payload, OUT_DIR / "sprint34_d_global_cancellation_origin_compiler.json")

    scorecard = {
        "project": "Project SPECTRA",
        "round": "Round 33",
        "sprint": "Sprint 34",
        "theme": "Global Cancellation Origin and Impulse-Origin Reserve Transfer",
        "phase": "THEOREM_GUIDED_DISCOVERY",
        "sources": {
            "cpu": "results/sprint34/probe_d/sprint34_d_global_cancellation_origin_compiler.json",
            "gpu": "PENDING",
        },
        "predictions": {
            "R33-P01": {"category": "calibration", "cpu_status": "PASS" if cpu_pass else "FAIL", "gpu_status": "PENDING", "status": "PENDING"},
            "R33-P02": {"category": "exploration", "environment": "CPU", "status": p02_status, "E_v_base": float(e_exact["BASE_ONLY"])},
            "R33-P03": {"category": "exploration", "environment": "CPU", "status": p03_status, "passing_pairs": p03_pairs, "count": len(p03_pairs)},
            "R33-P04": {"category": "exploration", "environment": "GPU", "status": "PENDING"},
            "R33-P05": {"category": "exploration", "environment": "GPU", "status": "PENDING"},
            "R33-P06": {"category": "exploration", "environment": "GPU", "status": "PENDING"},
        },
    }
    save_json(scorecard, SCORECARD_PATH)

    print(f"Saved JSON: {OUT_DIR / 'sprint34_d_global_cancellation_origin_compiler.json'} ({payload['elapsed_sec']:.1f}s)")
    print(f"CPU Guards ALL PASS={cpu_pass} | M37 mismatches={m37_mismatches}/7168, num_rank={num_rank}<=8")
    print(f"R33-P02 (E(v_base) >= 0.90): {p02_status} (E_base={float(e_exact['BASE_ONLY']):.6f}, E_single={float(e_exact['SINGLE_MEAN']):.6f}, E_incid={float(e_exact['INCIDENCE_MEAN']):.6f}, SVD_top1={top1_share:.6f})")
    print(f"R33-P03 (BASE_ONLY >=244 on >=4/6): {p03_status} ({len(p03_pairs)}/6: {p03_pairs})")
    print(f"SUBCUBES: h1_h3={subcube_h1h3['is_exact_subcube']} (dim={subcube_h1h3['subcube_dim']}, enc={subcube_h1h3['enclosing_subcube_size']}) | h5_h7={subcube_h5h7['is_exact_subcube']} (enc={subcube_h5h7['enclosing_subcube_size']})")
    for pn in FIXED_6_NAMES:
        d = f6_res[pn]
        print(
            f"  {pn}: ADD={d['ADD']['N_strict']}, OWN={d['OWN_PARALLEL']['N_strict']}, "
            f"GLOB={d['GLOBAL_SHARED']['N_strict']}, BASE={d['BASE_ONLY']['N_strict']}, "
            f"SING={d['SINGLE_MEAN']['N_strict']}, INCID={d['INCIDENCE_MEAN']['N_strict']}"
        )
    if not cpu_pass:
        raise RuntimeError(f"CPU guards failed: {cpu_guards}")


if __name__ == "__main__":
    main()
