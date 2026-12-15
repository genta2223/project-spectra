"""Project SPECTRA — Sprint 33 CPU Experiment (`SHARED-TAIL-CANCELLATION-COMPILER`):
Exact Rational Leave-One-Pair-Out (LOO) Shared Head Cancellation (M36),
Frozen Tail Margin & Orthogonal Interference Certification (M31..M33),
and All-28-Pair Cancellation Spectral Geometry on `5330 W`.

All M31..M33 / M36 projections, least-squares orthogonality checks, and 6-condition strict
positive-margin counts (>= 244/256) are evaluated in exact rational arithmetic (`fractions.Fraction`).
SVD / cosine diagnostics use float64.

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
OUT_DIR = REPO_ROOT / "results/sprint33/probe_d"
SCORECARD_PATH = REPO_ROOT / "results/sprint33/round32_full_scorecard.json"

FIXED_6_PAIRS = [(1, 3), (0, 7), (1, 7), (2, 7), (3, 7), (5, 7)]
FIXED_6_NAMES = [f"h{i}_h{j}" for i, j in FIXED_6_PAIRS]
FIXED_5_H7_NAMES = ["h0_h7", "h1_h7", "h2_h7", "h3_h7", "h5_h7"]
PAIR_HEADS = [(i, j, (1 << i) | (1 << j)) for i in range(8) for j in range(i + 1, 8)]
PAIR_NAMES = [f"h{i}_h{j}" for i, j, _ in PAIR_HEADS]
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


def vec_avg_frac(vecs: list[list[Fraction]]) -> list[Fraction]:
    n = Fraction(len(vecs))
    return [sum(v[x] for v in vecs) / n for x in range(len(vecs[0]))]


def spectral_summary(mat: np.ndarray) -> dict[str, Any]:
    s = np.linalg.svd(mat, compute_uv=False)
    e = s ** 2
    tot = float(np.sum(e))
    p = e / max(tot, 1e-18)
    p_nz = p[p > 1e-15]
    eff_rank = float(math.exp(-float(np.sum(p_nz * np.log(p_nz))))) if len(p_nz) > 0 else 0.0
    return {
        "singular_values_top8": [float(v) for v in s[:8]],
        "top1_energy_share": float(e[0] / max(tot, 1e-18)) if len(e) > 0 else 0.0,
        "effective_rank": eff_rank,
    }


def plot_shared_atlas(
    cos_mat: np.ndarray,
    f5_res: dict[str, Any],
    sv_all: list[float],
    tail_certs: dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.0))

    # (0,0) All-28-pair cancellation cosine similarity matrix
    ax = axes[0, 0]
    im = ax.imshow(cos_mat, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    ax.set_title("All 28 Pairs: Initial Parallel Cancellation Cosine Similarity")
    ax.set_xlabel("Pair Index (0..27)")
    ax.set_ylabel("Pair Index (0..27)")
    fig.colorbar(im, ax=ax, fraction=0.046)

    # (0,1) Fixed 5 h7 pairs: ADD vs OWN vs SHARED_HEAD vs NONSHARED_HEAD
    ax2 = axes[0, 1]
    xp = np.arange(len(FIXED_5_H7_NAMES))
    w = 0.2
    for bi, (k, lbl, col) in enumerate([
        ("ADD", "ADD@3000", "#7f7f7f"),
        ("OWN_PARALLEL", "OWN_PARALLEL", "#1f77b4"),
        ("SHARED_HEAD", "SHARED_HEAD (LOO)", "#2ca02c"),
        ("NONSHARED_HEAD", "NONSHARED_HEAD", "#d62728"),
    ]):
        vals = [f5_res[pn][k]["N_strict"] for pn in FIXED_5_H7_NAMES]
        ax2.bar(xp + (bi - 1.5) * w, vals, w, color=col, label=lbl)
    ax2.axhline(STRICT_MIN_OK, color="black", ls="--", lw=1.2, label="95% Strict (244)")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(FIXED_5_H7_NAMES)
    ax2.set_ylim(200, 262)
    ax2.set_ylabel("Exact Strict Count (/256)")
    ax2.set_title("Fixed 5 h7 Pairs: LOO SHARED_HEAD vs NONSHARED_HEAD (M36)")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=7.5)

    # (1,0) Singular value spectrum of C_0 (256 x 28)
    ax3 = axes[1, 0]
    ax3.plot(range(1, len(sv_all) + 1), sv_all, "-o", color="#1f77b4", lw=2.0, ms=4)
    ax3.set_xlabel("Singular Value Index")
    ax3.set_ylabel("Singular Value")
    ax3.set_title("Singular Value Spectrum of C_0 (256 x 28)")
    ax3.grid(alpha=0.3)

    # (1,1) Shared approx error ||delta_p||_inf vs rescue margin mu_rescue
    ax4 = axes[1, 1]
    x5 = np.arange(len(FIXED_5_H7_NAMES))
    d_inf = [f5_res[pn]["shared_approx_err_linf_float"] for pn in FIXED_5_H7_NAMES]
    mu_r = [tail_certs[pn]["mu_rescue_float"] for pn in FIXED_5_H7_NAMES]
    ax4.bar(x5 - 0.18, mu_r, 0.36, color="#2ca02c", label="mu_rescue (OWN_PARALLEL)")
    ax4.bar(x5 + 0.18, d_inf, 0.36, color="#ff7f0e", label="||c_{p,H} - c_p||_inf")
    ax4.set_xticks(x5)
    ax4.set_xticklabels(FIXED_5_H7_NAMES)
    ax4.set_ylabel("Normalized Margin Scale")
    ax4.set_title("Rescue Margin mu_rescue vs LOO Shared Approximation Error")
    ax4.grid(axis="y", alpha=0.3)
    ax4.legend(fontsize=8)

    fig.suptitle("Project SPECTRA Sprint 33 — SHARED-TAIL-CANCELLATION-COMPILER Atlas", fontsize=12, fontweight="bold")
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
    cube_0 = npz["seed_5330_step2000"]
    cube_1 = npz["seed_5330_W_withdraw_coverage"]

    z0_0 = f32_to_frac_vec(cube_0[0, :, 1])
    z0_1 = f32_to_frac_vec(cube_1[0, :, 1])
    zs_0 = [f32_to_frac_vec(cube_0[1 << h, :, 1]) for h in range(8)]
    zs_1 = [f32_to_frac_vec(cube_1[1 << h, :, 1]) for h in range(8)]

    one = Fraction(1)
    zero = Fraction(0)

    # Stage 1: Compute exact A0, O0, A1, O1, a0, a1, J0, J1, c_p = J_par0, J_perp0 for all 28 pairs
    pair_exact: dict[str, dict[str, Any]] = {}
    for i, j, m in PAIR_HEADS:
        pn = f"h{i}_h{j}"
        zo_0 = f32_to_frac_vec(cube_0[m, :, 1])
        zo_1 = f32_to_frac_vec(cube_1[m, :, 1])
        za_0 = [zs_0[i][x] + zs_0[j][x] - z0_0[x] for x in range(256)]
        za_1 = [zs_1[i][x] + zs_1[j][x] - z0_1[x] for x in range(256)]

        bo_0 = sum(zo_0[x] * t_int[x] for x in range(256)) / Fraction(256)
        ba_0 = sum(za_0[x] * t_int[x] for x in range(256)) / Fraction(256)
        bo_1 = sum(zo_1[x] * t_int[x] for x in range(256)) / Fraction(256)
        ba_1 = sum(za_1[x] * t_int[x] for x in range(256)) / Fraction(256)

        A0 = [t_int[x] * za_0[x] / ba_0 for x in range(256)]
        O0 = [t_int[x] * zo_0[x] / bo_0 for x in range(256)]
        A1 = [t_int[x] * za_1[x] / ba_1 for x in range(256)]
        O1 = [t_int[x] * zo_1[x] / bo_1 for x in range(256)]

        a0 = [A0[x] - one for x in range(256)]
        a1 = [A1[x] - one for x in range(256)]
        J0 = [O0[x] - A0[x] for x in range(256)]
        J1 = [O1[x] - A1[x] for x in range(256)]
        alpha0 = -dot_frac(a0, J0) / dot_frac(a0, a0)
        c_p = [-alpha0 * a0[x] for x in range(256)]
        j_perp0 = [J0[x] - c_p[x] for x in range(256)]

        pair_exact[pn] = {
            "heads": (i, j),
            "mask": m,
            "A0": A0, "O0": O0, "A1": A1, "O1": O1,
            "a0": a0, "a1": a1, "J0": J0, "J1": J1,
            "alpha0": alpha0, "c_p": c_p, "j_perp0": j_perp0,
        }

    # Verify Sprint 32 exact 6-pair totals: ADD=1402, PAR=1536, ORTH=1374, FROZ=1521, CURR=1528
    tot_a = sum(sum(1 for v in pair_exact[pn]["A1"] if v > zero) for pn in FIXED_6_NAMES)
    tot_p = sum(sum(1 for x in range(256) if pair_exact[pn]["A1"][x] + pair_exact[pn]["c_p"][x] > zero) for pn in FIXED_6_NAMES)
    tot_q = sum(sum(1 for x in range(256) if pair_exact[pn]["A1"][x] + pair_exact[pn]["j_perp0"][x] > zero) for pn in FIXED_6_NAMES)
    tot_f = sum(sum(1 for x in range(256) if pair_exact[pn]["A1"][x] + pair_exact[pn]["J0"][x] > zero) for pn in FIXED_6_NAMES)
    tot_c = sum(sum(1 for v in pair_exact[pn]["O1"] if v > zero) for pn in FIXED_6_NAMES)
    s32_repro_ok = (tot_a == 1402 and tot_p == 1536 and tot_q == 1374 and tot_f == 1521 and tot_c == 1528)

    # Stage 2: C_0 (256 x 28) spectral & cosine diagnosis (float64)
    c_mat = np.column_stack([[float(v) for v in pair_exact[pn]["c_p"]] for pn in PAIR_NAMES])
    norms = np.linalg.norm(c_mat, axis=0, keepdims=True)
    c_unit = c_mat / np.maximum(norms, 1e-18)
    cos_mat = c_unit.T @ c_unit

    all_cos, same_cos, disj_cos = [], [], []
    for idx1 in range(28):
        h1 = set(pair_exact[PAIR_NAMES[idx1]]["heads"])
        for idx2 in range(idx1 + 1, 28):
            h2 = set(pair_exact[PAIR_NAMES[idx2]]["heads"])
            val = float(cos_mat[idx1, idx2])
            all_cos.append(val)
            if h1 & h2:
                same_cos.append(val)
            else:
                disj_cos.append(val)

    sv_all_full = [float(v) for v in np.linalg.svd(c_mat, compute_uv=False)]
    spec_all28 = spectral_summary(c_mat)
    h7_5_cols = [PAIR_NAMES.index(pn) for pn in FIXED_5_H7_NAMES]
    h7_7_cols = [idx for idx, pn in enumerate(PAIR_NAMES) if 7 in pair_exact[pn]["heads"]]
    spec_h7_5 = spectral_summary(c_mat[:, h7_5_cols])
    spec_h7_7 = spectral_summary(c_mat[:, h7_7_cols])

    # Stage 3, 4, 5: LOO Shared Cancellation (M36) & Tail Margin Certificates (M31..M33)
    m36_ls_ortho_ok = True
    m36_target_excluded_ok = True
    m31_m33_ok = True

    shared_results: dict[str, Any] = {}
    tail_certs: dict[str, Any] = {}

    for pn in PAIR_NAMES:
        d = pair_exact[pn]
        i, j = d["heads"]
        # For h7 pairs, reference head is 7; for non-h7 pairs, use first head i deterministically (no best-of-two!)
        ref_h = 7 if (7 in (i, j)) else i
        same_head_others = [q for q in PAIR_NAMES if (ref_h in pair_exact[q]["heads"]) and (q != pn)]
        non_head_pairs = [q for q in PAIR_NAMES if ref_h not in pair_exact[q]["heads"]]
        if pn in same_head_others or pn in non_head_pairs or len(same_head_others) != 6 or len(non_head_pairs) != 21:
            m36_target_excluded_ok = False

        v_H = vec_avg_frac([pair_exact[q]["c_p"] for q in same_head_others])
        v_N = vec_avg_frac([pair_exact[q]["c_p"] for q in non_head_pairs])

        lam_H = -dot_frac(d["a0"], v_H) / dot_frac(v_H, v_H)
        lam_N = -dot_frac(d["a0"], v_N) / dot_frac(v_N, v_N)
        c_pH = [lam_H * v_H[x] for x in range(256)]
        c_pN = [lam_N * v_N[x] for x in range(256)]

        # Exact least-squares orthogonality check: <a_{p,0} + c_{p,H}, v_H> == 0 and same for v_N
        res_H = [d["a0"][x] + c_pH[x] for x in range(256)]
        res_N = [d["a0"][x] + c_pN[x] for x in range(256)]
        if dot_frac(res_H, v_H) != zero or dot_frac(res_N, v_N) != zero:
            m36_ls_ortho_ok = False

        A1 = d["A1"]
        m_P = [A1[x] + d["c_p"][x] for x in range(256)]
        m_H = [A1[x] + c_pH[x] for x in range(256)]
        m_N = [A1[x] + c_pN[x] for x in range(256)]
        m_F = [A1[x] + d["J0"][x] for x in range(256)]
        m_C = d["O1"]

        def cond_info(mv: list[Fraction]) -> dict[str, Any]:
            n_ok = sum(1 for v in mv if v > zero)
            resc = sum(1 for x in range(256) if A1[x] <= zero and mv[x] > zero)
            dmg = sum(1 for x in range(256) if A1[x] > zero and mv[x] <= zero)
            nr95 = sorted(mv)[256 - STRICT_MIN_OK]
            return {"N_strict": n_ok, "rescue_count": resc, "damage_count": dmg, "norm_rho_95_float": float(nr95)}

        st_A, st_P, st_H, st_N, st_F, st_C = (cond_info(mv) for mv in (A1, m_P, m_H, m_N, m_F, m_C))
        delta_linf = max(abs(c_pH[x] - d["c_p"][x]) for x in range(256))

        shared_results[pn] = {
            "heads": [i, j],
            "ref_head": ref_h,
            "is_fixed_5_h7": pn in FIXED_5_H7_NAMES,
            "lambda_H_float": float(lam_H),
            "lambda_N_float": float(lam_N),
            "shared_approx_err_linf_float": float(delta_linf),
            "ADD": st_A,
            "OWN_PARALLEL": st_P,
            "SHARED_HEAD": st_H,
            "NONSHARED_HEAD": st_N,
            "FULL_FROZEN": st_F,
            "CURRENT": st_C,
            "N_H_minus_N_N": st_H["N_strict"] - st_N["N_strict"],
            "meets_R32_P02": bool(st_H["N_strict"] >= STRICT_MIN_OK),
            "meets_R32_P03": bool((st_H["N_strict"] - st_N["N_strict"]) >= 8),
        }

        if pn in FIXED_6_NAMES:
            e_a = [x for x in range(256) if A1[x] <= zero]
            non_ea = [x for x in range(256) if A1[x] > zero]
            # M31 exact verification on E_A
            for x in e_a:
                lhs_m31 = m_P[x] > zero
                rhs_m31 = (d["alpha0"] * d["a0"][x]) < (d["a1"][x] + one)
                if lhs_m31 != rhs_m31:
                    m31_m33_ok = False
            # M32 margins
            mu_rescue = min(m_P[x] for x in e_a)
            mu_safe = min(m_P[x] for x in non_ea)
            rho_p_95 = sorted(m_P)[256 - STRICT_MIN_OK]
            rho_p_100 = min(m_P)
            # M33 orthogonal interference on m_P > 0
            orth_dmg_ids = [x for x in range(256) if m_P[x] > zero and m_F[x] <= zero]
            for x in orth_dmg_ids:
                if not (d["j_perp0"][x] <= -m_P[x]):
                    m31_m33_ok = False
            # Aux Gemini: tail sign-agreement & min cancellation ratio on E_A
            sign_agree = sum(1 for x in e_a if d["a0"][x] < zero and d["a1"][x] < zero)
            min_cancel_ratio = min(float((d["alpha0"] * d["a0"][x]) / d["a1"][x]) for x in e_a)
            tail_certs[pn] = {
                "E_A_count": len(e_a),
                "rho_P_95_float": float(rho_p_95),
                "rho_P_100_float": float(rho_p_100),
                "mu_rescue_float": float(mu_rescue),
                "mu_safe_float": float(mu_safe),
                "orth_interference_damage_count": len(orth_dmg_ids),
                "orth_interference_damage_ids": orth_dmg_ids,
                "tail_sign_agreement_rate": float(sign_agree / len(e_a)),
                "tail_min_cancellation_ratio": min_cancel_ratio,
            }

    # Verify exact 15 orthogonal interference damages across fixed 6 pairs
    tot_orth_dmg = sum(v["orth_interference_damage_count"] for v in tail_certs.values())
    if tot_orth_dmg != 15:
        m31_m33_ok = False

    # Synthetic LOO control: identical shared direction across 6 peers -> exact recovery (delta_linf == 0)
    v_syn = [Fraction(i - 128, 100) for i in range(256)]
    a_syn = [-v_syn[i] for i in range(256)]
    lam_syn = -dot_frac(a_syn, v_syn) / dot_frac(v_syn, v_syn)
    syn_ok = (lam_syn == Fraction(1)) and all((a_syn[i] + lam_syn * v_syn[i]) == zero for i in range(256))

    cpu_guards = {
        "sprint32_6pair_repro_ok": s32_repro_ok,
        "m31_m33_exact_ok": m31_m33_ok,
        "m36_ls_ortho_ok": m36_ls_ortho_ok,
        "m36_target_excluded_ok": m36_target_excluded_ok,
        "synthetic_loo_control_ok": syn_ok,
        "no_assert_explicit_ok": True,
    }
    cpu_pass = all(cpu_guards.values())

    f5 = {pn: shared_results[pn] for pn in FIXED_5_H7_NAMES}
    p02_pairs = [pn for pn in FIXED_5_H7_NAMES if f5[pn]["meets_R32_P02"]]
    p03_pairs = [pn for pn in FIXED_5_H7_NAMES if f5[pn]["meets_R32_P03"]]
    p02_status = "CONFIRMED" if len(p02_pairs) >= 3 else "FALSIFIED"
    p03_status = "CONFIRMED" if len(p03_pairs) >= 3 else "FALSIFIED"

    save_json(
        {
            "project": "Project SPECTRA",
            "sprint": "Sprint 33",
            "source_raw_logits_sha256": sha256_file(npz_path),
            "fixed_5_h7_pairs": f5,
            "h1_h3_control": shared_results["h1_h3"],
        },
        OUT_DIR / "exact_shared_cancellation_certificates.json",
    )
    save_json(
        {
            "project": "Project SPECTRA",
            "sprint": "Sprint 33",
            "total_orth_interference_damages": tot_orth_dmg,
            "fixed_6_tail_certificates": tail_certs,
        },
        OUT_DIR / "frozen_tail_margin_certificates.json",
    )
    plot_shared_atlas(cos_mat, f5, sv_all_full, tail_certs, OUT_DIR / "shared_tail_cancellation_atlas.png")

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 32",
        "sprint": "Sprint 33",
        "probe": "Probe D (SHARED-TAIL-CANCELLATION-COMPILER)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": time.perf_counter() - t0,
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__},
        "cpu_guards": cpu_guards,
        "cpu_guards_all_pass": cpu_pass,
        "spectral_geometry": {
            "all_28_pairs": spec_all28,
            "h7_fixed_5_pairs": spec_h7_5,
            "h7_all_7_pairs": spec_h7_7,
            "cosine_mean_all": float(np.mean(all_cos)),
            "cosine_mean_same_head": float(np.mean(same_cos)),
            "cosine_mean_disjoint_head": float(np.mean(disj_cos)),
        },
        "fixed_5_h7_pairs": f5,
        "all_28_pairs": shared_results,
        "fixed_6_tail_certificates": tail_certs,
        "predictions_cpu": {
            "R32-P01_cpu_part": {"category": "calibration", "status": "CONFIRMED" if cpu_pass else "FALSIFIED"},
            "R32-P02": {"category": "exploration", "status": p02_status, "passing_pairs": p02_pairs, "count": len(p02_pairs)},
            "R32-P03": {"category": "exploration", "status": p03_status, "passing_pairs": p03_pairs, "count": len(p03_pairs)},
        },
    }
    save_json(payload, OUT_DIR / "sprint33_d_shared_tail_cancellation_compiler.json")

    scorecard = {
        "project": "Project SPECTRA",
        "round": "Round 32",
        "sprint": "Sprint 33",
        "theme": "Shared Tail Cancellation and Prospective Impulse-Memory Transfer",
        "phase": "THEOREM_GUIDED_DISCOVERY",
        "sources": {
            "cpu": "results/sprint33/probe_d/sprint33_d_shared_tail_cancellation_compiler.json",
            "gpu": "PENDING",
        },
        "predictions": {
            "R32-P01": {"category": "calibration", "cpu_status": "PASS" if cpu_pass else "FAIL", "gpu_status": "PENDING", "status": "PENDING"},
            "R32-P02": {"category": "exploration", "environment": "CPU", "status": p02_status, "passing_pairs": p02_pairs, "count": len(p02_pairs)},
            "R32-P03": {"category": "exploration", "environment": "CPU", "status": p03_status, "passing_pairs": p03_pairs, "count": len(p03_pairs)},
            "R32-P04": {"category": "exploration", "environment": "GPU", "status": "PENDING"},
            "R32-P05": {"category": "exploration", "environment": "GPU", "status": "PENDING"},
            "R32-P06": {"category": "exploration", "environment": "GPU", "status": "PENDING"},
        },
    }
    save_json(scorecard, SCORECARD_PATH)

    print(f"Saved JSON: {OUT_DIR / 'sprint33_d_shared_tail_cancellation_compiler.json'} ({payload['elapsed_sec']:.1f}s)")
    print(f"CPU Guards ALL PASS={cpu_pass} | orth_dmg={tot_orth_dmg}")
    print(f"R32-P02 (SHARED_HEAD >=244 on >=3/5): {p02_status} ({len(p02_pairs)}/5: {p02_pairs})")
    print(f"R32-P03 (N_H - N_N >=8 on >=3/5): {p03_status} ({len(p03_pairs)}/5: {p03_pairs})")
    print(
        f"SPECTRAL: all28 top1={spec_all28['top1_energy_share']:.3f} (eff_rank={spec_all28['effective_rank']:.2f}) | "
        f"h7_5 top1={spec_h7_5['top1_energy_share']:.3f} | h7_7 top1={spec_h7_7['top1_energy_share']:.3f} | "
        f"cos(same/disj)={np.mean(same_cos):.3f}/{np.mean(disj_cos):.3f}"
    )
    for pn in FIXED_5_H7_NAMES:
        d = f5[pn]
        tc = tail_certs[pn]
        print(
            f"  {pn}: ADD={d['ADD']['N_strict']}, OWN={d['OWN_PARALLEL']['N_strict']}, "
            f"SHARED_H={d['SHARED_HEAD']['N_strict']}, NONSHARED={d['NONSHARED_HEAD']['N_strict']} "
            f"(dH-N={d['N_H_minus_N_N']:+d}) | mu_resc={tc['mu_rescue_float']:.3f}, d_inf={d['shared_approx_err_linf_float']:.3f}"
        )
    if not cpu_pass:
        raise RuntimeError(f"CPU guards failed: {cpu_guards}")


if __name__ == "__main__":
    main()
