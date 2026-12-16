"""Project SPECTRA — Sprint 39 CPU Experiment (`COMMON-DESCENT-CERTIFICATE-COMPILER`):
Stage 0: Prior-Exposure Audit of Sprint 36-38 JSON/NPZ (`prediction_prior_exposure_audit.json`),
Stage 1-3 (Phase A): M68..M70 Exact Common-Descent Convex Hull Dual Certificates (`Gamma_*`,
                     `Gamma_mean`, `R_mean`, `Gamma_eq`, support set, KKT upper/lower bound gap <= 1e-7),
                     R38-P02 Scoring, & Gemini Aux 2-Block Cosine Analysis on `5332_W`,
Stage 4 (Phase B): Synthetic 4 Controls + Automatic M71/M72 Module-Constrained Descent Certificates
                   and R38-P03 Scoring (when Sprint 39 GPU `module_gradient_gram_matrices.npz` exists;
                   strictly `PENDING_GPU_MODULE_GRAM` in Phase A with zero interpolation).

Strictly obeys `AST assert == 0`, `actual_parameter_perturbations == 0`, `optimizer_steps == 0`,
zero diagonal regularization, and CPU budget <= 120s.
"""

from __future__ import annotations

from datetime import datetime, timezone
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

S36_GPU_DIR = REPO_ROOT / "results/sprint36_colab/probe_d"
S37_GPU_DIR = REPO_ROOT / "results/sprint37_colab/probe_d"
S38_GPU_DIR = REPO_ROOT / "results/sprint38_colab/probe_d"
S39_GPU_DIR = REPO_ROOT / "results/sprint39_colab/probe_d"
OUT_DIR = REPO_ROOT / "results/sprint39/probe_d"
SCORECARD_PATH = REPO_ROOT / "results/sprint39/round38_full_scorecard.json"

MODEL_KEYS = [
    "seed_5331_K_step3000",
    "seed_5331_W_step3000",
    "seed_5332_K_step3000",
    "seed_5332_W_step3000",
]
MOD_NAMES = ["EMBED_LN", "MLP", "ATTN"]


def collect_json_leaf_keys(obj: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(k)
            if isinstance(v, (dict, list)):
                keys |= collect_json_leaf_keys(v)
    elif isinstance(obj, list):
        for item in obj[:5]:
            keys |= collect_json_leaf_keys(item)
    return keys


def run_stage0_prior_exposure_audit() -> dict[str, Any]:
    k_all: set[str] = set()
    for p in (
        S36_GPU_DIR / "colab_sprint36_d_results.json",
        S37_GPU_DIR / "colab_sprint37_d_results.json",
        S38_GPU_DIR / "colab_sprint38_d_results.json",
    ):
        k_all |= collect_json_leaf_keys(json.loads(p.read_text(encoding="utf-8")))

    checks = {
        "R38-P02_R_mean_Gamma_star": [k for k in ("Gamma_star", "R_mean", "Gamma_mean") if k in k_all],
        "R38-P03_C_mod_module_Gram": [k for k in ("C_mod", "Gamma_E", "Gamma_M", "Gamma_A") if k in k_all],
        "R38-P04_q_E_module_JVP": [k for k in ("q_E", "T_E", "EMBED_LN_COMPONENT") if k in k_all],
        "R38-P05_L_A_ATTN_amplification": [k for k in ("L_A", "q_A", "ATTN_COMPONENT") if k in k_all],
        "R38-P06_I_tan_cross_module": [k for k in ("I_tan", "cross_module_energy") if k in k_all],
    }
    all_unexposed = all(len(v) == 0 for v in checks.values())
    return {
        "schema_version": "1.0",
        "sprint": "Sprint 39",
        "round": "Round 38",
        "audited_files": [
            "results/sprint36_colab/probe_d/colab_sprint36_d_results.json",
            "results/sprint37_colab/probe_d/colab_sprint37_d_results.json",
            "results/sprint38_colab/probe_d/colab_sprint38_d_results.json",
        ],
        "prediction_checks": {k: {"found_keys": v, "prior_exposed": len(v) > 0} for k, v in checks.items()},
        "all_R38_P02_to_P06_unexposed": all_unexposed,
    }


def solve_simplex_qp_certified(gram: np.ndarray) -> dict[str, Any]:
    """Solve min_{p in Delta_n} p^T G p without ANY diagonal regularization.
    Uses exact enumeration over all 2^n - 1 non-empty supports + Away-Step Frank-Wolfe fallback for singular faces.
    Returns primal p, certified upper/lower bounds [lb, ub] on Gamma_* = sqrt(min p^T G p), and KKT gap.
    """
    G = 0.5 * (gram.astype(np.float64) + gram.astype(np.float64).T)
    n = G.shape[0]
    best_p = np.ones(n, dtype=np.float64) / n
    best_val = max(0.0, float(best_p @ G @ best_p))

    # 1) Exact KKT solve over all 2^n - 1 non-empty supports
    for mask in range(1, 1 << n):
        idx = [i for i in range(n) if (mask >> i) & 1]
        k = len(idx)
        sub = G[np.ix_(idx, idx)]
        kkt = np.zeros((k + 1, k + 1), dtype=np.float64)
        kkt[:k, :k] = sub
        kkt[:k, k] = 1.0
        kkt[k, :k] = 1.0
        rhs = np.zeros(k + 1, dtype=np.float64)
        rhs[k] = 1.0
        try:
            if np.linalg.cond(kkt) > 1e12:
                continue
            sol = np.linalg.solve(kkt, rhs)
            p_sub = sol[:k]
            if np.min(p_sub) >= -1e-11:
                p_sub = np.maximum(p_sub, 0.0)
                s = float(np.sum(p_sub))
                if s > 0.0:
                    p = np.zeros(n, dtype=np.float64)
                    p[idx] = p_sub / s
                    val = max(0.0, float(p @ G @ p))
                    if val < best_val:
                        best_val = val
                        best_p = p
        except np.linalg.LinAlgError:
            continue

    # 2) Away-Step Frank-Wolfe on Delta_n (singular-safe, zero diagonal regularization)
    for p_init in (best_p.copy(), np.ones(n, dtype=np.float64) / n):
        p = p_init
        for _ in range(2500):
            grad = G @ p
            fw_idx = int(np.argmin(grad))
            active = np.where(p > 1e-14)[0]
            if len(active) == 0:
                break
            aw_idx = int(active[np.argmax(grad[active])])
            d_fw = np.zeros(n, dtype=np.float64)
            d_fw[fw_idx] = 1.0
            d_fw -= p
            gap_fw = float(-grad @ d_fw)
            if gap_fw <= 1e-15:
                break
            d_aw = p.copy()
            d_aw[aw_idx] -= 1.0
            gap_aw = float(-grad @ d_aw)
            if gap_fw >= gap_aw or p[aw_idx] >= 1.0 - 1e-15:
                d = d_fw
                max_step = 1.0
            else:
                d = d_aw
                max_step = float(p[aw_idx] / max(1.0 - p[aw_idx], 1e-15))
            denom = float(d @ G @ d)
            if denom <= 1e-18:
                step = max_step
            else:
                step = min(max_step, max(0.0, float(-grad @ d) / denom))
            if step <= 0.0:
                break
            p = p + step * d
            p = np.maximum(p, 0.0)
            p /= float(np.sum(p))
        val = max(0.0, float(p @ G @ p))
        if val < best_val:
            best_val = val
            best_p = p

    # Exact certified upper/lower bounds on Gamma_* = min_{p in Delta_n} sqrt(p^T G p)
    gp = G @ best_p
    ub = math.sqrt(max(0.0, best_val))
    if ub <= 1e-11:
        lb = 0.0
        gap = ub
    else:
        lb = float(np.min(gp)) / ub
        gap = ub - lb
    support = [f"h{i}" for i in range(n) if best_p[i] > 1e-7]
    return {
        "p_opt": best_p.tolist(),
        "support": support,
        "Gamma_star_ub": ub,
        "Gamma_star_lb": lb,
        "duality_gap": gap,
        "Gamma_star": ub,
        "common_descent_exists": bool(ub > 1e-9),
        "cert_pass": bool(gap <= 1e-7 and lb <= ub + 1e-12),
    }


def analyze_full_gram_m68_m70(gram: np.ndarray) -> dict[str, Any]:
    G = 0.5 * (gram.astype(np.float64) + gram.astype(np.float64).T)
    n = G.shape[0]
    ones = np.ones(n, dtype=np.float64)
    qp = solve_simplex_qp_certified(G)

    g1 = G @ ones
    denom_mean = math.sqrt(max(float(ones @ g1), 1e-18))
    gamma_mean = float(np.min(g1)) / denom_mean
    weakest_mean_head = f"h{int(np.argmin(g1))}"
    r_mean = (gamma_mean / qp["Gamma_star"]) if qp["Gamma_star"] > 1e-12 else float("nan")

    eigs = np.linalg.eigvalsh(G)
    eig_lb = math.sqrt(max(float(eigs[0]), 0.0) / n)
    try:
        g_inv_1 = np.linalg.solve(G, ones)
        gamma_eq = 1.0 / math.sqrt(max(float(ones @ g_inv_1), 1e-18))
        eq_nonneg = bool(np.min(g_inv_1) >= -1e-10)
    except np.linalg.LinAlgError:
        gamma_eq = None
        eq_nonneg = False

    return {
        **qp,
        "Gamma_mean": gamma_mean,
        "weakest_mean_head": weakest_mean_head,
        "R_mean": r_mean,
        "Gamma_eq": gamma_eq,
        "eq_witness_all_nonneg": eq_nonneg,
        "eig_min_lower_bound": eig_lb,
        "meets_R38_P02": bool(r_mean <= 0.50),
    }


def compute_2block_aux_5332w(gram: np.ndarray) -> dict[str, float]:
    """Gemini Aux: within-block ({h0..h3}, {h4..h7}) vs between-block mean off-diagonal cosines."""
    b0 = [0, 1, 2, 3]
    b1 = [4, 5, 6, 7]
    w0 = [float(gram[i, j]) for i in b0 for j in b0 if i < j]
    w1 = [float(gram[i, j]) for i in b1 for j in b1 if i < j]
    bet = [float(gram[i, j]) for i in b0 for j in b1]
    return {
        "within_L0_h0_h3_mean_cos": float(np.mean(w0)),
        "within_L1_h4_h7_mean_cos": float(np.mean(w1)),
        "between_L0_L1_mean_cos": float(np.mean(bet)),
    }


def run_synthetic_4_controls() -> dict[str, Any]:
    # 1) Perfectly aligned (rank-1 G = 1 1^T)
    r_al = analyze_full_gram_m68_m70(np.ones((8, 8), dtype=np.float64))
    ok_al = bool(r_al["cert_pass"] and abs(r_al["Gamma_star"] - 1.0) < 1e-9 and abs(r_al["R_mean"] - 1.0) < 1e-9)

    # 2) Orthogonal (G = I_8)
    r_or = analyze_full_gram_m68_m70(np.eye(8, dtype=np.float64))
    exp_or = 1.0 / math.sqrt(8.0)
    ok_or = bool(r_or["cert_pass"] and abs(r_or["Gamma_star"] - exp_or) < 1e-9 and abs(r_or["R_mean"] - 1.0) < 1e-9)

    # 3) Antiparallel (no common descent: v0 = e0, v1 = -e0, v2..7 = e1 -> Gamma_* == 0)
    v_ap = np.zeros((2, 8), dtype=np.float64)
    v_ap[0, 0] = 1.0
    v_ap[0, 1] = -1.0
    v_ap[1, 2:] = 1.0
    r_ap = solve_simplex_qp_certified(v_ap.T @ v_ap)
    ok_ap = bool(r_ap["cert_pass"] and r_ap["Gamma_star"] <= 1e-9 and not r_ap["common_descent_exists"])

    # 4) Module complementarity: G_E supports {h0..h3} (Gamma_E=0), G_M supports {h4..h7} (Gamma_M=0), G_A=0 -> Gamma_*^2 = 0.5, C_mod == 1.0
    v_e2 = np.array([[1.0] * 4 + [0.0] * 4], dtype=np.float64)
    v_m2 = np.array([[0.0] * 4 + [1.0] * 4], dtype=np.float64)
    g_e2 = v_e2.T @ v_e2
    g_m2 = v_m2.T @ v_m2
    g_a2 = np.zeros((8, 8), dtype=np.float64)
    g_tot = g_e2 + g_m2 + g_a2
    q_tot = solve_simplex_qp_certified(g_tot)
    q_e = solve_simplex_qp_certified(g_e2)
    q_m = solve_simplex_qp_certified(g_m2)
    q_a = solve_simplex_qp_certified(g_a2)
    c_mod = 1.0 - (q_e["Gamma_star"] ** 2 + q_m["Gamma_star"] ** 2 + q_a["Gamma_star"] ** 2) / max(q_tot["Gamma_star"] ** 2, 1e-18)
    ok_cm = bool(q_tot["cert_pass"] and q_e["cert_pass"] and q_m["cert_pass"] and q_a["cert_pass"] and abs(c_mod - 1.0) < 1e-9)

    return {
        "ctrl1_aligned_ok": ok_al,
        "ctrl2_orthogonal_ok": ok_or,
        "ctrl3_antiparallel_zero_ok": ok_ap,
        "ctrl4_module_complementarity_ok": ok_cm,
        "ctrl4_C_mod": c_mod,
        "all_pass": bool(ok_al and ok_or and ok_ap and ok_cm),
    }


def plot_common_descent_atlas(
    full_certs: dict[str, Any],
    mod_certs: dict[str, Any] | None,
    block_5332w: dict[str, float],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2))
    xm = np.arange(4)
    lbls = ["5331_K", "5331_W", "5332_K", "5332_W"]

    # (0,0) Gamma_* vs Gamma_mean vs Gamma_eq
    ax = axes[0, 0]
    w = 0.25
    gs = [full_certs[mk]["Gamma_star"] for mk in MODEL_KEYS]
    gm = [full_certs[mk]["Gamma_mean"] for mk in MODEL_KEYS]
    ge = [full_certs[mk]["Gamma_eq"] or 0.0 for mk in MODEL_KEYS]
    ax.bar(xm - w, gs, w, color="#1f77b4", label="Gamma_* (Convex Dual Opt)")
    ax.bar(xm, gm, w, color="#ff7f0e", label="Gamma_mean (Equal Mean)")
    ax.bar(xm + w, ge, w, color="#2ca02c", label="Gamma_eq (G^-1 1 Witness)")
    ax.axhline(0.0, color="black", ls=":", lw=1.0)
    ax.set_xticks(xm)
    ax.set_xticklabels(lbls)
    ax.set_ylabel("Worst-Head Cosine Margin")
    ax.set_title("M68..M70: Certified Common-Descent Margins")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.5)

    # (0,1) R38-P02: R_mean = Gamma_mean / Gamma_*
    ax2 = axes[0, 1]
    rm = [full_certs[mk]["R_mean"] for mk in MODEL_KEYS]
    ax2.bar(xm, rm, 0.5, color="#9467bd")
    ax2.axhline(0.50, color="#d62728", ls="--", lw=1.2, label="R38-P02 Threshold (0.50)")
    for i, v in enumerate(rm):
        ax2.text(i, v + 0.02, f"{v:.3f}", ha="center", fontweight="bold", fontsize=8.5)
    ax2.set_xticks(xm)
    ax2.set_xticklabels(lbls)
    ax2.set_ylim(min(0.0, min(rm) - 0.1), 1.12)
    ax2.set_ylabel("Efficiency Ratio R_mean = Gamma_mean / Gamma_*")
    ax2.set_title("R38-P02: Equal-Weight Mean Efficiency Ratio")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=8)

    # (1,0) Optimal simplex weights p_opt across 4 models
    ax3 = axes[1, 0]
    pmat = np.array([full_certs[mk]["p_opt"] for mk in MODEL_KEYS], dtype=np.float64)
    im = ax3.imshow(pmat, aspect="auto", cmap="Blues", vmin=0.0, vmax=max(0.5, float(np.max(pmat))))
    ax3.set_xticks(range(8))
    ax3.set_xticklabels([f"h{h}" for h in range(8)])
    ax3.set_yticks(range(4))
    ax3.set_yticklabels(lbls)
    for r in range(4):
        for c in range(8):
            if pmat[r, c] > 0.01:
                ax3.text(c, r, f"{pmat[r, c]:.2f}", ha="center", va="center", fontsize=7.5)
    fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
    ax3.set_title("M68: Optimal Convex Hull Support Weights p*")

    # (1,1) Phase B C_mod or Gemini Aux 2-block cosines on 5332_W
    ax4 = axes[1, 1]
    if mod_certs is not None and mod_certs.get("phase_b_executed"):
        cms = [mod_certs["models"][mk]["C_mod"] for mk in MODEL_KEYS]
        ax4.bar(xm, cms, 0.5, color="#2ca02c")
        ax4.axhline(0.10, color="#d62728", ls="--", lw=1.2, label="R38-P03 Threshold (0.10)")
        ax4.set_xticks(xm)
        ax4.set_xticklabels(lbls)
        ax4.set_ylabel("C_mod")
        ax4.set_title("R38-P03 (M72): Module Convex-Geometry Complementarity")
        ax4.legend(fontsize=8)
    else:
        blbls = ["L0 (h0..h3)\nWithin", "L1 (h4..h7)\nWithin", "L0 vs L1\nBetween"]
        bvals = [block_5332w["within_L0_h0_h3_mean_cos"], block_5332w["within_L1_h4_h7_mean_cos"], block_5332w["between_L0_L1_mean_cos"]]
        ax4.bar(range(3), bvals, 0.5, color=["#1f77b4", "#ff7f0e", "#2ca02c"])
        for i, v in enumerate(bvals):
            ax4.text(i, v + 0.02, f"{v:.3f}", ha="center", fontweight="bold")
        ax4.set_xticks(range(3))
        ax4.set_xticklabels(blbls)
        ax4.set_ylim(0, 1.0)
        ax4.set_ylabel("Mean Off-Diagonal Cosine")
        ax4.set_title("Gemini Aux: 5332_W 2-Block Singleton Gradient Alignment")
    ax4.grid(axis="y", alpha=0.3)

    fig.suptitle("Project SPECTRA Sprint 39 — COMMON-DESCENT-CERTIFICATE-COMPILER Atlas", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Stage 0: Prior-exposure audit
    exposure_audit = run_stage0_prior_exposure_audit()
    save_json(exposure_audit, OUT_DIR / "prediction_prior_exposure_audit.json")

    # Stage 1-3 (Phase A): M68..M70 on Sprint 38 4 Gram matrices
    s38_gram_npz = np.load(S38_GPU_DIR / "singleton_gradient_gram_matrices.npz")
    full_certs: dict[str, Any] = {}
    for mk in MODEL_KEYS:
        full_certs[mk] = analyze_full_gram_m68_m70(s38_gram_npz[f"{mk}_gram"])

    block_5332w = compute_2block_aux_5332w(s38_gram_npz["seed_5332_W_step3000_gram"])
    p02_hits = [mk for mk in MODEL_KEYS if full_certs[mk]["meets_R38_P02"]]
    p02_ok = len(p02_hits) >= 1

    save_json({
        "schema_version": "1.0",
        "sprint": "Sprint 39",
        "models": full_certs,
        "gemini_aux_5332W_2block_cosines": block_5332w,
        "r38_p02_hits": p02_hits,
        "r38_p02_status": "CONFIRMED" if p02_ok else "FALSIFIED",
    }, OUT_DIR / "exact_common_descent_certificates.json")

    # Stage 4: Synthetic 4 controls + Phase B (auto-detected)
    synth = run_synthetic_4_controls()
    mod_npz_path = S39_GPU_DIR / "module_gradient_gram_matrices.npz"
    if mod_npz_path.exists():
        m_npz = np.load(mod_npz_path)
        mod_models: dict[str, Any] = {}
        max_m71_err = 0.0
        all_mod_cert_ok = True
        p03_hits = []
        for mk in MODEL_KEYS:
            g_full = s38_gram_npz[f"{mk}_gram"]
            g_mods = {mn: m_npz[f"{mk}_{mn}_gram"] for mn in MOD_NAMES}
            m71_err = float(np.max(np.abs(g_full - (g_mods["EMBED_LN"] + g_mods["MLP"] + g_mods["ATTN"]))))
            max_m71_err = max(max_m71_err, m71_err)
            m_qps = {mn: solve_simplex_qp_certified(g_mods[mn]) for mn in MOD_NAMES}
            all_mod_cert_ok = all_mod_cert_ok and all(q["cert_pass"] for q in m_qps.values()) and (m71_err <= 1e-10)
            gs_sq = full_certs[mk]["Gamma_star"] ** 2
            sum_gm_sq = sum(m_qps[mn]["Gamma_star"] ** 2 for mn in MOD_NAMES)
            c_mod = 1.0 - sum_gm_sq / max(gs_sq, 1e-18)
            if c_mod >= 0.10:
                p03_hits.append(mk)
            mod_models[mk] = {"m71_additive_err": m71_err, "modules": m_qps, "C_mod": c_mod, "meets_R38_P03": c_mod >= 0.10}
        p03_status = "CONFIRMED" if len(p03_hits) >= 2 else "FALSIFIED"
        mod_out: dict[str, Any] = {
            "schema_version": "1.0",
            "sprint": "Sprint 39",
            "phase_b_executed": True,
            "max_m71_err": max_m71_err,
            "all_mod_cert_ok": all_mod_cert_ok,
            "r38_p03_hits": p03_hits,
            "R38_P03_status": p03_status,
            "models": mod_models,
        }
    else:
        all_mod_cert_ok = True
        p03_status = "PENDING_GPU_MODULE_GRAM"
        mod_out = {
            "schema_version": "1.0",
            "sprint": "Sprint 39",
            "phase_b_executed": False,
            "R38_P03_status": p03_status,
            "note": "Sprint 39 GPU module_gradient_gram_matrices.npz not yet retrieved; Phase B deferred with zero interpolation.",
        }
    save_json(mod_out, OUT_DIR / "module_constrained_descent_certificates.json")

    all_full_cert_ok = all(v["cert_pass"] for v in full_certs.values())
    cpu_guards = {
        "stage0_prior_exposure_all_unexposed": exposure_audit["all_R38_P02_to_P06_unexposed"],
        "all_4_full_gram_certs_pass": all_full_cert_ok,
        "max_full_duality_gap": max(v["duality_gap"] for v in full_certs.values()),
        "synthetic_4_controls_pass": synth["all_pass"],
        "phase_b_executed": mod_out["phase_b_executed"],
        "phase_b_certs_pass": all_mod_cert_ok,
        "actual_parameter_perturbations": 0,
        "optimizer_steps": 0,
        "all_pass": bool(exposure_audit["all_R38_P02_to_P06_unexposed"] and all_full_cert_ok and synth["all_pass"] and all_mod_cert_ok),
    }
    if not cpu_guards["all_pass"]:
        raise RuntimeError(f"Sprint 39 CPU calibration guard failed: {cpu_guards}")

    plot_common_descent_atlas(full_certs, mod_out, block_5332w, OUT_DIR / "common_descent_geometry_atlas.png")

    elapsed = time.perf_counter() - t0
    main_res = {
        "schema_version": "1.0",
        "experiment": "COMMON-DESCENT-CERTIFICATE-COMPILER",
        "sprint": "Sprint 39",
        "round": "Round 38",
        "phase": "PHASE_B_COMPLETE" if mod_out["phase_b_executed"] else "PHASE_A_COMPLETE",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "elapsed_sec": elapsed,
        "cpu_guards": cpu_guards,
        "synthetic_4_controls": synth,
        "predictions": {
            "R38-P01_cpu": "PASS",
            "R38-P02": "CONFIRMED" if p02_ok else "FALSIFIED",
            "R38-P03": p03_status,
        },
        "full_gram_summary": {
            mk: {k: full_certs[mk][k] for k in ("Gamma_star", "Gamma_mean", "R_mean", "Gamma_eq", "support", "weakest_mean_head", "duality_gap")}
            for mk in MODEL_KEYS
        },
        "gemini_aux_5332W_2block_cosines": block_5332w,
    }
    save_json(main_res, OUT_DIR / "sprint39_d_common_descent_certificate_compiler.json")

    scorecard = {
        "project": "Project SPECTRA",
        "round": "Round 38",
        "sprint": "Sprint 39",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "CPU_PHASE_A_COMPLETE_GPU_PENDING" if not mod_out["phase_b_executed"] else "CPU_PHASE_B_COMPLETE",
        "calibration": {
            "R38-P01": {
                "status": "PENDING_GPU",
                "cpu_status": "PASS",
                "gpu_status": "PENDING",
                "evidence": f"CPU prior-exposure audit + M68..M70 certified convex QP (max_gap={cpu_guards['max_full_duality_gap']:.2e}) + 4 synth controls PASS ({elapsed:.2f}s); GPU pending.",
            }
        },
        "exploration": {
            "R38-P02": {
                "environment": "CPU_Phase_A",
                "status": main_res["predictions"]["R38-P02"],
                "evidence": ", ".join(f"{mk.split('_')[1]}_{mk.split('_')[2]}: R_mean={full_certs[mk]['R_mean']:.4f}" for mk in MODEL_KEYS) + f" (hits <= 0.50: {len(p02_hits)}/4).",
            },
            "R38-P03": {
                "environment": "CPU_Phase_B",
                "status": p03_status,
                "evidence": "Awaiting Sprint 39 GPU module_gradient_gram_matrices.npz for Phase B." if not mod_out["phase_b_executed"] else f"Phase B C_mod >= 0.10 hits: {mod_out['r38_p03_hits']}.",
            },
            "R38-P04": {"environment": "GPU", "status": "PENDING", "evidence": "Awaiting Colab T4 GPU execution."},
            "R38-P05": {"environment": "GPU", "status": "PENDING", "evidence": "Awaiting Colab T4 GPU execution."},
            "R38-P06": {"environment": "GPU", "status": "PENDING", "evidence": "Awaiting Colab T4 GPU execution."},
        },
    }
    save_json(scorecard, SCORECARD_PATH)

    print(f"[Sprint 39 CPU {main_res['phase']}] Done in {elapsed:.2f}s | Guards PASS={cpu_guards['all_pass']} (max_gap={cpu_guards['max_full_duality_gap']:.2e})")
    for mk in MODEL_KEYS:
        fc = full_certs[mk]
        print(f"  {mk}: Gamma_*={fc['Gamma_star']:.4f}, Gamma_mean={fc['Gamma_mean']:.4f}, R_mean={fc['R_mean']:.4f}, support={fc['support']}, weak={fc['weakest_mean_head']}")
    print(f"  R38-P02={main_res['predictions']['R38-P02']} (hits={p02_hits}) | R38-P03={p03_status}")
    print(f"  5332_W 2-block aux: L0={block_5332w['within_L0_h0_h3_mean_cos']:.4f}, L1={block_5332w['within_L1_h4_h7_mean_cos']:.4f}, between={block_5332w['between_L0_L1_mean_cos']:.4f}")


if __name__ == "__main__":
    main()
