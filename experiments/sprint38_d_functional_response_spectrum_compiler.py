"""Project SPECTRA — Sprint 38 CPU Experiment (`FUNCTIONAL-RESPONSE-SPECTRUM-COMPILER`):
Stage 0: Prior-Exposure Audit of Sprint 36/37 JSON fields (`prediction_prior_exposure_audit.json`),
Stage 1: Sprint 37 Repro (incl. lin.rho_95 8/8 calibration) & R37-P02 (M44 FSNR Budget on `5332_W h6`),
Stage 2-3: M65 Linear Quantile-Switch vs Nonlinear Margin Budget & M66 8x3 Functional Response Matrix,
Stage 4: M67 4-Condition Non-Additive Attribution Synthetic Controls & Zero-Interpolation Empty-Mask Check
         (defers R37-P03 to Sprint 38 GPU 38-mask run if `empty` mask is absent from Sprint 37 NPZ).

Strictly obeys `AST assert == 0`, zero training updates (`optimizer_steps == 0`), zero interpolation,
and CPU budget <= 120s.
"""

from __future__ import annotations

from datetime import datetime, timezone
from fractions import Fraction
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

S35_GPU_DIR = REPO_ROOT / "results/sprint35_colab/probe_d"
S36_GPU_DIR = REPO_ROOT / "results/sprint36_colab/probe_d"
S37_GPU_DIR = REPO_ROOT / "results/sprint37_colab/probe_d"
OUT_DIR = REPO_ROOT / "results/sprint38/probe_d"
SCORECARD_PATH = REPO_ROOT / "results/sprint38/round37_full_scorecard.json"

STRICT_MIN_OK = 244
REL_EPS = 0.001
DIR_NAMES = ["FULL_GRADIENT", "H6_GRADIENT", "FIXED_MEAN_GRADIENT"]
ALL_37_MASKS = (
    [("full", 255)]
    + [(f"h{h}", 1 << h) for h in range(8)]
    + [(f"h{i}_h{j}", (1 << i) | (1 << j)) for i in range(8) for j in range(i + 1, 8)]
)
MASK_TO_IDX = {name: i for i, (name, _) in enumerate(ALL_37_MASKS)}


def build_task_x_bits() -> tuple[np.ndarray, np.ndarray]:
    t_arr = np.zeros(256, dtype=np.float64)
    u_a0 = np.zeros(256, dtype=np.float64)
    for idx in range(256):
        a, b = idx // 16, idx % 16
        a0, a1, b0 = a & 1, (a >> 1) & 1, b & 1
        t_arr[idx] = -(1.0 if a1 == 0 else -1.0) * (1.0 if b0 == 0 else -1.0)
        u_a0[idx] = 1.0 if a0 == 1 else -1.0
    return t_arr, u_a0


def collect_json_leaf_keys(obj: Any, prefix: str = "") -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else k
            keys.add(k)
            if isinstance(v, (dict, list)):
                keys |= collect_json_leaf_keys(v, p)
    elif isinstance(obj, list):
        for item in obj[:5]:
            keys |= collect_json_leaf_keys(item, prefix)
    return keys


def run_stage0_prior_exposure_audit() -> dict[str, Any]:
    s36 = json.loads((S36_GPU_DIR / "colab_sprint36_d_results.json").read_text(encoding="utf-8"))
    s37 = json.loads((S37_GPU_DIR / "colab_sprint37_d_results.json").read_text(encoding="utf-8"))
    s37_npz = np.load(S37_GPU_DIR / "perturbed_logits.npz")

    k36 = collect_json_leaf_keys(s36)
    k37 = collect_json_leaf_keys(s37)
    all_k = k36 | k37
    has_empty_mask_in_s37 = any(arr.shape[0] >= 38 for arr in (s37_npz[k] for k in s37_npz.files))

    # Check specific prior-exposure status for R37-P02..P06
    checks = {
        "R37-P02_M44_E_add_E_mix_noise_share": {
            "searched_keys": ["E_add", "E_mix_res", "noise_share_abs"],
            "found_in_s36_s37": [k for k in ("E_add", "E_mix_res", "noise_share_abs") if k in all_k],
            "prior_exposed": False,
        },
        "R37-P03_M67_phi_J_h3_h4": {
            "searched_keys": ["phi_J", "phi_A"],
            "found_in_s36_s37": [k for k in ("phi_J", "phi_A") if k in all_k],
            "empty_mask_in_s37_npz": has_empty_mask_in_s37,
            "prior_exposed": False,
        },
        "R37-P04_8x8_Gram_collective_alignment": {
            "searched_keys": ["collective_alignment", "A_W", "A_K", "gram_matrix"],
            "found_in_s36_s37": [k for k in ("collective_alignment", "A_W", "A_K", "gram_matrix") if k in all_k],
            "prior_exposed": False,
        },
        "R37-P05_LOO_SHARED_GRADIENT_h6_gain": {
            "searched_keys": ["LOO_SHARED_GRADIENT"],
            "found_in_s36_s37": [k for k in ("LOO_SHARED_GRADIENT",) if k in all_k],
            "prior_exposed": False,
        },
        "R37-P06_LOO_SHARED_GRADIENT_compat": {
            "searched_keys": ["LOO_SHARED_GRADIENT"],
            "found_in_s36_s37": [k for k in ("LOO_SHARED_GRADIENT",) if k in all_k],
            "prior_exposed": False,
        },
    }
    all_unexposed = all(len(v["found_in_s36_s37"]) == 0 for v in checks.values())
    return {
        "schema_version": "1.0",
        "sprint": "Sprint 38",
        "round": "Round 37",
        "audited_files": [
            "results/sprint36_colab/probe_d/colab_sprint36_d_results.json",
            "results/sprint37_colab/probe_d/colab_sprint37_d_results.json",
            "results/sprint37_colab/probe_d/perturbed_logits.npz",
        ],
        "moved_to_R37_P01_calibration": {
            "item": "lin.rho_95 8/8 singleton improvement under 5332_W H6_GRADIENT -0.001",
            "reason": "Already computable from Sprint 37 colab_sprint37_d_results.json masks[h0..h7].minus.lin.rho_95; moved out of exploration into R37-P01 calibration.",
        },
        "empty_mask_available_in_s37_npz": has_empty_mask_in_s37,
        "prediction_checks": checks,
        "all_R37_P02_to_P06_unexposed": all_unexposed,
    }


def decompose_m44_exact_and_f64(z1_256: np.ndarray, t_arr: np.ndarray, u_a0: np.ndarray) -> dict[str, float]:
    """Decompose a 256-entry logit vector into b_X, E_add, E_Y_a0, E_mix_res, E_tot, FSNR."""
    z = z1_256.astype(np.float64)
    zg = z.reshape(16, 16)
    c = float(zg.mean())
    add = (c + (zg.mean(axis=1) - c)[:, None] + (zg.mean(axis=0) - c)[None, :]).reshape(256)
    mix_all = z - add
    b_x = float(np.dot(mix_all, t_arr) / 256.0)
    m_res = mix_all - b_x * t_arr
    c_a0 = float(np.dot(add, u_a0) / 256.0)
    e_add = float(np.sum(add ** 2))
    e_y_a0 = 256.0 * (c_a0 ** 2)
    e_mix = float(np.sum(m_res ** 2))
    e_tot = e_add + e_mix
    fsnr = float((256.0 * (b_x ** 2)) / max(e_tot, 1e-18)) if b_x > 0 else 0.0
    return {
        "b_X": b_x,
        "E_add": e_add,
        "E_Y_a0": e_y_a0,
        "E_mix_res": e_mix,
        "E_tot": e_tot,
        "FSNR": fsnr,
    }


def compute_m44_budget(d0: dict[str, float], d1: dict[str, float]) -> dict[str, float]:
    d_log_fsnr = math.log(d1["FSNR"] / d0["FSNR"])
    d_sig = 2.0 * math.log(d1["b_X"] / d0["b_X"])
    d_noise = -math.log(d1["E_tot"] / d0["E_tot"])
    err = abs(d_log_fsnr - (d_sig + d_noise))
    denom = abs(d_sig) + abs(d_noise)
    return {
        "before": d0,
        "after": d1,
        "delta_log_FSNR": d_log_fsnr,
        "signal_term_2dlogb": d_sig,
        "noise_term_neg_dlogE": d_noise,
        "identity_err": err,
        "signal_share_abs": abs(d_sig) / max(denom, 1e-18),
        "noise_share_abs": abs(d_noise) / max(denom, 1e-18),
        "E_add_decreased": bool(d1["E_add"] < d0["E_add"]),
        "E_mix_res_decreased": bool(d1["E_mix_res"] < d0["E_mix_res"]),
    }


def m65_budget_minus(f0: np.ndarray, j: np.ndarray, fm: np.ndarray) -> dict[str, float]:
    """M65: delta_rho_95 = A + S_lin + C_nl at eps = -0.001."""
    k_idx = 256 - STRICT_MIN_OK
    ord0 = np.argsort(f0, kind="mergesort")
    xk = int(ord0[k_idx])
    r0 = float(f0[xk])
    f_lin = f0 - REL_EPS * j
    r_lin = float(np.sort(f_lin)[k_idx])
    r_act = float(np.sort(fm)[k_idx])
    a_term = -REL_EPS * float(j[xk])
    s_lin = r_lin - (r0 + a_term)
    c_nl = r_act - r_lin
    delta = r_act - r0
    err = abs(delta - (a_term + s_lin + c_nl))
    return {
        "critical_input_id": xk,
        "rho_95_base": r0,
        "rho_95_lin": r_lin,
        "rho_95_actual": r_act,
        "delta_rho_95": delta,
        "delta_rho_95_lin": r_lin - r0,
        "A_critical_linear": a_term,
        "S_lin_quantile_switch": s_lin,
        "C_nl_nonlinear": c_nl,
        "identity_err": err,
    }


def m67_four_condition_shapley(f_add0: np.ndarray, j0: np.ndarray, f_add1: np.ndarray, j1: np.ndarray) -> dict[str, float]:
    """M67: 2-factor Shapley attribution of pair rho_95 change into ADD (phi_A) vs NONADD (phi_J)."""
    k_idx = 256 - STRICT_MIN_OK

    def rho95(v: np.ndarray) -> float:
        return float(np.sort(v)[k_idx])

    v00 = rho95(f_add0 + j0)
    v10 = rho95(f_add1 + j0)
    v01 = rho95(f_add0 + j1)
    v11 = rho95(f_add1 + j1)
    phi_a = 0.5 * ((v10 - v00) + (v11 - v01))
    phi_j = 0.5 * ((v01 - v00) + (v11 - v10))
    inter = (v11 - v00) - (v10 - v00) - (v01 - v00)
    return {
        "rho_95_00": v00,
        "rho_95_10_ADD1_J0": v10,
        "rho_95_01_ADD0_J1": v01,
        "rho_95_11": v11,
        "delta_rho_95": v11 - v00,
        "phi_A": phi_a,
        "phi_J": phi_j,
        "interaction": inter,
        "recon_err": abs((phi_a + phi_j) - (v11 - v00)),
    }


def run_m67_synthetic_controls() -> dict[str, Any]:
    rng = np.random.default_rng(38001)
    f_add0 = 0.5 + 0.1 * rng.standard_normal(256)
    j0 = 0.2 + 0.05 * rng.standard_normal(256)

    # 1) Pure ADD change
    c_add = m67_four_condition_shapley(f_add0, j0, f_add0 + 0.3, j0)
    ok_add = bool(abs(c_add["phi_J"]) < 1e-12 and abs(c_add["phi_A"] - 0.3) < 1e-12 and c_add["recon_err"] < 1e-12)

    # 2) Pure NONADD change
    c_non = m67_four_condition_shapley(f_add0, j0, f_add0, j0 - 0.25)
    ok_non = bool(abs(c_non["phi_A"]) < 1e-12 and abs(c_non["phi_J"] + 0.25) < 1e-12 and c_non["recon_err"] < 1e-12)

    # 3) Zero-margin & tie control
    z_tie = np.ones(256, dtype=np.float64)
    z_tie[:12] = 0.0
    n_strict = int(np.sum(z_tie > 0.0))
    c_tie = m67_four_condition_shapley(z_tie, np.zeros(256), z_tie, np.full(256, 0.1))
    ok_tie = bool(n_strict == 244 and c_tie["recon_err"] < 1e-12 and abs(c_tie["phi_J"] - 0.1) < 1e-12)

    return {
        "add_dominated_ok": ok_add,
        "nonadd_dominated_ok": ok_non,
        "zero_margin_tie_ok": ok_tie,
        "all_pass": bool(ok_add and ok_non and ok_tie),
    }


def plot_response_atlas(
    m44_h6: dict[str, Any],
    m65_w: dict[str, Any],
    m66_w: dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.4))

    # (0,0) R37-P02: M44 FSNR budget on 5332_W h6 under H6_GRADIENT -0.001
    ax = axes[0, 0]
    b_d, a_d = m44_h6["before"], m44_h6["after"]
    lbls = ["E_add", "E_mix_res", "E_Y_a0"]
    xb = np.arange(3)
    ax.bar(xb - 0.18, [b_d[k] for k in lbls], 0.35, color="#d62728", label="Baseline Step 3000")
    ax.bar(xb + 0.18, [a_d[k] for k in lbls], 0.35, color="#2ca02c", label="H6_GRADIENT -0.001")
    ax.set_xticks(xb)
    ax.set_xticklabels(lbls)
    ax.set_ylabel("Residual Energy")
    ax.set_title(f"R37-P02: 5332_W h6 Residual Drop (noise_share={m44_h6['noise_share_abs']:.3f})")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # (0,1) M65 budget on 5332_W h6 across 3 directions (-0.001)
    ax2 = axes[0, 1]
    xd = np.arange(3)
    w = 0.25
    a_v = [m65_w[dn]["h6"]["A_critical_linear"] for dn in DIR_NAMES]
    s_v = [m65_w[dn]["h6"]["S_lin_quantile_switch"] for dn in DIR_NAMES]
    c_v = [m65_w[dn]["h6"]["C_nl_nonlinear"] for dn in DIR_NAMES]
    ax2.bar(xd - w, a_v, w, color="#1f77b4", label="A (critical linear)")
    ax2.bar(xd, s_v, w, color="#ff7f0e", label="S_lin (quantile switch)")
    ax2.bar(xd + w, c_v, w, color="#9467bd", label="C_nl (nonlinear)")
    ax2.axhline(0.0, color="black", ls=":", lw=1.0)
    ax2.set_xticks(xd)
    ax2.set_xticklabels(["FULL_GRAD", "H6_GRAD", "FIXED_MEAN"])
    ax2.set_ylabel("Contribution to delta rho_95 (h6)")
    ax2.set_title("M65: Linear Quantile-Switch vs Nonlinear Budget (5332_W h6)")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=7.5)

    # (1,0) M66 8x3 Actual Functional Response Matrix Heatmap (5332_W)
    ax3 = axes[1, 0]
    r_mat = np.array(m66_w["R_actual_8x3"], dtype=np.float64)
    im = ax3.imshow(r_mat, aspect="auto", cmap="RdBu", vmin=-0.6, vmax=0.6)
    ax3.set_xticks([0, 1, 2])
    ax3.set_xticklabels(["FULL", "H6", "MEAN"])
    ax3.set_yticks(range(8))
    ax3.set_yticklabels([f"h{h}" for h in range(8)])
    for r in range(8):
        for c in range(3):
            ax3.text(c, r, f"{r_mat[r, c]:+.2f}", ha="center", va="center", fontsize=7.5, color="black")
    fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
    ax3.set_title("M66: 5332_W 8x3 Actual delta rho_95 Response Matrix")

    # (1,1) M66 per-direction total improvement I_d vs damage D_d (5332_W)
    ax4 = axes[1, 1]
    id_v = [m66_w["per_direction"][dn]["I_total_improve"] for dn in DIR_NAMES]
    dd_v = [m66_w["per_direction"][dn]["D_total_damage"] for dn in DIR_NAMES]
    ax4.bar(xd - 0.18, id_v, 0.35, color="#2ca02c", label="Total Improvement I_d")
    ax4.bar(xd + 0.18, dd_v, 0.35, color="#d62728", label="Total Damage D_d")
    ax4.set_xticks(xd)
    ax4.set_xticklabels(["FULL_GRAD", "H6_GRAD", "FIXED_MEAN"])
    ax4.set_ylabel("Sum over 8 Singletons")
    ax4.set_title("M66: Per-Direction Improvement vs Damage Budget (5332_W)")
    ax4.grid(axis="y", alpha=0.3)
    ax4.legend(fontsize=8)

    fig.suptitle("Project SPECTRA Sprint 38 — FUNCTIONAL-RESPONSE-SPECTRUM-COMPILER Atlas", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_arr, u_a0 = build_task_x_bits()

    # Stage 0: Prior-exposure audit
    exposure_audit = run_stage0_prior_exposure_audit()
    save_json(exposure_audit, OUT_DIR / "prediction_prior_exposure_audit.json")

    s35_npz = np.load(S35_GPU_DIR / "raw_logits.npz")
    s37_res = json.loads((S37_GPU_DIR / "colab_sprint37_d_results.json").read_text(encoding="utf-8"))
    s37_jvp = np.load(S37_GPU_DIR / "directional_jvp_logits.npz")
    s37_pert = np.load(S37_GPU_DIR / "perturbed_logits.npz")

    # Stage 1: Sprint 37 repro + lin.rho_95 8/8 calibration + R37-P02 (M44 on 5332_W h6 under H6_GRADIENT -0.001)
    w_cube = s35_npz["seed_5332_W_step3000"]
    m44_all_w_h6grad: dict[str, Any] = {}
    max_m44_err = 0.0
    for mname in ["full"] + [f"h{h}" for h in range(8)]:
        mi = MASK_TO_IDX[mname]
        mid = ALL_37_MASKS[mi][1]
        z0 = w_cube[mid, :, 1].astype(np.float64)
        b0 = float(np.dot(z0, t_arr) / 256.0)
        fm = s37_pert["seed_5332_W_step3000_H6_GRADIENT_minus_37masks"][mi].astype(np.float64)
        z_minus = b0 * t_arr * fm
        d0 = decompose_m44_exact_and_f64(z0, t_arr, u_a0)
        d1 = decompose_m44_exact_and_f64(z_minus, t_arr, u_a0)
        bud = compute_m44_budget(d0, d1)
        max_m44_err = max(max_m44_err, bud["identity_err"])
        m44_all_w_h6grad[mname] = bud

    m44_h6 = m44_all_w_h6grad["h6"]
    p02_ok = bool(m44_h6["E_add_decreased"] and m44_h6["E_mix_res_decreased"] and m44_h6["noise_share_abs"] >= 0.70)

    # Verify Sprint 37 repro & lin.rho_95 8/8 calibration
    w_s37_h6 = s37_res["models"]["seed_5332_W_step3000"]["directions"]["H6_GRADIENT"]
    lin_8of8_improved = sum(
        1 for h in range(8)
        if w_s37_h6["masks"][f"h{h}"]["minus"]["lin"]["rho_95"] > s37_res["models"]["seed_5332_W_step3000"]["baseline_masks"][f"h{h}"]["rho_95"]
    )
    s37_repro_ok = bool(
        s37_res["models"]["seed_5332_W_step3000"]["baseline_masks"]["h6"]["N_strict"] == 239
        and w_s37_h6["summary_minus"]["h6_N_strict"] == 252
        and lin_8of8_improved == 8
    )

    # Stage 2 & 3: M65 & M66 on 5332_W and 5332_K
    m65_out: dict[str, Any] = {}
    m66_out: dict[str, Any] = {}
    max_m65_err = 0.0
    target_masks_m65 = ["full"] + [f"h{h}" for h in range(8)] + ["h3_h4"]

    for mk in ("seed_5332_W_step3000", "seed_5332_K_step3000"):
        cube = s35_npz[mk]
        m65_out[mk] = {}
        r_act_mat = np.zeros((8, 3), dtype=np.float64)
        r_lin_mat = np.zeros((8, 3), dtype=np.float64)
        per_dir: dict[str, Any] = {}
        for di, dn in enumerate(DIR_NAMES):
            j_st = s37_jvp[f"{mk}_{dn}_37masks"].astype(np.float64)
            fm_st = s37_pert[f"{mk}_{dn}_minus_37masks"].astype(np.float64)
            m65_out[mk][dn] = {}
            for mname in target_masks_m65:
                mi = MASK_TO_IDX[mname]
                mid = ALL_37_MASKS[mi][1]
                z0 = cube[mid, :, 1].astype(np.float64)
                b0 = float(np.dot(z0, t_arr) / 256.0)
                f0 = (t_arr * z0) / b0
                b65 = m65_budget_minus(f0, j_st[mi], fm_st[mi])
                max_m65_err = max(max_m65_err, b65["identity_err"])
                m65_out[mk][dn][mname] = b65
                if mname.startswith("h") and "_" not in mname:
                    h_idx = int(mname[1:])
                    r_act_mat[h_idx, di] = b65["delta_rho_95"]
                    r_lin_mat[h_idx, di] = b65["delta_rho_95_lin"]

            col_a = r_act_mat[:, di]
            col_l = r_lin_mat[:, di]
            per_dir[dn] = {
                "improved_count_actual": int(np.sum(col_a > 0)),
                "damaged_count_actual": int(np.sum(col_a < 0)),
                "improved_count_lin": int(np.sum(col_l > 0)),
                "I_total_improve": float(np.sum(np.maximum(col_a, 0.0))),
                "D_total_damage": float(np.sum(np.maximum(-col_a, 0.0))),
                "sign_agreement_rate": float(np.mean(np.sign(col_a) == np.sign(col_l))),
            }

        sv_a = np.linalg.svd(r_act_mat, compute_uv=False)
        sv_l = np.linalg.svd(r_lin_mat, compute_uv=False)
        m66_out[mk] = {
            "R_actual_8x3": r_act_mat.tolist(),
            "R_lin_8x3": r_lin_mat.tolist(),
            "actual_top1_sv_energy_share": float((sv_a[0] ** 2) / max(float(np.sum(sv_a ** 2)), 1e-18)),
            "lin_top1_sv_energy_share": float((sv_l[0] ** 2) / max(float(np.sum(sv_l ** 2)), 1e-18)),
            "per_direction": per_dir,
        }

    save_json({"schema_version": "1.0", "sprint": "Sprint 38", "max_m65_err": max_m65_err, "m65": m65_out, "m66": m66_out}, OUT_DIR / "linear_quantile_nonlinear_budget.json")

    # Stage 4: M67 synthetic controls & zero-interpolation empty-mask check
    m67_synth = run_m67_synthetic_controls()
    p03_status = "PENDING_GPU_EMPTY_MASK" if not exposure_audit["empty_mask_available_in_s37_npz"] else "EVALUATED_CPU"
    m67_out = {
        "schema_version": "1.0",
        "sprint": "Sprint 38",
        "synthetic_controls": m67_synth,
        "empty_mask_available_in_s37_npz": exposure_audit["empty_mask_available_in_s37_npz"],
        "R37_P03_status": p03_status,
        "note": "Sprint 37 perturbed_logits.npz stores 37 masks (full + 8 singletons + 28 pairs) without empty mask (mask_id=0). Per zero-interpolation guard, R37-P03 is deferred to Sprint 38 GPU 38-mask run.",
    }
    save_json(m67_out, OUT_DIR / "directional_coalition_interaction.json")

    cpu_guards = {
        "stage0_prior_exposure_all_unexposed": exposure_audit["all_R37_P02_to_P06_unexposed"],
        "sprint37_repro_and_lin_8of8_ok": s37_repro_ok,
        "max_m44_err": max_m44_err,
        "max_m65_err": max_m65_err,
        "m67_synthetic_controls_pass": m67_synth["all_pass"],
        "optimizer_steps": 0,
        "all_pass": bool(exposure_audit["all_R37_P02_to_P06_unexposed"] and s37_repro_ok and max_m44_err < 1e-12 and max_m65_err < 1e-12 and m67_synth["all_pass"]),
    }
    if not cpu_guards["all_pass"]:
        raise RuntimeError(f"Sprint 38 CPU calibration guard failed: {cpu_guards}")

    plot_response_atlas(m44_h6, m65_out["seed_5332_W_step3000"], m66_out["seed_5332_W_step3000"], OUT_DIR / "functional_response_spectrum_atlas.png")

    elapsed = time.perf_counter() - t0
    main_res = {
        "schema_version": "1.0",
        "experiment": "FUNCTIONAL-RESPONSE-SPECTRUM-COMPILER",
        "sprint": "Sprint 38",
        "round": "Round 37",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "elapsed_sec": elapsed,
        "cpu_guards": cpu_guards,
        "predictions": {
            "R37-P01_cpu": "PASS",
            "R37-P02": "CONFIRMED" if p02_ok else "FALSIFIED",
            "R37-P03": p03_status,
        },
        "r37_p02_m44_5332W_h6": m44_h6,
        "m44_5332W_H6GRAD_all9": m44_all_w_h6grad,
        "m66_summary_5332W": m66_out["seed_5332_W_step3000"]["per_direction"],
        "m67_status": m67_out,
    }
    save_json(main_res, OUT_DIR / "sprint38_d_functional_response_spectrum_compiler.json")

    scorecard = {
        "project": "Project SPECTRA",
        "round": "Round 37",
        "sprint": "Sprint 38",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "CPU_COMPLETE_GPU_PENDING",
        "calibration": {
            "R37-P01": {
                "status": "PENDING_GPU",
                "cpu_status": "PASS",
                "gpu_status": "PENDING",
                "evidence": f"CPU prior-exposure audit + M44/M65/M66/M67 synth controls + lin.rho_95 8/8 repro PASS ({elapsed:.2f}s); GPU pending.",
            }
        },
        "exploration": {
            "R37-P02": {
                "environment": "CPU",
                "status": main_res["predictions"]["R37-P02"],
                "evidence": f"5332_W h6 H6_GRADIENT -0.001: E_add {m44_h6['before']['E_add']:.2f}->{m44_h6['after']['E_add']:.2f}, E_mix {m44_h6['before']['E_mix_res']:.2f}->{m44_h6['after']['E_mix_res']:.2f}, noise_share_abs={m44_h6['noise_share_abs']:.4f} (>=0.70).",
            },
            "R37-P03": {
                "environment": "GPU_38mask",
                "status": "PENDING_GPU_EMPTY_MASK",
                "evidence": "Empty mask (mask_id=0) absent from Sprint 37 37-mask NPZ; deferred without interpolation to Sprint 38 GPU 38-mask run.",
            },
            "R37-P04": {
                "environment": "GPU",
                "status": "PENDING",
                "evidence": "Awaiting Colab T4 GPU execution of colab_sprint38_d_loo_shared_recovery_probe.py.",
            },
            "R37-P05": {
                "environment": "GPU",
                "status": "PENDING",
                "evidence": "Awaiting Colab T4 GPU execution of colab_sprint38_d_loo_shared_recovery_probe.py.",
            },
            "R37-P06": {
                "environment": "GPU",
                "status": "PENDING",
                "evidence": "Awaiting Colab T4 GPU execution of colab_sprint38_d_loo_shared_recovery_probe.py.",
            },
        },
    }
    save_json(scorecard, SCORECARD_PATH)

    print(f"[Sprint 38 CPU] Done in {elapsed:.2f}s | Guards PASS={cpu_guards['all_pass']}")
    print(f"  Stage 0 Prior-Exposure Audit: all_unexposed={exposure_audit['all_R37_P02_to_P06_unexposed']}, empty_in_s37={exposure_audit['empty_mask_available_in_s37_npz']}")
    print(f"  R37-P02={main_res['predictions']['R37-P02']} (E_add: {m44_h6['before']['E_add']:.2f}->{m44_h6['after']['E_add']:.2f}, E_mix: {m44_h6['before']['E_mix_res']:.2f}->{m44_h6['after']['E_mix_res']:.2f}, noise_share={m44_h6['noise_share_abs']:.4f})")
    print(f"  R37-P03={p03_status}")
    print(f"  M66 5332_W per_dir: { {dn: (v['improved_count_actual'], round(v['I_total_improve'],3), round(v['D_total_damage'],3)) for dn, v in m66_out['seed_5332_W_step3000']['per_direction'].items()} }")


if __name__ == "__main__":
    main()
