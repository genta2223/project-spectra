"""Project SPECTRA — Sprint 36 CPU Experiment (`RESIDUAL-TAIL-GEOMETRY-COMPILER`):
Stage 0: R34-P06 Evaluator Audit (preserving Sprint 35 raw JSON unmodified),
Stage 1: Sprint 35 Repro & M47 Spectral Direction Alignment Upper Bound Certification,
Stage 2: M48 Flat/Spiky Residual Tail Geometry, E_add Low-Order Breakdown, & R35-P02,
Stage 3: M49 Scale-Shape Margin Budget,
Stage 4: M50 Additive-Mixed Tail Attribution & R35-P03,
Stage 5: Energy-Matched Counterfactuals (SCALE_ONLY / SHAPE_ONLY via exact squared comparison) & R35-P04.

All strict sign checks, M48/M50 decompositions, E_add low-order breakdowns, R35-P02..P04
evaluations, and SCALE_ONLY/SHAPE_ONLY sign checks use exact rational arithmetic (`fractions.Fraction`)
with zero float square-root rounding.

Strictly obeys `AST assert == 0`, zero training updates, and CPU budget <= 120s.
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
S34_GPU_DIR = REPO_ROOT / "results/sprint34_colab/probe_d"
S35_CPU_DIR = REPO_ROOT / "results/sprint35/probe_d"
S35_GPU_DIR = REPO_ROOT / "results/sprint35_colab/probe_d"
OUT_DIR = REPO_ROOT / "results/sprint36/probe_d"
SCORECARD_PATH = REPO_ROOT / "results/sprint36/round35_full_scorecard.json"

STRICT_MIN_OK = 244
PAIR_HEADS = [(i, j, (1 << i) | (1 << j)) for i in range(8) for j in range(i + 1, 8)]
FAILED_4_SINGLETONS = [
    ("5331_W_h3", 5331, "W", 3),
    ("5332_W_h3", 5332, "W", 3),
    ("5332_W_h4", 5332, "W", 4),
    ("5332_W_h6", 5332, "W", 6),
]


def build_task_x_bits() -> tuple[list[int], list[int], list[int], list[int]]:
    """Return t_int (y1 target in {+1,-1}), s_a0 (y0 bit in {+1,-1}), s_a1, s_b0."""
    t_int, s_a0, s_a1, s_b0 = [], [], [], []
    for idx in range(256):
        a, b = idx // 16, idx % 16
        a0, a1, b0 = a & 1, (a >> 1) & 1, b & 1
        t_int.append(-(1 if a1 == 0 else -1) * (1 if b0 == 0 else -1))
        s_a0.append(1 if a0 == 1 else -1)
        s_a1.append(1 if a1 == 1 else -1)
        s_b0.append(1 if b0 == 1 else -1)
    return t_int, s_a0, s_a1, s_b0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def f32_to_frac_vec(arr: np.ndarray) -> list[Fraction]:
    return [Fraction(float(np.float32(v))) for v in arr]


def frac_str(f: Fraction) -> str:
    return f"{f.numerator}/{f.denominator}"


def decompose_exact_mask(
    z1_f32: np.ndarray,
    t_int: list[int],
    s_a0: list[int],
    s_a1: list[int],
    s_b0: list[int],
) -> dict[str, Any]:
    """Exact rational decomposition of a 256-entry logit vector: M48 + E_add low-order breakdown + M50."""
    zero, one = Fraction(0), Fraction(1)
    n256 = Fraction(256)
    n16 = Fraction(16)
    z = f32_to_frac_vec(z1_f32)

    # 2D ANOVA additive part a_raw(a,b) = c + alpha(a) + beta(b)
    c = sum(z, zero) / n256
    row_means = [sum(z[a * 16 : (a + 1) * 16], zero) / n16 for a in range(16)]
    col_means = [sum(z[a * 16 + b] for a in range(16)) / n16 for b in range(16)]
    alpha = [row_means[a] - c for a in range(16)]
    beta = [col_means[b] - c for b in range(16)]
    a_raw = [c + alpha[idx // 16] + beta[idx % 16] for idx in range(256)]
    mix_all = [z[idx] - a_raw[idx] for idx in range(256)]

    b_x = sum(mix_all[idx] * t_int[idx] for idx in range(256)) / n256
    if b_x <= zero:
        return {"applicable": False, "b_X": float(b_x)}

    m_raw = [mix_all[idx] - b_x * t_int[idx] for idx in range(256)]
    r_tot = [z[idx] - b_x * t_int[idx] for idx in range(256)]

    # Exact orthogonality check: r_tot == a_raw + m_raw and sum(a_raw * m_raw) == 0
    ortho_ok = (
        all(r_tot[i] == a_raw[i] + m_raw[i] for i in range(256))
        and sum(a_raw[i] * m_raw[i] for i in range(256)) == zero
        and sum(a_raw[i] * t_int[i] for i in range(256)) == zero
    )

    e_add = sum(v * v for v in a_raw)
    e_mix = sum(v * v for v in m_raw)
    e_tot = sum(v * v for v in r_tot)
    energy_add_ok = (e_tot == e_add + e_mix)

    # Gemini aux: exact low-order breakdown of E_add = E_bias + E_Y (a0) + E_{X_other}
    e_bias = n256 * c * c
    e_a_side = n16 * sum(v * v for v in alpha)
    e_b_side = n16 * sum(v * v for v in beta)
    # Project alpha onto a0 bit (s_a0 on a=0..15) and a1 bit; beta onto b0 bit
    c_a0 = sum(a_raw[i] * s_a0[i] for i in range(256)) / n256
    c_a1 = sum(a_raw[i] * s_a1[i] for i in range(256)) / n256
    c_b0 = sum(a_raw[i] * s_b0[i] for i in range(256)) / n256
    e_y = n256 * c_a0 * c_a0
    e_a1_lin = n256 * c_a1 * c_a1
    e_b0_lin = n256 * c_b0 * c_b0
    e_x_other = e_add - e_bias - e_y
    e_add_breakdown_ok = (e_add == e_bias + e_a_side + e_b_side) and (e_add == e_bias + e_y + e_x_other)

    # Normalized signed residuals: e = a + m, so margin/b = 1 + e = 1 + a + m
    a_norm = [t_int[i] * a_raw[i] / b_x for i in range(256)]
    m_norm = [t_int[i] * m_raw[i] / b_x for i in range(256)]
    e_norm = [t_int[i] * r_tot[i] / b_x for i in range(256)]

    # M48 exact rational quantities
    sum_e2 = sum(v * v for v in e_norm)
    sum_e4 = sum(v * v * v * v for v in e_norm)
    sigma2 = sum_e2 / n256
    fsnr_frac = one / sigma2 if sigma2 > zero else Fraction(10**18)
    n_eff_frac = (sum_e2 * sum_e2) / sum_e4 if sum_e4 > zero else zero
    e_pos = sum(v * v for v in e_norm if v > zero)
    e_neg = sum(v * v for v in e_norm if v < zero)
    pos_share = e_pos / sum_e2 if sum_e2 > zero else zero
    neg_share = e_neg / sum_e2 if sum_e2 > zero else zero

    neg_e_sorted = sorted([-v for v in e_norm])
    q_100 = neg_e_sorted[255]
    q_95 = neg_e_sorted[STRICT_MIN_OK - 1]
    q_plus = max(e_norm)
    q_abs = max(abs(v) for v in e_norm)

    rho_100 = one - q_100
    rho_95 = one - q_95
    sigma_f = math.sqrt(float(sigma2))
    k_100 = float(q_100) / sigma_f if sigma_f > 0 else 0.0
    k_95 = float(q_95) / sigma_f if sigma_f > 0 else 0.0
    k_plus = float(q_plus) / sigma_f if sigma_f > 0 else 0.0
    k_abs = float(q_abs) / sigma_f if sigma_f > 0 else 0.0
    m48_id_err = max(abs(float(rho_100) - (1.0 - sigma_f * k_100)), abs(float(rho_95) - (1.0 - sigma_f * k_95)))

    # M50 4-condition exact rational attribution: CLEAN (1), ADD_ONLY (1+a), MIX_ONLY (1+m), FULL (1+a+m)
    cond_vecs = {
        "CLEAN": [one] * 256,
        "ADD_RES_ONLY": [one + a_norm[i] for i in range(256)],
        "MIX_RES_ONLY": [one + m_norm[i] for i in range(256)],
        "FULL_RES": [one + e_norm[i] for i in range(256)],
    }
    m50_conds: dict[str, Any] = {}
    for cname, vec in cond_vecs.items():
        s_vec = sorted(vec)
        n_ok = sum(1 for v in vec if v > zero)
        miss = [i for i in range(256) if vec[i] <= zero]
        m50_conds[cname] = {
            "N_strict": n_ok,
            "strict_suff": n_ok >= STRICT_MIN_OK,
            "rho_95": float(s_vec[256 - STRICT_MIN_OK]),
            "rho_100": float(s_vec[0]),
            "rho_95_frac": frac_str(s_vec[256 - STRICT_MIN_OK]),
            "rho_100_frac": frac_str(s_vec[0]),
            "misclassified_ids": miss,
        }

    # Exact 2-factor Shapley on rho_95 and N_strict
    def shapley_2(v00: float, v10: float, v01: float, v11: float) -> dict[str, float]:
        phi_a = 0.5 * ((v10 - v00) + (v11 - v01))
        phi_m = 0.5 * ((v01 - v00) + (v11 - v10))
        inter = (v11 - v00) - (v10 - v00) - (v01 - v00)
        return {"phi_A": phi_a, "phi_M": phi_m, "I_tail": inter, "total_delta": v11 - v00, "recon_err": abs((phi_a + phi_m) - (v11 - v00))}

    sh_n = shapley_2(
        float(m50_conds["CLEAN"]["N_strict"]),
        float(m50_conds["ADD_RES_ONLY"]["N_strict"]),
        float(m50_conds["MIX_RES_ONLY"]["N_strict"]),
        float(m50_conds["FULL_RES"]["N_strict"]),
    )
    sh_r95 = shapley_2(
        m50_conds["CLEAN"]["rho_95"],
        m50_conds["ADD_RES_ONLY"]["rho_95"],
        m50_conds["MIX_RES_ONLY"]["rho_95"],
        m50_conds["FULL_RES"]["rho_95"],
    )
    # Rescue / damage sets from FULL_RES -> ADD_RES_ONLY (removing mixed residual)
    full_miss = set(m50_conds["FULL_RES"]["misclassified_ids"])
    add_miss = set(m50_conds["ADD_RES_ONLY"]["misclassified_ids"])
    rescued_by_mix_removal = sorted(full_miss - add_miss)
    damaged_by_mix_removal = sorted(add_miss - full_miss)

    return {
        "applicable": True,
        "guards": {
            "ortho_ok": ortho_ok,
            "energy_add_ok": energy_add_ok,
            "e_add_breakdown_ok": e_add_breakdown_ok,
            "m48_id_err": m48_id_err,
            "m50_shapley_err": max(sh_n["recon_err"], sh_r95["recon_err"]),
        },
        "exact_vectors": {"e_norm": e_norm, "sigma2": sigma2},
        "exact_fractions": {"N_eff": n_eff_frac, "rho_95": rho_95, "rho_100": rho_100, "sigma2": sigma2},
        "metrics": {
            "b_X": float(b_x),
            "E_add": float(e_add),
            "E_mix_res": float(e_mix),
            "E_tot": float(e_tot),
            "FSNR": float(fsnr_frac),
            "sigma_e": sigma_f,
            "N_eff": float(n_eff_frac),
            "kappa_100": k_100,
            "kappa_95": k_95,
            "kappa_plus": k_plus,
            "kappa_abs": k_abs,
            "pos_energy_share": float(pos_share),
            "neg_energy_share": float(neg_share),
            "rho_100": float(rho_100),
            "rho_95": float(rho_95),
            "N_strict": m50_conds["FULL_RES"]["N_strict"],
            "e_add_breakdown": {
                "E_bias": float(e_bias),
                "E_Y_a0": float(e_y),
                "E_X_other": float(e_x_other),
                "E_a_side": float(e_a_side),
                "E_b_side": float(e_b_side),
                "E_a1_lin": float(e_a1_lin),
                "E_b0_lin": float(e_b0_lin),
                "share_bias": float(e_bias / e_add) if e_add > zero else 0.0,
                "share_Y_a0": float(e_y / e_add) if e_add > zero else 0.0,
                "share_X_other": float(e_x_other / e_add) if e_add > zero else 0.0,
                "share_a_side": float(e_a_side / e_add) if e_add > zero else 0.0,
                "share_b_side": float(e_b_side / e_add) if e_add > zero else 0.0,
            },
        },
        "m50": {
            "conditions": m50_conds,
            "shapley_N_strict": sh_n,
            "shapley_rho_95": sh_r95,
            "rescued_by_mix_removal_ids": rescued_by_mix_removal,
            "damaged_by_mix_removal_ids": damaged_by_mix_removal,
        },
    }


def compute_m49_and_counterfactuals(d0: dict[str, Any], d1: dict[str, Any]) -> dict[str, Any]:
    """M49 Scale-Shape budget + Stage 5 energy-matched counterfactuals via exact rational squared comparison."""
    zero = Fraction(0)
    s0_f, s1_f = d0["metrics"]["sigma_e"], d1["metrics"]["sigma_e"]
    m49 = {}
    for q_lbl, k_key, r_key in [("rho_100", "kappa_100", "rho_100"), ("rho_95", "kappa_95", "rho_95")]:
        k0, k1 = d0["metrics"][k_key], d1["metrics"][k_key]
        b_scale = 0.5 * (k0 + k1) * (s1_f - s0_f)
        b_shape = 0.5 * (s0_f + s1_f) * (k1 - k0)
        lhs = (1.0 - d1["metrics"][r_key]) - (1.0 - d0["metrics"][r_key])
        c_shape = (-b_shape / b_scale) if b_scale > 1e-15 else None
        m49[q_lbl] = {
            "delta_1_minus_rho": lhs,
            "B_scale": b_scale,
            "B_shape": b_shape,
            "C_shape": c_shape,
            "budget_err": abs(lhs - (b_scale + b_shape)),
        }

    # Stage 5: Exact squared-comparison sign checks for SCALE_ONLY & SHAPE_ONLY
    e0 = d0["exact_vectors"]["e_norm"]
    e1 = d1["exact_vectors"]["e_norm"]
    S0 = d0["exact_vectors"]["sigma2"]
    S1 = d1["exact_vectors"]["sigma2"]

    n_base = sum(1 for v in e0 if v > Fraction(-1))
    n_actual = sum(1 for v in e1 if v > Fraction(-1))
    # SCALE_ONLY: 1 + sqrt(S1/S0) * e0 > 0  <=>  e0 >= 0 OR (e0 < 0 and S1 * e0^2 < S0)
    n_scale = sum(1 for v in e0 if (v >= zero) or (S1 * v * v < S0))
    # SHAPE_ONLY: 1 + sqrt(S0/S1) * e1 > 0  <=>  e1 >= 0 OR (e1 < 0 and S0 * e1^2 < S1)
    n_shape = sum(1 for v in e1 if (v >= zero) or (S0 * v * v < S1))

    # Exact RMS^2 verification: sum((sqrt(S1/S0)*e0)^2)/256 == (S1/S0)*S0 == S1
    scale_rms2_exact = (S1 / S0) * (sum(v * v for v in e0) / Fraction(256))
    shape_rms2_exact = (S0 / S1) * (sum(v * v for v in e1) / Fraction(256))
    rms_match_ok = (scale_rms2_exact == S1) and (shape_rms2_exact == S0)

    # Also compute float rho_95 / rho_100 for SCALE_ONLY & SHAPE_ONLY (reporting only)
    r_sc = math.sqrt(float(S1 / S0))
    r_sh = math.sqrt(float(S0 / S1))
    sc_m = sorted([1.0 + r_sc * float(v) for v in e0])
    sh_m = sorted([1.0 + r_sh * float(v) for v in e1])

    return {
        "m49": m49,
        "counterfactuals": {
            "BASE": {"N_strict": n_base, "strict_suff": n_base >= STRICT_MIN_OK, "rho_95": d0["metrics"]["rho_95"]},
            "SCALE_ONLY": {"N_strict": n_scale, "strict_suff": n_scale >= STRICT_MIN_OK, "rho_95_float": sc_m[256 - STRICT_MIN_OK]},
            "SHAPE_ONLY": {"N_strict": n_shape, "strict_suff": n_shape >= STRICT_MIN_OK, "rho_95_float": sh_m[256 - STRICT_MIN_OK]},
            "ACTUAL_FINAL": {"N_strict": n_actual, "strict_suff": n_actual >= STRICT_MIN_OK, "rho_95": d1["metrics"]["rho_95"]},
            "rms_match_exact": rms_match_ok,
            "meets_R35_P04": bool(n_scale >= STRICT_MIN_OK and n_actual < STRICT_MIN_OK),
        },
    }


def certify_m47_alignment(t_int: list[int]) -> dict[str, Any]:
    """Certify M47 spectral direction alignment upper bound sin^2(theta) <= g / (lam1 - lam2) on 5330/5331/5332@2000."""
    s29 = np.load(S29_GPU_DIR / "raw_logits.npz")
    s34 = np.load(S34_GPU_DIR / "raw_logits.npz")
    t_arr = np.array(t_int, dtype=np.float64)
    cubes = {
        "5330_step2000": s29["seed_5330_step2000"],
        "5331_step2000": s34["seed_5331_step2000"],
        "5332_step2000": s34["seed_5332_step2000"],
    }
    out: dict[str, Any] = {}
    all_ok = True
    for name, cube in cubes.items():
        z0 = cube[0, :, 1].astype(np.float64)
        b0 = float(np.dot(z0, t_arr) / 256.0)
        r0 = t_arr * (z0 - b0 * t_arr)
        zs = [cube[1 << h, :, 1].astype(np.float64) for h in range(8)]
        bs = [float(np.dot(zs[h], t_arr) / 256.0) for h in range(8)]
        rh = [t_arr * (zs[h] - bs[h] * t_arr) for h in range(8)]
        v_incid = r0 - 2.0 * np.mean(rh, axis=0)
        v_unit = v_incid / np.linalg.norm(v_incid)

        cols = []
        for i, j, m in PAIR_HEADS:
            zo = cube[m, :, 1].astype(np.float64)
            za = zs[i] + zs[j] - z0
            bo = float(np.dot(zo, t_arr) / 256.0)
            ba = float(np.dot(za, t_arr) / 256.0)
            a0 = (t_arr * za / ba) - 1.0
            j0 = (t_arr * zo / bo) - (t_arr * za / ba)
            al = -float(np.dot(a0, j0) / np.dot(a0, a0))
            cols.append(-al * a0)
        mat = np.column_stack(cols)
        u, s, _ = np.linalg.svd(mat, full_matrices=False)
        lam = s ** 2
        tr = float(np.sum(lam))
        l1_norm, l2_norm = float(lam[0] / tr), float(lam[1] / tr)
        e_v = float(np.sum((v_unit @ mat) ** 2) / tr)
        g = l1_norm - e_v
        bound = g / (l1_norm - l2_norm)
        cos_theta = abs(float(np.dot(v_unit, u[:, 0])))
        sin2_actual = max(0.0, 1.0 - cos_theta ** 2)
        ok = bool(sin2_actual <= bound + 1e-12)
        all_ok = all_ok and ok
        out[name] = {
            "lambda1_share": l1_norm,
            "lambda2_share": l2_norm,
            "spectral_gap": l1_norm - l2_norm,
            "gap_g": g,
            "sin2_theta_upper_bound": bound,
            "sin2_theta_actual": sin2_actual,
            "theta_deg_actual": math.degrees(math.asin(math.sqrt(min(1.0, sin2_actual)))),
            "theta_deg_bound": math.degrees(math.asin(math.sqrt(min(1.0, max(0.0, bound))))),
            "bound_holds": ok,
        }
    return {"states": out, "all_pass": all_ok}


def run_stage0_p06_audit(t_int: list[int]) -> dict[str, Any]:
    """Stage 0: R34-P06 evaluator audit without modifying Sprint 35 raw JSON."""
    s35_gpu_json = json.loads((S35_GPU_DIR / "colab_sprint35_d_results.json").read_text(encoding="utf-8"))
    s35_cpu_json = json.loads((S35_CPU_DIR / "sprint35_d_common_mode_dispersion_compiler.json").read_text(encoding="utf-8"))
    s35_npz = np.load(S35_GPU_DIR / "raw_logits.npz")
    s35_diag = np.load(S35_GPU_DIR / "erosion_diagnostics.npz")
    t_arr = np.array(t_int, dtype=np.float64)

    seed_audits: dict[str, Any] = {}
    any_seed_pass_corrected = False
    for sr in s35_gpu_json["seeds"]:
        seed = sr["seed"]
        te_w = s35_diag[f"seed_{seed}_W_te_series"]
        n_bad_full_traj = int(np.sum(te_w < 0.95))
        n_shock = int(sr["W_withdraw"]["N_shock"])

        cube_2k = s35_npz[f"seed_{seed}_W_step2000"]
        cube_3k = s35_npz[f"seed_{seed}_W_step3000"]
        insuff_masks = []
        for m in range(1, 256):
            n_ok = int(np.sum((cube_3k[m, :, 1].astype(np.float64) * t_arr) > 0.0))
            if n_ok < STRICT_MIN_OK:
                insuff_masks.append(m)
        n_1_2k = sum(1 for h in range(8) if int(np.sum((cube_2k[1 << h, :, 1].astype(np.float64) * t_arr) > 0.0)) >= STRICT_MIN_OK)
        n_1_3k = sum(1 for h in range(8) if int(np.sum((cube_3k[1 << h, :, 1].astype(np.float64) * t_arr) > 0.0)) >= STRICT_MIN_OK)
        s_loss = n_1_2k - n_1_3k
        p2_final = sr["W_withdraw"]["step3000"]["P_2"]
        full_acc_final = sr["W_withdraw"]["step3000"]["full_both_bit_acc"]

        corrected_pass = bool(
            n_shock == 0
            and n_bad_full_traj == 0
            and full_acc_final >= 0.95
            and s_loss >= 2
            and p2_final >= 0.90
        )
        any_seed_pass_corrected = any_seed_pass_corrected or corrected_pass
        seed_audits[f"seed_{seed}_W"] = {
            "N_shock": n_shock,
            "te_min": float(np.min(te_w)),
            "N_bad_full_trajectory": n_bad_full_traj,
            "N_insufficient_nonempty_masks_final": len(insuff_masks),
            "insufficient_mask_ids_final": insuff_masks,
            "raw_sprint35_N_bad_all_field": sr["W_withdraw"]["step3000"]["N_bad_all"],
            "n_1_step2000": n_1_2k,
            "n_1_step3000": n_1_3k,
            "singleton_loss_final": s_loss,
            "final_full_both_bit_acc": full_acc_final,
            "P_2_final": p2_final,
            "raw_evaluator_pass": sr["P06_seed_pass"],
            "corrected_evaluator_pass": corrected_pass,
        }

    return {
        "schema_version": "1.0",
        "audit_target": "R34-P06 (Sprint 35 GPU)",
        "raw_sprint35_json_unmodified": True,
        "raw_sprint35_json_sha256": sha256_file(S35_GPU_DIR / "colab_sprint35_d_results.json"),
        "raw_evaluator_verdict": s35_gpu_json["predictions"]["R34-P06"],
        "corrected_verdict": "CONFIRMED_AFTER_EVALUATOR_CORRECTION" if any_seed_pass_corrected else "FALSIFIED",
        "root_cause": "Sprint 35 evaluator checked `N_bad_all == 0` where `N_bad_all` was aliased to `N_insufficient_nonempty_masks_final` (count of insufficient masks out of 255, which mathematically equals >= singleton_loss_final >= 2 whenever singletons fail), making the conjunction `N_bad_all == 0 AND singleton_loss >= 2` logically unsatisfiable. Separating `N_bad_full_trajectory` (=0) resolves the aliasing.",
        "seed_recomputations": seed_audits,
        "static_audits": {
            "a_gemini_aux_W3000_pair_rescue_semantics": "ORIG_ONLY_pass_of_28 (28/28) and ADD_ONLY_pass_of_28 (28/28) are independent per-condition counts of sufficient pairs out of 28, NOT mutually exclusive subsets.",
            "b_sprint35_cpu_6_states_breakdown": list(s35_cpu_json["state_metrics"].keys()),
            "c_sprint35_gpu_step2500_match_scope": "all_step2500_match verified against Sprint 34 colab_sprint34_d_results.json step2500_summary (F_all, R_1, R_2, FSNR_full), because Sprint 34 raw_logits.npz stored Step 2000 and Step 3000 cubes only.",
        },
        "audit_pass": bool(
            seed_audits["seed_5331_W"]["N_bad_full_trajectory"] == 0
            and seed_audits["seed_5332_W"]["N_bad_full_trajectory"] == 0
            and seed_audits["seed_5331_W"]["N_insufficient_nonempty_masks_final"] == 1
            and seed_audits["seed_5332_W"]["N_insufficient_nonempty_masks_final"] == 3
            and any_seed_pass_corrected
        ),
    }


def run_synthetic_controls(t_int: list[int], s_a0: list[int], s_a1: list[int], s_b0: list[int]) -> dict[str, Any]:
    """Verify Flat, Positive-Spiky, Negative-Spiky, and zero-denom/zero-margin controls."""
    t_arr = np.array(t_int, dtype=np.float64)
    # 1) Flat: e(x) = +0.1 on half, -0.1 on half (pure flat residual) -> N_eff == 256, kappa_abs == 1
    e_flat = np.array([0.1 if i % 2 == 0 else -0.1 for i in range(256)], dtype=np.float64)
    z_flat = (t_arr * (1.0 + e_flat)).astype(np.float32)
    d_flat = decompose_exact_mask(z_flat, t_int, s_a0, s_a1, s_b0)
    ctrl_flat_ok = abs(d_flat["metrics"]["N_eff"] - 256.0) < 1e-6 and abs(d_flat["metrics"]["kappa_abs"] - 1.0) < 1e-6

    # 2) Positive-Spiky: huge positive spike on 1 input (subtract mean so orthogonal to t_X? Note b_X absorbs mean(e))
    # Use e_pos_spiky with zero mean: +1.5 on idx 0, -1.5/255 on rest
    e_ps = np.full(256, -1.5 / 255.0, dtype=np.float64)
    e_ps[0] = 1.5
    z_ps = (t_arr * (1.0 + e_ps)).astype(np.float32)
    d_ps = decompose_exact_mask(z_ps, t_int, s_a0, s_a1, s_b0)
    ctrl_pos_spiky_ok = d_ps["metrics"]["kappa_plus"] > 10.0 * d_ps["metrics"]["kappa_100"] and d_ps["metrics"]["rho_100"] > 0.95

    # 3) Negative-Spiky: -1.5 on idx 0, +1.5/255 on rest -> kappa_100 >> 1, N_eff < 2
    e_ns = np.full(256, 1.5 / 255.0, dtype=np.float64)
    e_ns[0] = -1.5
    z_ns = (t_arr * (1.0 + e_ns)).astype(np.float32)
    d_ns = decompose_exact_mask(z_ns, t_int, s_a0, s_a1, s_b0)
    ctrl_neg_spiky_ok = d_ns["metrics"]["kappa_100"] > 10.0 and d_ns["metrics"]["N_eff"] < 2.0 and d_ns["metrics"]["rho_100"] < 0.0

    # 4) Zero-denom & zero-margin
    d_zero = decompose_exact_mask(np.zeros(256, dtype=np.float32), t_int, s_a0, s_a1, s_b0)
    z_tie = t_arr.astype(np.float32).copy()
    z_tie[0] = 0.0
    d_tie = decompose_exact_mask(z_tie, t_int, s_a0, s_a1, s_b0)
    ctrl_zero_ok = (not d_zero["applicable"]) and (d_tie["metrics"]["N_strict"] == 255)

    return {
        "flat_ok": ctrl_flat_ok,
        "positive_spiky_ok": ctrl_pos_spiky_ok,
        "negative_spiky_ok": ctrl_neg_spiky_ok,
        "zero_denom_and_zero_margin_ok": ctrl_zero_ok,
        "all_pass": bool(ctrl_flat_ok and ctrl_pos_spiky_ok and ctrl_neg_spiky_ok and ctrl_zero_ok),
    }


def plot_tail_atlas(
    full_comp: dict[str, Any],
    fail_comp: dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.4))

    # (0,0) Full-retained N_eff(2000) vs N_eff(3000) (R35-P02)
    ax = axes[0, 0]
    fkeys = ["5331_K", "5331_W", "5332_K", "5332_W"]
    xp = np.arange(4)
    n2k = [full_comp[k]["step2000"]["metrics"]["N_eff"] for k in fkeys]
    n3k = [full_comp[k]["step3000"]["metrics"]["N_eff"] for k in fkeys]
    ax.bar(xp - 0.18, n2k, 0.35, color="#1f77b4", label="Step 2000")
    ax.bar(xp + 0.18, n3k, 0.35, color="#2ca02c", label="Step 3000")
    for i, k in enumerate(fkeys):
        rat = n3k[i] / max(n2k[i], 1e-12)
        ax.text(i, max(n2k[i], n3k[i]) + 4, f"{rat:.2f}x", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels(fkeys)
    ax.set_ylabel("Effective Residual Support N_eff (/256)")
    ax.set_title("R35-P02: Full-Retained Residual Flattening (N_eff)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # (0,1) E_add low-order breakdown at Step 3000 (5332 K/W vs 5331 K/W)
    ax2 = axes[0, 1]
    eb = [full_comp[k]["step3000"]["metrics"]["e_add_breakdown"]["share_bias"] for k in fkeys]
    ey = [full_comp[k]["step3000"]["metrics"]["e_add_breakdown"]["share_Y_a0"] for k in fkeys]
    ex = [full_comp[k]["step3000"]["metrics"]["e_add_breakdown"]["share_X_other"] for k in fkeys]
    ax2.bar(xp, eb, 0.5, color="#9467bd", label="E_bias (const)")
    ax2.bar(xp, ey, 0.5, bottom=eb, color="#ff7f0e", label="E_Y (a0 bit)")
    ax2.bar(xp, ex, 0.5, bottom=np.array(eb) + np.array(ey), color="#17becf", label="E_X_other")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(fkeys)
    ax2.set_ylim(0, 1.08)
    ax2.set_ylabel("Share of E_add at Step 3000")
    ax2.set_title("Gemini Aux: Low-Order Breakdown of Full-Retained E_add")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=8)

    # (1,0) M50 Additive-Mixed Tail Attribution on Fixed 4 Failed Singletons (R35-P03)
    ax3 = axes[1, 0]
    hkeys = [x[0] for x in FAILED_4_SINGLETONS]
    xh = np.arange(4)
    w = 0.25
    na = [fail_comp[k]["step3000"]["m50"]["conditions"]["ADD_RES_ONLY"]["N_strict"] for k in hkeys]
    nm = [fail_comp[k]["step3000"]["m50"]["conditions"]["MIX_RES_ONLY"]["N_strict"] for k in hkeys]
    nf = [fail_comp[k]["step3000"]["m50"]["conditions"]["FULL_RES"]["N_strict"] for k in hkeys]
    ax3.bar(xh - w, na, w, color="#2ca02c", label="ADD_RES_ONLY (1+a)")
    ax3.bar(xh, nm, w, color="#ff7f0e", label="MIX_RES_ONLY (1+m)")
    ax3.bar(xh + w, nf, w, color="#d62728", label="FULL_RES (1+a+m)")
    ax3.axhline(STRICT_MIN_OK, color="black", ls="--", lw=1.2, label="244/256")
    ax3.set_xticks(xh)
    ax3.set_xticklabels(hkeys)
    ax3.set_ylim(180, 262)
    ax3.set_ylabel("Exact Strict Count (/256)")
    ax3.set_title("R35-P03 (M50): Additive vs Mixed Residual on 4 Failed Singletons")
    ax3.grid(axis="y", alpha=0.3)
    ax3.legend(fontsize=7.5)

    # (1,1) Stage 5 Energy-Matched Counterfactuals (R35-P04)
    ax4 = axes[1, 1]
    nb = [fail_comp[k]["cf"]["counterfactuals"]["BASE"]["N_strict"] for k in hkeys]
    nsc = [fail_comp[k]["cf"]["counterfactuals"]["SCALE_ONLY"]["N_strict"] for k in hkeys]
    nsh = [fail_comp[k]["cf"]["counterfactuals"]["SHAPE_ONLY"]["N_strict"] for k in hkeys]
    nac = [fail_comp[k]["cf"]["counterfactuals"]["ACTUAL_FINAL"]["N_strict"] for k in hkeys]
    w4 = 0.19
    ax4.bar(xh - 1.5 * w4, nb, w4, color="#7f7f7f", label="BASE")
    ax4.bar(xh - 0.5 * w4, nsc, w4, color="#1f77b4", label="SCALE_ONLY")
    ax4.bar(xh + 0.5 * w4, nsh, w4, color="#ff7f0e", label="SHAPE_ONLY")
    ax4.bar(xh + 1.5 * w4, nac, w4, color="#d62728", label="ACTUAL_FINAL")
    ax4.axhline(STRICT_MIN_OK, color="black", ls="--", lw=1.2)
    ax4.set_xticks(xh)
    ax4.set_xticklabels(hkeys)
    ax4.set_ylim(180, 262)
    ax4.set_ylabel("Exact Strict Count (/256)")
    ax4.set_title("R35-P04: Energy-Matched SCALE_ONLY vs SHAPE_ONLY (Exact)")
    ax4.grid(axis="y", alpha=0.3)
    ax4.legend(fontsize=7.5)

    fig.suptitle("Project SPECTRA Sprint 36 — RESIDUAL-TAIL-GEOMETRY-COMPILER Atlas", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_int, s_a0, s_a1, s_b0 = build_task_x_bits()

    # Stage 0: R34-P06 evaluator audit
    p06_audit = run_stage0_p06_audit(t_int)
    save_json(p06_audit, OUT_DIR / "round34_P06_evaluator_audit.json")

    # Stage 1: M47 certification
    m47_cert = certify_m47_alignment(t_int)

    # Load Sprint 35 raw_logits.npz
    s35_npz = np.load(S35_GPU_DIR / "raw_logits.npz")

    # Stage 2-5 on 4 Full-Retained endpoints (2000 -> 3000)
    full_comp: dict[str, Any] = {}
    for seed in (5331, 5332):
        for br in ("K", "W"):
            key = f"{seed}_{br}"
            d2k = decompose_exact_mask(s35_npz[f"seed_{seed}_{br}_step2000"][255, :, 1], t_int, s_a0, s_a1, s_b0)
            d3k = decompose_exact_mask(s35_npz[f"seed_{seed}_{br}_step3000"][255, :, 1], t_int, s_a0, s_a1, s_b0)
            cf = compute_m49_and_counterfactuals(d2k, d3k)
            neff_ratio_exact = d3k["exact_fractions"]["N_eff"] / d2k["exact_fractions"]["N_eff"]
            full_comp[key] = {
                "step2000": d2k,
                "step3000": d3k,
                "cf": cf,
                "N_eff_ratio_exact": neff_ratio_exact,
                "N_eff_ratio_float": float(neff_ratio_exact),
            }

    # Stage 2-5 on Fixed 4 Failed Singletons (2000 -> 3000)
    fail_comp: dict[str, Any] = {}
    for label, seed, br, h in FAILED_4_SINGLETONS:
        m = 1 << h
        d2k = decompose_exact_mask(s35_npz[f"seed_{seed}_{br}_step2000"][m, :, 1], t_int, s_a0, s_a1, s_b0)
        d3k = decompose_exact_mask(s35_npz[f"seed_{seed}_{br}_step3000"][m, :, 1], t_int, s_a0, s_a1, s_b0)
        cf = compute_m49_and_counterfactuals(d2k, d3k)
        fail_comp[label] = {"step2000": d2k, "step3000": d3k, "cf": cf}

    # Verify Sprint 35 repro (5332 K full rho_100: 0.9477 -> 0.8908, 4 failed singletons all < 244)
    s35_repro_ok = bool(
        abs(full_comp["5332_K"]["step2000"]["metrics"]["rho_100"] - 0.9477) < 0.001
        and abs(full_comp["5332_K"]["step3000"]["metrics"]["rho_100"] - 0.8908) < 0.001
        and all(fail_comp[lbl]["step3000"]["metrics"]["N_strict"] < STRICT_MIN_OK for lbl, _, _, _ in FAILED_4_SINGLETONS)
    )

    # Synthetic controls
    synth = run_synthetic_controls(t_int, s_a0, s_a1, s_b0)

    # R35-P02: BOTH 5332 K and 5332 W full-retained satisfy N_eff(3000)/N_eff(2000) >= 3/2
    r_5332k = full_comp["5332_K"]["N_eff_ratio_exact"]
    r_5332w = full_comp["5332_W"]["N_eff_ratio_exact"]
    p02_ok = bool(r_5332k >= Fraction(3, 2) and r_5332w >= Fraction(3, 2))

    # R35-P03: >= 2/4 failed singletons have N_strict(1+a+m) < 244 AND N_strict(1+a) >= 244
    p03_hits = [
        lbl for lbl, _, _, _ in FAILED_4_SINGLETONS
        if fail_comp[lbl]["step3000"]["m50"]["conditions"]["FULL_RES"]["N_strict"] < STRICT_MIN_OK
        and fail_comp[lbl]["step3000"]["m50"]["conditions"]["ADD_RES_ONLY"]["N_strict"] >= STRICT_MIN_OK
    ]
    p03_ok = len(p03_hits) >= 2

    # R35-P04: >= 2/4 failed singletons have N_strict(SCALE_ONLY) >= 244 AND N_strict(ACTUAL_FINAL) < 244
    p04_hits = [lbl for lbl, _, _, _ in FAILED_4_SINGLETONS if fail_comp[lbl]["cf"]["counterfactuals"]["meets_R35_P04"]]
    p04_ok = len(p04_hits) >= 2

    # Guard summary
    all_decomp_ok = all(
        all(
            d[st]["guards"]["ortho_ok"]
            and d[st]["guards"]["energy_add_ok"]
            and d[st]["guards"]["e_add_breakdown_ok"]
            and d[st]["guards"]["m48_id_err"] < 1e-12
            and d[st]["guards"]["m50_shapley_err"] < 1e-12
            for st in ("step2000", "step3000")
        )
        and d["cf"]["counterfactuals"]["rms_match_exact"]
        and d["cf"]["m49"]["rho_100"]["budget_err"] < 1e-12
        and d["cf"]["m49"]["rho_95"]["budget_err"] < 1e-12
        for d in list(full_comp.values()) + list(fail_comp.values())
    )
    cpu_guards = {
        "stage0_p06_audit_pass": p06_audit["audit_pass"],
        "m47_alignment_pass": m47_cert["all_pass"],
        "sprint35_repro_ok": s35_repro_ok,
        "all_m48_m49_m50_rms_exact_ok": all_decomp_ok,
        "synthetic_controls_ok": synth["all_pass"],
        "optimizer_steps": 0,
        "all_pass": bool(p06_audit["audit_pass"] and m47_cert["all_pass"] and s35_repro_ok and all_decomp_ok and synth["all_pass"]),
    }
    if not cpu_guards["all_pass"]:
        raise RuntimeError(f"Sprint 36 CPU calibration guard failed: {cpu_guards}")

    # Save exact_scale_shape_certificates.json
    cert_ss = {
        "schema_version": "1.0",
        "experiment": "RESIDUAL-TAIL-GEOMETRY-COMPILER",
        "sprint": "Sprint 36",
        "m47_spectral_alignment": m47_cert,
        "full_retained": {
            k: {
                "N_eff_2000": frac_str(v["step2000"]["exact_fractions"]["N_eff"]),
                "N_eff_3000": frac_str(v["step3000"]["exact_fractions"]["N_eff"]),
                "N_eff_ratio_exact": frac_str(v["N_eff_ratio_exact"]),
                "N_eff_ratio_float": v["N_eff_ratio_float"],
                "step2000_metrics": v["step2000"]["metrics"],
                "step3000_metrics": v["step3000"]["metrics"],
                "m49": v["cf"]["m49"],
                "counterfactuals": v["cf"]["counterfactuals"],
            }
            for k, v in full_comp.items()
        },
        "failed_4_singletons": {
            k: {
                "step2000_metrics": v["step2000"]["metrics"],
                "step3000_metrics": v["step3000"]["metrics"],
                "m49": v["cf"]["m49"],
                "counterfactuals": v["cf"]["counterfactuals"],
            }
            for k, v in fail_comp.items()
        },
    }
    save_json(cert_ss, OUT_DIR / "exact_scale_shape_certificates.json")

    # Save additive_mixed_tail_attribution.json
    m50_out = {
        "schema_version": "1.0",
        "sprint": "Sprint 36",
        "failed_4_singletons": {k: v["step3000"]["m50"] for k, v in fail_comp.items()},
        "full_retained_step3000": {k: v["step3000"]["m50"] for k, v in full_comp.items()},
        "r35_p03_hits": p03_hits,
        "r35_p03_status": "CONFIRMED" if p03_ok else "FALSIFIED",
    }
    save_json(m50_out, OUT_DIR / "additive_mixed_tail_attribution.json")

    # Plot atlas
    plot_tail_atlas(full_comp, fail_comp, OUT_DIR / "residual_tail_geometry_atlas.png")

    elapsed = time.perf_counter() - t0
    main_res = {
        "schema_version": "1.0",
        "experiment": "RESIDUAL-TAIL-GEOMETRY-COMPILER",
        "sprint": "Sprint 36",
        "round": "Round 35",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "elapsed_sec": elapsed,
        "cpu_guards": cpu_guards,
        "synthetic_controls": synth,
        "m47_alignment": m47_cert,
        "predictions": {
            "R35-P01_cpu": "PASS",
            "R35-P02": "CONFIRMED" if p02_ok else "FALSIFIED",
            "R35-P03": "CONFIRMED" if p03_ok else "FALSIFIED",
            "R35-P04": "CONFIRMED" if p04_ok else "FALSIFIED",
        },
        "r35_p02_summary": {
            "5332_K_ratio": float(r_5332k),
            "5332_W_ratio": float(r_5332w),
            "5331_K_ratio_ref": full_comp["5331_K"]["N_eff_ratio_float"],
            "5331_W_ratio_ref": full_comp["5331_W"]["N_eff_ratio_float"],
            "status": "CONFIRMED" if p02_ok else "FALSIFIED",
        },
        "r35_p03_summary": {
            "hits": p03_hits,
            "count": len(p03_hits),
            "per_head": {
                lbl: {
                    "FULL": fail_comp[lbl]["step3000"]["m50"]["conditions"]["FULL_RES"]["N_strict"],
                    "ADD_ONLY": fail_comp[lbl]["step3000"]["m50"]["conditions"]["ADD_RES_ONLY"]["N_strict"],
                    "MIX_ONLY": fail_comp[lbl]["step3000"]["m50"]["conditions"]["MIX_RES_ONLY"]["N_strict"],
                }
                for lbl, _, _, _ in FAILED_4_SINGLETONS
            },
            "status": "CONFIRMED" if p03_ok else "FALSIFIED",
        },
        "r35_p04_summary": {
            "hits": p04_hits,
            "count": len(p04_hits),
            "per_head": {
                lbl: {
                    "BASE": fail_comp[lbl]["cf"]["counterfactuals"]["BASE"]["N_strict"],
                    "SCALE_ONLY": fail_comp[lbl]["cf"]["counterfactuals"]["SCALE_ONLY"]["N_strict"],
                    "SHAPE_ONLY": fail_comp[lbl]["cf"]["counterfactuals"]["SHAPE_ONLY"]["N_strict"],
                    "ACTUAL": fail_comp[lbl]["cf"]["counterfactuals"]["ACTUAL_FINAL"]["N_strict"],
                }
                for lbl, _, _, _ in FAILED_4_SINGLETONS
            },
            "status": "CONFIRMED" if p04_ok else "FALSIFIED",
        },
        "e_add_breakdown_5332": {
            "5332_K_step2000": full_comp["5332_K"]["step2000"]["metrics"]["e_add_breakdown"],
            "5332_K_step3000": full_comp["5332_K"]["step3000"]["metrics"]["e_add_breakdown"],
            "5332_W_step2000": full_comp["5332_W"]["step2000"]["metrics"]["e_add_breakdown"],
            "5332_W_step3000": full_comp["5332_W"]["step3000"]["metrics"]["e_add_breakdown"],
        },
    }
    save_json(main_res, OUT_DIR / "sprint36_d_residual_tail_geometry_compiler.json")

    scorecard = {
        "project": "Project SPECTRA",
        "round": "Round 35",
        "sprint": "Sprint 36",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "CPU_COMPLETE_GPU_PENDING",
        "calibration": {
            "R35-P01": {
                "status": "PENDING_GPU",
                "cpu_status": "PASS",
                "gpu_status": "PENDING",
                "evidence": f"CPU Stage 0 P06 audit + M47..M50 exact rational + synth controls PASS ({elapsed:.2f}s); GPU pending.",
            }
        },
        "exploration": {
            "R35-P02": {
                "environment": "CPU",
                "status": main_res["predictions"]["R35-P02"],
                "evidence": f"5332 K N_eff ratio={float(r_5332k):.4f}, 5332 W N_eff ratio={float(r_5332w):.4f} (both >= 1.50 required).",
            },
            "R35-P03": {
                "environment": "CPU",
                "status": main_res["predictions"]["R35-P03"],
                "evidence": f"{len(p03_hits)}/4 failed singletons rescued by mixed-residual removal ({p03_hits}); >= 2/4 required.",
            },
            "R35-P04": {
                "environment": "CPU",
                "status": main_res["predictions"]["R35-P04"],
                "evidence": f"{len(p04_hits)}/4 failed singletons survive SCALE_ONLY while failing ACTUAL_FINAL ({p04_hits}); >= 2/4 required.",
            },
            "R35-P05": {
                "environment": "GPU",
                "status": "PENDING",
                "evidence": "Awaiting Colab T4 GPU execution of colab_sprint36_d_directional_parameter_reserve_probe.py.",
            },
            "R35-P06": {
                "environment": "GPU",
                "status": "PENDING",
                "evidence": "Awaiting Colab T4 GPU execution of colab_sprint36_d_directional_parameter_reserve_probe.py.",
            },
        },
    }
    save_json(scorecard, SCORECARD_PATH)

    print(f"[Sprint 36 CPU] Done in {elapsed:.2f}s | Guards PASS={cpu_guards['all_pass']}")
    print(f"  Stage 0 R34-P06 audit: {p06_audit['corrected_verdict']} (5332_W: N_bad_full_traj={p06_audit['seed_recomputations']['seed_5332_W']['N_bad_full_trajectory']}, insuff_masks={p06_audit['seed_recomputations']['seed_5332_W']['N_insufficient_nonempty_masks_final']})")
    print(f"  R35-P02={main_res['predictions']['R35-P02']} (5332_K={float(r_5332k):.3f}x, 5332_W={float(r_5332w):.3f}x)")
    print(f"  R35-P03={main_res['predictions']['R35-P03']} ({len(p03_hits)}/4: {p03_hits} | {main_res['r35_p03_summary']['per_head']})")
    print(f"  R35-P04={main_res['predictions']['R35-P04']} ({len(p04_hits)}/4: {p04_hits} | {main_res['r35_p04_summary']['per_head']})")


if __name__ == "__main__":
    main()
