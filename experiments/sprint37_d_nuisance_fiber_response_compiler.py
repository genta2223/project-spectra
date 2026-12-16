"""Project SPECTRA — Sprint 37 CPU Experiment (`NUISANCE-FIBER-RESPONSE-COMPILER`):
Stage 1: M53..M56 Exact Rational Walsh-a0 Projection, Sprint 36 Repro, & 6 Synthetic Controls,
Stage 2-3: M54/M55 Nuisance-Fiber Tail Concentration & Structured Lower Bound (R36-P02, R36-P03),
Stage 4: M56 Cooperative Failure Input Sets on Fixed 4 Failed Singletons,
Stage 5-6: M57/M58 Even-Odd Nonlinearity & Rank-Switch Decomposition (R36-P04 Reverification),
           Gemini Aux (a) JVP Signal vs Residual Orthogonal Decomposition,
           Gemini Aux (b) Exact Broken Weakest-Pair Identification on `5332_W BACKBONE_GRADIENT -0.001`.

All Walsh-a0 projections, energy identities, fiber counts, L_structured bounds, cooperative
failure sets, and R36-P02..P04 checks use exact rational arithmetic (`fractions.Fraction`).
M57/M58 directional response checks use float64 with exact identity residuals (< 1e-12).

Strictly obeys `AST assert == 0`, zero training updates (`optimizer_steps == 0`), and CPU budget <= 120s.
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
if str(REPO_ROOT / "colab") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "colab"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call

from common.spectra_audit import save_json
import colab_sprint36_d_directional_parameter_reserve_probe as s36_mod

S35_GPU_DIR = REPO_ROOT / "results/sprint35_colab/probe_d"
S36_CPU_DIR = REPO_ROOT / "results/sprint36/probe_d"
S36_GPU_DIR = REPO_ROOT / "results/sprint36_colab/probe_d"
OUT_DIR = REPO_ROOT / "results/sprint37/probe_d"
SCORECARD_PATH = REPO_ROOT / "results/sprint37/round36_full_scorecard.json"

STRICT_MIN_OK = 244
REL_EPS = 0.001
REL_EPS_FRAC = Fraction(1, 1000)
PRIMARY_MASKS = [("full", 255)] + [(f"h{h}", 1 << h) for h in range(8)]
MODEL_KEYS = [
    "seed_5331_K_step3000",
    "seed_5331_W_step3000",
    "seed_5332_K_step3000",
    "seed_5332_W_step3000",
]
DIR_NAMES = ["BACKBONE_ISOTROPIC", "READOUT_ISOTROPIC", "BACKBONE_GRADIENT"]
FAILED_4_SINGLETONS = [
    ("5331_W_h3", "seed_5331_W_step3000", 3),
    ("5332_W_h3", "seed_5332_W_step3000", 3),
    ("5332_W_h4", "seed_5332_W_step3000", 4),
    ("5332_W_h6", "seed_5332_W_step3000", 6),
]


def build_task_x_bits() -> tuple[list[int], list[int]]:
    t_int, u_a0 = [], []
    for idx in range(256):
        a, b = idx // 16, idx % 16
        a0, a1, b0 = a & 1, (a >> 1) & 1, b & 1
        t_int.append(-(1 if a1 == 0 else -1) * (1 if b0 == 0 else -1))
        u_a0.append(1 if a0 == 1 else -1)
    return t_int, u_a0


def f32_to_frac_vec(arr: np.ndarray) -> list[Fraction]:
    return [Fraction(float(np.float32(v))) for v in arr]


def frac_str(f: Fraction) -> str:
    return f"{f.numerator}/{f.denominator}"


def analyze_walsh_leakage_exact(z_vec: list[Fraction], t_int: list[int], u_a0: list[int]) -> dict[str, Any]:
    """Exact rational M53/M54/M55 Walsh-a0 projection, structured lower bound, and adverse fiber T_13."""
    zero, one = Fraction(0), Fraction(1)
    n256 = Fraction(256)
    b = sum(z_vec[i] * t_int[i] for i in range(256)) / n256
    if b <= zero:
        return {"applicable": False, "b_X": float(b)}

    c = sum(z_vec[i] * u_a0[i] for i in range(256)) / n256
    w = [z_vec[i] - b * t_int[i] - c * u_a0[i] for i in range(256)]

    # Exact orthogonality & Parseval checks
    ortho_tu = sum(t_int[i] * u_a0[i] for i in range(256)) == 0
    ortho_tw = sum(t_int[i] * w[i] for i in range(256)) == zero
    ortho_uw = sum(u_a0[i] * w[i] for i in range(256)) == zero
    z_e = sum(v * v for v in z_vec)
    w_e = sum(v * v for v in w)
    parseval_ok = (z_e == n256 * b * b + n256 * c * c + w_e)

    ell = c / b
    abs_ell = abs(ell)
    chi = [t_int[i] * u_a0[i] for i in range(256)]
    e_rem = [t_int[i] * w[i] / b for i in range(256)]
    f_margin = [one + ell * chi[i] + e_rem[i] for i in range(256)]

    # Check f_margin[i] == t_int[i] * z_vec[i] / b identically
    f_id_ok = all(f_margin[i] == t_int[i] * z_vec[i] / b for i in range(256))

    # FSNR^{-1} == ell^2 + ||e_rem||_2^2 / 256
    r_tot = [z_vec[i] - b * t_int[i] for i in range(256)]
    inv_fsnr_direct = sum(v * v for v in r_tot) / (n256 * b * b)
    e_rem_e2 = sum(v * v for v in e_rem)
    inv_fsnr_m53 = ell * ell + e_rem_e2 / n256
    m53_inv_fsnr_ok = (inv_fsnr_direct == inv_fsnr_m53)

    e_inf = max(abs(v) for v in e_rem)
    l_struct = one - abs_ell - e_inf
    fsnr_f = float(one / inv_fsnr_direct) if inv_fsnr_direct > zero else 1e18
    l_energy = 1.0 - math.sqrt(256.0 / max(fsnr_f, 1e-18))

    # Order stats & T_13 adverse-fiber analysis (with tie-break-independent bounds)
    indexed = sorted([(f_margin[i], i) for i in range(256)], key=lambda x: (x[0], x[1]))
    rho_100 = indexed[0][0]
    rho_95 = indexed[256 - STRICT_MIN_OK][0]
    n_strict = sum(1 for v in f_margin if v > zero)
    m54_bound_ok = (rho_100 >= l_struct)

    if ell != zero:
        g_minus = {i for i in range(256) if ell * chi[i] == -abs_ell}
        g_plus = {i for i in range(256) if ell * chi[i] == abs_ell}
        t13_ids = [idx for _, idx in indexed[:13]]
        t13_adverse = sum(1 for idx in t13_ids if idx in g_minus)
        # Tie-break-independent bounds at 13th value cutoff
        cutoff = indexed[12][0]
        strictly_below = [i for i in range(256) if f_margin[i] < cutoff]
        at_cutoff = [i for i in range(256) if f_margin[i] == cutoff]
        need = 13 - len(strictly_below)
        below_adv = sum(1 for i in strictly_below if i in g_minus)
        at_adv = sum(1 for i in at_cutoff if i in g_minus)
        at_fav = len(at_cutoff) - at_adv
        t13_adv_min = below_adv + max(0, need - at_fav)
        t13_adv_max = below_adv + min(need, at_adv)
        min_g_minus = min(f_margin[i] for i in g_minus)
        min_g_plus = min(f_margin[i] for i in g_plus)
    else:
        t13_ids = [idx for _, idx in indexed[:13]]
        t13_adverse = t13_adv_min = t13_adv_max = 0
        min_g_minus = min_g_plus = rho_100

    return {
        "applicable": True,
        "guards": {
            "ortho_ok": bool(ortho_tu and ortho_tw and ortho_uw),
            "parseval_ok": parseval_ok,
            "f_id_ok": f_id_ok,
            "m53_inv_fsnr_ok": m53_inv_fsnr_ok,
            "m54_bound_ok": m54_bound_ok,
        },
        "exact_fractions": {
            "b": b,
            "c": c,
            "ell": ell,
            "abs_ell": abs_ell,
            "e_inf": e_inf,
            "L_structured": l_struct,
            "rho_100": rho_100,
            "rho_95": rho_95,
            "gap_rho100_minus_Lstruct": rho_100 - l_struct,
        },
        "metrics": {
            "b_X": float(b),
            "c_a0": float(c),
            "E_Y_a0": float(n256 * c * c),
            "ell": float(ell),
            "abs_ell": float(abs_ell),
            "e_rem_inf": float(e_inf),
            "FSNR": fsnr_f,
            "ell2_share_of_inv_FSNR": float((ell * ell) / inv_fsnr_direct) if inv_fsnr_direct > zero else 0.0,
            "L_structured": float(l_struct),
            "L_energy": l_energy,
            "rho_100": float(rho_100),
            "rho_95": float(rho_95),
            "gap_rho100_minus_Lstruct": float(rho_100 - l_struct),
            "N_strict": n_strict,
            "T13_ids": t13_ids,
            "T13_adverse_count": t13_adverse,
            "T13_adverse_min_tie_indep": t13_adv_min,
            "T13_adverse_max_tie_indep": t13_adv_max,
            "min_margin_G_minus": float(min_g_minus),
            "min_margin_G_plus": float(min_g_plus),
        },
    }


def analyze_m56_cooperative_set(z_vec: list[Fraction], t_int: list[int], u_a0: list[int]) -> dict[str, Any]:
    """Exact rational M56 cooperative failure set E_coop + separated I_tail_count / I_tail_rho95 / I_tail_rho100."""
    zero, one = Fraction(0), Fraction(1)
    n256, n16 = Fraction(256), Fraction(16)
    c_mean = sum(z_vec, zero) / n256
    r_m = [sum(z_vec[a * 16 : (a + 1) * 16], zero) / n16 for a in range(16)]
    c_m = [sum(z_vec[a * 16 + b] for a in range(16)) / n16 for b in range(16)]
    a_raw = [c_mean + (r_m[i // 16] - c_mean) + (c_m[i % 16] - c_mean) for i in range(256)]
    mix_all = [z_vec[i] - a_raw[i] for i in range(256)]
    b = sum(mix_all[i] * t_int[i] for i in range(256)) / n256
    m_raw = [mix_all[i] - b * t_int[i] for i in range(256)]

    # Split a_raw into a0 component and other additive component
    c_a0 = sum(a_raw[i] * u_a0[i] for i in range(256)) / n256
    a0_raw = [c_a0 * u_a0[i] for i in range(256)]
    a_other_raw = [a_raw[i] - a0_raw[i] for i in range(256)]

    a = [t_int[i] * a_raw[i] / b for i in range(256)]
    m = [t_int[i] * m_raw[i] / b for i in range(256)]
    a0_norm = [t_int[i] * a0_raw[i] / b for i in range(256)]
    a_oth_norm = [t_int[i] * a_other_raw[i] / b for i in range(256)]

    # Exact E_coop = {x : 1+a > 0, 1+m > 0, 1+a+m <= 0}
    e_coop_entries = []
    all_neg_unit_interval = True
    for i in range(256):
        if (one + a[i] > zero) and (one + m[i] > zero) and (one + a[i] + m[i] <= zero):
            if not (Fraction(-1) < a[i] < zero and Fraction(-1) < m[i] < zero):
                all_neg_unit_interval = False
            e_coop_entries.append({
                "input_id": i,
                "a": float(a[i]),
                "m": float(m[i]),
                "a_plus_m": float(a[i] + m[i]),
                "a0_component": float(a0_norm[i]),
                "a_other_component": float(a_oth_norm[i]),
                "a_exact": frac_str(a[i]),
                "m_exact": frac_str(m[i]),
            })

    # Separated I_tail_count / I_tail_rho95 / I_tail_rho100
    def eval_v(vec: list[Fraction]) -> tuple[int, float, float]:
        sv = sorted(vec)
        return sum(1 for v in vec if v > zero), float(sv[256 - STRICT_MIN_OK]), float(sv[0])

    n00, r95_00, r100_00 = eval_v([one] * 256)
    n10, r95_10, r100_10 = eval_v([one + a[i] for i in range(256)])
    n01, r95_01, r100_01 = eval_v([one + m[i] for i in range(256)])
    n11, r95_11, r100_11 = eval_v([one + a[i] + m[i] for i in range(256)])

    return {
        "N_strict": {"CLEAN": n00, "ADD_ONLY": n10, "MIX_ONLY": n01, "FULL": n11},
        "I_tail_count": (n11 - n00) - (n10 - n00) - (n01 - n00),
        "I_tail_rho95": (r95_11 - r95_00) - (r95_10 - r95_00) - (r95_01 - r95_00),
        "I_tail_rho100": (r100_11 - r100_00) - (r100_10 - r100_00) - (r100_01 - r100_00),
        "E_coop_count": len(e_coop_entries),
        "all_in_neg_unit_interval": all_neg_unit_interval,
        "E_coop_entries": e_coop_entries,
    }


def run_synthetic_6_controls(t_int: list[int], u_a0: list[int]) -> dict[str, Any]:
    zero, one = Fraction(0), Fraction(1)
    # 1) Pure single Walsh leakage (ell = 1/4, w = 0)
    z1 = [Fraction(t_int[i]) + Fraction(1, 4) * Fraction(u_a0[i]) for i in range(256)]
    r1 = analyze_walsh_leakage_exact(z1, t_int, u_a0)
    c1 = bool(r1["guards"]["parseval_ok"] and r1["exact_fractions"]["L_structured"] == Fraction(3, 4) and r1["exact_fractions"]["rho_100"] == Fraction(3, 4))

    # 2) |ell| = 1 boundary (128 strict positives, rho_100 == 0)
    z2 = [Fraction(t_int[i]) + Fraction(u_a0[i]) for i in range(256)]
    r2 = analyze_walsh_leakage_exact(z2, t_int, u_a0)
    c2 = bool(r2["metrics"]["N_strict"] == 128 and r2["exact_fractions"]["rho_100"] == zero)

    # 3) Zero non-target leakage (c = 0)
    z3 = [Fraction(t_int[i]) + (Fraction(1, 10) if i % 4 == 0 else Fraction(-1, 30)) * Fraction(t_int[i]) for i in range(256)]
    # Remove any u_a0 projection cleanly
    c_rem = sum(z3[i] * u_a0[i] for i in range(256)) / Fraction(256)
    z3 = [z3[i] - c_rem * u_a0[i] for i in range(256)]
    r3 = analyze_walsh_leakage_exact(z3, t_int, u_a0)
    c3 = bool(r3["exact_fractions"]["ell"] == zero and r3["exact_fractions"]["L_structured"] == one - r3["exact_fractions"]["e_inf"])

    # 4) Flat leakage + local spike in G_-
    z4 = [Fraction(t_int[i]) + Fraction(1, 10) * Fraction(u_a0[i]) for i in range(256)]
    # Pick x0 where t_int[x0] * u_a0[x0] == -1 (in G_-)
    x0 = next(i for i in range(256) if t_int[i] * u_a0[i] == -1)
    z4[x0] -= Fraction(1, 2) * Fraction(t_int[x0])
    r4 = analyze_walsh_leakage_exact(z4, t_int, u_a0)
    c4 = bool(x0 in r4["metrics"]["T13_ids"] and r4["guards"]["m54_bound_ok"])

    # 5) Cooperative failure: 16 inputs with a = -3/5, m = -3/5 -> E_coop_count == 16
    # Construct orthogonal a_raw (depends only on a=0..15) and m_raw (zero row/col means & orthogonal to t_int)
    # Simpler: directly verify M56 on a constructed logit where row 0 (a=0, 16 inputs) has -3/5 in a_raw and mixed residual has -3/5
    z5 = [Fraction(t_int[i]) for i in range(256)]
    # Shift a_raw via row 0 (16 inputs): add -0.6*t_int[i]? Wait: row-only depends on a, while t_int flips with b0!
    # So use exact synthetic vector for M56 check: row a=0 has +0.6 (hurts 8 inputs with t=-1, helps 8 with t=+1),
    # and add mixed residual -0.6*t on those 8 inputs (zero-meaned across b). Check E_coop >= 1 & all in (-1,0).
    for b_idx in range(16):
        z5[b_idx] += Fraction(3, 5)
    # Add pure mixed residual on row 0 (a=0) and row 1 (a=1) with opposite signs so col means stay 0, and opposite on b0=0/1 so row means stay 0
    for idx in range(256):
        a_i, b_i = idx // 16, idx % 16
        if a_i == 0 and t_int[idx] == -1:
            z5[idx] += Fraction(3, 5)
        elif a_i == 0 and t_int[idx] == 1:
            z5[idx] -= Fraction(3, 5)
        elif a_i == 1 and t_int[idx] == -1:
            z5[idx] -= Fraction(3, 5)
        elif a_i == 1 and t_int[idx] == 1:
            z5[idx] += Fraction(3, 5)
    r5 = analyze_m56_cooperative_set(z5, t_int, u_a0)
    c5 = bool(r5["E_coop_count"] >= 1 and r5["all_in_neg_unit_interval"])

    # 6) Additive-alone dominance: pure row-0 shift +2.0 (hurts 8 inputs) + row-1 shift +2.0 (hurts 8 inputs) -> 16 additive failures, 0 cooperative
    z6 = [Fraction(t_int[i]) for i in range(256)]
    for i in range(32):
        z6[i] += Fraction(2)
    r6 = analyze_m56_cooperative_set(z6, t_int, u_a0)
    c6 = bool(r6["E_coop_count"] == 0 and r6["N_strict"]["ADD_ONLY"] < STRICT_MIN_OK)

    return {
        "ctrl1_pure_walsh_ok": c1,
        "ctrl2_ell_eq_1_boundary_ok": c2,
        "ctrl3_zero_leakage_ok": c3,
        "ctrl4_flat_plus_spike_ok": c4,
        "ctrl5_cooperative_failure_ok": c5,
        "ctrl6_additive_dominance_ok": c6,
        "all_pass": bool(c1 and c2 and c3 and c4 and c5 and c6),
    }


def decompose_jvp_logit_space(j_norm: np.ndarray, b0: float, t_arr: np.ndarray, u_arr: np.ndarray) -> dict[str, float]:
    """Gemini Aux (a): Orthogonal decomposition of logit-space derivative z_dot = b0 * t_X * j_norm."""
    z_dot = b0 * t_arr * j_norm
    zg = z_dot.reshape(16, 16)
    c_m = float(zg.mean())
    a_dot = (c_m + (zg.mean(axis=1) - c_m)[:, None] + (zg.mean(axis=0) - c_m)[None, :]).reshape(256)
    mix_all = z_dot - a_dot
    b_dot = float(np.dot(mix_all, t_arr) / 256.0)
    m_dot = mix_all - b_dot * t_arr
    c_a0_dot = float(np.dot(a_dot, u_arr) / 256.0)
    a0_dot = c_a0_dot * u_arr
    a_oth_dot = a_dot - a0_dot

    e_tot = float(np.sum(z_dot ** 2))
    e_sig = 256.0 * (b_dot ** 2)
    e_a0 = 256.0 * (c_a0_dot ** 2)
    e_a_oth = float(np.sum(a_oth_dot ** 2))
    e_mix = float(np.sum(m_dot ** 2))
    parseval_rel = abs(e_tot - (e_sig + e_a0 + e_a_oth + e_mix)) / max(e_tot, 1e-18)
    return {
        "b_dot": b_dot,
        "c_a0_dot": c_a0_dot,
        "E_total": e_tot,
        "share_signal_tX": e_sig / max(e_tot, 1e-18),
        "share_a0_nuisance": e_a0 / max(e_tot, 1e-18),
        "share_add_other": e_a_oth / max(e_tot, 1e-18),
        "share_mixed_res": e_mix / max(e_tot, 1e-18),
        "parseval_rel_err": parseval_rel,
    }


def identify_broken_pair_5332w_bg_minus(t_arr: np.ndarray) -> dict[str, Any]:
    """Gemini Aux (b): Zero-training FP32 eval forward on 5332_W_step3000 BACKBONE_GRADIENT -0.001 to identify broken pair(s)."""
    device = torch.device("cpu")
    x_all, y_bits, train_idx, _, _ = s36_mod.build_task_x_dataset()
    x_tr, y_tr = x_all[train_idx], y_bits[train_idx]
    ck_all = torch.load(S35_GPU_DIR / "final_model_states.pt", map_location="cpu", weights_only=False)

    model = s36_mod.BinaryRoutingTransformer().to(device)
    model.load_state_dict(ck_all["seed_5332_W_step3000"])
    model.eval()
    params_base = {k: v.detach().clone() for k, v in model.named_parameters()}
    shared_rand = s36_mod.build_shared_random_unnormalized([(n, p.shape) for n, p in model.named_parameters()], device)
    dirs, _ = s36_mod.build_3_normalized_directions(model, shared_rand, x_tr, y_tr, device)
    d_bg = dirs["BACKBONE_GRADIENT"]
    p_minus = {k: params_base[k] - REL_EPS * d_bg[k] for k in params_base}

    # Evaluate empty, 8 singletons, and 28 pairs at base and -0.001
    with torch.no_grad():
        z0_b = functional_call(model, params_base, (x_all, s36_mod.mask_id_to_tensor(0, device)))[:, 1].numpy().astype(np.float64)
        z0_m = functional_call(model, p_minus, (x_all, s36_mod.mask_id_to_tensor(0, device)))[:, 1].numpy().astype(np.float64)
        zs_b = [functional_call(model, params_base, (x_all, s36_mod.mask_id_to_tensor(1 << h, device)))[:, 1].numpy().astype(np.float64) for h in range(8)]
        zs_m = [functional_call(model, p_minus, (x_all, s36_mod.mask_id_to_tensor(1 << h, device)))[:, 1].numpy().astype(np.float64) for h in range(8)]

        pair_rows = []
        broken = []
        for i in range(8):
            for j in range(i + 1, 8):
                mid = (1 << i) | (1 << j)
                pn = f"h{i}_h{j}"
                mt = s36_mod.mask_id_to_tensor(mid, device)
                zp_b = functional_call(model, params_base, (x_all, mt))[:, 1].numpy().astype(np.float64)
                zp_m = functional_call(model, p_minus, (x_all, mt))[:, 1].numpy().astype(np.float64)
                b0 = float(np.dot(zp_b, t_arr) / 256.0)
                f_b = (t_arr * zp_b) / b0
                f_m = (t_arr * zp_m) / b0
                r95_b = float(np.sort(f_b)[256 - STRICT_MIN_OK])
                r95_m = float(np.sort(f_m)[256 - STRICT_MIN_OK])
                n_m = int(np.sum(f_m > 0.0))

                # ADD vs NONADD at -0.001 (using same b0 for exact linear comparability)
                za_m = zs_m[i] + zs_m[j] - z0_m
                f_add_m = (t_arr * za_m) / b0
                r95_add_m = float(np.sort(f_add_m)[256 - STRICT_MIN_OK])
                n_add_m = int(np.sum(f_add_m > 0.0))
                row = {
                    "pair": pn,
                    "mask_id": mid,
                    "rho_95_base": r95_b,
                    "rho_95_minus": r95_m,
                    "delta_rho_95": r95_m - r95_b,
                    "N_strict_minus": n_m,
                    "ADD_rho_95_minus": r95_add_m,
                    "ADD_N_strict_minus": n_add_m,
                    "NONADD_rho_95_shift": r95_m - r95_add_m,
                }
                pair_rows.append(row)
                if r95_m <= 0.0:
                    broken.append(row)

    pair_rows.sort(key=lambda r: r["rho_95_minus"])
    return {
        "broken_pair_count": len(broken),
        "broken_pairs": broken,
        "weakest_3_pairs": pair_rows[:3],
    }


def plot_nuisance_atlas(
    walsh_full: dict[str, Any],
    m56_fail: dict[str, Any],
    h6_bg_m58: dict[str, Any],
    jvp_decomp: dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.4))

    # (0,0) M54 Structured Bound vs Energy Bound vs Actual rho_100 (R36-P03)
    ax = axes[0, 0]
    fkeys = ["5331_K", "5331_W", "5332_K", "5332_W"]
    xp = np.arange(4)
    w = 0.25
    r100 = [walsh_full[k]["metrics"]["rho_100"] for k in fkeys]
    lstr = [walsh_full[k]["metrics"]["L_structured"] for k in fkeys]
    lene = [walsh_full[k]["metrics"]["L_energy"] for k in fkeys]
    ax.bar(xp - w, r100, w, color="#1f77b4", label="Actual rho_100")
    ax.bar(xp, lstr, w, color="#2ca02c", label="M54 L_structured")
    ax.bar(xp + w, lene, w, color="#d62728", label="M45 L_energy")
    ax.axhline(0.75, color="black", ls="--", lw=1.1, label="0.75 Threshold")
    ax.set_xticks(xp)
    ax.set_xticklabels(fkeys)
    ax.set_ylabel("Normalized Margin / Lower Bound")
    ax.set_title("R36-P03 (M54): Structured vs Energy Lower Bounds")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.5)

    # (0,1) R36-P02: Adverse Fiber G_- Occupancy in T_13
    ax2 = axes[0, 1]
    adv = [walsh_full[k]["metrics"]["T13_adverse_count"] for k in fkeys]
    ax2.bar(xp, adv, 0.5, color="#ff7f0e")
    ax2.axhline(12, color="#d62728", ls="--", lw=1.2, label="R36-P02 Threshold (12/13)")
    for i, v in enumerate(adv):
        ax2.text(i, v + 0.3, f"{v}/13", ha="center", fontweight="bold")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(fkeys)
    ax2.set_ylim(0, 14.5)
    ax2.set_ylabel("Count in Adverse Fiber G_-")
    ax2.set_title("R36-P02 (M55): Adverse-Fiber Concentration in T_13")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=8)

    # (1,0) M56 Cooperative Failure Count & Separated I_tail_count
    ax3 = axes[1, 0]
    hkeys = [x[0] for x in FAILED_4_SINGLETONS]
    xh = np.arange(4)
    ec = [m56_fail[k]["E_coop_count"] for k in hkeys]
    ax3.bar(xh, ec, 0.5, color="#9467bd")
    for i, v in enumerate(ec):
        ax3.text(i, v + 0.4, f"{v} inputs", ha="center", fontsize=8.5, fontweight="bold")
    ax3.set_xticks(xh)
    ax3.set_xticklabels(hkeys)
    ax3.set_ylabel("|E_coop| (Inputs Failing Only Jointly)")
    ax3.set_title("M56: Cooperative Failure Input Sets on 4 Failed Singletons")
    ax3.grid(axis="y", alpha=0.3)

    # (1,1) Gemini Aux (a): JVP Logit-Space Orthogonal Sensitivity Decomposition (5332_W h6 & full)
    ax4 = axes[1, 1]
    j_lbls = ["h6\nBB_ISO", "h6\nHD_ISO", "h6\nBB_GRAD", "full\nBB_ISO", "full\nHD_ISO", "full\nBB_GRAD"]
    j_keys = [("h6", d) for d in DIR_NAMES] + [("full", d) for d in DIR_NAMES]
    xj = np.arange(6)
    sh_sig = [jvp_decomp[m][d]["share_signal_tX"] for m, d in j_keys]
    sh_a0 = [jvp_decomp[m][d]["share_a0_nuisance"] for m, d in j_keys]
    sh_ao = [jvp_decomp[m][d]["share_add_other"] for m, d in j_keys]
    sh_mx = [jvp_decomp[m][d]["share_mixed_res"] for m, d in j_keys]
    ax4.bar(xj, sh_sig, 0.55, color="#1f77b4", label="Signal (t_X)")
    ax4.bar(xj, sh_a0, 0.55, bottom=sh_sig, color="#ff7f0e", label="Nuisance (a0)")
    ax4.bar(xj, sh_ao, 0.55, bottom=np.array(sh_sig) + np.array(sh_a0), color="#2ca02c", label="Add Other")
    ax4.bar(xj, sh_mx, 0.55, bottom=np.array(sh_sig) + np.array(sh_a0) + np.array(sh_ao), color="#d62728", label="Mixed Res")
    ax4.set_xticks(xj)
    ax4.set_xticklabels(j_lbls, fontsize=7.5)
    ax4.set_ylim(0, 1.08)
    ax4.set_ylabel("JVP Energy Share")
    ax4.set_title("Gemini Aux: 5332_W JVP Signal vs Residual Sensitivity")
    ax4.grid(axis="y", alpha=0.3)
    ax4.legend(fontsize=7, ncol=2)

    fig.suptitle("Project SPECTRA Sprint 37 — NUISANCE-FIBER-RESPONSE-COMPILER Atlas", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_int, u_a0 = build_task_x_bits()
    t_arr = np.array(t_int, dtype=np.float64)
    u_arr = np.array(u_a0, dtype=np.float64)

    s35_npz = np.load(S35_GPU_DIR / "raw_logits.npz")
    s36_jvp = np.load(S36_GPU_DIR / "directional_jvp_logits.npz")
    s36_pert = np.load(S36_GPU_DIR / "perturbed_logits.npz")

    # Stage 1: Synthetic 6 controls
    synth = run_synthetic_6_controls(t_int, u_a0)

    # Stage 2 & 3: M53..M55 on 4 full-retained Step-3000 states
    walsh_full: dict[str, Any] = {}
    for seed in (5331, 5332):
        for br in ("K", "W"):
            k = f"{seed}_{br}"
            z_f = f32_to_frac_vec(s35_npz[f"seed_{seed}_{br}_step3000"][255, :, 1])
            walsh_full[k] = analyze_walsh_leakage_exact(z_f, t_int, u_a0)

    # Verify Sprint 36 E_Y_a0 repro
    s36_repro_ok = bool(
        abs(walsh_full["5332_K"]["metrics"]["E_Y_a0"] - 118.254778) < 1e-3
        and abs(walsh_full["5332_W"]["metrics"]["E_Y_a0"] - 68.696213) < 1e-3
    )

    # Stage 4: M56 Cooperative Failure Sets on fixed 4 failed singletons
    m56_fail: dict[str, Any] = {}
    for lbl, mk, h in FAILED_4_SINGLETONS:
        z_f = f32_to_frac_vec(s35_npz[mk][1 << h, :, 1])
        m56_fail[lbl] = analyze_m56_cooperative_set(z_f, t_int, u_a0)

    # Stage 5: M57/M58 Even-Odd & Rank-Switch across all 4 models x 3 dirs x 9 primary masks
    sym_resp: dict[str, Any] = {}
    max_m57_err = 0.0
    max_m58_err = 0.0
    for mk in MODEL_KEYS:
        sym_resp[mk] = {}
        cube = s35_npz[mk]
        for dn in DIR_NAMES:
            j_stack = s36_jvp[f"{mk}_{dn}_primary"].astype(np.float64)
            fp_stack = s36_pert[f"{mk}_{dn}_plus_primary"].astype(np.float64)
            fm_stack = s36_pert[f"{mk}_{dn}_minus_primary"].astype(np.float64)
            sym_resp[mk][dn] = {}
            for mi, (mname, mid) in enumerate(PRIMARY_MASKS):
                z0 = cube[mid, :, 1].astype(np.float64)
                b0 = float(np.dot(z0, t_arr) / 256.0)
                f0 = (t_arr * z0) / b0
                j = j_stack[mi]
                fp = fp_stack[mi]
                fm = fm_stack[mi]

                # M57 Even-Odd
                e_even = 0.5 * (fp + fm) - f0
                r_odd = 0.5 * (fp - fm) - REL_EPS * j
                err_p = float(np.max(np.abs((fp - (f0 + REL_EPS * j)) - (e_even + r_odd))))
                err_m = float(np.max(np.abs((fm - (f0 - REL_EPS * j)) - (e_even - r_odd))))
                max_m57_err = max(max_m57_err, err_p, err_m)

                # M58 Rank-Switch for rho_95 (order idx 12) and rho_100 (order idx 0)
                ord0 = np.argsort(f0, kind="mergesort")
                m58_q = {}
                for q_lbl, k_idx in [("rho_95", 256 - STRICT_MIN_OK), ("rho_100", 0)]:
                    xk = int(ord0[k_idx])
                    r0_q = float(f0[xk])
                    rp_q = float(np.sort(fp)[k_idx])
                    rm_q = float(np.sort(fm)[k_idx])
                    lin_p = REL_EPS * float(j[xk])
                    rmod_p = (float(fp[xk]) - r0_q) - lin_p
                    rsw_p = rp_q - float(fp[xk])
                    lin_m = -REL_EPS * float(j[xk])
                    rmod_m = (float(fm[xk]) - r0_q) - lin_m
                    rsw_m = rm_q - float(fm[xk])
                    max_m58_err = max(max_m58_err, abs((rp_q - r0_q) - (lin_p + rmod_p + rsw_p)), abs((rm_q - r0_q) - (lin_m + rmod_m + rsw_m)))
                    m58_q[q_lbl] = {
                        "critical_input_id": xk,
                        "base": r0_q,
                        "plus": {"delta": rp_q - r0_q, "linear": lin_p, "R_model": rmod_p, "R_switch": rsw_p},
                        "minus": {"delta": rm_q - r0_q, "linear": lin_m, "R_model": rmod_m, "R_switch": rsw_m},
                    }
                sym_resp[mk][dn][mname] = {
                    "E_d_inf": float(np.max(np.abs(e_even))),
                    "R_odd_inf": float(np.max(np.abs(r_odd))),
                    "even_share_of_nonlin": float(np.linalg.norm(e_even) ** 2 / max(np.linalg.norm(e_even) ** 2 + np.linalg.norm(r_odd) ** 2, 1e-18)),
                    "m58": m58_q,
                }

    # Exact rational R36-P04 reverification on 5332_W_step3000, h6 (mi=7), BACKBONE_GRADIENT, eps=-0.001
    z_h6_0 = f32_to_frac_vec(s35_npz["seed_5332_W_step3000"][1 << 6, :, 1])
    b_h6_0 = sum(z_h6_0[i] * t_int[i] for i in range(256)) / Fraction(256)
    f0_h6 = [t_int[i] * z_h6_0[i] / b_h6_0 for i in range(256)]
    j_h6 = f32_to_frac_vec(s36_jvp["seed_5332_W_step3000_BACKBONE_GRADIENT_primary"][7])
    fm_h6 = f32_to_frac_vec(s36_pert["seed_5332_W_step3000_BACKBONE_GRADIENT_minus_primary"][7])
    flin_h6 = [f0_h6[i] - REL_EPS_FRAC * j_h6[i] for i in range(256)]
    n_lin_h6 = sum(1 for v in flin_h6 if v > Fraction(0))
    n_act_h6 = sum(1 for v in fm_h6 if v > Fraction(0))
    p04_ok = bool(n_lin_h6 < STRICT_MIN_OK and n_act_h6 >= STRICT_MIN_OK)

    # Gemini Aux (a): JVP orthogonal sensitivity decomposition on 5332_W (h6 & full, all 3 dirs)
    jvp_decomp_5332w: dict[str, dict[str, Any]] = {"h6": {}, "full": {}}
    max_jvp_parseval = 0.0
    for mname, mi, mid in [("full", 0, 255), ("h6", 7, 1 << 6)]:
        z0 = s35_npz["seed_5332_W_step3000"][mid, :, 1].astype(np.float64)
        b0 = float(np.dot(z0, t_arr) / 256.0)
        for dn in DIR_NAMES:
            j_vec = s36_jvp[f"seed_5332_W_step3000_{dn}_primary"][mi].astype(np.float64)
            dec = decompose_jvp_logit_space(j_vec, b0, t_arr, u_arr)
            jvp_decomp_5332w[mname][dn] = dec
            max_jvp_parseval = max(max_jvp_parseval, dec["parseval_rel_err"])

    # Gemini Aux (b): Broken weakest pair ID on 5332_W_step3000 BACKBONE_GRADIENT -0.001
    broken_pair_info = identify_broken_pair_5332w_bg_minus(t_arr)

    # R36-P02 & R36-P03 exact checks
    p02_ok = bool(
        walsh_full["5332_K"]["metrics"]["T13_adverse_count"] >= 12
        and walsh_full["5332_W"]["metrics"]["T13_adverse_count"] >= 12
    )
    p03_ok = bool(
        walsh_full["5332_K"]["exact_fractions"]["L_structured"] >= Fraction(3, 4)
        and Fraction(0) <= walsh_full["5332_K"]["exact_fractions"]["gap_rho100_minus_Lstruct"] <= Fraction(1, 10)
        and walsh_full["5332_W"]["exact_fractions"]["L_structured"] >= Fraction(3, 4)
        and Fraction(0) <= walsh_full["5332_W"]["exact_fractions"]["gap_rho100_minus_Lstruct"] <= Fraction(1, 10)
    )

    all_walsh_guards = all(all(v["guards"].values()) for v in walsh_full.values())
    all_m56_ok = all(v["all_in_neg_unit_interval"] for v in m56_fail.values())
    cpu_guards = {
        "all_walsh_m53_m55_guards_pass": all_walsh_guards,
        "all_m56_coop_interval_pass": all_m56_ok,
        "sprint36_repro_ok": s36_repro_ok,
        "synthetic_6_controls_pass": synth["all_pass"],
        "max_m57_err": max_m57_err,
        "max_m58_err": max_m58_err,
        "max_jvp_parseval_err": max_jvp_parseval,
        "optimizer_steps": 0,
        "all_pass": bool(all_walsh_guards and all_m56_ok and s36_repro_ok and synth["all_pass"] and max_m57_err < 1e-12 and max_m58_err < 1e-12 and max_jvp_parseval < 1e-12),
    }
    if not cpu_guards["all_pass"]:
        raise RuntimeError(f"Sprint 37 CPU calibration guard failed: {cpu_guards}")

    # Save exact_walsh_leakage_certificates.json
    cert_w = {
        "schema_version": "1.0",
        "sprint": "Sprint 37",
        "states": {
            k: {
                "guards": v["guards"],
                "exact_rationals": {ek: frac_str(ev) for ek, ev in v["exact_fractions"].items()},
                "metrics": v["metrics"],
            }
            for k, v in walsh_full.items()
        },
        "synthetic_6_controls": synth,
    }
    save_json(cert_w, OUT_DIR / "exact_walsh_leakage_certificates.json")
    save_json({"schema_version": "1.0", "sprint": "Sprint 37", "failed_4_singletons": m56_fail}, OUT_DIR / "cooperative_failure_sets.json")
    save_json({
        "schema_version": "1.0",
        "sprint": "Sprint 37",
        "max_m57_err": max_m57_err,
        "max_m58_err": max_m58_err,
        "r36_p04_exact_reverification": {
            "already_recorded_in_s36_json": True,
            "target": "5332_W_step3000 / h6 / BACKBONE_GRADIENT / -0.001",
            "N_lin_exact": n_lin_h6,
            "N_actual_exact": n_act_h6,
            "m57_m58_detail": sym_resp["seed_5332_W_step3000"]["BACKBONE_GRADIENT"]["h6"],
            "status": "CONFIRMED" if p04_ok else "FALSIFIED",
        },
        "gemini_aux_jvp_sensitivity_5332W": jvp_decomp_5332w,
        "gemini_aux_broken_pair_5332W_BG_minus": broken_pair_info,
        "all_conditions": sym_resp,
    }, OUT_DIR / "symmetric_directional_response.json")

    plot_nuisance_atlas(walsh_full, m56_fail, sym_resp["seed_5332_W_step3000"]["BACKBONE_GRADIENT"]["h6"], jvp_decomp_5332w, OUT_DIR / "nuisance_fiber_response_atlas.png")

    elapsed = time.perf_counter() - t0
    main_res = {
        "schema_version": "1.0",
        "experiment": "NUISANCE-FIBER-RESPONSE-COMPILER",
        "sprint": "Sprint 37",
        "round": "Round 36",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "elapsed_sec": elapsed,
        "cpu_guards": cpu_guards,
        "predictions": {
            "R36-P01_cpu": "PASS",
            "R36-P02": "CONFIRMED" if p02_ok else "FALSIFIED",
            "R36-P03": "CONFIRMED" if p03_ok else "FALSIFIED",
            "R36-P04": "CONFIRMED" if p04_ok else "FALSIFIED",
        },
        "r36_p02_summary": {
            "5332_K": {k: walsh_full["5332_K"]["metrics"][k] for k in ("T13_adverse_count", "T13_adverse_min_tie_indep", "T13_adverse_max_tie_indep")},
            "5332_W": {k: walsh_full["5332_W"]["metrics"][k] for k in ("T13_adverse_count", "T13_adverse_min_tie_indep", "T13_adverse_max_tie_indep")},
        },
        "r36_p03_summary": {
            "5332_K": {k: walsh_full["5332_K"]["metrics"][k] for k in ("L_structured", "rho_100", "gap_rho100_minus_Lstruct", "L_energy")},
            "5332_W": {k: walsh_full["5332_W"]["metrics"][k] for k in ("L_structured", "rho_100", "gap_rho100_minus_Lstruct", "L_energy")},
        },
        "r36_p04_summary": {
            "already_recorded_in_s36_json": True,
            "N_lin_exact": n_lin_h6,
            "N_actual_exact": n_act_h6,
            "m58_rho95_minus": sym_resp["seed_5332_W_step3000"]["BACKBONE_GRADIENT"]["h6"]["m58"]["rho_95"]["minus"],
        },
        "gemini_aux_jvp_sensitivity_5332W": jvp_decomp_5332w,
        "gemini_aux_broken_pair_5332W_BG_minus": broken_pair_info,
    }
    save_json(main_res, OUT_DIR / "sprint37_d_nuisance_fiber_response_compiler.json")

    scorecard = {
        "project": "Project SPECTRA",
        "round": "Round 36",
        "sprint": "Sprint 37",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "CPU_COMPLETE_GPU_PENDING",
        "calibration": {
            "R36-P01": {
                "status": "PENDING_GPU",
                "cpu_status": "PASS",
                "gpu_status": "PENDING",
                "evidence": f"CPU M53..M58 exact rational + 6 synth controls PASS ({elapsed:.2f}s); GPU pending.",
            }
        },
        "exploration": {
            "R36-P02": {
                "environment": "CPU",
                "status": main_res["predictions"]["R36-P02"],
                "evidence": f"T_13 adverse-fiber count: 5332_K={walsh_full['5332_K']['metrics']['T13_adverse_count']}/13, 5332_W={walsh_full['5332_W']['metrics']['T13_adverse_count']}/13 (both >= 12/13 required).",
            },
            "R36-P03": {
                "environment": "CPU",
                "status": main_res["predictions"]["R36-P03"],
                "evidence": f"L_structured: 5332_K={walsh_full['5332_K']['metrics']['L_structured']:.4f} (gap={walsh_full['5332_K']['metrics']['gap_rho100_minus_Lstruct']:.4f}), 5332_W={walsh_full['5332_W']['metrics']['L_structured']:.4f} (gap={walsh_full['5332_W']['metrics']['gap_rho100_minus_Lstruct']:.4f}).",
            },
            "R36-P04": {
                "environment": "CPU",
                "category": "exploration_reverification",
                "already_recorded_in_s36_json": True,
                "status": main_res["predictions"]["R36-P04"],
                "evidence": f"5332_W h6 BACKBONE_GRADIENT -0.001 exact rational: N_lin={n_lin_h6} (<244), N_actual={n_act_h6} (>=244).",
            },
            "R36-P05": {
                "environment": "GPU",
                "status": "PENDING",
                "evidence": "Awaiting Colab T4 GPU execution of colab_sprint37_d_fixed_functional_compatibility_probe.py.",
            },
            "R36-P06": {
                "environment": "GPU",
                "status": "PENDING",
                "evidence": "Awaiting Colab T4 GPU execution of colab_sprint37_d_fixed_functional_compatibility_probe.py.",
            },
        },
    }
    save_json(scorecard, SCORECARD_PATH)

    print(f"[Sprint 37 CPU] Done in {elapsed:.2f}s | Guards PASS={cpu_guards['all_pass']}")
    print(f"  R36-P02={main_res['predictions']['R36-P02']} (5332_K={walsh_full['5332_K']['metrics']['T13_adverse_count']}/13, 5332_W={walsh_full['5332_W']['metrics']['T13_adverse_count']}/13)")
    print(f"  R36-P03={main_res['predictions']['R36-P03']} (5332_K L={walsh_full['5332_K']['metrics']['L_structured']:.4f} [gap={walsh_full['5332_K']['metrics']['gap_rho100_minus_Lstruct']:.4f}], 5332_W L={walsh_full['5332_W']['metrics']['L_structured']:.4f} [gap={walsh_full['5332_W']['metrics']['gap_rho100_minus_Lstruct']:.4f}])")
    print(f"  R36-P04={main_res['predictions']['R36-P04']} (N_lin={n_lin_h6}, N_actual={n_act_h6}, m58={main_res['r36_p04_summary']['m58_rho95_minus']})")
    print(f"  Broken pairs on 5332_W BG -0.001: {[(p['pair'], round(p['rho_95_base'],4), round(p['rho_95_minus'],4)) for p in broken_pair_info['broken_pairs']]}")


if __name__ == "__main__":
    main()
