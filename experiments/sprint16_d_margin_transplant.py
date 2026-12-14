"""Project SPECTRA — Sprint 16 CPU Experiment 1 (`MARGIN-TRANSPLANT`):
3-Component Orthogonal Logit Decomposition, All-8 Transplant & Exact Shapley Attribution.

1) Decomposes bit-1 logits of all 6 archived Sprint 15 states (`results/sprint15_colab/probe_d/raw_logits.npz`)
   into z_S = a_S + b(S)*T_mix + e_S (T_mix = -A*(B_0 - B_1)/2), verifying reconstruction error <= 1e-10,
   zero k=0 mixing energy, and positive uniform scaling invariance (R15-P01).
2) Evaluates all 8 component-transplant combinations (C, A, B, E, AB, AE, BE, ABE) for primary pair
   (recipient = seed_5317_control, donor = seed_5317_step1000) and auxiliary pairs, computing full-256
   R_k, A_mid, k_min, N_min, n_core, D_hole, signed margin stats, both-bits accuracy, and exact Shapley
   attributions phi_a, phi_b, phi_e on v(U) = A_mid(z^(U)) (R15-P02, R15-P03).

Strictly obeys `AST assert == 0`.
"""

from __future__ import annotations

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

POPCOUNT_8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)
COMB_8 = [math.comb(8, k) for k in range(9)]
SUFFICIENT_THRESH = 0.95


def build_task_r_labels_and_tmix() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y0 = np.zeros(256, dtype=np.int64)
    y1 = np.zeros(256, dtype=np.int64)
    t_mix = np.zeros(256, dtype=np.float64)
    for idx in range(256):
        a = idx // 16
        b = idx % 16
        a0 = a & 1
        b0 = b & 1
        b1 = (b >> 1) & 1
        y0[idx] = a0
        y1[idx] = b0 if a0 == 0 else b1
        t_mix[idx] = -0.5 * (2.0 * a0 - 1.0) * ((2.0 * b0 - 1.0) - (2.0 * b1 - 1.0))
    return y0, y1, t_mix


def project_cross_token_mix(z_256: np.ndarray) -> np.ndarray:
    orig_shape = z_256.shape
    g = z_256.reshape(*orig_shape[:-1], 16, 16)
    g_mix = (
        g
        - g.mean(axis=-1, keepdims=True)
        - g.mean(axis=-2, keepdims=True)
        + g.mean(axis=(-2, -1), keepdims=True)
    )
    return g_mix.reshape(orig_shape)


def decompose_3comp(z1: np.ndarray, t_mix: np.ndarray) -> dict[str, np.ndarray]:
    t_sq = float(np.dot(t_mix, t_mix))
    m_mat = project_cross_token_mix(z1)
    a_comp = z1 - m_mat
    b_amp = (m_mat @ t_mix) / t_sq  # (256,)
    b_comp = np.outer(b_amp, t_mix)
    e_comp = m_mat - b_comp
    return {"a": a_comp, "b_amp": b_amp, "b": b_comp, "e": e_comp}


def coalition_metrics(v_by_mask: np.ndarray, thresh: float = SUFFICIENT_THRESH) -> dict[str, Any]:
    suff = v_by_mask >= thresh
    min_masks: list[int] = []
    for s in range(256):
        if not suff[s]:
            continue
        is_minimal = True
        if s > 0:
            t = (s - 1) & s
            while True:
                if suff[t]:
                    is_minimal = False
                    break
                if t == 0:
                    break
                t = (t - 1) & s
        if is_minimal:
            min_masks.append(s)

    r_k = [float(np.sum(suff[POPCOUNT_8 == k]) / COMB_8[k]) for k in range(9)]
    a_mid = float((r_k[4] + r_k[5] + r_k[6]) / 3.0)
    if not min_masks:
        return {
            "coalition_family_empty": True,
            "k_min": None,
            "N_min": 0,
            "n_core": None,
            "D_hole": None,
            "A_mid": a_mid,
            "R_k": r_k,
        }
    up_m = np.zeros(256, dtype=bool)
    for s in range(256):
        for m in min_masks:
            if (s & m) == m:
                up_m[s] = True
                break
    hole = up_m & (~suff)
    d_hole = float(np.sum(hole) / np.sum(up_m))
    core_mask = 255
    for m in min_masks:
        core_mask &= m
    n_core = bin(core_mask).count("1")
    return {
        "coalition_family_empty": False,
        "k_min": min(int(POPCOUNT_8[m]) for m in min_masks),
        "N_min": len(min_masks),
        "n_core": n_core,
        "D_hole": d_hole,
        "A_mid": a_mid,
        "R_k": r_k,
    }


def evaluate_transplant_pair(
    rec_cube: np.ndarray,
    don_cube: np.ndarray,
    y0: np.ndarray,
    y1: np.ndarray,
    t_mix: np.ndarray,
) -> dict[str, Any]:
    z0_rec = rec_cube[:, :, 0].astype(np.float64)
    z1_rec = rec_cube[:, :, 1].astype(np.float64)
    z1_don = don_cube[:, :, 1].astype(np.float64)

    dc_rec = decompose_3comp(z1_rec, t_mix)
    dc_don = decompose_3comp(z1_don, t_mix)

    y1_pm = 2.0 * y1 - 1.0
    p0_rec = (z0_rec > 0.0).astype(np.int64)
    combos = [
        ("C", False, False, False),
        ("A", True, False, False),
        ("B", False, True, False),
        ("E", False, False, True),
        ("AB", True, True, False),
        ("AE", True, False, True),
        ("BE", False, True, True),
        ("ABE", True, True, True),
    ]

    cond_results: dict[str, Any] = {}
    for code, use_a, use_b, use_e in combos:
        z_new = (
            (dc_don["a"] if use_a else dc_rec["a"])
            + (dc_don["b"] if use_b else dc_rec["b"])
            + (dc_don["e"] if use_e else dc_rec["e"])
        )
        p1 = (z_new > 0.0).astype(np.int64)
        v1 = np.mean(p1 == y1[None, :], axis=1)
        both_full = float(np.mean((p0_rec[255] == y0) & (p1[255] == y1)))
        margins_full = z_new[255] * y1_pm
        cm = coalition_metrics(v1, thresh=SUFFICIENT_THRESH)
        cond_results[code] = {
            **cm,
            "full_v1_acc": float(v1[255]),
            "full_both_acc_with_rec_y0": both_full,
            "full_margin_mean": float(np.mean(margins_full)),
            "full_margin_min": float(np.min(margins_full)),
            "full_margin_p10": float(np.percentile(margins_full, 10)),
        }

    # Verify ABE matches donor z1 exactly
    abe_recon_err = float(np.max(np.abs((dc_don["a"] + dc_don["b"] + dc_don["e"]) - z1_don)))

    # Exact 3-player Shapley values on v(U) = A_mid(z^(U))
    v = {k: cond_results[k]["A_mid"] for k in cond_results}
    phi_a = (v["A"] - v["C"]) / 3.0 + ((v["AB"] - v["B"]) + (v["AE"] - v["E"])) / 6.0 + (v["ABE"] - v["BE"]) / 3.0
    phi_b = (v["B"] - v["C"]) / 3.0 + ((v["AB"] - v["A"]) + (v["BE"] - v["E"])) / 6.0 + (v["ABE"] - v["AE"]) / 3.0
    phi_e = (v["E"] - v["C"]) / 3.0 + ((v["AE"] - v["A"]) + (v["BE"] - v["B"])) / 6.0 + (v["ABE"] - v["AB"]) / 3.0
    shapley_sum_err = abs((phi_a + phi_b + phi_e) - (v["ABE"] - v["C"]))

    return {
        "conditions": cond_results,
        "abe_max_abs_err": abe_recon_err,
        "shapley_A_mid": {
            "phi_a": float(phi_a),
            "phi_b": float(phi_b),
            "phi_e": float(phi_e),
            "total_gain": float(v["ABE"] - v["C"]),
            "sum_check_abs_err": float(shapley_sum_err),
        },
    }


def main() -> None:
    y0, y1, t_mix = build_task_r_labels_and_tmix()
    npz_path = REPO_ROOT / "results" / "sprint15_colab" / "probe_d" / "raw_logits.npz"
    data = np.load(npz_path)

    state_keys = [
        "seed_5317_step1000",
        "seed_5317_control",
        "seed_5317_decay_relief",
        "seed_5318_step1000",
        "seed_5318_control",
        "seed_5318_decay_relief",
    ]

    # 1. Calibration across all 6 archived states (R15-P01)
    max_recon_err = 0.0
    max_k0_mix = 0.0
    scaling_invariant_all = True
    for key in state_keys:
        z1 = data[key][:, :, 1].astype(np.float64)
        dc = decompose_3comp(z1, t_mix)
        err = float(np.max(np.abs((dc["a"] + dc["b"] + dc["e"]) - z1)))
        max_recon_err = max(max_recon_err, err)
        k0_mix = float(np.linalg.norm(dc["b"][0] + dc["e"][0]))
        max_k0_mix = max(max_k0_mix, k0_mix)

        # Positive uniform scaling invariance check
        v_orig = np.mean((z1 > 0.0).astype(np.int64) == y1[None, :], axis=1) >= SUFFICIENT_THRESH
        for scale in (0.1, 3.7, 100.0):
            v_sc = np.mean(((scale * z1) > 0.0).astype(np.int64) == y1[None, :], axis=1) >= SUFFICIENT_THRESH
            if not np.array_equal(v_orig, v_sc):
                scaling_invariant_all = False

    # 2. Transplant analyses
    primary = evaluate_transplant_pair(data["seed_5317_control"], data["seed_5317_step1000"], y0, y1, t_mix)
    aux_5317_relief = evaluate_transplant_pair(data["seed_5317_control"], data["seed_5317_decay_relief"], y0, y1, t_mix)
    aux_5318 = evaluate_transplant_pair(data["seed_5318_control"], data["seed_5318_step1000"], y0, y1, t_mix)

    max_recon_err = max(max_recon_err, primary["abe_max_abs_err"], aux_5317_relief["abe_max_abs_err"], aux_5318["abe_max_abs_err"])

    p01_pass = bool(max_recon_err <= 1e-10 and scaling_invariant_all)
    b_a_mid = primary["conditions"]["B"]["A_mid"]
    p02_pass = bool(primary["conditions"]["C"]["A_mid"] == 0.0 and b_a_mid >= 0.50)
    sh = primary["shapley_A_mid"]
    p03_pass = bool(sh["phi_b"] > sh["phi_a"] and sh["phi_b"] > sh["phi_e"])

    out_dir = REPO_ROOT / "results" / "sprint16" / "probe_d"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "sprint16_d_margin_transplant.json"
    png_path = out_dir / "functional_margin_rescue_map.png"

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 15",
        "sprint": "Sprint 16",
        "probe": "Probe D (MARGIN-TRANSPLANT)",
        "timestamp_utc": utc_now_iso(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "calibration": {
            "max_recon_err": max_recon_err,
            "max_k0_mix_norm": max_k0_mix,
            "scaling_invariant_all": scaling_invariant_all,
        },
        "primary_5317_control_from_step1000": primary,
        "aux_5317_control_from_decay_relief": aux_5317_relief,
        "aux_5318_control_from_step1000": aux_5318,
        "predictions": {
            "R15-P01": {"category": "calibration", "status": "PASS" if p01_pass else "FALSIFIED", "pass": p01_pass, "max_recon_err": max_recon_err},
            "R15-P02": {"category": "exploration", "status": "CONFIRMED" if p02_pass else "FALSIFIED", "pass": p02_pass, "C_A_mid": primary["conditions"]["C"]["A_mid"], "B_A_mid": b_a_mid},
            "R15-P03": {"category": "exploration", "status": "CONFIRMED" if p03_pass else "FALSIFIED", "pass": p03_pass, **sh},
        },
    }
    save_json(payload, json_path)

    # Plot functional_margin_rescue_map.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.8), dpi=150, gridspec_kw={"width_ratios": [1.6, 1.0]})
    ks = list(range(9))
    plot_specs = [
        ("C", "black", "-", "o", "C (Recipient: 5317 ctrl)"),
        ("B", "#E45756", "-", "s", "B (+Amplitude b only)"),
        ("A", "#4C78A8", "--", "^", "A (+Additive a only)"),
        ("E", "#72B7B2", ":", "v", "E (+Residual e only)"),
        ("AB", "#F58518", "-", "D", "AB (+a, +b)"),
        ("ABE", "#54A24B", "--", "P", "ABE (Donor: step 1000)"),
    ]
    for code, col, ls, mk, lbl in plot_specs:
        cm = primary["conditions"][code]
        ax1.plot(ks, cm["R_k"], color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=5, label=f"{lbl} [A_mid={cm['A_mid']:.2f}]")
    ax1.set_xlabel("Retained Heads k")
    ax1.set_ylabel("Sufficient Fraction R_k (all-256 v1>=0.95)")
    ax1.set_title("MARGIN-TRANSPLANT: 5317 Control Rescued by Step-1000 Components")
    ax1.set_xticks(ks)
    ax1.set_ylim(-0.05, 1.05)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.5, loc="upper left")

    bars = ax2.bar(
        [r"$\phi_a$ (Additive)", r"$\phi_b$ (Amplitude)", r"$\phi_e$ (Residual)"],
        [sh["phi_a"], sh["phi_b"], sh["phi_e"]],
        color=["#4C78A8", "#E45756", "#72B7B2"],
        width=0.55,
    )
    for bar, val in zip(bars, [sh["phi_a"], sh["phi_b"], sh["phi_e"]]):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, val + 0.02, f"{val:+.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.axhline(0.0, color="black", linewidth=0.8)
    ax2.set_ylabel("Exact Shapley Attribution on A_mid")
    ax2.set_title(f"Shapley Decomposition (Total Gain = {sh['total_gain']:+.3f})")
    ax2.set_ylim(min(-0.1, min(sh["phi_a"], sh["phi_b"], sh["phi_e"]) - 0.1), 1.05)
    ax2.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved: {json_path}")
    print(f"Saved: {png_path}")
    for code, cm in primary["conditions"].items():
        print(f"  {code:3s}: A_mid={cm['A_mid']:.4f}, full_v1={cm['full_v1_acc']:.4f}, full_both={cm['full_both_acc_with_rec_y0']:.4f}, k_min={cm['k_min']}, N_min={cm['N_min']}, n_core={cm['n_core']}, D_hole={cm['D_hole']}")
    print(f"Shapley: phi_a={sh['phi_a']:+.4f}, phi_b={sh['phi_b']:+.4f}, phi_e={sh['phi_e']:+.4f} (sum_err={sh['sum_check_abs_err']:.2e})")
    print(f"R15-P01={payload['predictions']['R15-P01']['status']}, R15-P02={payload['predictions']['R15-P02']['status']}, R15-P03={payload['predictions']['R15-P03']['status']}")


if __name__ == "__main__":
    main()
