"""Project SPECTRA — Sprint 17 CPU Experiment 1 (`MARGIN-BUDGET-COMPILER`):
4-Component Orthogonal Margin Decomposition, Region U/V Localization, All-16 Transplant & 2D Margin Budget.

1) Loads Sprint 15 & Sprint 16 `raw_logits.npz`, verifies exact duplicate match for A/B branches,
   and analyzes all 10 unique states in float64.
2) Decomposes bit-1 logits into 4 mutually orthogonal components (Walsh sign convention A=(-1)^{a0}, B_k=(-1)^{b_k}):
     z_S = b_a(S)*t_add + r_a(S) + b_m(S)*T_mix + r_m(S)
     where t_add = -(B_0 + B_1)/2 (supported on non-routing region U: b_0==b_1, 128 inputs)
           T_mix = -A*(B_0 - B_1)/2 (supported on routing region V: b_0!=b_1, 128 inputs).
   Verifies reconstruction error <= 1e-10, exact U/V accuracy recovery, and reproduction of all 8 Sprint 16
   transplant conditions (R16-P01).
3) Evaluates region U vs V error localization in condition B (R16-P02), all 16 4-component transplants and
   exact 4-player Shapley attributions (phi_ba, phi_ra, phi_bm, phi_rm; R16-P03), and a 101x101 2D margin
   budget map on fixed residual (r_a + r_m).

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


def build_task_r_templates() -> dict[str, np.ndarray]:
    y0 = np.zeros(256, dtype=np.int64)
    y1 = np.zeros(256, dtype=np.int64)
    t_add = np.zeros(256, dtype=np.float64)
    t_mix = np.zeros(256, dtype=np.float64)
    region_u = np.zeros(256, dtype=bool)
    region_v = np.zeros(256, dtype=bool)

    for idx in range(256):
        a = idx // 16
        b = idx % 16
        a0 = a & 1
        b0 = b & 1
        b1 = (b >> 1) & 1
        y0[idx] = a0
        y1[idx] = b0 if a0 == 0 else b1

        a_w = 1.0 if a0 == 0 else -1.0
        b0_w = 1.0 if b0 == 0 else -1.0
        b1_w = 1.0 if b1 == 0 else -1.0
        t_add[idx] = -0.5 * (b0_w + b1_w)
        t_mix[idx] = -0.5 * a_w * (b0_w - b1_w)
        region_u[idx] = (b0 == b1)
        region_v[idx] = (b0 != b1)

    return {
        "y0": y0,
        "y1": y1,
        "y1_pm": 2.0 * y1 - 1.0,
        "t_add": t_add,
        "t_mix": t_mix,
        "region_u": region_u,
        "region_v": region_v,
    }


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


def decompose_4comp(z1: np.ndarray, t_add: np.ndarray, t_mix: np.ndarray) -> dict[str, np.ndarray]:
    m_mat = project_cross_token_mix(z1)
    a_mat = z1 - m_mat
    ba_amp = (a_mat @ t_add) / float(np.dot(t_add, t_add))
    ba_comp = np.outer(ba_amp, t_add)
    ra_comp = a_mat - ba_comp

    bm_amp = (m_mat @ t_mix) / float(np.dot(t_mix, t_mix))
    bm_comp = np.outer(bm_amp, t_mix)
    rm_comp = m_mat - bm_comp

    return {
        "ba_amp": ba_amp,
        "ba": ba_comp,
        "ra": ra_comp,
        "bm_amp": bm_amp,
        "bm": bm_comp,
        "rm": rm_comp,
    }


def eval_a_mid_and_uv(z1: np.ndarray, tpl: dict[str, np.ndarray]) -> dict[str, Any]:
    y1 = tpl["y1"]
    y1_pm = tpl["y1_pm"]
    ru = tpl["region_u"]
    rv = tpl["region_v"]

    p1 = (z1 > 0.0).astype(np.int64)
    correct = (p1 == y1[None, :])
    v1_all = np.mean(correct, axis=1)
    v1_u = np.mean(correct[:, ru], axis=1)
    v1_v = np.mean(correct[:, rv], axis=1)

    suff = v1_all >= SUFFICIENT_THRESH
    r_k = [float(np.sum(suff[POPCOUNT_8 == k]) / COMB_8[k]) for k in range(9)]
    a_mid = float((r_k[4] + r_k[5] + r_k[6]) / 3.0)

    m_full = z1[255] * y1_pm
    err_u_full = int(np.sum(~correct[255, ru]))
    err_v_full = int(np.sum(~correct[255, rv]))
    err_tot_full = err_u_full + err_v_full

    return {
        "A_mid": a_mid,
        "R_k": r_k,
        "full_acc_all": float(v1_all[255]),
        "full_acc_U": float(v1_u[255]),
        "full_acc_V": float(v1_v[255]),
        "full_err_U": err_u_full,
        "full_err_V": err_v_full,
        "full_err_total": err_tot_full,
        "full_err_U_share": float(err_u_full / err_tot_full) if err_tot_full > 0 else 0.0,
        "full_margin_min": float(np.min(m_full)),
        "full_margin_p10": float(np.percentile(m_full, 10)),
        "full_margin_min_U": float(np.min(m_full[ru])),
        "full_margin_min_V": float(np.min(m_full[rv])),
        "uv_recovery_max_err": float(np.max(np.abs(v1_all - 0.5 * (v1_u + v1_v)))),
    }


def main() -> None:
    tpl = build_task_r_templates()
    d15 = np.load(REPO_ROOT / "results" / "sprint15_colab" / "probe_d" / "raw_logits.npz")
    d16 = np.load(REPO_ROOT / "results" / "sprint16_colab" / "probe_d" / "raw_logits.npz")

    # Verify A/B duplicates between Sprint 15 and Sprint 16
    dup_checks = {
        "5317_A_vs_control": float(np.max(np.abs(d16["seed_5317_A_control"] - d15["seed_5317_control"]))),
        "5317_B_vs_relief": float(np.max(np.abs(d16["seed_5317_B_relief"] - d15["seed_5317_decay_relief"]))),
        "5318_A_vs_control": float(np.max(np.abs(d16["seed_5318_A_control"] - d15["seed_5318_control"]))),
        "5318_B_vs_relief": float(np.max(np.abs(d16["seed_5318_B_relief"] - d15["seed_5318_decay_relief"]))),
    }

    unique_states: dict[str, np.ndarray] = {
        "s5317_step1000": d15["seed_5317_step1000"],
        "s5317_control_A": d15["seed_5317_control"],
        "s5317_relief_B": d15["seed_5317_decay_relief"],
        "s5317_C_half_strong": d16["seed_5317_C_half_lr_strong_decay"],
        "s5317_D_half_weak": d16["seed_5317_D_half_lr_weak_decay"],
        "s5318_step1000": d15["seed_5318_step1000"],
        "s5318_control_A": d15["seed_5318_control"],
        "s5318_relief_B": d15["seed_5318_decay_relief"],
        "s5318_C_half_strong": d16["seed_5318_C_half_lr_strong_decay"],
        "s5318_D_half_weak": d16["seed_5318_D_half_lr_weak_decay"],
    }

    # 1. Calibration across all 10 unique states (R16-P01)
    max_recon_err = 0.0
    max_ortho_err = 0.0
    max_uv_rec_err = 0.0
    state_summaries: dict[str, Any] = {}
    for name, cube in unique_states.items():
        z1 = cube[:, :, 1].astype(np.float64)
        dc = decompose_4comp(z1, tpl["t_add"], tpl["t_mix"])
        rec = dc["ba"] + dc["ra"] + dc["bm"] + dc["rm"]
        max_recon_err = max(max_recon_err, float(np.max(np.abs(rec - z1))))

        # Check pairwise orthogonality at full mask
        vecs = [dc["ba"][255], dc["ra"][255], dc["bm"][255], dc["rm"][255]]
        for i in range(4):
            for j in range(i + 1, 4):
                max_ortho_err = max(max_ortho_err, abs(float(np.dot(vecs[i], vecs[j]))))

        ev = eval_a_mid_and_uv(z1, tpl)
        max_uv_rec_err = max(max_uv_rec_err, ev["uv_recovery_max_err"])
        state_summaries[name] = {
            "ba_full": float(dc["ba_amp"][255]),
            "bm_full": float(dc["bm_amp"][255]),
            **ev,
        }

    # 2. All 16 4-component transplants (recipient=5317 control, donor=5317 step1000)
    z1_rec = unique_states["s5317_control_A"][:, :, 1].astype(np.float64)
    z1_don = unique_states["s5317_step1000"][:, :, 1].astype(np.float64)
    dc_rec = decompose_4comp(z1_rec, tpl["t_add"], tpl["t_mix"])
    dc_don = decompose_4comp(z1_don, tpl["t_add"], tpl["t_mix"])

    comp_names = ["ba", "ra", "bm", "rm"]
    transplant_16: dict[str, Any] = {}
    v_game: dict[int, float] = {}
    for mask in range(16):
        chosen = [comp_names[i] for i in range(4) if (mask >> i) & 1]
        label = "+".join(chosen) if chosen else "NONE"
        z_new = np.zeros_like(z1_rec)
        for i, cn in enumerate(comp_names):
            z_new += dc_don[cn] if ((mask >> i) & 1) else dc_rec[cn]
        ev = eval_a_mid_and_uv(z_new, tpl)
        transplant_16[label] = ev
        v_game[mask] = ev["A_mid"]

    # Verify exact reproduction of Sprint 16 8 conditions (ba+ra=A, bm=B, rm=E)
    s16_ref = {
        "C": ("NONE", 0.0000),
        "A": ("ba+ra", 0.5511904761904762),
        "B": ("bm", 0.12380952380952381),
        "E": ("rm", 0.04047619047619048),
        "AB": ("ba+ra+bm", 1.0000),
        "AE": ("ba+ra+rm", 0.7452380952380953),
        "BE": ("bm+rm", 0.16428571428571428),
        "ABE": ("ba+ra+bm+rm", 1.0000),
    }
    s16_max_diff = max(abs(transplant_16[lbl]["A_mid"] - val) for lbl, val in s16_ref.values())

    # Exact 4-player Shapley values
    shapley_4: dict[str, float] = {}
    fact = [1, 1, 2, 6, 24]
    for i, cn in enumerate(comp_names):
        phi = 0.0
        for s in range(16):
            if (s >> i) & 1:
                continue
            sz = bin(s).count("1")
            w = (fact[sz] * fact[3 - sz]) / 24.0
            phi += w * (v_game[s | (1 << i)] - v_game[s])
        shapley_4[f"phi_{cn}"] = float(phi)
    shapley_sum_err = abs(sum(shapley_4.values()) - (v_game[15] - v_game[0]))

    # 3. 2D Margin Budget Map (101x101 grid) on fixed residual (r_a + r_m) of 5317 control full-head
    res_fixed = dc_rec["ra"][255] + dc_rec["rm"][255]
    x_max = 1.5 * max(abs(float(dc_don["ba_amp"][255])), abs(float(dc_rec["ba_amp"][255])))
    y_max = 1.5 * max(abs(float(dc_don["bm_amp"][255])), abs(float(dc_rec["bm_amp"][255])))
    xs = np.linspace(0.0, x_max, 101)
    ys = np.linspace(0.0, y_max, 101)
    acc_grid = np.zeros((101, 101), dtype=np.float64)
    y1 = tpl["y1"]
    t_add = tpl["t_add"]
    t_mix = tpl["t_mix"]
    for iy, yv in enumerate(ys):
        for ix, xv in enumerate(xs):
            z_xy = xv * t_add + yv * t_mix + res_fixed
            acc_grid[iy, ix] = float(np.mean((z_xy > 0.0).astype(np.int64) == y1))

    # Score R16-P01..P03
    p01_pass = bool(max_recon_err <= 1e-10 and max_uv_rec_err <= 1e-12 and s16_max_diff <= 1e-10)
    b_u_share = transplant_16["bm"]["full_err_U_share"]
    p02_pass = bool(transplant_16["bm"]["full_err_total"] > 0 and b_u_share >= 0.80)
    ba_only_amid = transplant_16["ba"]["A_mid"]
    p03_pass = bool(ba_only_amid >= 0.35)

    out_dir = REPO_ROOT / "results" / "sprint17" / "probe_d"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "sprint17_d_margin_budget_compiler.json"
    png_path = out_dir / "functional_margin_budget_map.png"

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 16",
        "sprint": "Sprint 17",
        "probe": "Probe D (MARGIN-BUDGET-COMPILER)",
        "timestamp_utc": utc_now_iso(),
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__},
        "duplicate_checks": dup_checks,
        "calibration": {
            "max_recon_err": max_recon_err,
            "max_ortho_err": max_ortho_err,
            "max_uv_recovery_err": max_uv_rec_err,
            "sprint16_8cond_max_diff": s16_max_diff,
        },
        "unique_state_summaries": state_summaries,
        "transplant_16_5317_control_from_step1000": transplant_16,
        "shapley_4comp_A_mid": {**shapley_4, "total_gain": float(v_game[15] - v_game[0]), "sum_check_abs_err": float(shapley_sum_err)},
        "margin_budget_grid_meta": {
            "x_range": [0.0, float(x_max)],
            "y_range": [0.0, float(y_max)],
            "fraction_ge_95pct": float(np.mean(acc_grid >= 0.95)),
            "points": {
                "C": [float(dc_rec["ba_amp"][255]), float(dc_rec["bm_amp"][255])],
                "ba": [float(dc_don["ba_amp"][255]), float(dc_rec["bm_amp"][255])],
                "bm": [float(dc_rec["ba_amp"][255]), float(dc_don["bm_amp"][255])],
                "ba+bm": [float(dc_don["ba_amp"][255]), float(dc_don["bm_amp"][255])],
            },
        },
        "predictions": {
            "R16-P01": {"category": "calibration", "status": "PASS" if p01_pass else "FALSIFIED", "pass": p01_pass, "max_recon_err": max_recon_err},
            "R16-P02": {"category": "exploration", "status": "CONFIRMED" if p02_pass else "FALSIFIED", "pass": p02_pass, "B_err_U": transplant_16["bm"]["full_err_U"], "B_err_V": transplant_16["bm"]["full_err_V"], "B_err_U_share": b_u_share},
            "R16-P03": {"category": "exploration", "status": "CONFIRMED" if p03_pass else "FALSIFIED", "pass": p03_pass, "ba_only_A_mid": ba_only_amid, "ra_only_A_mid": transplant_16["ra"]["A_mid"]},
        },
    }
    save_json(payload, json_path)

    # Plot functional_margin_budget_map.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=150, gridspec_kw={"width_ratios": [1.3, 1.0]})
    im = ax1.imshow(acc_grid, origin="lower", extent=[0.0, x_max, 0.0, y_max], aspect="auto", cmap="viridis", vmin=0.5, vmax=1.0)
    ax1.contour(xs, ys, acc_grid, levels=[0.95], colors=["white"], linewidths=1.8, linestyles=["--"])
    pts = payload["margin_budget_grid_meta"]["points"]
    pt_styles = [("C", "black", "o"), ("ba", "#4C78A8", "^"), ("bm", "#E45756", "s"), ("ba+bm", "#F58518", "D")]
    for lbl, col, mk in pt_styles:
        px, py = pts[lbl]
        ax1.scatter([px], [py], color=col, edgecolors="white", s=85, marker=mk, zorder=5, label=f"{lbl} ({px:.2f}, {py:.2f})")
    fig.colorbar(im, ax=ax1, label="Full-256 Accuracy (fixed r_a + r_m)")
    ax1.set_xlabel(r"Additive Target Amplitude $x$ ($t_{\mathrm{add}}$)")
    ax1.set_ylabel(r"Mixing Target Amplitude $y$ ($T_{\mathrm{mix}}$)")
    ax1.set_title("2D Margin Budget Map (5317 ctrl fixed residual, dashed=95%)")
    ax1.legend(fontsize=7.5, loc="lower right")

    bars = ax2.bar(
        [r"$\phi_{b_a}$", r"$\phi_{r_a}$", r"$\phi_{b_m}$", r"$\phi_{r_m}$"],
        [shapley_4["phi_ba"], shapley_4["phi_ra"], shapley_4["phi_bm"], shapley_4["phi_rm"]],
        color=["#4C78A8", "#72B7B2", "#E45756", "#F58518"],
        width=0.55,
    )
    for bar, val in zip(bars, [shapley_4["phi_ba"], shapley_4["phi_ra"], shapley_4["phi_bm"], shapley_4["phi_rm"]]):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, val + 0.02, f"{val:+.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.axhline(0.0, color="black", linewidth=0.8)
    ax2.set_ylabel("Exact 4-Component Shapley Attribution on A_mid")
    ax2.set_title(
        f"4-Component Shapley & B-Condition U/V Error\n"
        f"B errors: U={transplant_16['bm']['full_err_U']}/{transplant_16['bm']['full_err_total']} ({b_u_share*100:.1f}%), "
        f"ba_only={ba_only_amid:.3f}, ra_only={transplant_16['ra']['A_mid']:.3f}",
        fontsize=8.5,
    )
    ax2.set_ylim(min(-0.1, min(shapley_4.values()) - 0.1), 0.95)
    ax2.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved: {json_path}")
    print(f"Saved: {png_path}")
    print(f"B errors: U={transplant_16['bm']['full_err_U']}, V={transplant_16['bm']['full_err_V']} (U_share={b_u_share:.4f})")
    print(f"ba_only A_mid={ba_only_amid:.4f}, ra_only A_mid={transplant_16['ra']['A_mid']:.4f}, bm_only={transplant_16['bm']['A_mid']:.4f}, ba+bm={transplant_16['ba+bm']['A_mid']:.4f}")
    print(f"Shapley4: {shapley_4} (sum_err={shapley_sum_err:.2e})")
    print(f"R16-P01={payload['predictions']['R16-P01']['status']}, R16-P02={payload['predictions']['R16-P02']['status']}, R16-P03={payload['predictions']['R16-P03']['status']}")


if __name__ == "__main__":
    main()
