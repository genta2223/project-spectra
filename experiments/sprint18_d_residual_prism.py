"""Project SPECTRA — Sprint 18 CPU Experiment 1 (`RESIDUAL-PRISM`):
Post-Collapse Coalition Scar Dissection on Archived `Task_X` Logits (3-Component Decomposition & FSNR).

1) Loads all 6 archived Task_X states (`results/sprint17_colab/probe_d/raw_logits.npz`, float64).
2) Decomposes bit-1 logits into z_S = b_S*t_X + a_S + r_S (t_X = -A_1 * B_0), verifying
   reconstruction error <= 1e-10, b_S invariance under residual scaling, exact ORIGINAL R_k match
   with Sprint 17 JSON, and FSNR positive scaling invariance (R17-P01).
3) Evaluates 25-condition (u, v) in {0, 0.25, 0.50, 0.75, 1.0}^2 residual scaling z_S^{u,v} = b_S*t_X + u*a_S + v*r_S,
   highlighting ORIGINAL (1,1), NO-ADD (0,1), NO-MIX-RESIDUAL (1,0), TARGET-ONLY (0,0),
   lost-pair recovery rate |L & P'| / |L| (R17-P02, R17-P03), beneficial-residual count, and
   Cantelli FSNR >= 19 sufficiency comparison.

Strictly obeys `AST assert == 0`.
"""

from __future__ import annotations

import json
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
PAIR_MASKS = [m for m in range(256) if POPCOUNT_8[m] == 2]
SUFFICIENT_THRESH = 0.95
UV_GRID = [0.0, 0.25, 0.50, 0.75, 1.0]


def build_task_x_labels() -> tuple[np.ndarray, np.ndarray]:
    y1 = np.zeros(256, dtype=np.int64)
    t_x = np.zeros(256, dtype=np.float64)
    for idx in range(256):
        a = idx // 16
        b = idx % 16
        a1 = (a >> 1) & 1
        b0 = b & 1
        y1[idx] = a1 ^ b0
        t_x[idx] = -(1.0 if a1 == 0 else -1.0) * (1.0 if b0 == 0 else -1.0)
    return y1, t_x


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


def decompose_task_x(z1: np.ndarray, t_x: np.ndarray) -> dict[str, np.ndarray]:
    m_mat = project_cross_token_mix(z1)
    a_mat = z1 - m_mat
    b_amp = (m_mat @ t_x) / float(np.dot(t_x, t_x))
    b_comp = np.outer(b_amp, t_x)
    r_mat = m_mat - b_comp
    return {"b_amp": b_amp, "b_comp": b_comp, "a": a_mat, "r": r_mat}


def eval_z_metrics(z1: np.ndarray, y1: np.ndarray, t_x: np.ndarray) -> dict[str, Any]:
    p1 = (z1 > 0.0).astype(np.int64)
    v1 = np.mean(p1 == y1[None, :], axis=1)
    suff = v1 >= SUFFICIENT_THRESH
    r_k = [float(np.sum(suff[POPCOUNT_8 == k]) / COMB_8[k]) for k in range(9)]
    a_mid = float((r_k[4] + r_k[5] + r_k[6]) / 3.0)

    # FSNR & Cantelli (b_S > 0 and FSNR >= 19)
    dc = decompose_task_x(z1, t_x)
    b_s = dc["b_amp"]
    res_var = (np.sum(dc["a"] ** 2, axis=1) + np.sum(dc["r"] ** 2, axis=1)) / 256.0
    fsnr = np.where(res_var > 1e-18, (b_s ** 2) / res_var, np.where(b_s != 0.0, 1e18, 0.0))
    cantelli_ok = (b_s > 0.0) & (fsnr >= 19.0)

    margins = z1 * t_x[None, :]
    m_sorted = np.sort(margins, axis=1)
    m_min_full = float(m_sorted[255, 0])
    m_13th_full = float(m_sorted[255, 12])

    return {
        "R_k": r_k,
        "R_1": r_k[1],
        "R_2": r_k[2],
        "A_mid": a_mid,
        "suff_count": int(np.sum(suff)),
        "cantelli_count": int(np.sum(cantelli_ok)),
        "full_FSNR": float(fsnr[255]),
        "full_margin_min": m_min_full,
        "full_margin_13th": m_13th_full,
        "suff_bool": suff,
    }


def main() -> None:
    y1, t_x = build_task_x_labels()
    npz_path = REPO_ROOT / "results" / "sprint17_colab" / "probe_d" / "raw_logits.npz"
    s17_json = json.loads((REPO_ROOT / "results" / "sprint17_colab" / "probe_d" / "colab_sprint17_d_results.json").read_text(encoding="utf-8"))
    data = np.load(npz_path)

    # Extract Sprint 17 reference R_k for exact match calibration
    s17_ref_rk: dict[str, list[float]] = {}
    for rep in s17_json["seeds"]:
        s = rep["seed"]
        s17_ref_rk[f"seed_{s}_step1000"] = rep["fork_step_full256"]["coalitions_all256"]["R_k"]
        s17_ref_rk[f"seed_{s}_strong_decay"] = rep["branches"]["strong_decay"]["final_full256"]["coalitions_all256"]["R_k"]
        s17_ref_rk[f"seed_{s}_weak_decay"] = rep["branches"]["weak_decay"]["final_full256"]["coalitions_all256"]["R_k"]

    state_keys = list(s17_ref_rk.keys())

    # 1. Calibration across all 6 states (R17-P01)
    max_recon_err = 0.0
    max_bs_drift = 0.0
    max_rk_diff = 0.0
    max_fsnr_scale_err = 0.0
    state_decomp: dict[str, dict[str, np.ndarray]] = {}
    state_orig_suff: dict[str, np.ndarray] = {}

    for key in state_keys:
        z1 = data[key][:, :, 1].astype(np.float64)
        dc = decompose_task_x(z1, t_x)
        state_decomp[key] = dc
        rec = dc["b_comp"] + dc["a"] + dc["r"]
        max_recon_err = max(max_recon_err, float(np.max(np.abs(rec - z1))))

        # b_S invariance under (u, v) = (0.25, 0.75)
        z_uv = dc["b_comp"] + 0.25 * dc["a"] + 0.75 * dc["r"]
        dc_uv = decompose_task_x(z_uv, t_x)
        max_bs_drift = max(max_bs_drift, float(np.max(np.abs(dc_uv["b_amp"] - dc["b_amp"]))))

        ev = eval_z_metrics(z1, y1, t_x)
        state_orig_suff[key] = ev["suff_bool"]
        rk_diff = max(abs(a - b) for a, b in zip(ev["R_k"], s17_ref_rk[key]))
        max_rk_diff = max(max_rk_diff, rk_diff)

        # FSNR positive uniform scaling invariance
        ev_sc = eval_z_metrics(4.3 * z1, y1, t_x)
        rel_f = abs(ev_sc["full_FSNR"] - ev["full_FSNR"]) / max(abs(ev["full_FSNR"]), 1e-12)
        max_fsnr_scale_err = max(max_fsnr_scale_err, rel_f)

    p01_pass = bool(max_recon_err <= 1e-10 and max_bs_drift <= 1e-10 and max_rk_diff <= 1e-12 and max_fsnr_scale_err <= 1e-10)

    # 2. 25-condition (u, v) sweep on strong_decay states (5319, 5320)
    seed_analyses: dict[str, Any] = {}
    p02_hits: list[int] = []
    p03_hits: list[int] = []
    p03_any_lost = False

    for seed in (5319, 5320):
        k_fork = f"seed_{seed}_step1000"
        k_str = f"seed_{seed}_strong_decay"
        dc = state_decomp[k_str]

        p_f = {m for m in PAIR_MASKS if state_orig_suff[k_fork][m]}
        p_c = {m for m in PAIR_MASKS if state_orig_suff[k_str][m]}
        lost_pairs = p_f - p_c
        if len(lost_pairs) > 0:
            p03_any_lost = True

        orig_suff_all = state_orig_suff[k_str]
        grid_r2 = np.zeros((5, 5), dtype=np.float64)
        grid_rec = np.zeros((5, 5), dtype=np.float64)
        cond_map: dict[str, Any] = {}

        for iu, u in enumerate(UV_GRID):
            for iv, v in enumerate(UV_GRID):
                z_uv = dc["b_comp"] + u * dc["a"] + v * dc["r"]
                ev = eval_z_metrics(z_uv, y1, t_x)
                suff_uv = ev.pop("suff_bool")
                p_prime = {m for m in PAIR_MASKS if suff_uv[m]}
                rec_rate = float(len(lost_pairs & p_prime) / len(lost_pairs)) if lost_pairs else None
                beneficial_lost = int(np.sum(orig_suff_all & (~suff_uv)))

                grid_r2[iu, iv] = ev["R_2"]
                grid_rec[iu, iv] = rec_rate if rec_rate is not None else 0.0
                cond_map[f"u={u:.2f},v={v:.2f}"] = {
                    **ev,
                    "lost_pair_recovery_rate": rec_rate,
                    "beneficial_residual_lost_masks": beneficial_lost,
                }

        main4 = {
            "ORIGINAL": cond_map["u=1.00,v=1.00"],
            "NO-ADD": cond_map["u=0.00,v=1.00"],
            "NO-MIX-RESIDUAL": cond_map["u=1.00,v=0.00"],
            "TARGET-ONLY": cond_map["u=0.00,v=0.00"],
        }
        dr2_no_add = main4["NO-ADD"]["R_2"] - main4["ORIGINAL"]["R_2"]
        if dr2_no_add >= 0.25:
            p02_hits.append(seed)
        if main4["NO-ADD"]["lost_pair_recovery_rate"] is not None and main4["NO-ADD"]["lost_pair_recovery_rate"] >= 0.50:
            p03_hits.append(seed)

        seed_analyses[f"seed_{seed}"] = {
            "step1000_R_2": float(len(p_f) / 28.0),
            "strong_R_2": float(len(p_c) / 28.0),
            "lost_pairs_count": len(lost_pairs),
            "delta_R2_NO_ADD": dr2_no_add,
            "main4": main4,
            "grid_R2": grid_r2.tolist(),
            "grid_recovery": grid_rec.tolist(),
        }

    p02_status = "CONFIRMED" if len(p02_hits) >= 1 else "FALSIFIED"
    if not p03_any_lost:
        p03_status = "NOT_TESTED"
    else:
        p03_status = "CONFIRMED" if len(p03_hits) >= 1 else "FALSIFIED"

    out_dir = REPO_ROOT / "results" / "sprint18" / "probe_d"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "sprint18_d_residual_prism.json"
    png_path = out_dir / "residual_suppression_coalition_recovery_map.png"

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 17",
        "sprint": "Sprint 18",
        "probe": "Probe D (RESIDUAL-PRISM)",
        "timestamp_utc": utc_now_iso(),
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__},
        "calibration": {
            "max_recon_err": max_recon_err,
            "max_bs_drift": max_bs_drift,
            "max_rk_diff_vs_s17": max_rk_diff,
            "max_fsnr_scale_err": max_fsnr_scale_err,
        },
        "strong_decay_analyses": seed_analyses,
        "predictions": {
            "R17-P01": {"category": "calibration", "status": "PASS" if p01_pass else "FALSIFIED", "pass": p01_pass},
            "R17-P02": {"category": "exploration", "status": p02_status, "pass": bool(p02_status == "CONFIRMED"), "matching_seeds": p02_hits},
            "R17-P03": {"category": "exploration", "status": p03_status, "pass": bool(p03_status == "CONFIRMED"), "matching_seeds": p03_hits},
        },
    }
    save_json(payload, json_path)

    # Plot residual_suppression_coalition_recovery_map.png (2 panels: 5319 & 5320 5x5 heatmaps)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.0), dpi=150)
    for ax, seed in zip(axes, (5319, 5320)):
        sa = seed_analyses[f"seed_{seed}"]
        g_r2 = np.array(sa["grid_R2"])
        g_rec = np.array(sa["grid_recovery"])
        im = ax.imshow(g_r2, origin="lower", cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        ax.set_xticklabels([f"{v:.2f}" for v in UV_GRID])
        ax.set_yticklabels([f"{u:.2f}" for u in UV_GRID])
        ax.set_xlabel(r"Mix-Residual Scale $v$ ($r_S$)")
        ax.set_ylabel(r"Additive-Residual Scale $u$ ($a_S$)")
        ax.set_title(
            f"Task_X Seed {seed} Strong-Decay (ref step1000 R2={sa['step1000_R_2']:.3f})\n"
            f"ORIG R2={sa['strong_R_2']:.3f}, NO-ADD R2={sa['main4']['NO-ADD']['R_2']:.3f} "
            f"(rec={sa['main4']['NO-ADD']['lost_pair_recovery_rate']*100:.1f}%)",
            fontsize=8.8,
        )
        for iu in range(5):
            for iv in range(5):
                col = "black" if g_r2[iu, iv] > 0.65 else "white"
                ax.text(iv, iu, f"{g_r2[iu, iv]:.2f}\n({g_rec[iu, iv]*100:.0f}%)", ha="center", va="center", color=col, fontsize=7.2)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, label="Pair Sufficiency R_2 (cell text: R_2 & lost-pair recovery %)")
    fig.suptitle("RESIDUAL-PRISM: Post-Collapse Coalition Recovery Map (u=a_S, v=r_S)", fontsize=11)
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {json_path}")
    print(f"Saved: {png_path}")
    for seed in (5319, 5320):
        sa = seed_analyses[f"seed_{seed}"]
        print(f"=== Seed {seed} (step1000 R2={sa['step1000_R_2']:.4f}, lost={sa['lost_pairs_count']}) ===")
        for cname in ("ORIGINAL", "NO-ADD", "NO-MIX-RESIDUAL", "TARGET-ONLY"):
            m = sa["main4"][cname]
            print(f"  {cname:16s}: R1={m['R_1']:.4f}, R2={m['R_2']:.4f}, A_mid={m['A_mid']:.4f}, rec={m['lost_pair_recovery_rate']:.4f}, ben_lost={m['beneficial_residual_lost_masks']}, cantelli={m['cantelli_count']}/{m['suff_count']}")
    print(f"R17-P01={payload['predictions']['R17-P01']['status']}, R17-P02={p02_status}, R17-P03={p03_status}")


if __name__ == "__main__":
    main()
