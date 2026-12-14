"""Project SPECTRA — Sprint 19 CPU Experiment 1 (`ADDITIVE-LEAKAGE-COMPILER`):
5-Component Orthogonal Decomposition & 4-Bit Walsh Spectral Fingerprinting of Additive Leakage
across 10 Archived `Task_X` States (`step1000` + Sprint 18 `A/B/C/D` for seeds 5319, 5320).

1) Loads 10 archived Task_X states in float64:
   - Sprint 17 `raw_logits.npz`: `seed_{5319,5320}_step1000`
   - Sprint 18 `raw_logits.npz`: `seed_{5319,5320}_{A_strong_all,B_head_relief,C_backbone_relief,D_weak_all}`
2) Performs exact 5-component orthogonal decomposition on bit-1 logits:
      z_S(a, b) = b_S * t_X(a, b) + c_S + g_S(a) + h_S(b) + r_S(a, b)
   and verifies R18-P01 (reconstruction error <= 1e-10, additive Parseval identity,
   4-bit FWHT Parseval identity, and exact match with Sprint 18 NO-ADD results).
3) Computes 16-point normalized 4-bit Walsh spectra of g_S(a) and h_S(b) on full-head (S=255)
   and k=2 pair-total (28 masks), evaluating L_pair (R18-P02: >= 0.50 on BOTH seeds).
4) Evaluates 6 ablation conditions (ORIGINAL, NO-DC, NO-A, NO-B, NO-TASK-BITS, NO-ADD)
   preserving b_S and r_S, evaluating G_task (R18-P03: >= 0.50 on >= 1 seed).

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
POPCOUNT_4 = np.array([bin(i).count("1") for i in range(16)], dtype=np.int64)
COMB_8 = [math.comb(8, k) for k in range(9)]
PAIR_MASKS = [m for m in range(256) if POPCOUNT_8[m] == 2]
SUFFICIENT_THRESH = 0.95

# Walsh-Hadamard matrix H_4 / 4 (orthogonal symmetric involution on R^16)
H4_NORM = np.array(
    [[1.0 if (bin(u & x).count("1") % 2 == 0) else -1.0 for x in range(16)] for u in range(16)],
    dtype=np.float64,
) / 4.0

MODE_NAMES_A = [
    "a_0000", "a0", "a1", "a0a1", "a2", "a0a2", "a1a2", "a0a1a2",
    "a3", "a0a3", "a1a3", "a0a1a3", "a2a3", "a0a2a3", "a1a2a3", "a0a1a2a3",
]
MODE_NAMES_B = [
    "b_0000", "b0", "b1", "b0b1", "b2", "b0b2", "b1b2", "b0b1b2",
    "b3", "b0b3", "b1b3", "b0b1b3", "b2b3", "b0b2b3", "b1b2b3", "b0b1b2b3",
]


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


def fwht_4bit(x: np.ndarray) -> np.ndarray:
    """Normalized 4-bit Walsh-Hadamard transform along last axis (size 16)."""
    return x @ H4_NORM


def decompose_5comp(z1: np.ndarray, t_x: np.ndarray) -> dict[str, np.ndarray]:
    """5-component orthogonal decomposition on z1 of shape (256, 256):
    z_S(a, b) = b_S * t_X(a, b) + c_S + g_S(a) + h_S(b) + r_S(a, b).
    """
    z_grid = z1.reshape(256, 16, 16)
    c_s = z_grid.mean(axis=(1, 2))  # (256,)
    g_s = z_grid.mean(axis=2) - c_s[:, None]  # (256, 16)
    h_s = z_grid.mean(axis=1) - c_s[:, None]  # (256, 16)

    add_grid = c_s[:, None, None] + g_s[:, :, None] + h_s[:, None, :]
    a_total = add_grid.reshape(256, 256)
    m_mat = z1 - a_total

    b_amp = (m_mat @ t_x) / float(np.dot(t_x, t_x))
    b_comp = np.outer(b_amp, t_x)
    r_mat = m_mat - b_comp

    g_hat = fwht_4bit(g_s)  # (256, 16)
    h_hat = fwht_4bit(h_s)  # (256, 16)

    return {
        "b_amp": b_amp,
        "b_comp": b_comp,
        "c_s": c_s,
        "g_s": g_s,
        "h_s": h_s,
        "g_hat": g_hat,
        "h_hat": h_hat,
        "a_total": a_total,
        "r": r_mat,
    }


def eval_z_metrics(z1: np.ndarray, y1: np.ndarray, t_x: np.ndarray) -> dict[str, Any]:
    p1 = (z1 > 0.0).astype(np.int64)
    v1 = np.mean(p1 == y1[None, :], axis=1)
    suff = v1 >= SUFFICIENT_THRESH
    r_k = [float(np.sum(suff[POPCOUNT_8 == k]) / COMB_8[k]) for k in range(9)]
    a_mid = float((r_k[4] + r_k[5] + r_k[6]) / 3.0)

    dc = decompose_5comp(z1, t_x)
    b_s = dc["b_amp"]
    res_var = (np.sum(dc["a_total"] ** 2, axis=1) + np.sum(dc["r"] ** 2, axis=1)) / 256.0
    fsnr = np.where(res_var > 1e-18, (b_s ** 2) / res_var, np.where(b_s != 0.0, 1e18, 0.0))

    return {
        "R_k": r_k,
        "R_1": r_k[1],
        "R_2": r_k[2],
        "A_mid": a_mid,
        "suff_count": int(np.sum(suff)),
        "full_FSNR": float(fsnr[255]),
        "suff_bool": suff,
    }


def summarize_spectrum(dc: dict[str, np.ndarray], mask_indices: list[int]) -> dict[str, Any]:
    """Summarize additive Walsh energy breakdown over a given set of masks."""
    idx = np.array(mask_indices, dtype=np.int64)
    e_dc = float(np.sum(256.0 * (dc["c_s"][idx] ** 2)))
    e_g_modes = np.sum(16.0 * (dc["g_hat"][idx] ** 2), axis=0)  # (16,)
    e_h_modes = np.sum(16.0 * (dc["h_hat"][idx] ** 2), axis=0)  # (16,)

    e_a = float(np.sum(e_g_modes))
    e_b = float(np.sum(e_h_modes))
    e_add = e_dc + e_a + e_b
    e_mix_res = float(np.sum(dc["r"][idx] ** 2))
    e_target = float(np.sum(256.0 * (dc["b_amp"][idx] ** 2)))

    e_a0 = float(e_g_modes[1])
    e_a1 = float(e_g_modes[2])
    e_a2 = float(e_g_modes[4])
    e_a3 = float(e_g_modes[8])
    e_a_deg2p = float(np.sum(e_g_modes[POPCOUNT_4 >= 2]))

    e_b0 = float(e_h_modes[1])
    e_b1 = float(e_h_modes[2])
    e_b2 = float(e_h_modes[4])
    e_b3 = float(e_h_modes[8])
    e_b_deg2p = float(np.sum(e_h_modes[POPCOUNT_4 >= 2]))

    e_task_bits = e_a0 + e_a1 + e_b0
    e_nontask_deg1 = e_a2 + e_a3 + e_b1 + e_b2 + e_b3
    e_deg2p = e_a_deg2p + e_b_deg2p

    denom = e_add if e_add > 1e-18 else 1.0
    frac_task_bits = float(e_task_bits / denom) if e_add > 1e-18 else 0.0

    # Top-5 individual modes across DC + g_modes + h_modes
    all_modes: list[tuple[str, float]] = [("DC", e_dc)]
    for u in range(1, 16):
        all_modes.append((MODE_NAMES_A[u], float(e_g_modes[u])))
    for v in range(1, 16):
        all_modes.append((MODE_NAMES_B[v], float(e_h_modes[v])))
    all_modes.sort(key=lambda kv: kv[1], reverse=True)
    top5 = [{"mode": m, "energy": val, "fraction_of_E_add": float(val / denom) if e_add > 1e-18 else 0.0} for m, val in all_modes[:5]]

    return {
        "E_target": e_target,
        "E_add": e_add,
        "E_mix_res": e_mix_res,
        "E_DC": e_dc,
        "E_A": e_a,
        "E_B": e_b,
        "E_task_bits": e_task_bits,
        "E_nontask_deg1": e_nontask_deg1,
        "E_deg2plus": e_deg2p,
        "frac_DC": float(e_dc / denom) if e_add > 1e-18 else 0.0,
        "frac_task_bits": frac_task_bits,
        "frac_nontask_deg1": float(e_nontask_deg1 / denom) if e_add > 1e-18 else 0.0,
        "frac_deg2plus": float(e_deg2p / denom) if e_add > 1e-18 else 0.0,
        "per_bit_deg1": {
            "a0": e_a0, "a1": e_a1, "a2": e_a2, "a3": e_a3, "a_deg2plus": e_a_deg2p,
            "b0": e_b0, "b1": e_b1, "b2": e_b2, "b3": e_b3, "b_deg2plus": e_b_deg2p,
        },
        "top5_modes": top5,
    }


def build_ablation_logits(dc: dict[str, np.ndarray], cond: str) -> np.ndarray:
    """Construct ablated (256, 256) bit-1 logits preserving b_S * t_X and r_S."""
    c_s = dc["c_s"]
    g_s = dc["g_s"]
    h_s = dc["h_s"]
    base = dc["b_comp"] + dc["r"]

    if cond == "ORIGINAL":
        add = c_s[:, None, None] + g_s[:, :, None] + h_s[:, None, :]
    elif cond == "NO-DC":
        add = g_s[:, :, None] + h_s[:, None, :]
    elif cond == "NO-A":
        add = np.broadcast_to(c_s[:, None, None] + h_s[:, None, :], (256, 16, 16))
    elif cond == "NO-B":
        add = np.broadcast_to(c_s[:, None, None] + g_s[:, :, None], (256, 16, 16))
    elif cond == "NO-TASK-BITS":
        g_hat_mod = dc["g_hat"].copy()
        h_hat_mod = dc["h_hat"].copy()
        g_hat_mod[:, 1] = 0.0  # a0
        g_hat_mod[:, 2] = 0.0  # a1
        h_hat_mod[:, 1] = 0.0  # b0
        g_mod = fwht_4bit(g_hat_mod)
        h_mod = fwht_4bit(h_hat_mod)
        add = c_s[:, None, None] + g_mod[:, :, None] + h_mod[:, None, :]
    elif cond == "NO-ADD":
        add = np.zeros((256, 16, 16), dtype=np.float64)
    else:
        raise ValueError(f"Unknown ablation condition: {cond}")

    return base + add.reshape(256, 256)


def main() -> None:
    y1, t_x = build_task_x_labels()
    npz17 = np.load(REPO_ROOT / "results" / "sprint17_colab" / "probe_d" / "raw_logits.npz")
    npz18 = np.load(REPO_ROOT / "results" / "sprint18_colab" / "probe_d" / "raw_logits.npz")
    s18_cpu = json.loads((REPO_ROOT / "results" / "sprint18" / "probe_d" / "sprint18_d_residual_prism.json").read_text(encoding="utf-8"))

    states: dict[str, np.ndarray] = {}
    for seed in (5319, 5320):
        states[f"seed_{seed}_step1000"] = npz17[f"seed_{seed}_step1000"][:, :, 1].astype(np.float64)
        for br in ("A_strong_all", "B_head_relief", "C_backbone_relief", "D_weak_all"):
            states[f"seed_{seed}_{br}"] = npz18[f"seed_{seed}_{br}"][:, :, 1].astype(np.float64)

    if len(states) != 10:
        raise RuntimeError(f"Expected 10 archived states, found {len(states)}")

    # 1. Calibration (R18-P01) + spectral summary across all 10 states
    max_recon_err = 0.0
    max_add_parseval_err = 0.0
    max_fwht_parseval_err = 0.0
    max_s18_noadd_diff = 0.0

    state_decomp: dict[str, dict[str, np.ndarray]] = {}
    state_orig_suff: dict[str, np.ndarray] = {}
    state_spectra: dict[str, Any] = {}

    for key, z1 in states.items():
        dc = decompose_5comp(z1, t_x)
        state_decomp[key] = dc

        # Reconstruction error
        rec = dc["b_comp"] + (dc["c_s"][:, None, None] + dc["g_s"][:, :, None] + dc["h_s"][:, None, :]).reshape(256, 256) + dc["r"]
        max_recon_err = max(max_recon_err, float(np.max(np.abs(rec - z1))))

        # Additive energy Parseval: ||a_total||^2 == 256*c_s^2 + 16*sum(g_s^2) + 16*sum(h_s^2)
        e_add_direct = np.sum(dc["a_total"] ** 2, axis=1)
        e_add_parts = 256.0 * (dc["c_s"] ** 2) + 16.0 * np.sum(dc["g_s"] ** 2, axis=1) + 16.0 * np.sum(dc["h_s"] ** 2, axis=1)
        add_rel_err = float(np.max(np.abs(e_add_direct - e_add_parts) / np.maximum(e_add_direct, 1.0)))
        max_add_parseval_err = max(max_add_parseval_err, add_rel_err)

        # FWHT Parseval: sum(g_s^2) == sum(g_hat^2) and sum(h_s^2) == sum(h_hat^2)
        g_err = float(np.max(np.abs(np.sum(dc["g_s"] ** 2, axis=1) - np.sum(dc["g_hat"] ** 2, axis=1)) / np.maximum(np.sum(dc["g_s"] ** 2, axis=1), 1.0)))
        h_err = float(np.max(np.abs(np.sum(dc["h_s"] ** 2, axis=1) - np.sum(dc["h_hat"] ** 2, axis=1)) / np.maximum(np.sum(dc["h_s"] ** 2, axis=1), 1.0)))
        max_fwht_parseval_err = max(max_fwht_parseval_err, g_err, h_err)

        ev = eval_z_metrics(z1, y1, t_x)
        state_orig_suff[key] = ev["suff_bool"]

        state_spectra[key] = {
            "full_head": summarize_spectrum(dc, [255]),
            "k2_pairs_total": summarize_spectrum(dc, PAIR_MASKS),
            "R_1": ev["R_1"],
            "R_2": ev["R_2"],
            "A_mid": ev["A_mid"],
            "full_FSNR": ev["full_FSNR"],
        }

    # 2. 6-condition ablation on A_strong_all and B_head_relief for both seeds
    cond_order = ["ORIGINAL", "NO-DC", "NO-A", "NO-B", "NO-TASK-BITS", "NO-ADD"]
    ablation_results: dict[str, Any] = {}
    l_pair_by_seed: dict[str, float] = {}
    g_task_by_seed: dict[str, float] = {}

    for seed in (5319, 5320):
        k_fork = f"seed_{seed}_step1000"
        p_f = {m for m in PAIR_MASKS if state_orig_suff[k_fork][m]}
        seed_block: dict[str, Any] = {"step1000_pairs_count": len(p_f), "branches": {}}

        for br in ("A_strong_all", "B_head_relief"):
            k_br = f"seed_{seed}_{br}"
            dc = state_decomp[k_br]
            orig_suff_all = state_orig_suff[k_br]
            p_c = {m for m in PAIR_MASKS if orig_suff_all[m]}
            lost_pairs = p_f - p_c

            cond_metrics: dict[str, Any] = {}
            for cond in cond_order:
                z_mod = build_ablation_logits(dc, cond)
                ev = eval_z_metrics(z_mod, y1, t_x)
                suff_mod = ev.pop("suff_bool")
                p_prime = {m for m in PAIR_MASKS if suff_mod[m]}
                rec_rate = float(len(lost_pairs & p_prime) / len(lost_pairs)) if lost_pairs else None
                beneficial_lost = int(np.sum(orig_suff_all & (~suff_mod)))
                cond_metrics[cond] = {
                    **ev,
                    "lost_pair_recovery_rate": rec_rate,
                    "beneficial_residual_lost_masks": beneficial_lost,
                }

            dr2_noadd = cond_metrics["NO-ADD"]["R_2"] - cond_metrics["ORIGINAL"]["R_2"]
            dr2_task = cond_metrics["NO-TASK-BITS"]["R_2"] - cond_metrics["ORIGINAL"]["R_2"]
            g_task = float(dr2_task / dr2_noadd) if dr2_noadd > 1e-12 else 0.0
            l_pair = float(state_spectra[k_br]["k2_pairs_total"]["frac_task_bits"])

            seed_block["branches"][br] = {
                "lost_pairs_count": len(lost_pairs),
                "L_pair": l_pair,
                "delta_R2_NO_ADD": float(dr2_noadd),
                "delta_R2_NO_TASK_BITS": float(dr2_task),
                "G_task": g_task,
                "conditions": cond_metrics,
            }

            if br == "A_strong_all":
                l_pair_by_seed[str(seed)] = l_pair
                g_task_by_seed[str(seed)] = g_task
                # Cross-check against Sprint 18 RESIDUAL-PRISM NO-ADD
                s18_ref = s18_cpu["strong_decay_analyses"][f"seed_{seed}"]["main4"]["NO-ADD"]
                rk_diff = max(abs(a - b) for a, b in zip(cond_metrics["NO-ADD"]["R_k"], s18_ref["R_k"]))
                max_s18_noadd_diff = max(max_s18_noadd_diff, rk_diff)

        ablation_results[f"seed_{seed}"] = seed_block

    # 3. Prediction scoring (R18-P01..P03)
    p01_pass = bool(
        max_recon_err <= 1e-10
        and max_add_parseval_err <= 1e-10
        and max_fwht_parseval_err <= 1e-10
        and max_s18_noadd_diff <= 1e-12
    )
    p02_pass = bool(all(val >= 0.50 for val in l_pair_by_seed.values()))
    p03_hits = [s for s, val in g_task_by_seed.items() if val >= 0.50]
    p03_pass = bool(len(p03_hits) >= 1)

    out_dir = REPO_ROOT / "results" / "sprint19" / "probe_d"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "sprint19_d_additive_leakage_compiler.json"
    png_path = out_dir / "additive_leakage_fingerprint.png"

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 18",
        "sprint": "Sprint 19",
        "probe": "Probe D (ADDITIVE-LEAKAGE-COMPILER)",
        "timestamp_utc": utc_now_iso(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "calibration": {
            "states_checked": len(states),
            "max_recon_err": max_recon_err,
            "max_add_parseval_rel_err": max_add_parseval_err,
            "max_fwht_parseval_rel_err": max_fwht_parseval_err,
            "max_s18_noadd_rk_diff": max_s18_noadd_diff,
        },
        "state_spectra": state_spectra,
        "ablation_analyses": ablation_results,
        "predictions": {
            "R18-P01": {
                "category": "calibration",
                "status": "PASS" if p01_pass else "FALSIFIED",
                "pass": p01_pass,
            },
            "R18-P02": {
                "category": "exploration",
                "status": "CONFIRMED" if p02_pass else "FALSIFIED",
                "pass": p02_pass,
                "L_pair_by_seed": l_pair_by_seed,
            },
            "R18-P03": {
                "category": "exploration",
                "status": "CONFIRMED" if p03_pass else "FALSIFIED",
                "pass": p03_pass,
                "G_task_by_seed": g_task_by_seed,
                "matching_seeds": p03_hits,
            },
        },
    }
    save_json(payload, json_path)

    # 4. Visualization: 2x2 fingerprint atlas
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=160)

    # Panel A (0,0): Stacked bar of k=2 additive energy composition across 10 states
    ax = axes[0, 0]
    state_labels = [
        "5319\ns1000", "5319\nA", "5319\nB", "5319\nC", "5319\nD",
        "5320\ns1000", "5320\nA", "5320\nB", "5320\nC", "5320\nD",
    ]
    state_order = [
        "seed_5319_step1000", "seed_5319_A_strong_all", "seed_5319_B_head_relief",
        "seed_5319_C_backbone_relief", "seed_5319_D_weak_all",
        "seed_5320_step1000", "seed_5320_A_strong_all", "seed_5320_B_head_relief",
        "seed_5320_C_backbone_relief", "seed_5320_D_weak_all",
    ]
    x = np.arange(len(state_order))
    f_dc = np.array([state_spectra[k]["k2_pairs_total"]["frac_DC"] for k in state_order])
    f_task = np.array([state_spectra[k]["k2_pairs_total"]["frac_task_bits"] for k in state_order])
    f_nt = np.array([state_spectra[k]["k2_pairs_total"]["frac_nontask_deg1"] for k in state_order])
    f_d2 = np.array([state_spectra[k]["k2_pairs_total"]["frac_deg2plus"] for k in state_order])
    ax.bar(x, f_task, label="Task deg-1 (a0,a1,b0)", color="#d62728")
    ax.bar(x, f_dc, bottom=f_task, label="DC (c_S)", color="#1f77b4")
    ax.bar(x, f_nt, bottom=f_task + f_dc, label="Non-task deg-1", color="#ff7f0e")
    ax.bar(x, f_d2, bottom=f_task + f_dc + f_nt, label="Deg >= 2", color="#7f7f7f")
    ax.axhline(0.50, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(state_labels, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Fraction of k=2 Additive Energy")
    ax.set_title("A. k=2 Additive Energy Composition (10 States)")
    ax.legend(fontsize=7.5, loc="upper right", ncol=2)

    # Panel B (0,1): Per-bit breakdown for A_strong_all (k=2 total)
    ax = axes[0, 1]
    bit_keys = ["DC", "a0", "a1", "a2", "a3", "a_d>=2", "b0", "b1", "b2", "b3", "b_d>=2"]
    xb = np.arange(len(bit_keys))
    w = 0.36
    for idx_s, (seed, col) in enumerate([(5319, "#d62728"), (5320, "#9467bd")]):
        sp = state_spectra[f"seed_{seed}_A_strong_all"]["k2_pairs_total"]
        pb = sp["per_bit_deg1"]
        denom = max(sp["E_add"], 1e-12)
        vals = [
            sp["E_DC"] / denom,
            pb["a0"] / denom, pb["a1"] / denom, pb["a2"] / denom, pb["a3"] / denom, pb["a_deg2plus"] / denom,
            pb["b0"] / denom, pb["b1"] / denom, pb["b2"] / denom, pb["b3"] / denom, pb["b_deg2plus"] / denom,
        ]
        ax.bar(xb + (idx_s - 0.5) * w, vals, width=w, label=f"seed {seed} (L_pair={sp['frac_task_bits']:.3f})", color=col)
    ax.set_xticks(xb)
    ax.set_xticklabels(bit_keys, fontsize=8, rotation=20)
    ax.set_ylabel("Fraction of k=2 E_add")
    ax.set_title("B. A_strong_all k=2 Walsh Mode Breakdown")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Panel C (1,0): 6-condition ablation R_2 on A_strong_all
    ax = axes[1, 0]
    xc = np.arange(len(cond_order))
    for idx_s, (seed, col) in enumerate([(5319, "#d62728"), (5320, "#9467bd")]):
        br = ablation_results[f"seed_{seed}"]["branches"]["A_strong_all"]
        vals = [br["conditions"][c]["R_2"] for c in cond_order]
        ax.bar(xc + (idx_s - 0.5) * w, vals, width=w, label=f"seed {seed} (G_task={br['G_task']:.3f})", color=col)
    ax.set_xticks(xc)
    ax.set_xticklabels(cond_order, fontsize=8, rotation=15)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Pair Sufficiency Rate R_2")
    ax.set_title("C. A_strong_all 6-Condition Additive Ablation")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Panel D (1,1): 6-condition ablation R_2 on B_head_relief
    ax = axes[1, 1]
    for idx_s, (seed, col) in enumerate([(5319, "#ff7f0e"), (5320, "#2ca02c")]):
        br = ablation_results[f"seed_{seed}"]["branches"]["B_head_relief"]
        vals = [br["conditions"][c]["R_2"] for c in cond_order]
        ax.bar(xc + (idx_s - 0.5) * w, vals, width=w, label=f"seed {seed} (L={br['L_pair']:.3f}, G={br['G_task']:.3f})", color=col)
    ax.set_xticks(xc)
    ax.set_xticklabels(cond_order, fontsize=8, rotation=15)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Pair Sufficiency Rate R_2")
    ax.set_title("D. B_head_relief 6-Condition Additive Ablation")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Project SPECTRA Sprint 19 — ADDITIVE-LEAKAGE-COMPILER Fingerprint", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved JSON: {json_path}")
    print(f"Saved PNG:  {png_path}")
    print(f"R18-P01 (calibration): {payload['predictions']['R18-P01']['status']} "
          f"(recon={max_recon_err:.2e}, add_P={max_add_parseval_err:.2e}, fwht_P={max_fwht_parseval_err:.2e}, s18_diff={max_s18_noadd_diff:.2e})")
    print(f"R18-P02 (L_pair>=0.50 both): {payload['predictions']['R18-P02']['status']} ({l_pair_by_seed})")
    print(f"R18-P03 (G_task>=0.50 >=1):  {payload['predictions']['R18-P03']['status']} ({g_task_by_seed})")
    for seed in (5319, 5320):
        br = ablation_results[f"seed_{seed}"]["branches"]["A_strong_all"]
        r2_str = ", ".join(f"{c}={br['conditions'][c]['R_2']:.4f}" for c in cond_order)
        top3 = state_spectra[f"seed_{seed}_A_strong_all"]["k2_pairs_total"]["top5_modes"][:3]
        top3_str = ", ".join(f"{m['mode']}({m['fraction_of_E_add']:.3f})" for m in top3)
        print(f"  seed {seed} A_strong_all: {r2_str} | top3={top3_str}")


if __name__ == "__main__":
    main()
