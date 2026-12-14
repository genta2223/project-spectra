"""Project SPECTRA — Sprint 20 CPU Experiment 1 (`RESIDUAL-SUBSPACE-COMPILER`):
Leave-One-Pair-Out (LOO) Shared Low-Dimensional Additive Residual Subspace Analysis
on Deduplicated Archived `Task_X` Logits.

1) Loads Sprint 17, 18, and 19 `raw_logits.npz` and deduplicates strictly by SHA-256 content hash.
   Primary targets are fixed to Sprint 18 `seed_5319_A_strong_all` and `seed_5320_A_strong_all`
   (float64); all other unique archived states are logged as auxiliary diagnostics.
2) Builds the orthonormal 31-dimensional additive Walsh basis W_add (31 x 256) and 28x31 pair
   additive residual matrix C_2, verifying R19-P01 (basis orthonormality, reconstruction, LOO
   projector symmetry/idempotence <= 1e-10, exact NO-ADD match with archived Sprint 18/19 JSON).
3) Computes full-28 SVD (M_1, D_1..D_3, r_eff) and strict Leave-One-Pair-Out (LOO) rank-1/2/3
   orthogonal projections P_{-S, r}, scoring R19-P02 (D_2^LOO >= 0.80 on BOTH primary states).
4) Evaluates 6 removal conditions (ORIGINAL, TOP1-WALSH, LOO-RANK1, LOO-RANK2, LOO-RANK3, NO-ADD)
   preserving b_S and r_S, scoring R19-P03 (G_2 >= 0.60 on >= 1 primary state), and renders
   `coalition_residual_subspace_frontier.png`.

Strictly obeys `AST assert == 0`.
"""

from __future__ import annotations

import hashlib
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
PAIR_MASKS = [m for m in range(256) if POPCOUNT_8[m] == 2]
SUFFICIENT_THRESH = 0.95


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


def build_orthonormal_additive_walsh_basis() -> tuple[np.ndarray, list[str]]:
    """Orthonormal 31 x 256 basis W_add spanning {c + g(a) + h(b)} on R^256."""
    w = np.zeros((31, 256), dtype=np.float64)
    names: list[str] = ["DC"]
    w[0, :] = 1.0 / 16.0

    # Token-A modes u = 1..15
    for u in range(1, 16):
        names.append(f"A_{u:04b}")
        for idx in range(256):
            a = idx // 16
            w[u, idx] = (1.0 if (bin(u & a).count("1") % 2 == 0) else -1.0) / 16.0

    # Token-B modes v = 1..15
    for v in range(1, 16):
        names.append(f"B_{v:04b}")
        for idx in range(256):
            b = idx % 16
            w[15 + v, idx] = (1.0 if (bin(v & b).count("1") % 2 == 0) else -1.0) / 16.0

    return w, names


def direct_additive_component(z1: np.ndarray) -> np.ndarray:
    """Direct (256, 256) additive component c_S + g_S(a) + h_S(b)."""
    zg = z1.reshape(256, 16, 16)
    c = zg.mean(axis=(1, 2), keepdims=True)
    g = zg.mean(axis=2, keepdims=True) - c
    h = zg.mean(axis=1, keepdims=True) - c
    return (c + g + h).reshape(256, 256)


def analyze_state_subspace(
    z1: np.ndarray,
    w_add: np.ndarray,
    mode_names: list[str],
    y1: np.ndarray,
    t_x: np.ndarray,
    step1000_pairs: set[int] | None,
) -> dict[str, Any]:
    """Compute 31D additive Walsh matrix C_2, full SVD, LOO projections, and 6-condition ablations."""
    a_direct = direct_additive_component(z1)
    m_mat = z1 - a_direct
    b_amp = (m_mat @ t_x) / float(np.dot(t_x, t_x))

    # 31D coordinates for all 256 masks and calibration errors
    coords_all = z1 @ w_add.T  # (256, 31)
    a_recon = coords_all @ w_add  # (256, 256)
    recon_err = float(np.max(np.abs(a_recon - a_direct)))
    e_direct = np.sum(a_direct ** 2, axis=1)
    e_coords = np.sum(coords_all ** 2, axis=1)
    energy_rel_err = float(np.max(np.abs(e_direct - e_coords) / np.maximum(e_direct, 1.0)))

    # 28 x 31 pair matrix C_2
    pair_idx = np.array(PAIR_MASKS, dtype=np.int64)
    c2 = coords_all[pair_idx]  # (28, 31)
    m_pairs = m_mat[pair_idx]  # (28, 256)
    b_pairs = b_amp[pair_idx]  # (28,)

    # Full-28 SVD diagnostics
    _, svals, _ = np.linalg.svd(c2, full_matrices=False)
    e_tot = float(np.sum(svals ** 2))
    if e_tot > 1e-18:
        p = (svals ** 2) / e_tot
        p_pos = p[p > 1e-18]
        r_eff = float(math.exp(-float(np.sum(p_pos * np.log(p_pos)))))
        d_full = {f"D_{r}": float(np.sum(svals[:r] ** 2) / e_tot) for r in (1, 2, 3)}
        mode_energies = np.sum(c2 ** 2, axis=0)
        top_m_idx = int(np.argmax(mode_energies))
        m1_share = float(mode_energies[top_m_idx] / e_tot)
        top_mode_name = mode_names[top_m_idx]
    else:
        r_eff = 0.0
        d_full = {"D_1": 0.0, "D_2": 0.0, "D_3": 0.0}
        m1_share = 0.0
        top_mode_name = "NONE"

    # Strict Leave-One-Pair-Out (LOO) projections for r in {1, 2, 3} + TOP1-WALSH
    max_sym_err = 0.0
    max_idem_err = 0.0
    c_mod: dict[str, np.ndarray] = {
        "ORIGINAL": c2.copy(),
        "TOP1-WALSH": np.zeros_like(c2),
        "LOO-RANK1": np.zeros_like(c2),
        "LOO-RANK2": np.zeros_like(c2),
        "LOO-RANK3": np.zeros_like(c2),
        "NO-ADD": np.zeros_like(c2),
    }

    for i in range(28):
        c_minus = np.delete(c2, i, axis=0)  # (27, 31)
        ci = c2[i]  # (31,)

        # TOP1-WALSH on the other 27 pairs
        j_star = int(np.argmax(np.sum(c_minus ** 2, axis=0)))
        ci_top1 = ci.copy()
        ci_top1[j_star] = 0.0
        c_mod["TOP1-WALSH"][i] = ci_top1

        # LOO SVD on the other 27 pairs
        _, _, vt = np.linalg.svd(c_minus, full_matrices=False)
        for r in (1, 2, 3):
            u_r = vt[:r].T  # (31, r)
            p_r = u_r @ u_r.T  # (31, 31)
            max_sym_err = max(max_sym_err, float(np.max(np.abs(p_r - p_r.T))))
            max_idem_err = max(max_idem_err, float(np.max(np.abs(p_r @ p_r - p_r))))
            c_mod[f"LOO-RANK{r}"][i] = ci - (p_r @ ci)

    d_loo = {}
    for cond, key in [("TOP1-WALSH", "D_top1_LOO"), ("LOO-RANK1", "D_1_LOO"), ("LOO-RANK2", "D_2_LOO"), ("LOO-RANK3", "D_3_LOO")]:
        rem_e = float(np.sum(c_mod[cond] ** 2))
        d_loo[key] = float(1.0 - rem_e / e_tot) if e_tot > 1e-18 else 0.0

    # Evaluate 6 removal conditions on the 28 pairs (b_S and r_S strictly preserved)
    orig_z = m_pairs + c2 @ w_add
    orig_v1 = np.mean(((orig_z > 0.0).astype(np.int64)) == y1[None, :], axis=1)
    orig_suff = orig_v1 >= SUFFICIENT_THRESH
    orig_pair_set = {PAIR_MASKS[i] for i in range(28) if orig_suff[i]}
    lost_pairs = (step1000_pairs - orig_pair_set) if step1000_pairs is not None else set()

    cond_results: dict[str, Any] = {}
    for cond in ("ORIGINAL", "TOP1-WALSH", "LOO-RANK1", "LOO-RANK2", "LOO-RANK3", "NO-ADD"):
        z_p = m_pairs + c_mod[cond] @ w_add
        v1_p = np.mean(((z_p > 0.0).astype(np.int64)) == y1[None, :], axis=1)
        suff_p = v1_p >= SUFFICIENT_THRESH
        p_set = {PAIR_MASKS[i] for i in range(28) if suff_p[i]}
        r2_val = float(len(p_set) / 28.0)
        newly_failed = len(orig_pair_set - p_set)
        rec_rate = float(len(lost_pairs & p_set) / len(lost_pairs)) if lost_pairs else None

        # Normalized margin gamma_tilde = t_X * z_S / b_S (lower-tail across valid b_S > 1e-10)
        valid_b = b_pairs > 1e-10
        if np.any(valid_b):
            gt = (z_p[valid_b] * t_x[None, :]) / b_pairs[valid_b, None]
            gt_sorted = np.sort(gt, axis=1)
            med_min = float(np.median(gt_sorted[:, 0]))
            med_13th = float(np.median(gt_sorted[:, 12]))
        else:
            med_min = 0.0
            med_13th = 0.0

        cond_results[cond] = {
            "R_2": r2_val,
            "suff_pairs_count": len(p_set),
            "lost_pair_recovery_rate": rec_rate,
            "newly_failed_pairs": newly_failed,
            "norm_margin_min_median": med_min,
            "norm_margin_13th_median": med_13th,
        }

    dr2_noadd = cond_results["NO-ADD"]["R_2"] - cond_results["ORIGINAL"]["R_2"]
    g_ratios: dict[str, float] = {}
    for cond, gkey in [("TOP1-WALSH", "G_top1"), ("LOO-RANK1", "G_1"), ("LOO-RANK2", "G_2"), ("LOO-RANK3", "G_3")]:
        dr2_c = cond_results[cond]["R_2"] - cond_results["ORIGINAL"]["R_2"]
        g_ratios[gkey] = float(dr2_c / dr2_noadd) if dr2_noadd > 1e-12 else 0.0

    return {
        "calibration": {
            "recon_err": recon_err,
            "energy_rel_err": energy_rel_err,
            "max_loo_sym_err": max_sym_err,
            "max_loo_idem_err": max_idem_err,
        },
        "pair_total_E_add": e_tot,
        "M_1": m1_share,
        "top_single_mode": top_mode_name,
        "r_eff": r_eff,
        **d_full,
        **d_loo,
        "lost_pairs_count": len(lost_pairs),
        "delta_R2_NO_ADD": float(dr2_noadd),
        "G_ratios": g_ratios,
        "conditions": cond_results,
    }


def main() -> None:
    y1, t_x = build_task_x_labels()
    w_add, mode_names = build_orthonormal_additive_walsh_basis()
    basis_ortho_err = float(np.max(np.abs(w_add @ w_add.T - np.eye(31))))

    # 1. Load & deduplicate all archived Task_X states across Sprints 17, 18, 19
    sources = [
        ("sprint17", REPO_ROOT / "results/sprint17_colab/probe_d/raw_logits.npz"),
        ("sprint18", REPO_ROOT / "results/sprint18_colab/probe_d/raw_logits.npz"),
        ("sprint19", REPO_ROOT / "results/sprint19_colab/probe_d/raw_logits.npz"),
    ]
    hash_to_canonical: dict[str, str] = {}
    duplicate_groups: dict[str, list[str]] = {}
    unique_arrays: dict[str, np.ndarray] = {}
    total_loaded = 0

    for tag, path in sources:
        npz = np.load(path)
        for key in npz.files:
            total_loaded += 1
            arr = npz[key]
            h = hashlib.sha256(arr.tobytes()).hexdigest()
            label = f"{tag}:{key}"
            if h not in hash_to_canonical:
                hash_to_canonical[h] = label
                duplicate_groups[label] = [label]
                unique_arrays[label] = arr[:, :, 1].astype(np.float64)
            else:
                canon = hash_to_canonical[h]
                duplicate_groups[canon].append(label)

    # Also ensure Sprint 18 primary targets are directly addressable
    npz18 = np.load(REPO_ROOT / "results/sprint18_colab/probe_d/raw_logits.npz")
    npz17 = np.load(REPO_ROOT / "results/sprint17_colab/probe_d/raw_logits.npz")
    s19_cpu = json.loads((REPO_ROOT / "results/sprint19/probe_d/sprint19_d_additive_leakage_compiler.json").read_text(encoding="utf-8"))

    step1000_pair_sets: dict[int, set[int]] = {}
    for seed in (5319, 5320):
        z1_f = npz17[f"seed_{seed}_step1000"][:, :, 1].astype(np.float64)
        v1_f = np.mean(((z1_f > 0.0).astype(np.int64)) == y1[None, :], axis=1)
        step1000_pair_sets[seed] = {m for m in PAIR_MASKS if v1_f[m] >= SUFFICIENT_THRESH}

    # 2. Analyze primary 2 states (Sprint 18 5319/5320 A_strong_all) + all unique states
    primary_analyses: dict[str, Any] = {}
    max_recon_err = 0.0
    max_energy_err = 0.0
    max_sym_err = 0.0
    max_idem_err = 0.0
    max_noadd_r2_diff = 0.0

    for seed in (5319, 5320):
        z1 = npz18[f"seed_{seed}_A_strong_all"][:, :, 1].astype(np.float64)
        res = analyze_state_subspace(z1, w_add, mode_names, y1, t_x, step1000_pair_sets[seed])
        primary_analyses[f"seed_{seed}_A_strong_all"] = res

        cal = res["calibration"]
        max_recon_err = max(max_recon_err, cal["recon_err"])
        max_energy_err = max(max_energy_err, cal["energy_rel_err"])
        max_sym_err = max(max_sym_err, cal["max_loo_sym_err"])
        max_idem_err = max(max_idem_err, cal["max_loo_idem_err"])

        ref_r2 = s19_cpu["ablation_analyses"][f"seed_{seed}"]["branches"]["A_strong_all"]["conditions"]["NO-ADD"]["R_2"]
        max_noadd_r2_diff = max(max_noadd_r2_diff, abs(res["conditions"]["NO-ADD"]["R_2"] - ref_r2))

    aux_analyses: dict[str, Any] = {}
    for label, z1 in unique_arrays.items():
        seed_num = 5319 if "5319" in label else (5320 if "5320" in label else None)
        ref_ps = step1000_pair_sets.get(seed_num) if seed_num is not None else None
        res = analyze_state_subspace(z1, w_add, mode_names, y1, t_x, ref_ps)
        cal = res["calibration"]
        max_recon_err = max(max_recon_err, cal["recon_err"])
        max_energy_err = max(max_energy_err, cal["energy_rel_err"])
        max_sym_err = max(max_sym_err, cal["max_loo_sym_err"])
        max_idem_err = max(max_idem_err, cal["max_loo_idem_err"])
        aux_analyses[label] = {
            "duplicates": duplicate_groups[label],
            "M_1": res["M_1"],
            "top_single_mode": res["top_single_mode"],
            "r_eff": res["r_eff"],
            "D_1": res["D_1"],
            "D_2": res["D_2"],
            "D_3": res["D_3"],
            "D_1_LOO": res["D_1_LOO"],
            "D_2_LOO": res["D_2_LOO"],
            "D_3_LOO": res["D_3_LOO"],
            "G_2": res["G_ratios"]["G_2"],
            "R2_ORIG": res["conditions"]["ORIGINAL"]["R_2"],
            "R2_LOO2": res["conditions"]["LOO-RANK2"]["R_2"],
            "R2_NOADD": res["conditions"]["NO-ADD"]["R_2"],
        }

    # 3. Prediction scoring (R19-P01..P03)
    p01_pass = bool(
        basis_ortho_err <= 1e-10
        and max_recon_err <= 1e-10
        and max_energy_err <= 1e-10
        and max_sym_err <= 1e-10
        and max_idem_err <= 1e-10
        and max_noadd_r2_diff <= 1e-12
    )
    d2_loo_by_seed = {
        "5319": primary_analyses["seed_5319_A_strong_all"]["D_2_LOO"],
        "5320": primary_analyses["seed_5320_A_strong_all"]["D_2_LOO"],
    }
    g2_by_seed = {
        "5319": primary_analyses["seed_5319_A_strong_all"]["G_ratios"]["G_2"],
        "5320": primary_analyses["seed_5320_A_strong_all"]["G_ratios"]["G_2"],
    }
    p02_pass = bool(all(v >= 0.80 for v in d2_loo_by_seed.values()))
    p03_hits = [s for s, v in g2_by_seed.items() if v >= 0.60]
    p03_pass = bool(len(p03_hits) >= 1)

    out_dir = REPO_ROOT / "results/sprint20/probe_d"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "sprint20_d_residual_subspace_compiler.json"
    png_path = out_dir / "coalition_residual_subspace_frontier.png"

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 19",
        "sprint": "Sprint 20",
        "probe": "Probe D (RESIDUAL-SUBSPACE-COMPILER)",
        "timestamp_utc": utc_now_iso(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "deduplication": {
            "total_arrays_loaded": total_loaded,
            "unique_states": len(unique_arrays),
            "duplicate_groups": {k: v for k, v in duplicate_groups.items() if len(v) > 1},
        },
        "calibration": {
            "basis_ortho_err": basis_ortho_err,
            "max_recon_err": max_recon_err,
            "max_energy_rel_err": max_energy_err,
            "max_loo_sym_err": max_sym_err,
            "max_loo_idem_err": max_idem_err,
            "max_noadd_r2_diff_vs_archived": max_noadd_r2_diff,
        },
        "primary_analyses": primary_analyses,
        "auxiliary_unique_states": aux_analyses,
        "predictions": {
            "R19-P01": {"category": "calibration", "status": "PASS" if p01_pass else "FALSIFIED", "pass": p01_pass},
            "R19-P02": {
                "category": "exploration",
                "status": "CONFIRMED" if p02_pass else "FALSIFIED",
                "pass": p02_pass,
                "D_2_LOO_by_seed": d2_loo_by_seed,
            },
            "R19-P03": {
                "category": "exploration",
                "status": "CONFIRMED" if p03_pass else "FALSIFIED",
                "pass": p03_pass,
                "G_2_by_seed": g2_by_seed,
                "matching_seeds": p03_hits,
            },
        },
    }
    save_json(payload, json_path)

    # 4. Visualization: coalition_residual_subspace_frontier.png (1x3 frontier)
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), dpi=160)
    cond_labels = ["r=0\n(ORIG)", "TOP1\nWALSH", "r=1\n(LOO)", "r=2\n(LOO)", "r=3\n(LOO)", "r=31\n(NO-ADD)"]
    cond_keys = ["ORIGINAL", "TOP1-WALSH", "LOO-RANK1", "LOO-RANK2", "LOO-RANK3", "NO-ADD"]
    x = np.arange(len(cond_labels))
    colors = {"5319": "#d62728", "5320": "#1f77b4"}

    # Panel A: LOO explained energy D_r^LOO
    ax = axes[0]
    for s in ("5319", "5320"):
        pa = primary_analyses[f"seed_{s}_A_strong_all"]
        vals = [0.0, pa["D_top1_LOO"], pa["D_1_LOO"], pa["D_2_LOO"], pa["D_3_LOO"], 1.0]
        ax.plot(x, vals, marker="o", linewidth=2.0, color=colors[s], label=f"seed {s} (r_eff={pa['r_eff']:.2f})")
    ax.axhline(0.80, color="gray", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(cond_labels, fontsize=8)
    ax.set_ylim(-0.05, 1.08)
    ax.set_ylabel("LOO Explained Additive Energy D^LOO")
    ax.set_title("A. LOO Subspace Energy Frontier")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel B: Pair sufficiency R_2
    ax = axes[1]
    for s in ("5319", "5320"):
        pa = primary_analyses[f"seed_{s}_A_strong_all"]
        vals = [pa["conditions"][k]["R_2"] for k in cond_keys]
        ax.plot(x, vals, marker="s", linewidth=2.0, color=colors[s], label=f"seed {s} (G_2={pa['G_ratios']['G_2']:.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels(cond_labels, fontsize=8)
    ax.set_ylim(-0.05, 1.08)
    ax.set_ylabel("Pair Sufficiency Rate R_2")
    ax.set_title("B. Pair Sufficiency Recovery Frontier")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel C: Lost-pair recovery rate & G_r
    ax = axes[2]
    for s in ("5319", "5320"):
        pa = primary_analyses[f"seed_{s}_A_strong_all"]
        vals = [pa["conditions"][k]["lost_pair_recovery_rate"] or 0.0 for k in cond_keys]
        ax.plot(x, vals, marker="^", linewidth=2.0, color=colors[s], label=f"seed {s} (lost={pa['lost_pairs_count']})")
    ax.axhline(0.60, color="gray", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(cond_labels, fontsize=8)
    ax.set_ylim(-0.05, 1.08)
    ax.set_ylabel("Lost-Pair Recovery Rate")
    ax.set_title("C. Lost-Pair Recovery Frontier")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.suptitle("Project SPECTRA Sprint 20 — RESIDUAL-SUBSPACE-COMPILER (LOO Shared Residual Subspace)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved JSON: {json_path}")
    print(f"Saved PNG:  {png_path}")
    print(f"Deduplication: {total_loaded} loaded -> {len(unique_arrays)} unique states")
    print(
        f"R19-P01 (calibration): {payload['predictions']['R19-P01']['status']} "
        f"(ortho={basis_ortho_err:.2e}, recon={max_recon_err:.2e}, sym={max_sym_err:.2e}, idem={max_idem_err:.2e}, diff={max_noadd_r2_diff:.2e})"
    )
    print(f"R19-P02 (D2_LOO>=0.80 both): {payload['predictions']['R19-P02']['status']} ({d2_loo_by_seed})")
    print(f"R19-P03 (G2>=0.60 >=1):      {payload['predictions']['R19-P03']['status']} ({g2_by_seed})")
    for seed in (5319, 5320):
        pa = primary_analyses[f"seed_{seed}_A_strong_all"]
        r2_s = ", ".join(f"{k}={pa['conditions'][k]['R_2']:.4f}" for k in cond_keys)
        print(
            f"  seed {seed}: M1={pa['M_1']:.4f} ({pa['top_single_mode']}), r_eff={pa['r_eff']:.3f}, "
            f"D1/D2/D3={pa['D_1']:.4f}/{pa['D_2']:.4f}/{pa['D_3']:.4f}, "
            f"LOO D1/D2/D3={pa['D_1_LOO']:.4f}/{pa['D_2_LOO']:.4f}/{pa['D_3_LOO']:.4f}"
        )
        print(f"    R2: {r2_s}")


if __name__ == "__main__":
    main()
