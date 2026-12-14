"""Project SPECTRA — Sprint 21 CPU Experiment 1 (`READOUT-RECOVERY-COMPILER`):
Frozen-Representation Linear Readout Recoverability on Archived Sprint 20 Features (`5321, 5322` x `A, C, D`).

1) Loads `results/sprint20_colab/probe_d/{pre_head_features.npz, raw_logits.npz, final_model_states.pt}`
   in float64 without post-hoc feature standardization, fixing bit-0 Head and refitting bit-1 Head only.
2) Verifies R20-P01 (original Head logit reconstruction max err <= 1e-5 across all 6 states and exact R2 match).
3) Runs strict closed-form Ridge readout refit (ridge_lambda=1e-3, train192 ONLY, full weight 0.5 + masked pairs 0.5):
   - LOO Refit (28 heads, each excluding held-out pair S) -> scores R20-P02 on 5321 A_strong_all.
   - Single Fixed Head (fit on 14 even-indexed pairs by ascending pair mask ID + full) evaluated on
     held-out 14 odd-indexed pairs (test64 & all256) and full-head test64 -> scores R20-P03 on 5321 A_strong_all.
4) Records lost-pair recovery, newly lost/formed pairs, FSNR_full, median FSNR(|S|=2), b_S <= 0 count,
   normalized margin g13, and additive/mix-residual energies, rendering
   `frozen_representation_readout_recoverability_atlas.png`.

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
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.spectra_audit import save_json, utc_now_iso

POPCOUNT_8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)
PAIR_MASKS = [m for m in range(256) if POPCOUNT_8[m] == 2]  # ascending mask ID order
FEAT_MASKS = [255] + PAIR_MASKS  # 29 masks: index 0 = full, 1..28 = 28 pairs
EVEN_PAIR_POS = list(range(0, 28, 2))  # 14 even-indexed pairs (0, 2, ..., 26)
ODD_PAIR_POS = list(range(1, 28, 2))   # 14 odd-indexed pairs  (1, 3, ..., 27)
RIDGE_LAMBDA = 1e-3
SUFFICIENT_THRESH = 0.95


def build_task_x_split() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact same Task_X labels and stratified 192/64 split as Sprint 17-20."""
    y0 = np.zeros(256, dtype=np.int64)
    y1 = np.zeros(256, dtype=np.int64)
    t_x = np.zeros(256, dtype=np.float64)
    strata: dict[tuple[int, int, int], list[int]] = {}

    for idx in range(256):
        a = idx // 16
        b = idx % 16
        a0 = a & 1
        a1 = (a >> 1) & 1
        b0 = b & 1
        y0[idx] = a0
        y1[idx] = a1 ^ b0
        t_x[idx] = -(1.0 if a1 == 0 else -1.0) * (1.0 if b0 == 0 else -1.0)
        strata.setdefault((a0, a1, b0), []).append(idx)

    rng = np.random.default_rng(202608)
    train_idx: list[int] = []
    test_idx: list[int] = []
    for key in sorted(strata.keys()):
        bucket = np.array(strata[key], dtype=np.int64)
        rng.shuffle(bucket)
        train_idx.extend(bucket[:24].tolist())
        test_idx.extend(bucket[24:].tolist())

    return y0, y1, t_x, np.array(sorted(train_idx), dtype=np.int64), np.array(sorted(test_idx), dtype=np.int64)


def fit_weighted_ridge_head(
    h_full_tr: np.ndarray,
    h_pairs_tr: list[np.ndarray],
    t_tr: np.ndarray,
    ridge_lambda: float = RIDGE_LAMBDA,
) -> tuple[np.ndarray, float]:
    """Closed-form weighted Ridge on train192 ONLY:
    0.5 * MSE(full) + 0.5 * mean_m MSE(pair_m) + ridge_lambda * ||w||_2^2.
    """
    n_tr, d = h_full_tr.shape
    ones = np.ones((n_tr, 1), dtype=np.float64)
    x_full = np.hstack([h_full_tr, ones])  # (n_tr, d+1)

    gram = (0.5 / n_tr) * (x_full.T @ x_full)
    rhs = (0.5 / n_tr) * (x_full.T @ t_tr)

    n_m = len(h_pairs_tr)
    if n_m > 0:
        w_m = 0.5 / (n_tr * n_m)
        for hm in h_pairs_tr:
            xm = np.hstack([hm, ones])
            gram += w_m * (xm.T @ xm)
            rhs += w_m * (xm.T @ t_tr)

    reg = np.diag([ridge_lambda] * d + [0.0])
    theta = np.linalg.solve(gram + reg, rhs)
    return theta[:d], float(theta[d])


def decompose_single_vector(z1_256: np.ndarray, t_x: np.ndarray) -> dict[str, float]:
    zg = z1_256.reshape(16, 16)
    c = float(zg.mean())
    g = zg.mean(axis=1) - c
    h = zg.mean(axis=0) - c
    add = (c + g[:, None] + h[None, :]).reshape(256)
    m = z1_256 - add
    b_s = float(np.dot(m, t_x) / float(np.dot(t_x, t_x)))
    r = m - b_s * t_x
    e_add = float(np.sum(add ** 2))
    e_mix = float(np.sum(r ** 2))
    res_var = (e_add + e_mix) / 256.0
    fsnr = float((b_s ** 2) / res_var) if res_var > 1e-18 else (1e18 if b_s != 0.0 else 0.0)
    margins = np.sort(z1_256 * t_x)
    g13 = float(margins[12] / b_s) if b_s > 1e-10 else float("nan")
    return {
        "b_S": b_s,
        "E_add": e_add,
        "E_mix_res": e_mix,
        "FSNR": fsnr,
        "margin_13th": float(margins[12]),
        "g13": g13,
    }


def summarize_28pairs(
    z1_full: np.ndarray,
    z1_pairs: np.ndarray,
    z0_full: np.ndarray,
    y0: np.ndarray,
    y1: np.ndarray,
    t_x: np.ndarray,
    test_idx: np.ndarray,
    step1000_pairs: set[int],
    orig_pairs: set[int] | None,
) -> dict[str, Any]:
    p0_full_te = (z0_full[test_idx] > 0.0).astype(np.int64)
    p1_full_te = (z1_full[test_idx] > 0.0).astype(np.int64)
    full_te_both = float(np.mean((p0_full_te == y0[test_idx]) & (p1_full_te == y1[test_idx])))

    full_dc = decompose_single_vector(z1_full, t_x)

    p1_all = (z1_pairs > 0.0).astype(np.int64)
    v1_all = np.mean(p1_all == y1[None, :], axis=1)
    v1_te = np.mean(p1_all[:, test_idx] == y1[None, test_idx], axis=1)
    suff_all = v1_all >= SUFFICIENT_THRESH
    suff_te = v1_te >= SUFFICIENT_THRESH

    cur_pairs = {PAIR_MASKS[i] for i in range(28) if suff_all[i]}
    odd_suff_te = int(sum(1 for i in ODD_PAIR_POS if suff_te[i]))
    odd_suff_all = int(sum(1 for i in ODD_PAIR_POS if suff_all[i]))

    pair_dcs = [decompose_single_vector(z1_pairs[i], t_x) for i in range(28)]
    b_nonpos_cnt = int(sum(1 for d in pair_dcs if d["b_S"] <= 0.0))
    pos_fsnrs = [d["FSNR"] for d in pair_dcs if d["b_S"] > 0.0]
    pos_g13s = [d["g13"] for d in pair_dcs if d["b_S"] > 1e-10 and not math.isnan(d["g13"])]
    all_g13_plot = [d["g13"] if (d["b_S"] > 1e-10 and not math.isnan(d["g13"])) else -1.0 for d in pair_dcs]

    lost_from_fork = step1000_pairs - orig_pairs if orig_pairs is not None else set()
    rec_rate = float(len(lost_from_fork & cur_pairs) / len(lost_from_fork)) if lost_from_fork else None
    newly_lost = len(orig_pairs - cur_pairs) if orig_pairs is not None else 0
    newly_formed = len(cur_pairs - orig_pairs) if orig_pairs is not None else 0

    return {
        "full_test64_both_acc": full_te_both,
        "R_2_all256": float(len(cur_pairs) / 28.0),
        "suff_pairs_all256": len(cur_pairs),
        "R_2_test64": float(np.mean(suff_te)),
        "suff_pairs_test64": int(np.sum(suff_te)),
        "odd14_suff_test64": odd_suff_te,
        "odd14_suff_all256": odd_suff_all,
        "lost_pair_recovery_rate": rec_rate,
        "newly_lost_vs_orig": newly_lost,
        "newly_formed_vs_orig": newly_formed,
        "FSNR_full": full_dc["FSNR"],
        "E_add_full": full_dc["E_add"],
        "E_mix_res_full": full_dc["E_mix_res"],
        "b_S_nonpos_pairs": b_nonpos_cnt,
        "median_FSNR_pairs_pos_b": float(np.median(pos_fsnrs)) if pos_fsnrs else 0.0,
        "median_g13_pairs_pos_b": float(np.median(pos_g13s)) if pos_g13s else 0.0,
        "mean_E_add_pairs": float(np.mean([d["E_add"] for d in pair_dcs])),
        "mean_E_mix_res_pairs": float(np.mean([d["E_mix_res"] for d in pair_dcs])),
        "per_pair_g13": all_g13_plot,
        "per_pair_v1_all256": [float(v) for v in v1_all],
        "suff_pair_masks": sorted(cur_pairs),
    }


def main() -> None:
    y0, y1, t_x, train_idx, test_idx = build_task_x_split()
    t_tr = t_x[train_idx]

    in_dir = REPO_ROOT / "results/sprint20_colab/probe_d"
    feats_npz = np.load(in_dir / "pre_head_features.npz")
    logits_npz = np.load(in_dir / "raw_logits.npz")
    final_states = torch.load(in_dir / "final_model_states.pt", map_location="cpu", weights_only=False)

    # Fork step-1000 sufficient pair sets for 5321, 5322
    step1000_pairs: dict[int, set[int]] = {}
    for seed in (5321, 5322):
        z1_f = logits_npz[f"seed_{seed}_step1000"][:, :, 1].astype(np.float64)
        v1_f = np.mean(((z1_f > 0.0).astype(np.int64)) == y1[None, :], axis=1)
        step1000_pairs[seed] = {m for m in PAIR_MASKS if v1_f[m] >= SUFFICIENT_THRESH}

    state_keys = [
        f"seed_{seed}_{br}"
        for seed in (5321, 5322)
        for br in ("A_strong_all", "C_backbone_relief", "D_weak_all")
    ]

    max_logit_recon_err = 0.0
    max_r2_diff = 0.0
    state_reports: dict[str, Any] = {}

    for key in state_keys:
        seed = 5321 if "5321" in key else 5322
        h_29 = feats_npz[key].astype(np.float64)  # (29, 256, 64)
        z_ref_29 = logits_npz[key][FEAT_MASKS].astype(np.float64)  # (29, 256, 2)
        sd = final_states[key]
        w_orig = sd["head.weight"].detach().cpu().numpy().astype(np.float64)  # (2, 64)
        b_orig = sd["head.bias"].detach().cpu().numpy().astype(np.float64)    # (2,)

        # 1. Calibration: exact logit reconstruction & R2 match
        z_recon_29 = np.einsum("mnd,cd->mnc", h_29, w_orig) + b_orig[None, None, :]
        recon_err = float(np.max(np.abs(z_recon_29 - z_ref_29)))
        max_logit_recon_err = max(max_logit_recon_err, recon_err)

        z0_full = z_recon_29[0, :, 0]
        z1_full_orig = z_recon_29[0, :, 1]
        z1_pairs_orig = z_recon_29[1:, :, 1]

        ref_v1_pairs = np.mean(((z_ref_29[1:, :, 1] > 0.0).astype(np.int64)) == y1[None, :], axis=1)
        ref_r2 = float(np.mean(ref_v1_pairs >= SUFFICIENT_THRESH))

        orig_sum = summarize_28pairs(
            z1_full_orig, z1_pairs_orig, z0_full, y0, y1, t_x, test_idx, step1000_pairs[seed], orig_pairs=None
        )
        r2_diff = abs(orig_sum["R_2_all256"] - ref_r2)
        max_r2_diff = max(max_r2_diff, r2_diff)
        orig_pair_set = set(orig_sum["suff_pair_masks"])

        # 2. LOO readout refit (28 heads, train192 ONLY, full weight 0.5 + other 27 pairs weight 0.5)
        h_full_all = h_29[0]  # (256, 64)
        h_full_tr = h_full_all[train_idx]  # (192, 64)
        h_pairs_all = h_29[1:]  # (28, 256, 64)
        h_pairs_tr = [h_pairs_all[i, train_idx] for i in range(28)]

        z1_pairs_loo = np.zeros((28, 256), dtype=np.float64)
        w_loo_list: list[np.ndarray] = []
        b_loo_list: list[float] = []
        for i in range(28):
            other_tr = [h_pairs_tr[j] for j in range(28) if j != i]
            w_i, b_i = fit_weighted_ridge_head(h_full_tr, other_tr, t_tr, ridge_lambda=RIDGE_LAMBDA)
            z1_pairs_loo[i] = h_pairs_all[i] @ w_i + b_i
            w_loo_list.append(w_i)
            b_loo_list.append(b_i)
        # Use mean LOO head for full-head diagnostic summary
        w_loo_mean = np.mean(w_loo_list, axis=0)
        b_loo_mean = float(np.mean(b_loo_list))
        z1_full_loo = h_full_all @ w_loo_mean + b_loo_mean

        loo_sum = summarize_28pairs(
            z1_full_loo, z1_pairs_loo, z0_full, y0, y1, t_x, test_idx, step1000_pairs[seed], orig_pairs=orig_pair_set
        )

        # 3. Single fixed Head fit on 14 even-indexed pairs + full (train192 ONLY)
        even_tr = [h_pairs_tr[j] for j in EVEN_PAIR_POS]
        w_even, b_even = fit_weighted_ridge_head(h_full_tr, even_tr, t_tr, ridge_lambda=RIDGE_LAMBDA)
        z1_full_even = h_full_all @ w_even + b_even
        z1_pairs_even = np.einsum("mnd,d->mn", h_pairs_all, w_even) + b_even

        even_sum = summarize_28pairs(
            z1_full_even, z1_pairs_even, z0_full, y0, y1, t_x, test_idx, step1000_pairs[seed], orig_pairs=orig_pair_set
        )

        lost_10_masks = sorted(step1000_pairs[seed] - orig_pair_set)
        state_reports[key] = {
            "seed": seed,
            "logit_recon_err": recon_err,
            "r2_diff_vs_raw": r2_diff,
            "step1000_suff_pairs_count": len(step1000_pairs[seed]),
            "lost_pairs_from_step1000": lost_10_masks,
            "lost_pairs_count": len(lost_10_masks),
            "ORIGINAL": orig_sum,
            "LOO_REFIT": loo_sum,
            "SINGLE_EVEN_HEAD": even_sum,
            "odd14_test64_gain_single_head": even_sum["odd14_suff_test64"] - orig_sum["odd14_suff_test64"],
        }

    # Prediction scoring: R20-P01, R20-P02, R20-P03
    p01_pass = bool(max_logit_recon_err <= 1e-5 and max_r2_diff <= 1e-12)
    s5321_a = state_reports["seed_5321_A_strong_all"]
    p02_r2 = s5321_a["LOO_REFIT"]["R_2_all256"]
    p02_cnt = s5321_a["LOO_REFIT"]["suff_pairs_all256"]
    p02_pass = bool(p02_cnt >= 21 and p02_r2 >= 0.75 - 1e-12)

    p03_gain = s5321_a["odd14_test64_gain_single_head"]
    p03_full_te = s5321_a["SINGLE_EVEN_HEAD"]["full_test64_both_acc"]
    p03_pass = bool(p03_gain >= 3 and p03_full_te >= 0.95)

    out_dir = REPO_ROOT / "results/sprint21/probe_d"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "sprint21_d_readout_recovery_compiler.json"
    png_path = out_dir / "frozen_representation_readout_recoverability_atlas.png"

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 20",
        "sprint": "Sprint 21",
        "probe": "Probe D (READOUT-RECOVERY-COMPILER)",
        "timestamp_utc": utc_now_iso(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "config": {
            "ridge_lambda": RIDGE_LAMBDA,
            "train_size": len(train_idx),
            "test_size": len(test_idx),
            "even_pair_indices": EVEN_PAIR_POS,
            "odd_pair_indices": ODD_PAIR_POS,
        },
        "calibration": {
            "states_checked": len(state_keys),
            "max_logit_recon_err": max_logit_recon_err,
            "max_r2_diff_vs_raw": max_r2_diff,
        },
        "states": state_reports,
        "predictions": {
            "R20-P01": {"category": "calibration", "status": "PASS" if p01_pass else "FALSIFIED", "pass": p01_pass},
            "R20-P02": {
                "category": "exploration",
                "status": "CONFIRMED" if p02_pass else "FALSIFIED",
                "pass": p02_pass,
                "seed_5321_A_orig_R2": s5321_a["ORIGINAL"]["R_2_all256"],
                "seed_5321_A_loo_R2": p02_r2,
                "seed_5321_A_loo_suff_pairs": p02_cnt,
            },
            "R20-P03": {
                "category": "exploration",
                "status": "CONFIRMED" if p03_pass else "FALSIFIED",
                "pass": p03_pass,
                "seed_5321_A_orig_odd14_test64": s5321_a["ORIGINAL"]["odd14_suff_test64"],
                "seed_5321_A_single_odd14_test64": s5321_a["SINGLE_EVEN_HEAD"]["odd14_suff_test64"],
                "odd14_test64_gain": p03_gain,
                "single_head_full_test64_both_acc": p03_full_te,
            },
        },
    }
    save_json(payload, json_path)

    # Visualization: 2x3 grid of 28-pair normalized margin g13 (Orig vs LOO vs Single Fixed Head)
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8), dpi=160)
    x = np.arange(28)
    for idx_k, key in enumerate(state_keys):
        ax = axes[idx_k // 3, idx_k % 3]
        rep = state_reports[key]
        seed = rep["seed"]
        fork_set = step1000_pairs[seed]
        lost_set = set(rep["lost_pairs_from_step1000"])

        # Highlight lost pairs in light red, fork-sufficient pairs in light gray
        for i, m in enumerate(PAIR_MASKS):
            if m in lost_set:
                ax.axvspan(i - 0.42, i + 0.42, color="#ffcccc", alpha=0.55, zorder=0)
            elif m in fork_set:
                ax.axvspan(i - 0.42, i + 0.42, color="#eeeeee", alpha=0.45, zorder=0)

        ax.plot(x, rep["ORIGINAL"]["per_pair_g13"], marker="o", markersize=3.2, linewidth=1.3, color="#d62728",
                label=f"Orig (R2={rep['ORIGINAL']['R_2_all256']:.2f})")
        ax.plot(x, rep["LOO_REFIT"]["per_pair_g13"], marker="s", markersize=3.2, linewidth=1.4, color="#1f77b4",
                label=f"LOO (R2={rep['LOO_REFIT']['R_2_all256']:.2f})")
        ax.plot(x, rep["SINGLE_EVEN_HEAD"]["per_pair_g13"], marker="^", markersize=3.2, linewidth=1.2, linestyle="--", color="#2ca02c",
                label=f"Even14 (odd={rep['SINGLE_EVEN_HEAD']['odd14_suff_test64']}/14)")
        ax.axhline(0.0, color="black", linestyle=":", linewidth=0.9)
        ax.set_title(f"{key} (lost={rep['lost_pairs_count']})", fontsize=9.5)
        ax.set_xlabel("Pair Index (0..27, ascending mask ID)", fontsize=8)
        ax.set_ylabel("Normalized Margin g13", fontsize=8)
        ax.legend(fontsize=7.2, loc="lower right")
        ax.grid(alpha=0.25)

    fig.suptitle("Project SPECTRA Sprint 21 — Frozen-Representation Readout Recoverability (All 6 States)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved JSON: {json_path}")
    print(f"Saved PNG:  {png_path}")
    print(f"R20-P01 (calibration): {payload['predictions']['R20-P01']['status']} (max_recon={max_logit_recon_err:.2e}, r2_diff={max_r2_diff:.2e})")
    print(f"R20-P02 (5321 A LOO R2>=21/28): {payload['predictions']['R20-P02']['status']} (orig={s5321_a['ORIGINAL']['suff_pairs_all256']}/28 -> LOO={p02_cnt}/28 [{p02_r2:.4f}])")
    print(f"R20-P03 (5321 A Single Head odd14 te64 gain>=3): {payload['predictions']['R20-P03']['status']} (orig={s5321_a['ORIGINAL']['odd14_suff_test64']}/14 -> single={s5321_a['SINGLE_EVEN_HEAD']['odd14_suff_test64']}/14 [+{p03_gain}], full_te={p03_full_te:.4f})")
    for key in state_keys:
        rep = state_reports[key]
        o, l, e = rep["ORIGINAL"], rep["LOO_REFIT"], rep["SINGLE_EVEN_HEAD"]
        print(
            f"  {key:28s}: ORIG={o['suff_pairs_all256']:2d}/28 (FSNR={o['FSNR_full']:6.1f}, g13={o['median_g13_pairs_pos_b']:+.3f}) | "
            f"LOO={l['suff_pairs_all256']:2d}/28 (rec={l['lost_pair_recovery_rate']}, FSNR={l['FSNR_full']:6.1f}, g13={l['median_g13_pairs_pos_b']:+.3f}) | "
            f"EVEN14 odd_te={o['odd14_suff_test64']:2d}->{e['odd14_suff_test64']:2d}/14 (full_te={e['full_test64_both_acc']:.4f})"
        )


if __name__ == "__main__":
    main()
