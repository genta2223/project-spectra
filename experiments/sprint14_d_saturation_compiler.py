"""Project SPECTRA — Sprint 14 CPU Experiment 1 (`SATURATION-COMPILER`):
1-Parameter Multiplicative Saturation Composition Law on Archived `raw_logits.npz`.

1) Calibration test (R13-P01): On a synthetic positive multiplicative saturation model,
   fits eta from 37 masks (|S| <= 2) and verifies recovery of all 256 mask amplitudes within 1e-10.
2) Archived 4-model analysis (`results/sprint13_colab/probe_d/raw_logits.npz`, seeds 5313..5316):
   - Sign convention: T_mix = -Y_mix = -A*(B_0 - B_1)/2, positive amplitude b(S) = <Pi_mix z_S, T_mix> / ||T_mix||^2.
   - Fits constrained least squares eta_hat in [0, 1/max(b_i)) from 37 masks (|S| <= 2) ONLY:
       b_sat(S) = (1 - prod_{i in S} (1 - eta_hat * b_i)) / eta_hat
   - Compares on 219 held-out masks (|S| >= 3): (1) simple additive, (2) 2nd-order Mobius amplitude,
     (3) multiplicative saturation relative error epsilon_b.
   - Records off-target residual energy fraction D_direction and SVD rank-1 energy share of M (256x256).

Strictly obeys `AST assert == 0`.
"""

from __future__ import annotations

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

SEEDS = [5313, 5314, 5315, 5316]
POPCOUNT_8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)


def build_t_mix() -> np.ndarray:
    """Target cross-token mixing template T_mix = -A*(B_0 - B_1)/2 on 256 inputs (a=idx//16, b=idx%16)."""
    t_mix = np.zeros(256, dtype=np.float64)
    for idx in range(256):
        a = idx // 16
        b = idx % 16
        a0 = 2.0 * (a & 1) - 1.0
        b0 = 2.0 * (b & 1) - 1.0
        b1 = 2.0 * ((b >> 1) & 1) - 1.0
        t_mix[idx] = -0.5 * a0 * (b0 - b1)
    return t_mix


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


def predict_saturation_all256(b_single: np.ndarray, eta: float) -> np.ndarray:
    """Compute b_sat(S) = (1 - prod_{i in S} (1 - eta * b_i)) / eta for all 256 masks."""
    out = np.zeros(256, dtype=np.float64)
    for s in range(256):
        if abs(eta) < 1e-14:
            out[s] = sum(b_single[i] for i in range(8) if (s >> i) & 1)
        else:
            prod = 1.0
            for i in range(8):
                if (s >> i) & 1:
                    prod *= (1.0 - eta * b_single[i])
            out[s] = (1.0 - prod) / eta
    return out


def fit_eta_from_37(b_all: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Fit constrained eta_hat from 37 masks (|S|<=2) and return (eta_hat, b_add, b_mob2, b_sat)."""
    b0 = float(b_all[0])
    b_single = np.array([float(b_all[1 << i]) for i in range(8)], dtype=np.float64)

    num = 0.0
    den = 0.0
    pair_excess = np.zeros((8, 8), dtype=np.float64)
    for i in range(8):
        for j in range(i + 1, 8):
            bij = float(b_all[(1 << i) | (1 << j)])
            diff = b_single[i] + b_single[j] - bij
            prod = b_single[i] * b_single[j]
            num += diff * prod
            den += prod * prod
            pair_excess[i, j] = bij - b_single[i] - b_single[j] + b0

    eta_raw = (num / den) if den > 1e-18 else 0.0
    max_bi = float(np.max(b_single))
    upper = (1.0 / max_bi - 1e-12) if max_bi > 0.0 else 1e6
    eta_hat = float(np.clip(eta_raw, 0.0, max(0.0, upper)))

    b_add = np.zeros(256, dtype=np.float64)
    b_mob2 = np.zeros(256, dtype=np.float64)
    for s in range(256):
        heads = [i for i in range(8) if (s >> i) & 1]
        add_val = sum(b_single[i] for i in heads)
        b_add[s] = add_val
        m2_val = b0 + sum(b_single[i] - b0 for i in heads)
        for idx_a in range(len(heads)):
            for idx_b in range(idx_a + 1, len(heads)):
                m2_val += pair_excess[heads[idx_a], heads[idx_b]]
        b_mob2[s] = m2_val

    b_sat = predict_saturation_all256(b_single, eta_hat)
    return eta_hat, b_add, b_mob2, b_sat


def run_calibration_test() -> dict[str, Any]:
    b_true_single = np.array([1.2, 1.5, 0.8, 1.1, 2.0, 1.7, 0.9, 1.4], dtype=np.float64)
    eta_true = 0.28  # < 1 / 2.0 = 0.5
    b_true = predict_saturation_all256(b_true_single, eta_true)
    eta_hat, _, _, b_sat = fit_eta_from_37(b_true)
    rel_err = float(np.linalg.norm(b_sat - b_true) / np.linalg.norm(b_true))
    return {
        "eta_true": eta_true,
        "eta_hat": eta_hat,
        "all256_rel_err": rel_err,
        "pass": bool(rel_err <= 1e-10),
    }


def main() -> None:
    cal = run_calibration_test()
    npz_path = REPO_ROOT / "results" / "sprint13_colab" / "probe_d" / "raw_logits.npz"
    data = np.load(npz_path)
    t_mix = build_t_mix()
    t_mix_sq = float(np.dot(t_mix, t_mix))
    m_ge3 = POPCOUNT_8 >= 3

    model_rows: list[dict[str, Any]] = []
    plot_cache: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]] = []

    for seed in SEEDS:
        cube = data[f"seed_{seed}"].astype(np.float64)
        z1 = cube[:, :, 1]  # (256 masks, 256 inputs)
        m_mat = project_cross_token_mix(z1)  # (256, 256)

        b_all = (m_mat @ t_mix) / t_mix_sq  # (256,)
        b0_abs = abs(float(b_all[0]))

        eta_hat, b_add, b_mob2, b_sat = fit_eta_from_37(b_all)
        b_single = [float(b_all[1 << i]) for i in range(8)]
        neg_single_count = sum(1 for x in b_single if x < 0.0)

        norm_ge3 = float(np.linalg.norm(b_all[m_ge3]))
        eps_add = float(np.linalg.norm(b_add[m_ge3] - b_all[m_ge3]) / norm_ge3)
        eps_mob2 = float(np.linalg.norm(b_mob2[m_ge3] - b_all[m_ge3]) / norm_ge3)
        eps_sat = float(np.linalg.norm(b_sat[m_ge3] - b_all[m_ge3]) / norm_ge3)
        sat_red_vs_add = float(1.0 - eps_sat / eps_add) if eps_add > 1e-12 else 0.0

        # Residual off-target mixing energy D_direction on 219 held-out masks (|S| >= 3)
        e_mat = m_mat - np.outer(b_all, t_mix)
        d_direction = float(np.sum(e_mat[m_ge3] ** 2) / np.sum(m_mat[m_ge3] ** 2))

        # SVD rank-1 energy share of full 256x256 mixing matrix M
        svals = np.linalg.svd(m_mat, compute_uv=False)
        svd_rank1_share = float((svals[0] ** 2) / np.sum(svals ** 2))

        row = {
            "seed": seed,
            "b_empty_abs": b0_abs,
            "b_full": float(b_all[255]),
            "b_single": b_single,
            "neg_single_count": neg_single_count,
            "eta_hat": eta_hat,
            "eps_b_add_ge3": eps_add,
            "eps_b_mob2_ge3": eps_mob2,
            "eps_b_sat_ge3": eps_sat,
            "sat_rel_reduction_vs_add": sat_red_vs_add,
            "D_direction_ge3": d_direction,
            "svd_rank1_share": svd_rank1_share,
        }
        model_rows.append(row)
        plot_cache.append((seed, b_add, b_all, b_sat, row))

    # Score R13-P01..P03
    p01_pass = cal["pass"]
    r5314 = next(r for r in model_rows if r["seed"] == 5314)
    r5316 = next(r for r in model_rows if r["seed"] == 5316)
    p02_pass = bool(r5314["sat_rel_reduction_vs_add"] >= 0.50 and r5316["sat_rel_reduction_vs_add"] >= 0.50)

    d_dir_hits = [r["seed"] for r in model_rows if r["D_direction_ge3"] <= 0.15]
    p03_pass = bool(len(d_dir_hits) >= 3)

    out_dir = REPO_ROOT / "results" / "sprint14" / "probe_d"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "sprint14_d_saturation_compiler.json"
    png_path = out_dir / "functional_saturation_frontier.png"

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 13",
        "sprint": "Sprint 14",
        "probe": "Probe D (SATURATION-COMPILER)",
        "timestamp_utc": utc_now_iso(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "calibration": cal,
        "models": model_rows,
        "predictions": {
            "R13-P01": {"category": "calibration", "pass": p01_pass, "all256_rel_err": cal["all256_rel_err"]},
            "R13-P02": {
                "category": "exploration",
                "pass": p02_pass,
                "seed_5314_reduction": r5314["sat_rel_reduction_vs_add"],
                "seed_5316_reduction": r5316["sat_rel_reduction_vs_add"],
            },
            "R13-P03": {
                "category": "exploration",
                "pass": p03_pass,
                "matching_seeds": d_dir_hits,
            },
        },
    }
    save_json(payload, json_path)

    # Plot functional_saturation_frontier.png (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.8), dpi=150)
    for ax, (seed, w_add, b_meas, b_sat, row) in zip(axes.flat, plot_cache):
        ax.scatter(w_add[m_ge3], b_meas[m_ge3], s=14, alpha=0.65, color="#1f77b4", label="Measured b(S) (|S|>=3)")
        ax.scatter(w_add[m_ge3], b_sat[m_ge3], s=10, alpha=0.75, color="#ff7f0e", marker="x", label="Saturation pred b_sat(S)")
        w_min, w_max = float(np.min(w_add)), float(np.max(w_add))
        ax.plot([w_min, w_max], [w_min, w_max], color="gray", linestyle="--", linewidth=1.2, label="Additive b = W")
        ax.axhline(row["b_full"], color="crimson", linestyle=":", linewidth=1.2, label=f"Full b_full={row['b_full']:.2f}")
        ax.set_title(
            f"Seed {seed}: eta={row['eta_hat']:.4f}, D_dir={row['D_direction_ge3']:.4f}, SVD_r1={row['svd_rank1_share']:.4f}\n"
            f"eps_add={row['eps_b_add_ge3']:.3f} -> eps_sat={row['eps_b_sat_ge3']:.3f} ({row['sat_rel_reduction_vs_add']*100:+.1f}%)",
            fontsize=8.5,
        )
        ax.set_xlabel("Additive Sum W(S) = sum_{i in S} b_i")
        ax.set_ylabel("Projected Mixing Amplitude b(S)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.0, loc="lower right")

    fig.suptitle("SATURATION-COMPILER: 1-Parameter Multiplicative Saturation Frontier (219 Held-Out Masks)", fontsize=11)
    fig.tight_layout()
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved: {json_path}")
    print(f"Saved: {png_path}")
    for r in model_rows:
        print(
            f"seed {r['seed']}: b0={r['b_empty_abs']:.2e}, eta={r['eta_hat']:.4f}, "
            f"eps_add={r['eps_b_add_ge3']:.4f}, eps_mob2={r['eps_b_mob2_ge3']:.4f}, eps_sat={r['eps_b_sat_ge3']:.4f} "
            f"(red={r['sat_rel_reduction_vs_add']*100:.1f}%), D_dir={r['D_direction_ge3']:.4f}, svd_r1={r['svd_rank1_share']:.4f}"
        )
    print(f"R13-P01={p01_pass} (err={cal['all256_rel_err']:.2e}), R13-P02={p02_pass}, R13-P03={p03_pass} ({d_dir_hits})")


if __name__ == "__main__":
    main()
