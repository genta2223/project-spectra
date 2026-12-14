"""Project SPECTRA — Sprint 15 CPU Experiment 1 (`LAYER-SATURATION-COMPILER`):
3-Parameter Layerwise Saturation/Amplification Composition Law Across All 8 Archived Models.

1) Calibration test (R14-P01):
   - Synthetic layerwise model (b_single=[0.4,0.7,1.0,1.3,0.5,0.8,1.1,1.4], eta_0=0.2, eta_1=0.3, eta_01=-0.15)
     fitted from 37 masks (|S|<=2) recovers all 256 mask amplitudes within rel err 1e-10.
   - Verifies exact reduction to 1-parameter saturation when eta_0 == eta_1 == eta_01 == eta.
2) Cross-model analysis on 8 archived models (Sprint 13 + Sprint 14 `raw_logits.npz`):
   - Computes target amplitudes b(S) under T_mix = -A*(B_0 - B_1)/2.
   - Classifies all 28 pairwise residuals v_ij = b_i + b_j - b_ij into L0-within (6), L1-within (6), cross (16).
   - Fits raw eta_single^raw, eta_0^raw, eta_1^raw, eta_01^raw from 37 masks only; clips within-layer
     eta_l in [0, 1/max_{i in L_l} b_i) while keeping cross-layer eta_01 sign-free.
   - Evaluates additive, 1-param saturation, and 3-param layerwise relative errors epsilon_b on
     219 held-out masks (|S|>=3), plus D_direction, N_eff, C_sign.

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

POPCOUNT_8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)


def build_t_mix() -> np.ndarray:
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


def predict_layerwise_all256(b_single: np.ndarray, eta0: float, eta1: float, eta01: float) -> np.ndarray:
    out = np.zeros(256, dtype=np.float64)
    for s in range(256):
        if abs(eta0) < 1e-14:
            b0_val = sum(b_single[i] for i in range(4) if (s >> i) & 1)
        else:
            p0 = 1.0
            for i in range(4):
                if (s >> i) & 1:
                    p0 *= (1.0 - eta0 * b_single[i])
            b0_val = (1.0 - p0) / eta0

        if abs(eta1) < 1e-14:
            b1_val = sum(b_single[i] for i in range(4, 8) if (s >> i) & 1)
        else:
            p1 = 1.0
            for i in range(4, 8):
                if (s >> i) & 1:
                    p1 *= (1.0 - eta1 * b_single[i])
            b1_val = (1.0 - p1) / eta1

        out[s] = b0_val + b1_val - eta01 * b0_val * b1_val
    return out


def ols_ratio(pairs: list[tuple[int, int]], b_single: np.ndarray, b_all: np.ndarray) -> float:
    num = 0.0
    den = 0.0
    for i, j in pairs:
        bij = float(b_all[(1 << i) | (1 << j)])
        vij = b_single[i] + b_single[j] - bij
        prod = b_single[i] * b_single[j]
        num += vij * prod
        den += prod * prod
    return float(num / den) if den > 1e-18 else 0.0


def fit_single_and_layerwise_from_37(b_all: np.ndarray) -> dict[str, Any]:
    b_single = np.array([float(b_all[1 << i]) for i in range(8)], dtype=np.float64)
    l0_pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    l1_pairs = [(i, j) for i in range(4, 8) for j in range(i + 1, 8)]
    cross_pairs = [(i, j) for i in range(4) for j in range(4, 8)]
    all_pairs = l0_pairs + l1_pairs + cross_pairs

    eta_single_raw = ols_ratio(all_pairs, b_single, b_all)
    eta0_raw = ols_ratio(l0_pairs, b_single, b_all)
    eta1_raw = ols_ratio(l1_pairs, b_single, b_all)
    eta01_raw = ols_ratio(cross_pairs, b_single, b_all)

    def clip_nonneg(val: float, vec: np.ndarray) -> float:
        mx = float(np.max(vec))
        upper = (1.0 / mx - 1e-12) if mx > 0.0 else 1e6
        return float(np.clip(val, 0.0, max(0.0, upper)))

    eta_single = clip_nonneg(eta_single_raw, b_single)
    eta0 = clip_nonneg(eta0_raw, b_single[:4])
    eta1 = clip_nonneg(eta1_raw, b_single[4:])
    eta01 = float(eta01_raw)  # sign-free cross-layer parameter

    b_add = predict_layerwise_all256(b_single, 0.0, 0.0, 0.0)
    b_single_pred = predict_layerwise_all256(b_single, eta_single, eta_single, eta_single)
    b_layer_pred = predict_layerwise_all256(b_single, eta0, eta1, eta01)

    return {
        "b_single": b_single,
        "eta_single_raw": eta_single_raw,
        "eta_single": eta_single,
        "eta0_raw": eta0_raw,
        "eta1_raw": eta1_raw,
        "eta01_raw": eta01_raw,
        "eta0": eta0,
        "eta1": eta1,
        "eta01": eta01,
        "b_add": b_add,
        "b_single_pred": b_single_pred,
        "b_layer_pred": b_layer_pred,
    }


def run_calibration_test() -> dict[str, Any]:
    b_s = np.array([0.4, 0.7, 1.0, 1.3, 0.5, 0.8, 1.1, 1.4], dtype=np.float64)
    b_true = predict_layerwise_all256(b_s, 0.2, 0.3, -0.15)
    fit = fit_single_and_layerwise_from_37(b_true)
    rel_err = float(np.linalg.norm(fit["b_layer_pred"] - b_true) / np.linalg.norm(b_true))

    # Verify exact reduction to 1-param saturation when eta0 == eta1 == eta01 == 0.25
    b_eq = predict_layerwise_all256(b_s, 0.25, 0.25, 0.25)
    b_direct = np.zeros(256, dtype=np.float64)
    for s in range(256):
        p = 1.0
        for i in range(8):
            if (s >> i) & 1:
                p *= (1.0 - 0.25 * b_s[i])
        b_direct[s] = (1.0 - p) / 0.25
    reduction_err = float(np.max(np.abs(b_eq - b_direct)))

    return {
        "all256_rel_err": rel_err,
        "reduction_to_1param_max_err": reduction_err,
        "eta_hat": [fit["eta0"], fit["eta1"], fit["eta01"]],
        "pass": bool(rel_err <= 1e-10 and reduction_err <= 1e-12),
    }


def main() -> None:
    cal = run_calibration_test()
    t_mix = build_t_mix()
    t_sq = float(np.dot(t_mix, t_mix))
    m_ge3 = POPCOUNT_8 >= 3

    d13 = np.load(REPO_ROOT / "results" / "sprint13_colab" / "probe_d" / "raw_logits.npz")
    d14 = np.load(REPO_ROOT / "results" / "sprint14_colab" / "probe_d" / "raw_logits.npz")

    sources: list[tuple[str, str, np.ndarray]] = [
        ("seed_5313", "sprint13", d13["seed_5313"]),
        ("seed_5314", "sprint13", d13["seed_5314"]),
        ("seed_5315", "sprint13", d13["seed_5315"]),
        ("seed_5316", "sprint13", d13["seed_5316"]),
        ("seed_5317_baseline", "sprint14", d14["seed_5317_baseline"]),
        ("seed_5317_coalition", "sprint14", d14["seed_5317_coalition"]),
        ("seed_5318_baseline", "sprint14", d14["seed_5318_baseline"]),
        ("seed_5318_coalition", "sprint14", d14["seed_5318_coalition"]),
    ]

    rows: list[dict[str, Any]] = []
    for name, src, cube_f32 in sources:
        z1 = cube_f32[:, :, 1].astype(np.float64)
        m_mat = project_cross_token_mix(z1)
        b_all = (m_mat @ t_mix) / t_sq
        fit = fit_single_and_layerwise_from_37(b_all)
        b_s = fit["b_single"]

        neg_cnt = int(np.sum(b_s < 0.0))
        out_of_domain = bool(neg_cnt > 0)

        norm_ge3 = float(np.linalg.norm(b_all[m_ge3]))
        eps_add = float(np.linalg.norm(fit["b_add"][m_ge3] - b_all[m_ge3]) / max(norm_ge3, 1e-12))
        eps_single = float(np.linalg.norm(fit["b_single_pred"][m_ge3] - b_all[m_ge3]) / max(norm_ge3, 1e-12))
        eps_layer = float(np.linalg.norm(fit["b_layer_pred"][m_ge3] - b_all[m_ge3]) / max(norm_ge3, 1e-12))
        red_layer_vs_single = float(1.0 - eps_layer / eps_single) if eps_single > 1e-12 else 0.0

        e_mat = m_mat - np.outer(b_all, t_mix)
        d_dir = float(np.sum(e_mat[m_ge3] ** 2) / max(float(np.sum(m_mat[m_ge3] ** 2)), 1e-15))
        sum_abs = float(np.sum(np.abs(b_s)))
        sum_sq = float(np.sum(b_s ** 2))
        n_eff = float((sum_abs ** 2) / sum_sq) if sum_sq > 1e-18 else 0.0
        c_sign = float(np.sum(b_s) / sum_abs) if sum_abs > 1e-18 else 0.0

        rows.append({
            "model": name,
            "source": src,
            "b_full": float(b_all[255]),
            "b_single": b_s.tolist(),
            "neg_single_count": neg_cnt,
            "out_of_positive_domain": out_of_domain,
            "eta_single_raw": fit["eta_single_raw"],
            "eta_single": fit["eta_single"],
            "eta0_raw": fit["eta0_raw"],
            "eta1_raw": fit["eta1_raw"],
            "eta01_raw": fit["eta01_raw"],
            "eta0": fit["eta0"],
            "eta1": fit["eta1"],
            "eta01": fit["eta01"],
            "eps_b_add_ge3": eps_add,
            "eps_b_single_ge3": eps_single,
            "eps_b_layer_ge3": eps_layer,
            "layer_rel_reduction_vs_single": red_layer_vs_single,
            "D_direction_ge3": d_dir,
            "N_eff": n_eff,
            "C_sign": c_sign,
        })

    # Score R14-P01..P03
    targets = [r for r in rows if r["model"] in ("seed_5313", "seed_5318_coalition")]
    p02_hits = [
        r["model"] for r in targets
        if (
            (r["eta0_raw"] >= 0.01 or r["eta1_raw"] >= 0.01)
            and r["eta01_raw"] <= -0.01
        )
    ]
    p03_hits = [
        r["model"] for r in targets
        if r["layer_rel_reduction_vs_single"] >= 0.30
    ]

    p01_status = "PASS" if cal["pass"] else "FALSIFIED"
    p02_status = "CONFIRMED" if len(p02_hits) >= 1 else "FALSIFIED"
    p03_status = "CONFIRMED" if len(p03_hits) >= 1 else "FALSIFIED"

    out_dir = REPO_ROOT / "results" / "sprint15" / "probe_d"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "sprint15_d_layer_saturation_compiler.json"
    png_path = out_dir / "layerwise_functional_composition_map.png"

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 14",
        "sprint": "Sprint 15",
        "probe": "Probe D (LAYER-SATURATION-COMPILER)",
        "timestamp_utc": utc_now_iso(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "calibration": cal,
        "models": rows,
        "predictions": {
            "R14-P01": {"category": "calibration", "status": p01_status, "pass": cal["pass"], "all256_rel_err": cal["all256_rel_err"]},
            "R14-P02": {"category": "exploration", "status": p02_status, "pass": bool(len(p02_hits) >= 1), "matching_models": p02_hits},
            "R14-P03": {"category": "exploration", "status": p03_status, "pass": bool(len(p03_hits) >= 1), "matching_models": p03_hits},
        },
    }
    save_json(payload, json_path)

    # Plot layerwise_functional_composition_map.png (2 panels: raw coefficients & eps_b comparison)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.2), dpi=150)
    labels = [r["model"].replace("seed_", "s").replace("_baseline", "\nbase").replace("_coalition", "\ncoal") for r in rows]
    x = np.arange(len(rows))
    w = 0.25

    ax1.bar(x - w, [r["eta0_raw"] for r in rows], width=w, label=r"$\eta_0^{\mathrm{raw}}$ (L0 within)", color="#4C78A8")
    ax1.bar(x, [r["eta1_raw"] for r in rows], width=w, label=r"$\eta_1^{\mathrm{raw}}$ (L1 within)", color="#54A24B")
    ax1.bar(x + w, [r["eta01_raw"] for r in rows], width=w, label=r"$\eta_{01}^{\mathrm{raw}}$ (Cross-layer)", color="#E45756")
    ax1.axhline(0.0, color="black", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.5)
    ax1.set_ylabel("Raw Pairwise Coupling Coefficient")
    ax1.set_title("Within-Layer Saturation (+) vs Cross-Layer Amplification (-)")
    ax1.legend(fontsize=8)
    ax1.grid(True, axis="y", alpha=0.3)

    ax2.bar(x - w / 2, [r["eps_b_single_ge3"] for r in rows], width=w * 1.2, label=r"1-Param Sat $\epsilon_b$", color="#F58518")
    ax2.bar(x + w / 2, [r["eps_b_layer_ge3"] for r in rows], width=w * 1.2, label=r"3-Param Layer $\epsilon_b$", color="#72B7B2")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.5)
    ax2.set_ylabel("Held-Out Amplitude Rel Error (219 Masks |S|>=3)")
    ax2.set_title("1-Parameter vs 3-Parameter Layerwise Generalization Error")
    ax2.legend(fontsize=8)
    ax2.grid(True, axis="y", alpha=0.3)

    fig.suptitle("LAYER-SATURATION-COMPILER: Cross-Model Composition Map (8 Archived Models)", fontsize=11)
    fig.tight_layout()
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved: {json_path}")
    print(f"Saved: {png_path}")
    for r in rows:
        print(
            f"{r['model']:20s} eta_raw=({r['eta0_raw']:+.4f}, {r['eta1_raw']:+.4f}, {r['eta01_raw']:+.4f}) "
            f"eps=(add={r['eps_b_add_ge3']:.4f}, 1p={r['eps_b_single_ge3']:.4f}, 3p={r['eps_b_layer_ge3']:.4f}, "
            f"red={r['layer_rel_reduction_vs_single']*100:+.1f}%) D_dir={r['D_direction_ge3']:.4f} C_sign={r['C_sign']:.3f}"
        )
    print(f"R14-P01={p01_status} (err={cal['all256_rel_err']:.2e}), R14-P02={p02_status} ({p02_hits}), R14-P03={p03_status} ({p03_hits})")


if __name__ == "__main__":
    main()
