"""Project SPECTRA — Sprint 09 CPU Experiment 1 (`CIRCUIT-PRISM`):
Double Walsh Spectroscopy (Head Mask x Input State) Calibration & Axis-Swap Guard.

Constructs 4 synthetic circuits on a (256, 256) float64 grid
(axis 0 = 8-bit head masks m in {0,1}^8, axis 1 = 8-bit input states x in {0,1}^8):
  Circuit I   (Single Product):    m_1 * A * B
  Circuit II  (Synergistic Prod):  m_1 * m_2 * A * B
  Circuit III (Redundant Prod):    (m_1 + m_2 - m_1 * m_2) * A * B
  Circuit IV  (Synergistic Lin):   m_1 * m_2 * A
where A = (-1)^{x_0}, B = (-1)^{x_1}.

Verifies:
  - R8-P01: Non-zero (p, q) degrees match theory and P_{>=2}^{head} == [0, 1/3, 1/3, 1/3] within 1e-10.
  - R8-P02: Circuit II & III share identical non-constant head Walsh energy spectra,
            while degree-2 Walsh coefficient and double-ablation interaction J_12 have opposite signs.
  - Guard: Transposing axis 0 and axis 1 breaks Circuit I & IV calibration.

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


def fwht_axis0(arr: np.ndarray) -> np.ndarray:
    """Normalized 8-bit Walsh-Hadamard transform along axis 0 (length 256)."""
    out = arr.astype(np.float64, copy=True)
    h = 1
    while h < 256:
        out = out.reshape(-1, 2, h, *out.shape[1:])
        a = out[:, 0].copy()
        b = out[:, 1].copy()
        out[:, 0] = a + b
        out[:, 1] = a - b
        out = out.reshape(256, *arr.shape[1:])
        h *= 2
    return out / 16.0


def fwht_2d(grid_256x256: np.ndarray) -> np.ndarray:
    """2D normalized Walsh-Hadamard transform: axis 0 = head masks (q), axis 1 = input states (p)."""
    tmp = fwht_axis0(grid_256x256)
    return fwht_axis0(tmp.T).T


def analyze_circuit_grid(grid: np.ndarray, head_i: int = 0, head_j: int = 1) -> dict[str, Any]:
    """Compute double Walsh spectrum E_{p,q} (p=input deg, q=head deg), P_{>=2}^{head}, and signed J_{ij}."""
    w2 = fwht_2d(grid)  # shape (256, 256): row=head mask freq (q), col=input freq (p)
    sq = w2 ** 2

    # E_pq[p, q]: p in 0..8 (input degree), q in 0..8 (head mask degree)
    e_pq = np.zeros((9, 9), dtype=np.float64)
    for q in range(9):
        q_mask = POPCOUNT_8 == q
        for p in range(9):
            p_mask = POPCOUNT_8 == p
            e_pq[p, q] = float(np.sum(sq[np.ix_(q_mask, p_mask)]))

    head_e_by_q = np.sum(e_pq, axis=0)  # length 9
    head_nonconst = float(np.sum(head_e_by_q[1:]))
    p_ge2_head = float(np.sum(head_e_by_q[2:]) / head_nonconst) if head_nonconst > 1e-15 else 0.0

    # Parseval check
    spatial_energy = float(np.sum(grid.astype(np.float64) ** 2))
    spectral_energy = float(np.sum(e_pq))
    parseval_rel_err = abs(spatial_energy - spectral_energy) / max(spatial_energy, 1e-15)

    # Non-zero (p, q) pairs
    nonzero_pq = [
        [int(p), int(q)]
        for p in range(9)
        for q in range(9)
        if e_pq[p, q] > 1e-12
    ]

    # Degree-2 Walsh coefficient for pair (head_i, head_j) summed/projected on active input mode
    pair_mask_idx = (1 << head_i) | (1 << head_j)
    # Use the dominant input frequency index
    col_energy = np.sum(sq, axis=0)
    dom_input_idx = int(np.argmax(col_energy))
    w_pair_coeff = float(w2[pair_mask_idx, dom_input_idx])

    # Signed double-ablation interaction J_ij:
    # z_full = grid[255, :], z_{-i} = grid[255 ^ (1<<i), :], etc.
    full_m = 255
    m_mi = full_m ^ (1 << head_i)
    m_mj = full_m ^ (1 << head_j)
    m_mij = full_m ^ (1 << head_i) ^ (1 << head_j)
    z_full = grid[full_m, :]
    k_ij = grid[m_mij, :] - grid[m_mi, :] - grid[m_mj, :] + z_full
    denom = float(np.dot(z_full, z_full))
    j_ij = float(np.dot(k_ij, z_full) / denom) if denom > 1e-15 else 0.0

    return {
        "E_pq": e_pq.tolist(),
        "head_energy_by_q": head_e_by_q.tolist(),
        "P_ge2_head": p_ge2_head,
        "nonzero_pq": nonzero_pq,
        "w_pair_coeff": w_pair_coeff,
        "J_12": j_ij,
        "parseval_rel_err": parseval_rel_err,
    }


def build_synthetic_circuits() -> dict[str, np.ndarray]:
    """Build 4 calibration circuits on (256 head masks, 256 input states)."""
    m_idx = np.arange(256, dtype=np.int64)[:, None]  # axis 0: head masks
    x_idx = np.arange(256, dtype=np.int64)[None, :]  # axis 1: input states

    m1 = ((m_idx >> 0) & 1).astype(np.float64)
    m2 = ((m_idx >> 1) & 1).astype(np.float64)
    a_sig = np.where(((x_idx >> 0) & 1) == 0, 1.0, -1.0)
    b_sig = np.where(((x_idx >> 1) & 1) == 0, 1.0, -1.0)

    return {
        "Circuit_I_SingleProd": m1 * a_sig * b_sig,
        "Circuit_II_SynergisticProd": (m1 * m2) * a_sig * b_sig,
        "Circuit_III_RedundantProd": (m1 + m2 - m1 * m2) * a_sig * b_sig,
        "Circuit_IV_SynergisticLin": (m1 * m2) * a_sig,
    }


def run_calibration_suite() -> dict[str, Any]:
    circuits = build_synthetic_circuits()
    expected_p_ge2 = {
        "Circuit_I_SingleProd": 0.0,
        "Circuit_II_SynergisticProd": 1.0 / 3.0,
        "Circuit_III_RedundantProd": 1.0 / 3.0,
        "Circuit_IV_SynergisticLin": 1.0 / 3.0,
    }
    expected_nonzero = {
        "Circuit_I_SingleProd": [[2, 0], [2, 1]],
        "Circuit_II_SynergisticProd": [[2, 0], [2, 1], [2, 2]],
        "Circuit_III_RedundantProd": [[2, 0], [2, 1], [2, 2]],
        "Circuit_IV_SynergisticLin": [[1, 0], [1, 1], [1, 2]],
    }

    results: dict[str, Any] = {}
    p_ge2_errs: list[float] = []
    degrees_ok = True
    for name, grid in circuits.items():
        res = analyze_circuit_grid(grid, head_i=0, head_j=1)
        err = abs(res["P_ge2_head"] - expected_p_ge2[name])
        p_ge2_errs.append(err)
        if res["nonzero_pq"] != expected_nonzero[name]:
            degrees_ok = False
        res["expected_P_ge2_head"] = expected_p_ge2[name]
        res["abs_err_P_ge2_head"] = err
        results[name] = res

    r8_p01_pass = bool(degrees_ok and max(p_ge2_errs) <= 1e-10)

    c2 = results["Circuit_II_SynergisticProd"]
    c3 = results["Circuit_III_RedundantProd"]
    nonconst_diff = float(np.max(np.abs(
        np.array(c2["head_energy_by_q"][1:]) - np.array(c3["head_energy_by_q"][1:])
    )))
    w_opp = bool(c2["w_pair_coeff"] * c3["w_pair_coeff"] < 0.0)
    j_opp = bool(c2["J_12"] * c3["J_12"] < 0.0)
    r8_p02_pass = bool(nonconst_diff <= 1e-10 and w_opp and j_opp)

    # Axis-swap guard: transpose axis 0 and axis 1 -> Circuit I & IV must break
    swapped_c1 = analyze_circuit_grid(circuits["Circuit_I_SingleProd"].T, head_i=0, head_j=1)
    swapped_c4 = analyze_circuit_grid(circuits["Circuit_IV_SynergisticLin"].T, head_i=0, head_j=1)
    swap_guard_detected = bool(
        abs(swapped_c1["P_ge2_head"] - expected_p_ge2["Circuit_I_SingleProd"]) > 0.5
        and abs(swapped_c4["P_ge2_head"] - expected_p_ge2["Circuit_IV_SynergisticLin"]) > 0.2
    )

    return {
        "circuits": results,
        "axis_swap_guard": {
            "detected": swap_guard_detected,
            "swapped_Circuit_I_P_ge2": swapped_c1["P_ge2_head"],
            "swapped_Circuit_IV_P_ge2": swapped_c4["P_ge2_head"],
        },
        "predictions": {
            "R8-P01": {
                "category": "calibration",
                "pass": r8_p01_pass,
                "max_abs_err_P_ge2": max(p_ge2_errs),
                "degrees_exact_match": degrees_ok,
            },
            "R8-P02": {
                "category": "calibration",
                "pass": r8_p02_pass,
                "nonconst_spectrum_max_diff": nonconst_diff,
                "c2_w_pair_coeff": c2["w_pair_coeff"],
                "c3_w_pair_coeff": c3["w_pair_coeff"],
                "c2_J_12": c2["J_12"],
                "c3_J_12": c3["J_12"],
            },
        },
    }


def main() -> None:
    cal = run_calibration_suite()
    out_dir = REPO_ROOT / "results" / "sprint09" / "probe_d"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "sprint09_d_circuit_prism.json"
    png_path = out_dir / "function_mechanism_spectrum_map.png"

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 8",
        "sprint": "Sprint 09",
        "probe": "Probe D (CIRCUIT-PRISM)",
        "timestamp_utc": utc_now_iso(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        **cal,
    }
    save_json(payload, json_path)

    # Plot 4-panel (p, q) double spectrum map
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 7.5), dpi=150)
    names = [
        "Circuit_I_SingleProd",
        "Circuit_II_SynergisticProd",
        "Circuit_III_RedundantProd",
        "Circuit_IV_SynergisticLin",
    ]
    titles = [
        "Circuit I: Single Prod (m1 A B)",
        "Circuit II: Synergistic Prod (m1 m2 A B)",
        "Circuit III: Redundant Prod ((m1+m2-m1m2) A B)",
        "Circuit IV: Synergistic Lin (m1 m2 A)",
    ]
    mats = [np.array(cal["circuits"][n]["E_pq"])[:5, :5] for n in names]
    vmax = max(float(np.max(m)) for m in mats)

    for ax, name, title, mat in zip(axes.flat, names, titles, mats):
        c = cal["circuits"][name]
        im = ax.imshow(mat, origin="lower", cmap="viridis", vmin=0.0, vmax=vmax, aspect="auto")
        ax.set_title(f"{title}\nP>=2={c['P_ge2_head']:.4f}, J_12={c['J_12']:+.2f}", fontsize=9)
        ax.set_xlabel("Head Mask Degree q")
        ax.set_ylabel("Input Bit Degree p")
        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        for p in range(5):
            for q in range(5):
                if mat[p, q] > 1e-6:
                    ax.text(q, p, f"{mat[p, q]:.1f}", ha="center", va="center", color="white", fontsize=7)

    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, label="Double Walsh Energy E_{p,q}")
    fig.suptitle("CIRCUIT-PRISM: Function (p) x Mechanism (q) Calibration", fontsize=11)
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {json_path}")
    print(f"Saved: {png_path}")
    print(f"R8-P01: {cal['predictions']['R8-P01']['pass']} (max_err={cal['predictions']['R8-P01']['max_abs_err_P_ge2']:.3e})")
    print(f"R8-P02: {cal['predictions']['R8-P02']['pass']} (c2_J12={cal['predictions']['R8-P02']['c2_J_12']:+.2f}, c3_J12={cal['predictions']['R8-P02']['c3_J_12']:+.2f})")
    print(f"Axis-swap guard detected: {cal['axis_swap_guard']['detected']}")


if __name__ == "__main__":
    main()
