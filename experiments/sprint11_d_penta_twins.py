"""Project SPECTRA — Sprint 11 CPU Experiment 1 (`PENTA-TWINS`):
Exhaustive Classification of 5-Variable Monotone Boolean Spectral Twins.

1) Enumerates all 7,579 non-constant 5-variable monotone Boolean functions (f(0)=0, f(1)=1)
   via Dedekind/antichain construction from the 168 4-variable monotone functions (also verifies
   the 4-variable baseline counts 166 / 28 / 27 / 1), and deduplicates modulo S_5 (120 perms)
   to obtain all 208 non-isomorphic representatives.
2) Computes exact unnormalized integer Walsh-Hadamard 6-degree signature Sigma_5(f) = (E_0..E_5),
   essential variable count, minimal sufficient coalition profile, and uniform reliability R_k (k=0..5).
3) Extracts all non-isomorphic spectral twin pairs, evaluates R10-P01..P03, and computes
   non-uniform failure reliability divergence across all 32 p in {0.1, 0.9}^5 environments
   (both raw and min-over-S_5-relabeling minimax gap).

Strictly obeys `AST assert == 0`.
"""

from __future__ import annotations

import itertools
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
from experiments.sprint10_d_coalition_twins import canonical_tt_4, integer_walsh_signature_4, is_monotone_4

POPCOUNT_5 = [bin(i).count("1") for i in range(32)]
COMB_5 = [math.comb(5, k) for k in range(6)]
ALL_PERMS_5 = list(itertools.permutations(range(5)))

# Precompute bit-position lookup for each of the 120 S_5 permutations
PERM_MAPS_5: list[list[int]] = []
for perm in ALL_PERMS_5:
    mapping = [0] * 32
    for x in range(32):
        px = 0
        for i in range(5):
            if (x >> i) & 1:
                px |= 1 << perm[i]
        mapping[x] = px
    PERM_MAPS_5.append(mapping)


def permute_tt_5(tt: int, mapping: list[int]) -> int:
    out = 0
    for x in range(32):
        if (tt >> x) & 1:
            out |= 1 << mapping[x]
    return out


def canonical_tt_5(tt: int) -> int:
    best = tt
    for mapping in PERM_MAPS_5:
        cand = permute_tt_5(tt, mapping)
        if cand < best:
            best = cand
    return best


def integer_walsh_signature_5(tt: int) -> tuple[int, int, int, int, int, int]:
    """Exact unnormalized integer Hadamard transform on 32 states."""
    vals = [(tt >> x) & 1 for x in range(32)]
    h = 1
    while h < 32:
        for i in range(0, 32, h * 2):
            for j in range(i, i + h):
                a = vals[j]
                b = vals[j + h]
                vals[j] = a + b
                vals[j + h] = a - b
        h *= 2
    energies = [0, 0, 0, 0, 0, 0]
    for s in range(32):
        energies[POPCOUNT_5[s]] += vals[s] * vals[s]
    return (energies[0], energies[1], energies[2], energies[3], energies[4], energies[5])


def analyze_monotone_5(tt: int) -> dict[str, Any]:
    sig = integer_walsh_signature_5(tt)

    essential_vars = 0
    for bit in range(5):
        for x in range(32):
            if ((tt >> x) & 1) != ((tt >> (x ^ (1 << bit))) & 1):
                essential_vars += 1
                break

    min_coalitions: list[list[int]] = []
    for s in range(32):
        if not ((tt >> s) & 1):
            continue
        is_min = True
        for bit in range(5):
            if (s >> bit) & 1:
                if (tt >> (s ^ (1 << bit))) & 1:
                    is_min = False
                    break
        if is_min:
            min_coalitions.append([b + 1 for b in range(5) if (s >> b) & 1])

    min_coalitions.sort(key=lambda c: (len(c), c))
    size_profile = [sum(1 for c in min_coalitions if len(c) == k) for k in range(1, 6)]

    hits_by_k = [0] * 6
    for x in range(32):
        if (tt >> x) & 1:
            hits_by_k[POPCOUNT_5[x]] += 1
    r_k = [hits_by_k[k] / COMB_5[k] for k in range(6)]
    formula = " | ".join("".join(f"m{v}" for v in c) for c in min_coalitions)

    return {
        "tt_int": tt,
        "formula": formula,
        "signature": list(sig),
        "essential_vars": essential_vars,
        "min_coalitions": min_coalitions,
        "num_min_coalitions": len(min_coalitions),
        "size_profile": size_profile,
        "hits_by_k": hits_by_k,
        "R_k": r_k,
    }


def build_nonuniform_weight_matrix() -> np.ndarray:
    """Build (32 environments, 32 states) probability matrix for p in {0.1, 0.9}^5."""
    w = np.zeros((32, 32), dtype=np.float64)
    for env_idx in range(32):
        ps = [0.9 if ((env_idx >> i) & 1) else 0.1 for i in range(5)]
        for x in range(32):
            prob = 1.0
            for i in range(5):
                prob *= ps[i] if ((x >> i) & 1) else (1.0 - ps[i])
            w[env_idx, x] = prob
    return w


def tt5_to_vec(tt: int) -> np.ndarray:
    return np.array([(tt >> x) & 1 for x in range(32)], dtype=np.float64)


def verify_4var_baseline() -> dict[str, int]:
    monotone_4_all: list[int] = []
    monotone_4_nonconst: list[int] = []
    canon_4: set[int] = set()
    for tt in range(65536):
        if is_monotone_4(tt):
            monotone_4_all.append(tt)
            if (tt & 1) == 0 and ((tt >> 15) & 1) == 1:
                monotone_4_nonconst.append(tt)
                canon_4.add(canonical_tt_4(tt))
    sigs_4: dict[tuple[int, ...], int] = {}
    for c in canon_4:
        s = integer_walsh_signature_4(c)
        sigs_4[s] = sigs_4.get(s, 0) + 1
    return {
        "monotone_4_with_const": len(monotone_4_all),
        "monotone_4_nonconst": len(monotone_4_nonconst),
        "reps_4": len(canon_4),
        "unique_sigs_4": len(sigs_4),
        "twin_groups_4": sum(1 for v in sigs_4.values() if v >= 2),
        "monotone_4_list": monotone_4_all,
    }


def main() -> None:
    v4 = verify_4var_baseline()
    m4_list: list[int] = v4.pop("monotone_4_list")

    # 1. Enumerate all 5-var monotone non-constant functions via Dedekind pairing g <= h
    monotone_5_nonconst: list[int] = []
    canon_5_set: set[int] = set()
    full_32 = (1 << 32) - 1
    for g in m4_list:
        for h in m4_list:
            if (g & h) == g:
                tt5 = g | (h << 16)
                if tt5 == 0 or tt5 == full_32:
                    continue
                monotone_5_nonconst.append(tt5)

    # Deduplicate modulo S_5 using visited set for speed
    visited: set[int] = set()
    for tt5 in monotone_5_nonconst:
        if tt5 in visited:
            continue
        orbit = [permute_tt_5(tt5, mp) for mp in PERM_MAPS_5]
        visited.update(orbit)
        canon_5_set.add(min(orbit))

    reps_5 = [analyze_monotone_5(tt) for tt in sorted(canon_5_set)]

    by_sig: dict[tuple[int, ...], list[dict[str, Any]]] = {}
    for item in reps_5:
        by_sig.setdefault(tuple(item["signature"]), []).append(item)

    w_nonunif = build_nonuniform_weight_matrix()

    twin_groups: list[dict[str, Any]] = []
    twin_pairs: list[dict[str, Any]] = []
    for sig, members in sorted(by_sig.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if len(members) < 2:
            continue
        twin_groups.append({
            "signature": list(sig),
            "group_size": len(members),
            "formulas": [m["formula"] for m in members],
        })
        for ma, mb in itertools.combinations(members, 2):
            same_ess = ma["essential_vars"] == mb["essential_vars"]
            diff_profile = ma["size_profile"] != mb["size_profile"]
            diff_rk = any(ma["hits_by_k"][k] != mb["hits_by_k"][k] for k in range(1, 5))
            max_rk_diff = max(abs(ma["R_k"][k] - mb["R_k"][k]) for k in range(1, 5))
            profile_l1 = sum(abs(a - b) for a, b in zip(ma["size_profile"], mb["size_profile"]))

            # Non-uniform failure gap across all 32 p in {0.1, 0.9}^5 environments
            ra = w_nonunif @ tt5_to_vec(ma["tt_int"])
            rb_raw = w_nonunif @ tt5_to_vec(mb["tt_int"])
            raw_nonunif_max_diff = float(np.max(np.abs(ra - rb_raw)))

            minimax_nonunif_diff = raw_nonunif_max_diff
            for mp in PERM_MAPS_5:
                tt_b_perm = permute_tt_5(mb["tt_int"], mp)
                rb_p = w_nonunif @ tt5_to_vec(tt_b_perm)
                d_p = float(np.max(np.abs(ra - rb_p)))
                if d_p < minimax_nonunif_diff:
                    minimax_nonunif_diff = d_p

            twin_pairs.append({
                "signature": list(sig),
                "formula_a": ma["formula"],
                "formula_b": mb["formula"],
                "essential_vars": [ma["essential_vars"], mb["essential_vars"]],
                "num_min_coalitions": [ma["num_min_coalitions"], mb["num_min_coalitions"]],
                "size_profile_a": ma["size_profile"],
                "size_profile_b": mb["size_profile"],
                "profile_l1_diff": profile_l1,
                "R_k_a": ma["R_k"],
                "R_k_b": mb["R_k"],
                "same_ess_diff_profile": bool(same_ess and diff_profile),
                "diff_Rk": bool(diff_rk),
                "max_uniform_Rk_diff": float(max_rk_diff),
                "raw_nonuniform_max_diff": raw_nonunif_max_diff,
                "minimax_nonuniform_diff": minimax_nonunif_diff,
            })

    p01_pass = bool(len(monotone_5_nonconst) == 7579 and len(reps_5) == 208)
    p02_pairs = [p for p in twin_pairs if p["same_ess_diff_profile"]]
    p03_pairs = [p for p in twin_pairs if p["diff_Rk"]]
    p02_pass = bool(len(p02_pairs) >= 1)
    p03_pass = bool(len(p03_pairs) >= 1)

    out_dir = REPO_ROOT / "results" / "sprint11" / "probe_d"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "sprint11_d_penta_twins.json"
    png_path = out_dir / "spectral_twin_reliability_landscape.png"

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 10",
        "sprint": "Sprint 11",
        "probe": "Probe D (PENTA-TWINS)",
        "timestamp_utc": utc_now_iso(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "baseline_4var_verification": v4,
        "counts_5var": {
            "monotone_nonconst_total": len(monotone_5_nonconst),
            "non_isomorphic_representatives": len(reps_5),
            "unique_signatures": len(by_sig),
            "spectral_twin_groups": len(twin_groups),
            "spectral_twin_pairs": len(twin_pairs),
        },
        "twin_groups": twin_groups,
        "twin_pairs": twin_pairs,
        "predictions": {
            "R10-P01": {
                "category": "calibration",
                "pass": p01_pass,
                "monotone_total": len(monotone_5_nonconst),
                "representatives": len(reps_5),
            },
            "R10-P02": {
                "category": "exploration",
                "pass": p02_pass,
                "matching_pairs_count": len(p02_pairs),
            },
            "R10-P03": {
                "category": "exploration",
                "pass": p03_pass,
                "matching_pairs_count": len(p03_pairs),
            },
        },
    }
    save_json(payload, json_path)

    # Plot spectral_twin_reliability_landscape.png
    fig, ax = plt.subplots(figsize=(8.0, 5.2), dpi=150)
    if twin_pairs:
        xs = [p["max_uniform_Rk_diff"] for p in twin_pairs]
        ys = [p["minimax_nonuniform_diff"] for p in twin_pairs]
        sizes = [35 + 25 * p["profile_l1_diff"] for p in twin_pairs]
        colors = ["#E45756" if p["same_ess_diff_profile"] else "#4C78A8" for p in twin_pairs]
        ax.scatter(xs, ys, s=sizes, c=colors, alpha=0.8, edgecolors="black", linewidth=0.6)
        # Annotate top pair by minimax_nonuniform_diff
        top = max(twin_pairs, key=lambda p: (p["max_uniform_Rk_diff"], p["minimax_nonuniform_diff"]))
        ax.annotate(
            f"Top twin: unif={top['max_uniform_Rk_diff']:.3f}, nonunif={top['minimax_nonuniform_diff']:.3f}\n"
            f"|M|={top['num_min_coalitions']}, ess={top['essential_vars']}",
            xy=(top["max_uniform_Rk_diff"], top["minimax_nonuniform_diff"]),
            xytext=(10, -25),
            textcoords="offset points",
            fontsize=7.5,
            arrowprops={"arrowstyle": "->", "lw": 0.8},
        )
    ax.set_xlabel(r"Max Uniform Reliability Gap $\max_{k\in\{1..4\}} |\Delta R_k|$")
    ax.set_ylabel(r"Minimax Non-Uniform Reliability Gap ($p \in \{0.1, 0.9\}^5$)")
    ax.set_title(
        f"PENTA-TWINS (n=5): {len(twin_groups)} Twin Groups, {len(twin_pairs)} Pairs\n"
        f"(Red = Same Essential Vars & Diff Coalition Profile; Size = Profile L1 Diff)",
        fontsize=9.5,
    )
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved: {json_path}")
    print(f"Saved: {png_path}")
    print(f"4-var check: {v4}")
    print(f"5-var: total={len(monotone_5_nonconst)}, reps={len(reps_5)}, sigs={len(by_sig)}, groups={len(twin_groups)}, pairs={len(twin_pairs)}")
    print(f"R10-P01={p01_pass}, R10-P02={p02_pass} ({len(p02_pairs)} pairs), R10-P03={p03_pass} ({len(p03_pairs)} pairs)")


if __name__ == "__main__":
    main()
