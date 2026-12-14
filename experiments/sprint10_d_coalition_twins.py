"""Project SPECTRA — Sprint 10 CPU Experiment 1 (`COALITION-TWINS`):
Exhaustive Classification of 4-Variable Monotone Boolean Spectral Twins.

1) Enumerates all 65,536 4-variable Boolean functions, filters monotone functions with f(0)=0, f(1)=1,
   and deduplicates modulo S_4 variable permutations (24 permutations).
2) Uses exact integer (unnormalized) Walsh-Hadamard transform to compute the 5-degree integer energy
   signature Sigma(f) = (E_0, E_1, E_2, E_3, E_4), essential variable count, minimal functional
   coalitions M(f), size profile, and retention reliability R_k(f) (k=0..4).
3) Groups non-isomorphic functions sharing identical Sigma(f) (Spectral Twins) and scores R9-P01..P03.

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

POPCOUNT_4 = [bin(i).count("1") for i in range(16)]
COMB_4 = [math.comb(4, k) for k in range(5)]
ALL_PERMS_4 = list(itertools.permutations(range(4)))


def is_monotone_4(tt: int) -> bool:
    """Check if 16-bit truth table tt is monotone: x <= y (bitwise) => f(x) <= f(y)."""
    for x in range(16):
        fx = (tt >> x) & 1
        if fx:
            for bit in range(4):
                y = x | (1 << bit)
                if not ((tt >> y) & 1):
                    return False
    return True


def permute_tt_4(tt: int, perm: tuple[int, ...]) -> int:
    """Permute 4 input variables of truth table tt according to perm."""
    out = 0
    for x in range(16):
        if (tt >> x) & 1:
            px = 0
            for i in range(4):
                if (x >> i) & 1:
                    px |= 1 << perm[i]
            out |= 1 << px
    return out


def canonical_tt_4(tt: int) -> int:
    return min(permute_tt_4(tt, p) for p in ALL_PERMS_4)


def integer_walsh_signature_4(tt: int) -> tuple[int, int, int, int, int]:
    """Exact unnormalized integer Hadamard transform: f_hat(S) = sum_x f(x) * (-1)^{<S, x>}."""
    vals = [(tt >> x) & 1 for x in range(16)]
    h = 1
    while h < 16:
        for i in range(0, 16, h * 2):
            for j in range(i, i + h):
                a = vals[j]
                b = vals[j + h]
                vals[j] = a + b
                vals[j + h] = a - b
        h *= 2
    energies = [0, 0, 0, 0, 0]
    for s in range(16):
        energies[POPCOUNT_4[s]] += vals[s] * vals[s]
    return (energies[0], energies[1], energies[2], energies[3], energies[4])


def analyze_monotone_fn(tt: int) -> dict[str, Any]:
    sig = integer_walsh_signature_4(tt)

    # Essential variables
    essential_vars = 0
    for bit in range(4):
        is_ess = False
        for x in range(16):
            if ((tt >> x) & 1) != ((tt >> (x ^ (1 << bit))) & 1):
                is_ess = True
                break
        if is_ess:
            essential_vars += 1

    # Minimal functional coalitions M(f)
    min_coalitions: list[list[int]] = []
    for s in range(16):
        if not ((tt >> s) & 1):
            continue
        is_min = True
        for bit in range(4):
            if (s >> bit) & 1:
                sub = s ^ (1 << bit)
                if (tt >> sub) & 1:
                    is_min = False
                    break
        if is_min:
            min_coalitions.append([b + 1 for b in range(4) if (s >> b) & 1])

    min_coalitions.sort(key=lambda c: (len(c), c))
    size_profile = [sum(1 for c in min_coalitions if len(c) == k) for k in range(1, 5)]

    # Exact hits per retention count k=0..4 and float reliability R_k
    hits_by_k = [0, 0, 0, 0, 0]
    for x in range(16):
        if (tt >> x) & 1:
            hits_by_k[POPCOUNT_4[x]] += 1
    r_k = [hits_by_k[k] / COMB_4[k] for k in range(5)]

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


def tt_from_dnf(clauses: list[list[int]]) -> int:
    """Build 16-bit truth table from 1-indexed variable clauses."""
    tt = 0
    for x in range(16):
        val = 0
        for cl in clauses:
            if all(((x >> (v - 1)) & 1) == 1 for v in cl):
                val = 1
                break
        if val:
            tt |= 1 << x
    return tt


def main() -> None:
    # 1. Enumerate all 4-var monotone functions with f(0)=0, f(1)=1
    monotone_all: list[int] = []
    canon_set: set[int] = set()
    for tt in range(65536):
        if (tt & 1) != 0 or ((tt >> 15) & 1) != 1:
            continue
        if is_monotone_4(tt):
            monotone_all.append(tt)
            canon_set.add(canonical_tt_4(tt))

    reps = [analyze_monotone_fn(tt) for tt in sorted(canon_set)]

    # Group by exact 5-degree integer Walsh energy signature
    by_sig: dict[tuple[int, ...], list[dict[str, Any]]] = {}
    for item in reps:
        by_sig.setdefault(tuple(item["signature"]), []).append(item)

    twin_groups: list[dict[str, Any]] = []
    for sig, members in sorted(by_sig.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if len(members) >= 2:
            # Check stronger twin criteria within group
            same_ess_diff_profile_pairs = []
            diff_rk_pairs = []
            for a, b in itertools.combinations(members, 2):
                if a["essential_vars"] == b["essential_vars"] and a["size_profile"] != b["size_profile"]:
                    same_ess_diff_profile_pairs.append([a["formula"], b["formula"]])
                if any(a["hits_by_k"][k] != b["hits_by_k"][k] for k in (1, 2, 3)):
                    diff_rk_pairs.append([a["formula"], b["formula"]])
            twin_groups.append({
                "signature": list(sig),
                "group_size": len(members),
                "members": members,
                "same_essential_diff_profile_pairs": same_ess_diff_profile_pairs,
                "diff_Rk_pairs": diff_rk_pairs,
            })

    # Score R9-P01 (Circuit A vs Circuit B)
    tt_a = tt_from_dnf([[1, 2], [1, 3], [2, 3]])
    tt_b = tt_from_dnf([[1, 2], [1, 3], [1, 4], [2, 3, 4]])
    info_a = analyze_monotone_fn(tt_a)
    info_b = analyze_monotone_fn(tt_b)
    p01_pass = bool(
        info_a["signature"] == [64, 48, 0, 16, 0]
        and info_b["signature"] == [64, 48, 0, 16, 0]
        and info_a["num_min_coalitions"] == 3
        and info_b["num_min_coalitions"] == 4
    )

    all_p02_pairs = [p for g in twin_groups for p in g["same_essential_diff_profile_pairs"]]
    all_p03_pairs = [p for g in twin_groups for p in g["diff_Rk_pairs"]]
    p02_pass = bool(len(all_p02_pairs) >= 1)
    p03_pass = bool(len(all_p03_pairs) >= 1)

    out_dir = REPO_ROOT / "results" / "sprint10" / "probe_d"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "sprint10_d_coalition_twins.json"
    png_path = out_dir / "spectral_identity_coalition_diversity.png"

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 9",
        "sprint": "Sprint 10",
        "probe": "Probe D (COALITION-TWINS)",
        "timestamp_utc": utc_now_iso(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "counts": {
            "monotone_nonconst_total": len(monotone_all),
            "non_isomorphic_representatives": len(reps),
            "unique_signatures": len(by_sig),
            "spectral_twin_groups": len(twin_groups),
        },
        "circuit_a_calibration": info_a,
        "circuit_b_calibration": info_b,
        "twin_groups": twin_groups,
        "predictions": {
            "R9-P01": {
                "category": "calibration",
                "pass": p01_pass,
                "sig_A": info_a["signature"],
                "sig_B": info_b["signature"],
                "min_coalitions_A": info_a["num_min_coalitions"],
                "min_coalitions_B": info_b["num_min_coalitions"],
            },
            "R9-P02": {
                "category": "exploration",
                "pass": p02_pass,
                "matching_pairs_count": len(all_p02_pairs),
                "matching_pairs": all_p02_pairs,
            },
            "R9-P03": {
                "category": "exploration",
                "pass": p03_pass,
                "matching_pairs_count": len(all_p03_pairs),
                "matching_pairs": all_p03_pairs,
            },
        },
    }
    save_json(payload, json_path)

    # Plot spectral_identity_coalition_diversity.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=150)

    # Left: Bar chart of minimal coalition counts per twin group
    labels = [f"G{i+1}\n{tuple(g['signature'])}" for i, g in enumerate(twin_groups)]
    x_pos = np.arange(len(twin_groups))
    min_c = [min(m["num_min_coalitions"] for m in g["members"]) for g in twin_groups]
    max_c = [max(m["num_min_coalitions"] for m in g["members"]) for g in twin_groups]
    ax1.bar(x_pos - 0.18, min_c, width=0.35, label="Min |M(f)| in twin group", color="#4C78A8")
    ax1.bar(x_pos + 0.18, max_c, width=0.35, label="Max |M(f)| in twin group", color="#F58518")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels, fontsize=7, rotation=20, ha="right")
    ax1.set_ylabel("Number of Minimal Functional Coalitions |M(f)|")
    ax1.set_title(f"Spectral Twin Groups (n={len(twin_groups)}) Coalition Diversity")
    ax1.legend(fontsize=8)
    ax1.grid(True, axis="y", alpha=0.3)

    # Right: R_k curves for representative twin pair (prefer R9-P03 pair if exists, else Circuit A vs B)
    ks = list(range(5))
    if all_p03_pairs:
        rep_group = next(g for g in twin_groups if g["diff_Rk_pairs"])
        fa, fb = rep_group["diff_Rk_pairs"][0]
        ma = next(m for m in rep_group["members"] if m["formula"] == fa)
        mb = next(m for m in rep_group["members"] if m["formula"] == fb)
        ax2.plot(ks, ma["R_k"], marker="o", linewidth=2, label=f"Twin 1: {ma['formula']} (|M|={ma['num_min_coalitions']})")
        ax2.plot(ks, mb["R_k"], marker="s", linestyle="--", linewidth=2, label=f"Twin 2: {mb['formula']} (|M|={mb['num_min_coalitions']})")
        ax2.set_title(f"Representative R_k-Divergent Spectral Twins\nSigma={tuple(rep_group['signature'])}", fontsize=9.5)
    else:
        ax2.plot(ks, info_a["R_k"], marker="o", linewidth=2, label=f"Circuit A: {info_a['formula']} (|M|=3)")
        ax2.plot(ks, info_b["R_k"], marker="s", linestyle="--", linewidth=2, label=f"Circuit B: {info_b['formula']} (|M|=4)")
        ax2.set_title("Circuit A vs Circuit B (Sigma=(64,48,0,16,0))", fontsize=9.5)
    ax2.set_xlabel("Retained Components k")
    ax2.set_ylabel("Retention Reliability R_k(f)")
    ax2.set_xticks(ks)
    ax2.set_ylim(-0.05, 1.05)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7.5, loc="lower right")

    fig.tight_layout()
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved: {json_path}")
    print(f"Saved: {png_path}")
    print(f"Monotone total={len(monotone_all)}, Reps={len(reps)}, Twin groups={len(twin_groups)}")
    print(f"R9-P01={p01_pass}, R9-P02={p02_pass} ({len(all_p02_pairs)} pairs), R9-P03={p03_pass} ({len(all_p03_pairs)} pairs)")


if __name__ == "__main__":
    main()
