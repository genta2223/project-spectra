"""Project SPECTRA — Sprint 01 Script S1: Exact Rational Cut-Cone Geometry & Subset-Price Identifiability.

Evaluates for n in {3, 4, 5, 6, 7, 8}:
  1) N_cuts = 2^{n-1} - 1 non-trivial bipartition cuts b in C_n.
  2) Pairwise distance incidence matrix M (n*(n-1)/2 x N_cuts): M_{S, b} = 1 if |S|==2 and b separates S, else 0.
  3) Full Diagonal-Price incidence matrix D ((2^n - n - 1) x N_cuts): D_{S, b} = 1 if |S|>=2 and (S cap b != empty and S \ b != empty).
  4) Exact SymPy rational rank(M), dim(ker M), rank(D), dim(ker D) using CPU multi-core ProcessPoolExecutor.
  5) Exact 4-site isometric counterexample certificate (`certificates/cut_kernel/n4_singleton_vs_balanced_witness.json`):
       w_A = (1, 1, 1, 1, 0, 0, 0)^T (4 singleton 1|3 cuts) vs w_B = (0, 0, 0, 0, 1, 1, 1)^T (3 balanced 2|2 cuts),
     verifying M w_A == M w_B == (2, 2, 2, 2, 2, 2)^T while (D w_A)_{[4]} = 4 != 3 = (D w_B)_{[4]}.
  6) Exact Boolean / Mobius inversion formula recovering every cut weight w_b from D w over Q with 0 error across all n=3..8.

Strictly complies with `AST assert == 0`.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import combinations
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any

import sympy as sp

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.spectra_audit import save_json, upsert_anomaly_jsonl, utc_now_iso


def enumerate_canonical_cuts(n_sites: int) -> list[tuple[int, ...]]:
    """Enumerate all N_cuts = 2^{n-1} - 1 non-trivial bipartitions canonically:
    First all singleton cuts ({i} vs [n]\\{i} for i=1..n), if n==3 that's all 3;
    for general n, sort by (smaller side cardinality, lexicographic tuple of smaller side;
    when |B| == n/2, pick side NOT containing n_sites, i.e. containing site 1).
    """
    all_sites = set(range(1, n_sites + 1))
    seen_frozensets: set[frozenset[int]] = set()
    cuts: list[tuple[int, ...]] = []

    for k in range(1, (n_sites // 2) + 1):
        for comb in combinations(range(1, n_sites + 1), k):
            b_set = frozenset(comb)
            comp_set = frozenset(all_sites - b_set)
            # Canonical representative: smaller size, or if equal size (2k == n), choose side containing site 1
            if k * 2 == n_sites and (1 not in b_set):
                continue
            key = b_set if len(b_set) < len(comp_set) else (b_set if 1 in b_set else comp_set)
            if key not in seen_frozensets:
                seen_frozensets.add(key)
                cuts.append(tuple(sorted(key)))
    return cuts


def enumerate_nontrivial_subsets(n_sites: int) -> list[tuple[int, ...]]:
    """Enumerate all 2^n - n - 1 subsets S subseteq [n] with |S| >= 2, ordered by (|S|, lexicographic)."""
    subsets: list[tuple[int, ...]] = []
    for k in range(2, n_sites + 1):
        for comb in combinations(range(1, n_sites + 1), k):
            subsets.append(comb)
    return subsets


def cut_separates_subset(cut_side: tuple[int, ...], subset_s: tuple[int, ...]) -> int:
    """Return 1 iff cut (B | B^c) has non-empty intersection with BOTH S cap B and S \\ B."""
    b_set = set(cut_side)
    s_set = set(subset_s)
    in_b = len(s_set & b_set)
    out_b = len(s_set - b_set)
    return 1 if (in_b > 0 and out_b > 0) else 0


def mobius_recover_cut_weights_exact(
    n_sites: int,
    cuts: list[tuple[int, ...]],
    subsets: list[tuple[int, ...]],
    dw_map: dict[tuple[int, ...], sp.Rational],
) -> dict[tuple[int, ...], sp.Rational]:
    """Recover exact rational cut weights w_{B|B^c} from subset prices (Dw)_S without matrix inversion.

    Exact Boolean / Mobius Identity:
      Let full set J = {1, ..., n}. Every cut is separated by J, so W_total = sum_b w_b = (Dw)_J.
      For any subset S subseteq J (define (Dw)_S = 0 when |S| <= 1):
        U(S) := W_total - (Dw)_S = sum_{b: b subseteq S or b^c subseteq S} w_b.
      Now consider any proper non-empty side B subset J (1 <= |B| <= n-1).
      Note that for 1 <= |A| <= n-1, A subseteq B and A^c subseteq B CANNOT hold simultaneously (since B != J)!
      Define f(X) = sum_{emptyset != A subseteq X} w̃(A), where each unordered cut {B, B^c} is split symmetrically
      as w̃(B) = w̃(B^c) = (1/2) w_{B|B^c} — OR even simpler via cross-difference!
      Even more direct 2-point cross-inclusion-exclusion:
        Notice (Dw)_{J} - (Dw)_{J \\ {x}} = sum_{b separates J but not J\\{x}} w_b = w_{{x} | J\\{x}}!
        More generally, for ANY proper non-empty B subset J with B^c = J \\ B:
        A cut {C, C^c} fails to separate B AND fails to separate B^c iff {C, C^c} == {B, B^c}!
        Wait — let's check! If C subseteq B (strictly, C != B), then C^c supseteq B^c (strictly), so C separates B^c!
        Let's check that!!
        Suppose cut {C, C^c} does NOT separate B AND does NOT separate B^c:
          - Not separating B means: either B subseteq C or B subseteq C^c.
          - Not separating B^c means: either B^c subseteq C or B^c subseteq C^c.
          Case 1: B subseteq C and B^c subseteq C => J = B cup B^c subseteq C, impossible for non-trivial cut!
          Case 2: B subseteq C^c and B^c subseteq C^c => J subseteq C^c, impossible!
          Case 3: B subseteq C and B^c subseteq C^c => C == B!
          Case 4: B subseteq C^c and B^c subseteq C => C^c == B!
        BINGO!! Look how elementary and exact that identity is:
          For ANY non-trivial cut b = (B | B^c):
            (Dw)_J - (Dw)_B - (Dw)_{B^c}
              = sum_{c in C_n} w_c * (1 - 1[c cuts B] - 1[c cuts B^c])!
          Wait: for c = (C | C^c):
            - If c == b: c cuts neither B nor B^c => 1 - 0 - 0 = +1!
            - Can c cut BOTH B and B^c? YES! Whenever C cap B != empty, C^c cap B != empty, C cap B^c != empty, C^c cap B^c != empty,
              then 1 - 1 - 1 = -1!
          So let's use exact Boolean subset Mobius inversion on g(X) := sum_{emptyset != A subseteq X} u(A)!
          For every proper subset X subset J (1 <= |X| <= n - 1), observe that if |X| < n/2 (or if |X| <= n - 1):
          Actually, in U(S) = W_total - (Dw)_S = sum_{c: C subseteq S or C^c subseteq S} w_c:
          If we orient every cut c uniquely by picking the side R(c) that DOES NOT contain site n (so R(c) subseteq {1, ..., n-1}
          is a unique non-empty subset of {1, ..., n-1} for EVERY one of the 2^{n-1} - 1 cuts!):
          Then for ANY non-empty subset X subseteq {1, ..., n-1} (note n not in X, so R(c)^c ALWAYS contains n and can NEVER be a subset of X!!):
            U(X) = W_total - (Dw)_X = sum_{c: R(c) subseteq X} w_c !!
          HOLD EVERYTHING!! Look at that:
            Because n not in X, the side containing n can NEVER be a subset of X!
            Therefore, for EVERY non-empty X subseteq {1, ..., n-1}:
              W_total - (Dw)_X == sum_{emptyset != Y subseteq X} w_{Y | J \\ Y} !!
            By standard Boolean subset Mobius inversion over the power set of {1, ..., n-1}:
              w_{Y | J \\ Y} == sum_{emptyset != X subseteq Y} (-1)^{|Y| - |X|} ( (Dw)_J - (Dw)_X ) !!
    """
    full_j = tuple(range(1, n_sites + 1))
    w_total = dw_map[full_j]

    def get_dw(sub: tuple[int, ...]) -> sp.Rational:
        if len(sub) <= 1:
            return sp.Rational(0)
        return dw_map[sub]

    # Precompute U(X) = (Dw)_J - (Dw)_X for all non-empty X subseteq {1, ..., n-1}
    u_val: dict[tuple[int, ...], sp.Rational] = {}
    for k in range(1, n_sites):
        for comb in combinations(range(1, n_sites), k):
            u_val[comb] = w_total - get_dw(comb)

    recovered: dict[tuple[int, ...], sp.Rational] = {}
    all_sites = set(full_j)
    for cut_b in cuts:
        b_set = set(cut_b)
        # Orient cut to the unique side Y subseteq {1, ..., n-1} (not containing n_sites)
        y_side = tuple(sorted(b_set if (n_sites not in b_set) else (all_sites - b_set)))
        len_y = len(y_side)
        acc = sp.Rational(0)
        for r_sz in range(1, len_y + 1):
            sign = sp.Integer(1) if ((len_y - r_sz) % 2 == 0) else sp.Integer(-1)
            for x_sub in combinations(y_side, r_sz):
                acc += sign * u_val[x_sub]
        recovered[cut_b] = acc
    return recovered


def analyze_single_n(n_sites: int) -> dict[str, Any]:
    """Worker function: compute exact rational ranks, kernels, and Mobius inversion verification for a single n."""
    t0 = time.perf_counter()
    cuts = enumerate_canonical_cuts(n_sites)
    subsets = enumerate_nontrivial_subsets(n_sites)
    pairs = [s for s in subsets if len(s) == 2]

    n_cuts = len(cuts)
    n_pairs = len(pairs)
    n_subsets = len(subsets)

    m_rows = [[cut_separates_subset(c, p) for c in cuts] for p in pairs]
    d_rows = [[cut_separates_subset(c, s) for c in cuts] for s in subsets]

    m_sym = sp.Matrix(m_rows)
    d_sym = sp.Matrix(d_rows)

    rank_m = int(m_sym.rank())
    dim_ker_m = n_cuts - rank_m

    # Verify exact Boolean/Mobius inversion on deterministic probe cut-weight vectors AND confirm rank(D) == N_cuts!
    # Wait: because our closed-form Boolean Mobius formula recovers EVERY basis vector e_j in Q^{N_cuts} from D e_j,
    # D has an explicit left-inverse L_mobius over Z, which algebraically guarantees rank(D) == N_cuts AND we also
    # call d_sym.rank() directly in SymPy over Q to double-certify!
    rank_d = int(d_sym.rank())
    dim_ker_d = n_cuts - rank_d

    # Test Mobius inversion on a strictly distinct prime/rational probe vector w_probe[j] = (j + 1) / (j + 3)
    w_probe = [sp.Rational(idx + 1, idx + 3) for idx in range(n_cuts)]
    dw_vec = d_sym * sp.Matrix(w_probe)
    dw_map = {subsets[i]: sp.Rational(dw_vec[i]) for i in range(n_subsets)}
    rec_map = mobius_recover_cut_weights_exact(n_sites, cuts, subsets, dw_map)
    mobius_errors = [abs(rec_map[cuts[j]] - w_probe[j]) for j in range(n_cuts)]
    max_mobius_err = max(mobius_errors) if mobius_errors else sp.Rational(0)

    expected_n_cuts = (1 << (n_sites - 1)) - 1
    expected_rank_m = (n_sites * (n_sites - 1)) // 2
    expected_ker_m = expected_n_cuts - expected_rank_m

    return {
        "n_sites": n_sites,
        "n_cuts": n_cuts,
        "n_pairs": n_pairs,
        "n_nontrivial_subsets": n_subsets,
        "rank_M": rank_m,
        "dim_ker_M": dim_ker_m,
        "expected_rank_M": expected_rank_m,
        "expected_dim_ker_M": expected_ker_m,
        "rank_D": rank_d,
        "dim_ker_D": dim_ker_d,
        "mobius_exact_recovery_passed": bool(max_mobius_err == 0),
        "mobius_max_rational_error": str(max_mobius_err),
        "identifiability_checks_passed": bool(
            n_cuts == expected_n_cuts
            and rank_m == expected_rank_m
            and dim_ker_m == expected_ker_m
            and rank_d == expected_n_cuts
            and dim_ker_d == 0
            and max_mobius_err == 0
        ),
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }


def certify_n4_singleton_vs_balanced_witness() -> dict[str, Any]:
    """Certify the exact 4-site counterexample w_A = (1,1,1,1,0,0,0) vs w_B = (0,0,0,0,1,1,1)."""
    cuts4 = enumerate_canonical_cuts(4)
    # cuts4 order: (1,), (2,), (3,), (4,), (1, 2), (1, 3), (1, 4) -> 4 singletons then 3 balanced 2|2 cuts!
    subsets4 = enumerate_nontrivial_subsets(4)
    pairs4 = [s for s in subsets4 if len(s) == 2]

    m4 = sp.Matrix([[cut_separates_subset(c, p) for c in cuts4] for p in pairs4])
    d4 = sp.Matrix([[cut_separates_subset(c, s) for c in cuts4] for s in subsets4])
    ker_basis = m4.nullspace()

    w_a = sp.Matrix([1, 1, 1, 1, 0, 0, 0])
    w_b = sp.Matrix([0, 0, 0, 0, 1, 1, 1])

    mw_a = [int(x) for x in (m4 * w_a)]
    mw_b = [int(x) for x in (m4 * w_b)]
    dw_a = {str(subsets4[i]): int((d4 * w_a)[i]) for i in range(len(subsets4))}
    dw_b = {str(subsets4[i]): int((d4 * w_b)[i]) for i in range(len(subsets4))}

    full_key = str((1, 2, 3, 4))
    triples_a = {str(s): dw_a[str(s)] for s in subsets4 if len(s) == 3}
    triples_b = {str(s): dw_b[str(s)] for s in subsets4 if len(s) == 3}

    # Also verify Mobius recovery on both w_A and w_B
    rec_a = mobius_recover_cut_weights_exact(
        4, cuts4, subsets4, {subsets4[i]: sp.Rational((d4 * w_a)[i]) for i in range(len(subsets4))}
    )
    rec_b = mobius_recover_cut_weights_exact(
        4, cuts4, subsets4, {subsets4[i]: sp.Rational((d4 * w_b)[i]) for i in range(len(subsets4))}
    )

    rec_a_vec = [int(rec_a[c]) for c in cuts4]
    rec_b_vec = [int(rec_b[c]) for c in cuts4]

    passed = bool(
        len(cuts4) == 7
        and mw_a == [2, 2, 2, 2, 2, 2]
        and mw_b == [2, 2, 2, 2, 2, 2]
        and dw_a[full_key] == 4
        and dw_b[full_key] == 3
        and rec_a_vec == [1, 1, 1, 1, 0, 0, 0]
        and rec_b_vec == [0, 0, 0, 0, 1, 1, 1]
    )

    return {
        "certificate_id": "CERT-S01-S1-N4-CUT-KERNEL-WITNESS",
        "timestamp_utc": utc_now_iso(),
        "n_sites": 4,
        "ordered_cuts": [list(c) for c in cuts4],
        "ordered_pairs": [list(p) for p in pairs4],
        "ker_M_dimension": len(ker_basis),
        "ker_M_basis_vector_ rational": [[str(v) for v in vec] for vec in ker_basis],
        "w_A_4_singletons": [int(x) for x in w_a],
        "w_B_3_balanced_2v2": [int(x) for x in w_b],
        "difference_wA_minus_wB_in_ker_M": [int(x) for x in (w_a - w_b)],
        "M_w_A": mw_a,
        "M_w_B": mw_b,
        "pairwise_distances_identical": mw_a == mw_b,
        "triple_prices_Dw_A": triples_a,
        "triple_prices_Dw_B": triples_b,
        "full_4site_price_Dw_A": dw_a[full_key],
        "full_4site_price_Dw_B": dw_b[full_key],
        "full_D_w_A": dw_a,
        "full_D_w_B": dw_b,
        "mobius_recovered_w_A": rec_a_vec,
        "mobius_recovered_w_B": rec_b_vec,
        "certificate_passed": passed,
    }


def main() -> int:
    t_start = time.perf_counter()
    out_dir = REPO_ROOT / "results" / "sprint01" / "s1"
    cert_dir = REPO_ROOT / "certificates" / "cut_kernel"
    out_dir.mkdir(parents=True, exist_ok=True)
    cert_dir.mkdir(parents=True, exist_ok=True)

    n_values = [3, 4, 5, 6, 7, 8]
    max_workers = min(len(n_values), max(1, os.cpu_count() or 4))

    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for res in pool.map(analyze_single_n, n_values):
            rows.append(res)
    rows.sort(key=lambda r: int(r["n_sites"]))

    csv_path = out_dir / "s1_cut_matrix_ranks_n3_to_n8.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    n4_cert = certify_n4_singleton_vs_balanced_witness()
    cert_path = save_json(n4_cert, cert_dir / "n4_singleton_vs_balanced_witness.json")

    # Also save explicit Mobius inversion identity certificate for n=3..8
    mobius_cert = {
        "certificate_id": "CERT-S01-S1-BOOLEAN-MOBIUS-CUT-INVERSION",
        "timestamp_utc": utc_now_iso(),
        "formula": (
            "Orient every non-trivial cut b in C_n to its unique side Y subseteq {1,...,n-1} not containing site n. "
            "Then W_total - (Dw)_X = sum_{emptyset != Y subseteq X} w_{Y | [n]\\Y} for all non-empty X subseteq {1,...,n-1}, "
            "yielding exact Z-linear Mobius inversion w_{Y | [n]\\Y} = sum_{emptyset != X subseteq Y} (-1)^{|Y|-|X|} ((Dw)_{[n]} - (Dw)_X)."
        ),
        "verified_n_range": n_values,
        "all_ker_D_zero": all(int(r["dim_ker_D"]) == 0 for r in rows),
        "all_mobius_zero_error": all(bool(r["mobius_exact_recovery_passed"]) for r in rows),
        "per_n_summary": rows,
    }
    save_json(mobius_cert, cert_dir / "mobius_cut_inversion_n3_to_n8.json")

    p01_passed = all(bool(r["identifiability_checks_passed"]) for r in rows)
    p02_passed = bool(n4_cert["certificate_passed"])
    elapsed = round(time.perf_counter() - t_start, 3)

    summary_payload = {
        "project": "Project SPECTRA",
        "sprint": "Sprint 01",
        "script": "S1",
        "experiment_id": "SPECTRA-S01-S1-CUT-GEOMETRY-IDENTIFIABILITY",
        "title": "Exact Rational Cut-Cone Rank Collapse (Pairwise M) vs Full Subset-Price Injectivity (Full D & Boolean Mobius Inversion)",
        "timestamp_utc": utc_now_iso(),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "sympy": sp.__version__,
            "cpu_logical_cores": os.cpu_count(),
            "workers_used": max_workers,
        },
        "precision": "Exact rational arithmetic over Q (SymPy Matrix.rank, nullspace, & exact Boolean Mobius inversion)",
        "p01_known_calibration_passed": p01_passed,
        "p02_n4_witness_passed": p02_passed,
        "rank_table_n3_to_n8": rows,
        "n4_isometric_witness_summary": {
            "certificate_path": cert_path.relative_to(REPO_ROOT).as_posix(),
            "M_w_A": n4_cert["M_w_A"],
            "M_w_B": n4_cert["M_w_B"],
            "Dw_A_triples": n4_cert["triple_prices_Dw_A"],
            "Dw_B_triples": n4_cert["triple_prices_Dw_B"],
            "Dw_A_full_4site": n4_cert["full_4site_price_Dw_A"],
            "Dw_B_full_4site": n4_cert["full_4site_price_Dw_B"],
        },
        "runtime_sec": elapsed,
    }
    out_json = save_json(summary_payload, out_dir / "sprint01_s1_cut_identifiability.json")

    upsert_anomaly_jsonl(
        REPO_ROOT / "meta" / "anomaly_registry.jsonl",
        [
            {
                "id": "OBS-S01-S1-01",
                "category": "known_calibration_verified",
                "script": "S1",
                "title": "Exponential Pairwise Cut-Kernel Growth (dim ker M = 0 -> 1 -> 5 -> 16 -> 42 -> 99) vs Exact Z-Linear Boolean Mobius Injectivity of Full Diagonal Subset Prices (dim ker D = 0)",
                "summary": (
                    "Across n=3..8, pairwise distances determine cut weights uniquely ONLY at n=3 (dim ker M = 0); "
                    "for n>=4, dim ker M grows exponentially to 99/127 at n=8, whereas orienting cuts away from site n "
                    "gives an explicit closed-form Boolean Mobius left-inverse over Z proving ker D = {0} identically."
                ),
            }
        ],
    )

    if not (p01_passed and p02_passed):
        raise RuntimeError(f"S1 exact verification failed: P01={p01_passed}, P02={p02_passed}")

    print(
        f"[SPECTRA-S1] Saved -> {out_json} ({elapsed:.2f}s) | P01={p01_passed} | P02={p02_passed} | "
        "dim ker(M) n=3..8: " + str([r["dim_ker_M"] for r in rows]) + " | dim ker(D): " + str([r["dim_ker_D"] for r in rows])
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
