"""Project SPECTRA — Final Evidence Closure Audit (CPU-Only, Append-Only).

Executes Tasks F01..F07, F10 (mandatory) and F08/F09 (optional within budget)
prior to closing the exploration phase and transitioning to Novelty Audit.

Invariants:
- CPU only: 0 training updates, 0 GPU runs, 0 diagnostic perturbations, 0 new predictions.
- Append-only: writes ONLY under audits/; zero edits to results/ or predictions/.
- AST assert == 0 across the entire script.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import eigh

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.sprint42_d_functional_gradient_span_compiler import (
    MOD_NAMES,
    check_rational_psd_ldlt_fixed,
    compute_exact_dual_regret_package,
    mat_f64_to_q,
    outward_float_hi as q_to_f64_up,
    outward_float_lo as q_to_f64_down,
    solve_simplex_qp_exact_kkt,
)


def f64_to_q(x: float) -> Fraction:
    return Fraction(*float(x).as_integer_ratio())


def quad_q(mat_q: list[list[Fraction]], vec_q: list[Fraction]) -> Fraction:
    n = len(vec_q)
    total = Fraction(0)
    for i in range(n):
        vi = vec_q[i]
        if vi == 0:
            continue
        row = mat_q[i]
        s = Fraction(0)
        for j in range(n):
            vj = vec_q[j]
            if vj != 0:
                s += row[j] * vj
        total += vi * s
    return total


def raw_mat_f64_to_q(mat: np.ndarray) -> list[list[Fraction]]:
    m = mat.astype(np.float64)
    return [[f64_to_q(float(m[i, j])) for j in range(m.shape[1])] for i in range(m.shape[0])]

AUDITS_DIR = REPO_ROOT / "audits"
S41_GPU_DIR = REPO_ROOT / "results" / "sprint41_colab" / "probe_d"
S41_SCORECARD = REPO_ROOT / "results" / "sprint41" / "round40_full_scorecard.json"
S42_CPU_DIR = REPO_ROOT / "results" / "sprint42" / "probe_d"
S42_GPU_DIR = REPO_ROOT / "results" / "sprint42_colab" / "probe_d"
S42_SCORECARD = REPO_ROOT / "results" / "sprint42" / "round41_full_scorecard.json"

HARD_BUDGET_SEC = 120.0
OPTIONAL_MIN_REMAINING_SEC = 40.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def q_str(x: Fraction) -> str:
    return f"{x.numerator}/{x.denominator}"


def iv_pack(lo: Fraction, hi: Fraction) -> dict[str, Any]:
    if lo > hi:
        raise RuntimeError(f"Inverted exact interval: {float(lo)} > {float(hi)}")
    return {
        "lo_exact": q_str(lo),
        "hi_exact": q_str(hi),
        "lo_float_outward": q_to_f64_down(lo),
        "hi_float_outward": q_to_f64_up(hi),
    }


def iv_sub(a: tuple[Fraction, Fraction], b: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    return (a[0] - b[1], a[1] - b[0])


def iv_abs(iv: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    lo, hi = iv
    if lo >= 0:
        return (lo, hi)
    if hi <= 0:
        return (-hi, -lo)
    return (Fraction(0), max(-lo, hi))


def check_rational_spd_strict(mat_q: list[list[Fraction]]) -> bool:
    """Exact rational LDL^T check for strict positive definiteness (all pivots > 0)."""
    n = len(mat_q)
    a = [[mat_q[i][j] for j in range(n)] for i in range(n)]
    zero = Fraction(0)
    for k in range(n):
        piv = a[k][k]
        if piv <= zero:
            return False
        col = [a[i][k] for i in range(k + 1, n)]
        for idx_i, i in enumerate(range(k + 1, n)):
            aik = col[idx_i]
            if aik == zero:
                continue
            factor = aik / piv
            for idx_j, j in enumerate(range(i, n)):
                a[i][j] = a[i][j] - factor * col[idx_j + idx_i]
                a[j][i] = a[i][j]
    return True


def mat_add_q(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]:
    n = len(a)
    return [[a[i][j] + b[i][j] for j in range(n)] for i in range(n)]


def mat_transpose_q(a: list[list[Fraction]]) -> list[list[Fraction]]:
    n = len(a)
    return [[a[j][i] for j in range(n)] for i in range(n)]


def mat_max_abs_diff_q(a: list[list[Fraction]], b: list[list[Fraction]]) -> Fraction:
    n = len(a)
    mx = Fraction(0)
    for i in range(n):
        for j in range(n):
            d = abs(a[i][j] - b[i][j])
            if d > mx:
                mx = d
    return mx


def sym_mat_q(mat_f64: np.ndarray) -> list[list[Fraction]]:
    """Convert raw float64 entries to exact Fraction first, then compute exact (M + M^T)/2."""
    raw = raw_mat_f64_to_q(mat_f64)
    n = len(raw)
    half = Fraction(1, 2)
    return [[(raw[i][j] + raw[j][i]) * half for j in range(n)] for i in range(n)]


def exact_dual_regret_with_strict_kkt_gate(
    g_full: np.ndarray,
    g_mods: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Solve full + 3 module QPs with explicit Exact Rational KKT gate and strict SPD check."""
    pkg = compute_exact_dual_regret_package(g_full, g_mods)

    # Re-solve exact rational KKT vectors directly so we have exact Fraction p_star
    full_qp = solve_simplex_qp_exact_kkt(g_full)
    mod_qps = {mn: solve_simplex_qp_exact_kkt(g_mods[mn]) for mn in MOD_NAMES}

    full_spd = check_rational_spd_strict(mat_f64_to_q(0.5 * (g_full + g_full.T)))
    mod_spd = {mn: check_rational_spd_strict(mat_f64_to_q(0.5 * (g_mods[mn] + g_mods[mn].T))) for mn in MOD_NAMES}

    full_eigs = np.linalg.eigvalsh(0.5 * (g_full + g_full.T))
    mod_min_eig = {mn: float(np.min(np.linalg.eigvalsh(0.5 * (g_mods[mn] + g_mods[mn].T)))) for mn in MOD_NAMES}

    all_4_formal = bool(pkg["all_4_formal_certified"])
    all_4_exact_kkt = bool(full_qp["exact_rational_kkt_certified"] and all(mod_qps[mn]["exact_rational_kkt_certified"] for mn in MOD_NAMES))
    all_4_strict_spd = bool(full_spd and all(mod_spd[mn] for mn in MOD_NAMES))
    dual_regret_formal_gate_passed = bool(all_4_formal and all_4_exact_kkt)

    # Exact Fraction intervals from pkg
    c_mod_iv = (
        Fraction(pkg["C_mod_iv"]["lo_exact"]),
        Fraction(pkg["C_mod_iv"]["hi_exact"]),
    )
    r_mean_iv = (
        Fraction(pkg["R_mean_iv"]["lo_exact"]),
        Fraction(pkg["R_mean_iv"]["hi_exact"]),
    )
    beta_iv = (
        Fraction(pkg["beta_bdry_iv"]["lo_exact"]),
        Fraction(pkg["beta_bdry_iv"]["hi_exact"]),
    )

    p_star_q: list[Fraction] | None = None
    if full_qp["exact_rational_kkt_certified"] and full_qp.get("p_opt_q") is not None:
        p_star_q = list(full_qp["p_opt_q"])

    # Exact rational R_m and R_mod from exact p_star_q and p_m_q
    r_mod_q = None
    r_a_q = None
    if dual_regret_formal_gate_passed and p_star_q is not None:
        r_total = Fraction(0)
        r_map: dict[str, Fraction] = {}
        for mn in MOD_NAMES:
            gm_q = sym_mat_q(g_mods[mn])
            pm_q = list(mod_qps[mn]["p_opt_q"])
            rm = quad_q(gm_q, p_star_q) - quad_q(gm_q, pm_q)
            r_map[mn] = rm
            r_total += rm
        r_mod_q = r_total
        r_a_q = r_map["ATTN"]

    return {
        "pkg": pkg,
        "full_qp": full_qp,
        "mod_qps": mod_qps,
        "all_4_formal": all_4_formal,
        "all_4_exact_kkt": all_4_exact_kkt,
        "all_4_strict_spd": all_4_strict_spd,
        "dual_regret_formal_gate_passed": dual_regret_formal_gate_passed,
        "full_strict_spd": full_spd,
        "mod_strict_spd": mod_spd,
        "full_min_eig_f64": float(np.min(full_eigs)),
        "mod_min_eig_f64": mod_min_eig,
        "C_mod_iv": c_mod_iv,
        "R_mean_iv": r_mean_iv,
        "beta_bdry_iv": beta_iv,
        "p_star_q": p_star_q,
        "R_mod_q": r_mod_q,
        "R_A_q": r_a_q,
    }


def run_task_f01_round40_crosscheck() -> tuple[dict[str, Any], dict[str, Any]]:
    """Task F01: Re-score Round 40 (R40-P02..P06) from scratch using recertified exact intervals."""
    s41_npz = np.load(S41_GPU_DIR / "checkpoint_module_grams.npz")
    s41_tr = json.loads((S41_GPU_DIR / "checkpoint_tangent_responses.json").read_text(encoding="utf-8"))
    s41_official = json.loads(S41_SCORECARD.read_text(encoding="utf-8"))

    seeds = [5335, 5336, 5337]
    steps = [500, 1000, 2000]
    certs: dict[str, dict[str, Any]] = {}

    for seed in seeds:
        for step in steps:
            ck = f"seed_{seed}_REF_step{step}"
            gf = s41_npz[f"{ck}_full_gram"]
            gm = {mn: s41_npz[f"{ck}_{mn}_gram"] for mn in MOD_NAMES}
            certs[ck] = exact_dual_regret_with_strict_kkt_gate(gf, gm)

    # R40-P02: At Step 500, >= 2/3 seeds satisfy q_S(500) >= 0.90 AND T_{S/A}(500) >= 2.0
    p02_pass = 0
    p02_fail = 0
    p02_details: dict[str, Any] = {}
    for seed in seeds:
        ck = f"seed_{seed}_REF_step500"
        q_s = f64_to_q(float(s41_tr[ck]["q_S"]))
        t_sa = f64_to_q(float(s41_tr[ck]["T_S_over_A"]))
        ok = bool(q_s >= Fraction(90, 100) and t_sa >= Fraction(2, 1))
        if ok:
            p02_pass += 1
        else:
            p02_fail += 1
        p02_details[str(seed)] = {"q_S_500": float(q_s), "T_S_over_A_500": float(t_sa), "pass": ok}
    p02_status = "CONFIRMED" if p02_pass >= 2 else ("FALSIFIED" if p02_fail >= 2 else "NOT_TESTED")

    # R40-P03: >= 2/3 seeds satisfy C_mod(2000) - C_mod(1000) <= -0.025 under certified interval bounds
    p03_pass = 0
    p03_fail = 0
    p03_details: dict[str, Any] = {}
    thr_p03 = Fraction(-25, 1000)
    for seed in seeds:
        c1 = certs[f"seed_{seed}_REF_step1000"]
        c2 = certs[f"seed_{seed}_REF_step2000"]
        dc_iv = iv_sub(c2["C_mod_iv"], c1["C_mod_iv"])
        if not (c1["dual_regret_formal_gate_passed"] and c2["dual_regret_formal_gate_passed"]):
            st = "UNCERTAIN"
        elif dc_iv[1] <= thr_p03:
            st = "PASS"
            p03_pass += 1
        elif dc_iv[0] > thr_p03:
            st = "FAIL"
            p03_fail += 1
        else:
            st = "UNCERTAIN"
        p03_details[str(seed)] = {"delta_C_mod_iv": iv_pack(dc_iv[0], dc_iv[1]), "seed_status": st}
    p03_status = "CONFIRMED" if p03_pass >= 2 else ("FALSIFIED" if p03_fail >= 2 else "NOT_TESTED")

    # R40-P04: >= 2/3 seeds satisfy |q_S(2000)-q_S(500)|<=0.04 AND |log(T(2000)/T(500))|<=log(2) AND |beta(2000)-beta(500)|>=0.10
    # Note: |log(T2/T1)| <= log(2) <=> 1/2 <= T2/T1 <= 2 (for T1, T2 > 0)
    p04_pass = 0
    p04_fail = 0
    p04_details: dict[str, Any] = {}
    thr_qs = Fraction(4, 100)
    thr_beta = Fraction(10, 100)
    for seed in seeds:
        ck5 = f"seed_{seed}_REF_step500"
        ck2 = f"seed_{seed}_REF_step2000"
        qs5 = f64_to_q(float(s41_tr[ck5]["q_S"]))
        qs2 = f64_to_q(float(s41_tr[ck2]["q_S"]))
        t5 = f64_to_q(float(s41_tr[ck5]["T_S_over_A"]))
        t2 = f64_to_q(float(s41_tr[ck2]["T_S_over_A"]))
        dqs = abs(qs2 - qs5)
        ratio_t = t2 / t5
        qs_ok = bool(dqs <= thr_qs)
        t_ok = bool(Fraction(1, 2) <= ratio_t <= Fraction(2, 1))
        dbeta_iv = iv_abs(iv_sub(certs[ck2]["beta_bdry_iv"], certs[ck5]["beta_bdry_iv"]))
        gate_ok = bool(certs[ck5]["dual_regret_formal_gate_passed"] and certs[ck2]["dual_regret_formal_gate_passed"])

        if not gate_ok:
            st = "UNCERTAIN"
        elif (not qs_ok) or (not t_ok) or (dbeta_iv[1] < thr_beta):
            st = "FAIL"
            p04_fail += 1
        elif dbeta_iv[0] >= thr_beta:
            st = "PASS"
            p04_pass += 1
        else:
            st = "UNCERTAIN"
        p04_details[str(seed)] = {
            "abs_dqS": float(dqs),
            "qs_ok": qs_ok,
            "T_ratio_2000_over_500": float(ratio_t),
            "abs_dlogT": abs(math.log(float(ratio_t))),
            "t_ok": t_ok,
            "abs_dbeta_iv": iv_pack(dbeta_iv[0], dbeta_iv[1]),
            "seed_status": st,
        }
    p04_status = "CONFIRMED" if p04_pass >= 2 else ("FALSIFIED" if p04_fail >= 2 else "NOT_TESTED")

    # R40-P05: >= 2/3 seeds satisfy R_mean(2000) - R_mean(1000) <= -0.08
    p05_pass = 0
    p05_fail = 0
    p05_details: dict[str, Any] = {}
    thr_p05 = Fraction(-8, 100)
    for seed in seeds:
        c1 = certs[f"seed_{seed}_REF_step1000"]
        c2 = certs[f"seed_{seed}_REF_step2000"]
        dr_iv = iv_sub(c2["R_mean_iv"], c1["R_mean_iv"])
        if not (c1["all_4_formal"] and c2["all_4_formal"]):
            st = "UNCERTAIN"
        elif dr_iv[1] <= thr_p05:
            st = "PASS"
            p05_pass += 1
        elif dr_iv[0] > thr_p05:
            st = "FAIL"
            p05_fail += 1
        else:
            st = "UNCERTAIN"
        p05_details[str(seed)] = {"delta_R_mean_iv": iv_pack(dr_iv[0], dr_iv[1]), "seed_status": st}
    p05_status = "CONFIRMED" if p05_pass >= 2 else ("FALSIFIED" if p05_fail >= 2 else "NOT_TESTED")

    # R40-P06: Under C_mod(1000) > 1e-6, >= 2/3 seeds satisfy beta_bdry(1000) <= 0.30
    p06_pass = 0
    p06_fail = 0
    p06_details: dict[str, Any] = {}
    thr_dom = Fraction(1, 10**6)
    thr_p06 = Fraction(30, 100)
    for seed in seeds:
        c1 = certs[f"seed_{seed}_REF_step1000"]
        dom_ok = bool(c1["C_mod_iv"][0] > thr_dom)
        b_iv = c1["beta_bdry_iv"]
        if not (c1["dual_regret_formal_gate_passed"] and dom_ok):
            st = "UNCERTAIN"
        elif b_iv[1] <= thr_p06:
            st = "PASS"
            p06_pass += 1
        elif b_iv[0] > thr_p06:
            st = "FAIL"
            p06_fail += 1
        else:
            st = "UNCERTAIN"
        p06_details[str(seed)] = {
            "C_mod_1000_iv": iv_pack(c1["C_mod_iv"][0], c1["C_mod_iv"][1]),
            "domain_guard_ok": dom_ok,
            "beta_bdry_1000_iv": iv_pack(b_iv[0], b_iv[1]),
            "seed_status": st,
        }
    p06_status = "CONFIRMED" if p06_pass >= 2 else ("FALSIFIED" if p06_fail >= 2 else "NOT_TESTED")

    recomputed = {
        "R40-P02": {"status": p02_status, "pass": p02_pass, "fail": p02_fail, "per_seed": p02_details},
        "R40-P03": {"status": p03_status, "pass": p03_pass, "fail": p03_fail, "per_seed": p03_details},
        "R40-P04": {"status": p04_status, "pass": p04_pass, "fail": p04_fail, "per_seed": p04_details},
        "R40-P05": {"status": p05_status, "pass": p05_pass, "fail": p05_fail, "per_seed": p05_details},
        "R40-P06": {"status": p06_status, "pass": p06_pass, "fail": p06_fail, "per_seed": p06_details},
    }

    matches_map: dict[str, bool] = {}
    for pid in ["R40-P02", "R40-P03", "R40-P04", "R40-P05", "R40-P06"]:
        matches_map[pid] = bool(recomputed[pid]["status"] == s41_official["exploration"][pid]["status"])

    report = {
        "schema_version": "1.0",
        "audit_task": "F01_ROUND40_RECERTIFIED_SCORECARD_CROSSCHECK",
        "source_sprint41_grams_sha256": sha256_file(S41_GPU_DIR / "checkpoint_module_grams.npz"),
        "source_sprint41_tangent_sha256": sha256_file(S41_GPU_DIR / "checkpoint_tangent_responses.json"),
        "source_official_scorecard_sha256": sha256_file(S41_SCORECARD),
        "recomputed_from_scratch": True,
        "all_36_qp_exact_kkt_gate_passed": all(v["dual_regret_formal_gate_passed"] for v in certs.values()),
        "official_verdicts": {pid: s41_official["exploration"][pid]["status"] for pid in matches_map},
        "recomputed_verdicts": {pid: recomputed[pid]["status"] for pid in matches_map},
        "per_prediction_match": matches_map,
        "recomputed_matches_official": all(matches_map.values()),
        "details": recomputed,
    }
    return report, certs


def run_tasks_f02_f03_f04_f05_f06(
    s41_certs: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    """Tasks F02, F03, F04, F05, F06 on Sprint 41 (36 QP) + Sprint 42 (32 QP & Canonical Functional Grams)."""
    s42_npz_path = S42_GPU_DIR / "checkpoint_param_and_func_grams.npz"
    s42_npz = np.load(s42_npz_path)
    s42_npz_sha = sha256_file(s42_npz_path)
    s42_old_certs = json.loads((S42_CPU_DIR / "gradient_span_certificates.json").read_text(encoding="utf-8"))["checkpoints"]
    s42_official = json.loads(S42_SCORECARD.read_text(encoding="utf-8"))

    models = [
        (5338, "REF"),
        (5338, "DEEP"),
        (5339, "REF"),
        (5339, "DEEP"),
    ]
    steps = [1000, 2000]

    s42_certs: dict[str, dict[str, Any]] = {}
    canonical_grams: dict[str, dict[str, Any]] = {}
    f03_diffs: dict[str, Any] = {}
    max_diff_k_em = Fraction(0)
    max_diff_k_t = Fraction(0)

    for seed, arch in models:
        for step in steps:
            ck = f"seed_{seed}_{arch}_step{step}"
            g_full = s42_npz[f"{ck}_G_full"]
            g_mods = {mn: s42_npz[f"{ck}_G_{mn}"] for mn in MOD_NAMES}
            s42_certs[ck] = exact_dual_regret_with_strict_kkt_gate(g_full, g_mods)

            # Task F03: Canonical Rational Gram — rationalize each module BEFORE summing
            k_e_q = sym_mat_q(s42_npz[f"{ck}_K_EMBED_LN"])
            k_m_q = sym_mat_q(s42_npz[f"{ck}_K_MLP"])
            k_a_q = sym_mat_q(s42_npz[f"{ck}_K_ATTN"])
            w_em_q = raw_mat_f64_to_q(s42_npz[f"{ck}_W_EMBED_LN_T_W_MLP"])
            k_em_q = mat_add_q(k_e_q, k_m_q)
            k_t_q = mat_add_q(k_em_q, k_a_q)
            k_s_q = mat_add_q(k_em_q, mat_add_q(w_em_q, mat_transpose_q(w_em_q)))

            g_e_q = sym_mat_q(g_mods["EMBED_LN"])
            g_m_q = sym_mat_q(g_mods["MLP"])
            g_a_q = sym_mat_q(g_mods["ATTN"])
            g_s_q = mat_add_q(g_e_q, g_m_q)

            # Compare against float64-summed-then-rationalized version
            k_em_old_f64 = 0.5 * ((s42_npz[f"{ck}_K_EMBED_LN"] + s42_npz[f"{ck}_K_MLP"]) + (s42_npz[f"{ck}_K_EMBED_LN"] + s42_npz[f"{ck}_K_MLP"]).T)
            k_t_old_f64 = 0.5 * ((k_em_old_f64 + s42_npz[f"{ck}_K_ATTN"]) + (k_em_old_f64 + s42_npz[f"{ck}_K_ATTN"]).T)
            diff_em = mat_max_abs_diff_q(k_em_q, mat_f64_to_q(k_em_old_f64))
            diff_t = mat_max_abs_diff_q(k_t_q, mat_f64_to_q(k_t_old_f64))
            if diff_em > max_diff_k_em:
                max_diff_k_em = diff_em
            if diff_t > max_diff_k_t:
                max_diff_k_t = diff_t

            # Verify PSD of Canonical Rational Grams
            k_em_psd = check_rational_psd_ldlt_fixed(k_em_q)
            k_a_psd = check_rational_psd_ldlt_fixed(k_a_q)
            k_t_psd = check_rational_psd_ldlt_fixed(k_t_q)
            k_s_psd = check_rational_psd_ldlt_fixed(k_s_q)

            canonical_grams[ck] = {
                "K_E": k_e_q,
                "K_M": k_m_q,
                "K_A": k_a_q,
                "K_EM": k_em_q,
                "K_T": k_t_q,
                "K_S": k_s_q,
                "G_S": g_s_q,
                "G_A": g_a_q,
                "K_EM_f64": np.array([[float(x) for x in row] for row in k_em_q], dtype=np.float64),
                "K_T_f64": np.array([[float(x) for x in row] for row in k_t_q], dtype=np.float64),
                "psd_ok": bool(k_em_psd and k_a_psd and k_t_psd and k_s_psd),
            }
            f03_diffs[ck] = {
                "max_abs_diff_K_EM_vs_f64sum": float(diff_em),
                "max_abs_diff_K_T_vs_f64sum": float(diff_t),
                "canonical_K_EM_psd": k_em_psd,
                "canonical_K_A_psd": k_a_psd,
                "canonical_K_T_psd": k_t_psd,
                "canonical_K_S_psd": k_s_psd,
            }

    # --- Task F02 summary across all 68 QPs (36 S41 + 32 S42) ---
    qp_records: dict[str, Any] = {}
    total_qps = 0
    formal_qps = 0
    exact_kkt_qps = 0
    strict_spd_qps = 0
    for tag, cmap in [("sprint41", s41_certs), ("sprint42", s42_certs)]:
        for ck, cert in sorted(cmap.items()):
            rec_key = f"{tag}:{ck}"
            f_formal = bool(cert["full_qp"]["certificate_tier"] == "FORMAL_INTERVAL_CERTIFIED")
            f_kkt = bool(cert["full_qp"]["exact_rational_kkt_certified"])
            f_spd = bool(cert["full_strict_spd"])
            total_qps += 1
            formal_qps += int(f_formal)
            exact_kkt_qps += int(f_kkt)
            strict_spd_qps += int(f_spd)

            mod_rec: dict[str, Any] = {}
            for mn in MOD_NAMES:
                m_formal = bool(cert["mod_qps"][mn]["certificate_tier"] == "FORMAL_INTERVAL_CERTIFIED")
                m_kkt = bool(cert["mod_qps"][mn]["exact_rational_kkt_certified"])
                m_spd = bool(cert["mod_strict_spd"][mn])
                total_qps += 1
                formal_qps += int(m_formal)
                exact_kkt_qps += int(m_kkt)
                strict_spd_qps += int(m_spd)
                mod_rec[mn] = {
                    "formal_interval": m_formal,
                    "exact_rational_kkt": m_kkt,
                    "strict_spd_unique_minimizer": m_spd,
                    "min_eig_f64": cert["mod_min_eig_f64"][mn],
                }
            qp_records[rec_key] = {
                "dual_regret_formal_gate_passed": cert["dual_regret_formal_gate_passed"],
                "full": {
                    "formal_interval": f_formal,
                    "exact_rational_kkt": f_kkt,
                    "strict_spd_unique_minimizer": f_spd,
                    "min_eig_f64": cert["full_min_eig_f64"],
                },
                "modules": mod_rec,
            }

    f02_f03_report = {
        "schema_version": "1.0",
        "audit_tasks": ["F02_EXACT_KKT_TIER_SEPARATION", "F03_CANONICAL_RATIONAL_GRAM"],
        "f02_qp_summary": {
            "total_qps": total_qps,
            "sprint41_qps": 36,
            "sprint42_qps": 32,
            "formal_interval_count": formal_qps,
            "exact_rational_kkt_gate_passed_count": exact_kkt_qps,
            "strict_spd_unique_minimizer_count": strict_spd_qps,
            "all_68_exact_kkt_passed": bool(exact_kkt_qps == 68 and formal_qps == 68),
            "all_17_checkpoints_dual_regret_gate_passed": all(
                v["dual_regret_formal_gate_passed"] for v in qp_records.values()
            ),
        },
        "f02_per_checkpoint": qp_records,
        "f03_canonical_functional_gram": {
            "source_npz_sha256": s42_npz_sha,
            "construction_rule": "Convert K_E, K_M, K_A, W_E^T W_M to exact Fraction FIRST, then K_EM^Q = K_E^Q + K_M^Q, K_T^Q = K_EM^Q + K_A^Q, K_S^Q = K_EM^Q + W_EM^Q + (W_EM^Q)^T.",
            "all_8_canonical_psd_ok": all(v["psd_ok"] for v in canonical_grams.values()),
            "max_abs_diff_K_EM_vs_f64sum": float(max_diff_k_em),
            "max_abs_diff_K_T_vs_f64sum": float(max_diff_k_t),
            "per_checkpoint": f03_diffs,
        },
    }

    # --- Task F04: Exact rational threshold verification for R41-P02 & R41-P05 ---
    f04_p02_hits: list[str] = []
    f04_p02_details: dict[str, Any] = {}
    f04_p05_pass = 0
    f04_p05_fail = 0
    f04_p05_details: dict[str, Any] = {}

    for seed, arch in models:
        ck = f"seed_{seed}_{arch}_step2000"
        cert = s42_certs[ck]
        cg = canonical_grams[ck]
        p_star_q = cert["p_star_q"]
        if p_star_q is None:
            raise RuntimeError(f"Missing exact rational p* for {ck}")

        num_em = quad_q(cg["K_EM"], p_star_q)
        den_t = quad_q(cg["K_T"], p_star_q)
        num_a = quad_q(cg["K_A"], p_star_q)
        if den_t <= 0:
            raise RuntimeError(f"Non-positive denominator p*^T K_T p* for {ck}")

        q_s_exact = num_em / den_t
        q_a_exact = num_a / den_t
        qs_ge_095 = bool(q_s_exact >= Fraction(95, 100))

        # Squared inequality without sqrt: (p*^T K_S p*)(p*^T G_A p*) >= 9 (p*^T G_S p*)(p*^T K_A p*)
        ks_val = quad_q(cg["K_S"], p_star_q)
        ga_val = quad_q(cg["G_A"], p_star_q)
        gs_val = quad_q(cg["G_S"], p_star_q)
        ka_val = num_a
        denom_pos = bool(gs_val > 0 and ka_val > 0 and ga_val > 0 and ks_val > 0)
        lhs_sq = ks_val * ga_val
        rhs_sq = Fraction(9, 1) * gs_val * ka_val
        t_sq_ge_9 = bool(denom_pos and lhs_sq >= rhs_sq)
        t_ratio_sq_float = float(lhs_sq / (gs_val * ka_val)) if (gs_val > 0 and ka_val > 0) else float("nan")

        p02_ok = bool(qs_ge_095 and t_sq_ge_9)
        if p02_ok:
            f04_p02_hits.append(ck)

        f04_p02_details[ck] = {
            "q_S_exact_float": float(q_s_exact),
            "q_S_ge_95_100": qs_ge_095,
            "T_S_over_A_sq_exact_float": t_ratio_sq_float,
            "T_S_over_A_float_approx": math.sqrt(t_ratio_sq_float) if t_ratio_sq_float >= 0 else float("nan"),
            "positive_denominators_verified": denom_pos,
            "squared_inequality_T2_ge_9_verified": t_sq_ge_9,
            "model_pass": p02_ok,
        }

        # R41-P05: R_mod^Q > 1e-6, q_A(p*) <= 5/100, R_A^Q / R_mod^Q >= 40/100
        r_mod_q = cert["R_mod_q"]
        r_a_q = cert["R_A_q"]
        if r_mod_q is None or r_a_q is None:
            raise RuntimeError(f"Missing exact R_mod_q / R_A_q for {ck}")
        r_mod_guard = bool(r_mod_q > Fraction(1, 10**6))
        qa_le_005 = bool(q_a_exact <= Fraction(5, 100))
        ra_share_q = r_a_q / r_mod_q if r_mod_q > 0 else Fraction(0)
        ra_ge_040 = bool(r_mod_guard and ra_share_q >= Fraction(40, 100))
        p05_ok = bool(r_mod_guard and qa_le_005 and ra_ge_040)
        if p05_ok:
            f04_p05_pass += 1
        else:
            f04_p05_fail += 1
        f04_p05_details[ck] = {
            "R_mod_exact_float": float(r_mod_q),
            "R_mod_gt_1e6": r_mod_guard,
            "q_A_exact_float": float(q_a_exact),
            "q_A_le_5_100": qa_le_005,
            "R_A_share_exact_float": float(ra_share_q),
            "R_A_share_ge_40_100": ra_ge_040,
            "model_pass": p05_ok,
        }

    p02_has_ref = any("_REF_" in h for h in f04_p02_hits)
    p02_has_deep = any("_DEEP_" in h for h in f04_p02_hits)
    f04_p02_status = "CONFIRMED" if (len(f04_p02_hits) >= 3 and p02_has_ref and p02_has_deep) else "FALSIFIED"
    f04_p05_status = "CONFIRMED" if f04_p05_pass >= 3 else "FALSIFIED"

    # --- Task F05: Exact Rational Witness Certificates on Canonical Rational Gram ---
    witnesses: list[dict[str, Any]] = []
    f05_p03_fail_count = 0
    f05_p04_witness_count = 0

    for seed, arch in models:
        ck = f"seed_{seed}_{arch}_step2000"
        cg = canonical_grams[ck]
        old_cp = s42_old_certs[ck]

        # 1) Simplex upper witness (R41-P03: threshold < 90/100)
        u_w_f64 = old_cp["q_min_Delta"]["upper_witness"]
        # Convert to exact rational simplex vector (non-negative, sum == 1)
        u_raw_q = [f64_to_q(max(0.0, float(x))) for x in u_w_f64]
        s_u = sum(u_raw_q, Fraction(0))
        if s_u <= 0:
            raise RuntimeError(f"Zero simplex witness for {ck}")
        u_q = [x / s_u for x in u_raw_q]
        if sum(u_q, Fraction(0)) != Fraction(1) or any(x < 0 for x in u_q):
            raise RuntimeError(f"Invalid simplex witness for {ck}")

        num_u = quad_q(cg["K_EM"], u_q)
        den_u = quad_q(cg["K_T"], u_q)
        ratio_u = num_u / den_u
        thr_p03 = Fraction(90, 100)
        rel_p03_lt = bool(ratio_u < thr_p03)
        if rel_p03_lt:
            f05_p03_fail_count += 1
        witnesses.append({
            "checkpoint": ck,
            "prediction_id": "R41-P03",
            "coefficient_domain": "SIMPLEX",
            "rational_coefficients": [q_str(x) for x in u_q],
            "simplex_sum_exact_one": bool(sum(u_q, Fraction(0)) == Fraction(1)),
            "all_nonnegative": all(x >= 0 for x in u_q),
            "numerator_exact": q_str(num_u),
            "denominator_exact": q_str(den_u),
            "ratio_exact": q_str(ratio_u),
            "ratio_float_approx": float(ratio_u),
            "threshold_exact": "90/100",
            "relation": "ratio < 90/100",
            "threshold_relation_verified": rel_p03_lt,
            "source_gram_sha256": s42_npz_sha,
        })

        # 2) Signed span counterexample witness (R41-P04: threshold <= 80/100)
        ce = old_cp["signed_span_ce"]
        if ce is not None and ce.get("witness_p") is not None:
            p_raw_q = [f64_to_q(float(x)) for x in ce["witness_p"]]
            norm_sq_q = sum((x * x for x in p_raw_q), Fraction(0))
            if norm_sq_q <= 0:
                raise RuntimeError(f"Zero signed witness for {ck}")
            num_s = quad_q(cg["K_EM"], p_raw_q)
            den_s = quad_q(cg["K_T"], p_raw_q)
            tr_kt_q = sum((cg["K_T"][i][i] for i in range(8)), Fraction(0))
            # Scale-invariant denominator guard: (p^T K_T p) / ||p||_2^2 >= 1e-12 Tr(K_T)
            den_guard_ok = bool(den_s * Fraction(10**12, 1) >= tr_kt_q * norm_sq_q)
            ratio_s = num_s / den_s
            thr_p04 = Fraction(80, 100)
            rel_p04_le = bool(den_guard_ok and ratio_s <= thr_p04)
            if rel_p04_le:
                f05_p04_witness_count += 1
            witnesses.append({
                "checkpoint": ck,
                "prediction_id": "R41-P04",
                "coefficient_domain": "SIGNED_SPAN",
                "rational_coefficients": [q_str(x) for x in p_raw_q],
                "l2_norm_sq_exact": q_str(norm_sq_q),
                "l2_norm_float_approx": math.sqrt(float(norm_sq_q)),
                "denominator_guard_verified": den_guard_ok,
                "numerator_exact": q_str(num_s),
                "denominator_exact": q_str(den_s),
                "ratio_exact": q_str(ratio_s),
                "ratio_float_approx": float(ratio_s),
                "threshold_exact": "80/100",
                "relation": "ratio <= 80/100",
                "threshold_relation_verified": rel_p04_le,
                "source_gram_sha256": s42_npz_sha,
            })

    f05_p03_status = "FALSIFIED" if f05_p03_fail_count >= 2 else "NOT_TESTED"
    f05_p04_status = "CONFIRMED" if f05_p04_witness_count >= 1 else "FALSIFIED"

    f05_report = {
        "schema_version": "1.0",
        "audit_task": "F05_FINAL_FUNCTIONAL_WITNESS_CERTIFICATES",
        "source_gram_sha256": s42_npz_sha,
        "canonical_rational_gram_used": True,
        "r41_p03_simplex_counterexample_count_lt_090": f05_p03_fail_count,
        "r41_p03_recomputed_status": f05_p03_status,
        "r41_p04_signed_counterexample_count_le_080": f05_p04_witness_count,
        "r41_p04_recomputed_status": f05_p04_status,
        "witnesses": witnesses,
    }

    # --- Task F06: Exact Fraction interval difference propagation for R41-P06 ---
    # First certify q_min^Delta [L_Delta, U_Delta] directly on Canonical Rational Gram for all 8 CPs
    canon_qmin_iv: dict[str, tuple[Fraction, Fraction]] = {}
    for seed, arch in models:
        for step in steps:
            ck = f"seed_{seed}_{arch}_step{step}"
            cg = canonical_grams[ck]
            old_cp = s42_old_certs[ck]
            # Verify rational PSD lower bound L_exact on Canonical Rational Gram:
            # (1 - L) K_EM^Q - L K_A^Q >= 0
            l_cand = Fraction(old_cp["q_min_Delta"]["interval"]["lo_exact"])
            # Check PSD on Canonical Rational Gram; if needed, step down by 1e-12
            def make_h(alpha: Fraction) -> list[list[Fraction]]:
                one_m = Fraction(1) - alpha
                return [
                    [one_m * cg["K_EM"][i][j] - alpha * cg["K_A"][i][j] for j in range(8)]
                    for i in range(8)
                ]

            if not check_rational_psd_ldlt_fixed(make_h(l_cand)):
                # Back off by tiny exact rational step if float64 sum rounding changed pivot
                step_back = Fraction(1, 10**12)
                for _ in range(100):
                    l_cand = max(Fraction(0), l_cand - step_back)
                    if check_rational_psd_ldlt_fixed(make_h(l_cand)):
                        break
                if not check_rational_psd_ldlt_fixed(make_h(l_cand)):
                    raise RuntimeError(f"Failed canonical rational PSD lower bound for {ck}")

            # Upper bound from simplex witness evaluated on Canonical Rational Gram
            u_raw_q = [f64_to_q(max(0.0, float(x))) for x in old_cp["q_min_Delta"]["upper_witness"]]
            s_u = sum(u_raw_q, Fraction(0))
            u_q = [x / s_u for x in u_raw_q]
            u_exact = quad_q(cg["K_EM"], u_q) / quad_q(cg["K_T"], u_q)
            if l_cand > u_exact:
                raise RuntimeError(f"Canonical q_min^Delta inverted for {ck}: {float(l_cand)} > {float(u_exact)}")
            canon_qmin_iv[ck] = (l_cand, u_exact)

    f06_pass = 0
    f06_fail = 0
    f06_uncertain = 0
    f06_details: dict[str, Any] = {}
    thr_dq = Fraction(10, 100)
    thr_dr = Fraction(20, 100)

    for seed, arch in models:
        mkey = f"seed_{seed}_{arch}"
        ck1 = f"{mkey}_step1000"
        ck2 = f"{mkey}_step2000"
        dq_diff_iv = iv_sub(canon_qmin_iv[ck2], canon_qmin_iv[ck1])
        dq_abs_iv = iv_abs(dq_diff_iv)

        dr_diff_iv = iv_sub(s42_certs[ck2]["R_mean_iv"], s42_certs[ck1]["R_mean_iv"])
        dr_abs_iv = iv_abs(dr_diff_iv)

        dq_cert_pass = bool(dq_abs_iv[1] <= thr_dq)
        dq_cert_fail = bool(dq_abs_iv[0] > thr_dq)
        dr_cert_pass = bool(dr_abs_iv[0] >= thr_dr)
        dr_cert_fail = bool(dr_abs_iv[1] < thr_dr)

        if dq_cert_pass and dr_cert_pass:
            mst = "PASS"
            f06_pass += 1
        elif dq_cert_fail or dr_cert_fail:
            mst = "FAIL"
            f06_fail += 1
        else:
            mst = "UNCERTAIN"
            f06_uncertain += 1

        f06_details[mkey] = {
            "q_min_Delta_1000_iv": iv_pack(canon_qmin_iv[ck1][0], canon_qmin_iv[ck1][1]),
            "q_min_Delta_2000_iv": iv_pack(canon_qmin_iv[ck2][0], canon_qmin_iv[ck2][1]),
            "delta_q_min_iv": iv_pack(dq_diff_iv[0], dq_diff_iv[1]),
            "abs_delta_q_min_iv": iv_pack(dq_abs_iv[0], dq_abs_iv[1]),
            "R_mean_1000_iv": iv_pack(s42_certs[ck1]["R_mean_iv"][0], s42_certs[ck1]["R_mean_iv"][1]),
            "R_mean_2000_iv": iv_pack(s42_certs[ck2]["R_mean_iv"][0], s42_certs[ck2]["R_mean_iv"][1]),
            "delta_R_mean_iv": iv_pack(dr_diff_iv[0], dr_diff_iv[1]),
            "abs_delta_R_mean_iv": iv_pack(dr_abs_iv[0], dr_abs_iv[1]),
            "model_status": mst,
        }

    f06_status = "CONFIRMED" if f06_pass >= 2 else ("FALSIFIED" if f06_fail >= 3 else "NOT_TESTED")

    recomputed_r41 = {
        "R41-P02": f04_p02_status,
        "R41-P03": f05_p03_status,
        "R41-P04": f05_p04_status,
        "R41-P05": f04_p05_status,
        "R41-P06": f06_status,
    }
    official_r41 = {pid: s42_official["exploration"][pid]["status"] for pid in recomputed_r41}
    r41_matches = {pid: bool(recomputed_r41[pid] == official_r41[pid]) for pid in recomputed_r41}

    f04_f06_report = {
        "schema_version": "1.0",
        "audit_tasks": ["F04_EXACT_RATIONAL_P02_P05", "F06_EXACT_FRACTION_INTERVAL_P06"],
        "source_gram_sha256": s42_npz_sha,
        "source_official_scorecard_sha256": sha256_file(S42_SCORECARD),
        "official_verdicts": official_r41,
        "recomputed_verdicts": recomputed_r41,
        "per_prediction_match": r41_matches,
        "all_recomputed_match_official": all(r41_matches.values()),
        "f04_R41_P02": {
            "status": f04_p02_status,
            "hits": f04_p02_hits,
            "per_model": f04_p02_details,
        },
        "f04_R41_P05": {
            "status": f04_p05_status,
            "pass": f04_p05_pass,
            "fail": f04_p05_fail,
            "per_model": f04_p05_details,
        },
        "f06_R41_P06": {
            "status": f06_status,
            "pass": f06_pass,
            "fail": f06_fail,
            "uncertain": f06_uncertain,
            "per_model": f06_details,
        },
    }
    return f02_f03_report, f04_f06_report, f05_report, canonical_grams


def run_optional_task_f08_support_scan(
    canonical_grams: dict[str, dict[str, Any]],
    t_start: float,
) -> dict[str, Any]:
    """Optional Task F08/F09: Numerical 255-support generalized eigenvalue scan (NOT a formal proof)."""
    remaining = HARD_BUDGET_SEC - (time.perf_counter() - t_start)
    if remaining < OPTIONAL_MIN_REMAINING_SEC:
        return {
            "schema_version": "1.0",
            "audit_task": "F08_OPTIONAL_255_SUPPORT_SCAN",
            "executed": False,
            "reason": f"Skipped due to remaining budget {remaining:.2f}s < {OPTIONAL_MIN_REMAINING_SEC}s",
        }

    t0 = time.perf_counter()
    per_cp: dict[str, Any] = {}
    timed_out = False

    for ck, cg in sorted(canonical_grams.items()):
        if (HARD_BUDGET_SEC - (time.perf_counter() - t_start)) < 20.0:
            timed_out = True
            break
        k_em = cg["K_EM_f64"]
        k_t = cg["K_T_f64"]
        best_val = 2.0
        best_p: list[float] | None = None
        best_mask = 0
        valid_support_hits = 0

        for mask in range(1, 256):
            idx = [i for i in range(8) if (mask >> i) & 1]
            sub_em = k_em[np.ix_(idx, idx)]
            sub_t = k_t[np.ix_(idx, idx)]
            if len(idx) == 1:
                den = float(sub_t[0, 0])
                if den > 1e-15:
                    val = float(sub_em[0, 0]) / den
                    valid_support_hits += 1
                    if val < best_val:
                        best_val = val
                        best_mask = mask
                        p_vec = np.zeros(8, dtype=np.float64)
                        p_vec[idx[0]] = 1.0
                        best_p = p_vec.tolist()
                continue

            # Ensure sub_t is numerically positive definite before eigh
            eig_t = np.linalg.eigvalsh(sub_t)
            if float(eig_t[0]) <= 1e-14 * max(1.0, float(eig_t[-1])):
                continue
            vals, vecs = eigh(sub_em, sub_t)
            for j in range(len(idx)):
                v = vecs[:, j]
                # Check if all entries have same sign (strictly interior or boundary of sub-simplex)
                if np.all(v >= -1e-12) and np.max(v) > 1e-12:
                    v_pos = np.maximum(v, 0.0)
                    s = float(np.sum(v_pos))
                    if s > 0:
                        v_pos = v_pos / s
                        den = float(v_pos @ sub_t @ v_pos)
                        if den > 1e-15:
                            val = float(v_pos @ sub_em @ v_pos) / den
                            valid_support_hits += 1
                            if val < best_val:
                                best_val = val
                                best_mask = mask
                                p_vec = np.zeros(8, dtype=np.float64)
                                for pos_i, orig_i in enumerate(idx):
                                    p_vec[orig_i] = float(v_pos[pos_i])
                                best_p = p_vec.tolist()
                elif np.all(v <= 1e-12) and np.min(v) < -1e-12:
                    v_pos = np.maximum(-v, 0.0)
                    s = float(np.sum(v_pos))
                    if s > 0:
                        v_pos = v_pos / s
                        den = float(v_pos @ sub_t @ v_pos)
                        if den > 1e-15:
                            val = float(v_pos @ sub_em @ v_pos) / den
                            valid_support_hits += 1
                            if val < best_val:
                                best_val = val
                                best_mask = mask
                                p_vec = np.zeros(8, dtype=np.float64)
                                for pos_i, orig_i in enumerate(idx):
                                    p_vec[orig_i] = float(v_pos[pos_i])
                                best_p = p_vec.tolist()

        # Also evaluate best_p on Canonical Rational Gram to make it an exact upper bound!
        exact_upper_f64 = None
        if best_p is not None:
            pq_raw = [f64_to_q(max(0.0, float(x))) for x in best_p]
            sp = sum(pq_raw, Fraction(0))
            pq = [x / sp for x in pq_raw]
            exact_upper_f64 = float(quad_q(cg["K_EM"], pq) / quad_q(cg["K_T"], pq))

        per_cp[ck] = {
            "numerical_min_q_S_over_255_supports": best_val,
            "exact_rational_eval_of_best_witness": exact_upper_f64,
            "best_support_mask": best_mask,
            "best_support_size": int(bin(best_mask).count("1")),
            "valid_support_eigenvector_hits": valid_support_hits,
            "best_p_simplex": best_p,
        }

    # Diagnostic reference for R41-P06 (purely numerical, does NOT alter official NOT_TESTED verdict)
    p06_diag: dict[str, Any] = {}
    if not timed_out:
        for seed, arch in [(5338, "REF"), (5338, "DEEP"), (5339, "REF"), (5339, "DEEP")]:
            mkey = f"seed_{seed}_{arch}"
            v1 = per_cp[f"{mkey}_step1000"]["exact_rational_eval_of_best_witness"]
            v2 = per_cp[f"{mkey}_step2000"]["exact_rational_eval_of_best_witness"]
            p06_diag[mkey] = {
                "num_min_step1000": v1,
                "num_min_step2000": v2,
                "abs_diff_diagnostic": abs(v2 - v1) if (v1 is not None and v2 is not None) else None,
            }

    return {
        "schema_version": "1.0",
        "audit_task": "F08_OPTIONAL_255_SUPPORT_SCAN",
        "status_disclaimer": "DIAGNOSTIC_NUMERICAL_ONLY_NOT_FORMAL_PROOF (official R41-P06 verdict remains NOT_TESTED)",
        "executed": True,
        "timed_out": timed_out,
        "elapsed_sec": time.perf_counter() - t0,
        "per_checkpoint": per_cp,
        "p06_numerical_diagnostic_reference": p06_diag,
    }


def build_task_f07_f10_claim_manifest() -> dict[str, Any]:
    """Tasks F07 & F10: Functional evaluation scope clarification + Novelty Audit Claim Freeze N01..N10."""
    def ev_entry(rel_path: str) -> dict[str, str]:
        p = REPO_ROOT / rel_path
        if not p.exists():
            raise RuntimeError(f"Missing primary evidence file for manifest: {rel_path}")
        return {"path": rel_path, "sha256": sha256_file(p)}

    claims = [
        {
            "claim_id": "N01",
            "title": "Architectural Support Separation in Pre-Projection Masked Bias-Free Attention",
            "ledger_ids": ["SPECTRA-D-M74", "SPECTRA-D-M75", "SPECTRA-D-M76", "SPECTRA-D-M77", "SPECTRA-D-C21"],
            "sprints": ["Sprint 39", "Sprint 40", "Sprint 41", "Sprint 42"],
            "evidence_class": "FORMAL_STRUCTURAL_IDENTITY_AND_EXACT_VERIFICATION",
            "novelty_status": "NOT_AUDITED",
            "primary_evidence": [
                ev_entry("results/sprint39/round38_full_scorecard.json"),
                ev_entry("results/sprint40/round39_full_scorecard.json"),
                ev_entry("results/sprint41/round40_full_scorecard.json"),
                ev_entry("results/sprint42/round41_full_scorecard.json"),
            ],
            "validity_conditions": "Bias-free QKV/output projection multi-head attention with pre-projection singleton head masks m = e_h; yields exact G^(A) = diag(a_0..a_7) (max_attn_offdiag == 0.0 across all 21 checkpoints in Sprints 39-42) and closed-form ATTN common-descent margin Gamma_A = (sum a_h^{-1})^{-1/2}.",
            "counterexamples_or_boundaries": "Does not hold if attention output projection has bias or if masks are applied post-projection across shared weights.",
            "prohibited_generalizations": "Do not extrapolate to standard unmasked multi-head attention or biased attention layers without re-deriving cross-head coupling.",
        },
        {
            "claim_id": "N02",
            "title": "Mean vs Optimal Common-Descent Direction (Simplex QP & R_mean Erosion)",
            "ledger_ids": ["SPECTRA-D-M68", "SPECTRA-D-M69", "SPECTRA-D-M70", "SPECTRA-D-E63", "SPECTRA-D-E68"],
            "sprints": ["Sprint 39", "Sprint 40", "Sprint 41", "Sprint 42"],
            "evidence_class": "FORMAL_INTERVAL_CERTIFIED_EMPIRICAL_CONTRAST",
            "novelty_status": "NOT_AUDITED",
            "primary_evidence": [
                ev_entry("results/sprint39/round38_full_scorecard.json"),
                ev_entry("results/sprint40/round39_full_scorecard.json"),
                ev_entry("results/sprint41/round40_full_scorecard.json"),
                ev_entry("results/sprint42/round41_full_scorecard.json"),
            ],
            "validity_conditions": "Equal-weight gradient average u = (1/8)1 is not universally inefficient at Step 1000 (Sprint 40 R39-P05 FALSIFIED: 0/4 <= 0.50), but R_mean erodes between Step 1000 and Step 2000 on 2/3 REF seeds in Sprint 41 (R40-P05 CONFIRMED) and turns negative (-0.8899) on seed_5338_DEEP_step2000 in Sprint 42.",
            "counterexamples_or_boundaries": "Seed-dependent trajectory: seed_5337_REF (Sprint 41) and seed_5339_REF/DEEP (Sprint 42) show R_mean increases from Step 1000 to Step 2000.",
            "prohibited_generalizations": "Do not claim monotonic R_mean decline across all seeds or architectures.",
        },
        {
            "claim_id": "N03",
            "title": "Module Dual-Regret Decomposition (Uniform-Regret & Quadratic-Boundary Identities)",
            "ledger_ids": ["SPECTRA-D-M79", "SPECTRA-D-M81", "SPECTRA-D-M82", "SPECTRA-D-M83", "SPECTRA-D-E66", "SPECTRA-D-E69"],
            "sprints": ["Sprint 40", "Sprint 41", "Sprint 42"],
            "evidence_class": "EXACT_ALGEBRAIC_IDENTITY_AND_68_OF_68_EXACT_KKT",
            "novelty_status": "NOT_AUDITED",
            "primary_evidence": [
                ev_entry("results/sprint41/round40_full_scorecard.json"),
                ev_entry("results/sprint42/probe_d/sprint41_recertification_audit.json"),
                ev_entry("results/sprint42/probe_d/gradient_span_certificates.json"),
            ],
            "validity_conditions": "For any additive PSD module Gram decomposition G = sum_m G^(m), sum_m [F_m(u)-F_m(p_m*)] = D_U + Gamma_*^2 C_mod and F_m(p*)-F_m(p_m*) = Q_m + L_m with Q_m >= 0, L_m >= 0. Verified with 68/68 Exact Rational KKT across Sprints 41-42; interior curvature dominates at Step 1000 (beta_bdry <= 0.30 on 3/3 Sprint 41 seeds and 4/4 Sprint 42 models).",
            "counterexamples_or_boundaries": "beta_bdry is undefined when total regret R_mod == 0 and tier-restricted if minimizers are non-unique.",
            "prohibited_generalizations": "Do not claim boundary regret is always zero; positive beta_bdry up to 0.2261 occurs.",
        },
        {
            "claim_id": "N04",
            "title": "Optimal-Direction Shared-Layer Functional Dominance Across REF and DEEP",
            "ledger_ids": ["SPECTRA-D-M80", "SPECTRA-D-M84", "SPECTRA-D-M85", "SPECTRA-D-M88", "SPECTRA-D-E60", "SPECTRA-D-E64", "SPECTRA-D-E70"],
            "sprints": ["Sprint 40", "Sprint 41", "Sprint 42"],
            "evidence_class": "EXACT_RATIONAL_THRESHOLD_CERTIFIED",
            "novelty_status": "NOT_AUDITED",
            "primary_evidence": [
                ev_entry("results/sprint40/round39_full_scorecard.json"),
                ev_entry("results/sprint42/round41_full_scorecard.json"),
                ev_entry("results/sprint42/probe_d/mixture_and_role_asymmetry_results.json"),
            ],
            "validity_conditions": "Evaluated on the 8 singleton masks x 256 inputs = 2,048-dim functional tangent space. At the exact KKT optimal mixture p* at Step 2000, 4/4 models across REF (2L x 4H) and DEEP (4L x 2H) satisfy q_S(p*) >= 0.95 (0.9569..0.9887) AND T_{S/A}(p*) >= 3.0 (3.3169..5.2340), verified via exact rational squared inequality T^2 >= 9.",
            "counterexamples_or_boundaries": "Scope is 8-singleton functional tangent energy at fixed architectures (d_model=64, Task_X); full-mask response is excluded from K_m.",
            "prohibited_generalizations": "Do not claim shared dominance holds uniformly over all linear combinations of singleton gradients (refuted by N05).",
        },
        {
            "claim_id": "N05",
            "title": "Direction-Selective Functional Dominance (Simplex & Signed-Span Counterexamples)",
            "ledger_ids": ["SPECTRA-D-M86", "SPECTRA-D-M87", "SPECTRA-D-E71", "SPECTRA-D-E72"],
            "sprints": ["Sprint 42"],
            "evidence_class": "EXACT_RATIONAL_WITNESS_CERTIFIED",
            "novelty_status": "NOT_AUDITED",
            "primary_evidence": [
                ev_entry("results/sprint42/round41_full_scorecard.json"),
                ev_entry("results/sprint42/probe_d/gradient_span_certificates.json"),
                ev_entry("results/sprint42_colab/probe_d/checkpoint_param_and_func_grams.npz"),
            ],
            "validity_conditions": "Shared dominance is direction-selective, NOT uniform over Delta_8 or R^8: R41-P03 (q_min^Delta >= 0.90) is FALSIFIED by exact rational simplex witnesses on 2/4 models (5338_REF: 0.8489, 5339_REF: 0.8986), and R41-P04 (signed span q_S(p) <= 0.80) is CONFIRMED on 4/4 models (0.6527, 0.5796, 0.4988, 0.0874).",
            "counterexamples_or_boundaries": "Even on DEEP models where U_Delta >= 0.90 (0.9179, 0.9366), signed combinations drop q_S(p) as low as 0.0874 via destructive shared-layer interference.",
            "prohibited_generalizations": "Do not claim q_S(p) >= 0.90 everywhere on the gradient cone or linear span.",
        },
        {
            "claim_id": "N06",
            "title": "Functional-Geometric Role Asymmetry (FGRA) of Attention",
            "ledger_ids": ["SPECTRA-D-M89", "SPECTRA-D-E73"],
            "sprints": ["Sprint 42"],
            "evidence_class": "EXACT_RATIONAL_THRESHOLD_CERTIFIED",
            "novelty_status": "NOT_AUDITED",
            "primary_evidence": [
                ev_entry("results/sprint42/round41_full_scorecard.json"),
                ev_entry("results/sprint42/probe_d/mixture_and_role_asymmetry_results.json"),
            ],
            "validity_conditions": "At Step 2000 under R_mod > 1e-6, 3/4 models (5338_REF, 5338_DEEP, 5339_REF) exhibit simultaneous tiny Attention functional tangent share q_A(p*) <= 0.05 (0.0113..0.0431) and large Attention dual-regret share R_A / R_mod >= 0.40 (0.5033..0.8118).",
            "counterexamples_or_boundaries": "Non-universal: seed_5339_DEEP_step2000 has q_A(p*) = 0.0147 <= 0.05 but R_A / R_mod = 0.1653 < 0.40.",
            "prohibited_generalizations": "Do not claim Attention always carries >= 40% of module dual regret across all seeds/depths.",
        },
        {
            "claim_id": "N07",
            "title": "Temporal Decoupling Limits (Absolute vs Relative Regret & Unresolved q_min^Delta Stability)",
            "ledger_ids": ["SPECTRA-D-E66", "SPECTRA-D-E67", "SPECTRA-D-E74"],
            "sprints": ["Sprint 41", "Sprint 42"],
            "evidence_class": "MIXED_FALSIFIED_AND_NOT_TESTED",
            "novelty_status": "NOT_AUDITED",
            "primary_evidence": [
                ev_entry("results/sprint41/round40_full_scorecard.json"),
                ev_entry("results/sprint42/round41_full_scorecard.json"),
            ],
            "validity_conditions": "While C_mod declines from Step 1000 to 2000 on 2/3 REF seeds (Sprint 41 R40-P03 CONFIRMED), strict trajectory decoupling R40-P04 was FALSIFIED (1/3), and R41-P06 (|Delta q_min^Delta| <= 0.10 with |Delta R_mean| >= 0.20) is formally NOT_TESTED (2/4 fail |Delta R_mean| >= 0.20; 2/4 straddle 0.10 under RATIONAL_PSD bounds).",
            "counterexamples_or_boundaries": "R40-P04 FALSIFIED and R41-P06 NOT_TESTED must remain explicitly preserved as negative/inconclusive boundaries.",
            "prohibited_generalizations": "Do not claim temporal invariance of q_min^Delta or universal trajectory decoupling.",
        },
        {
            "claim_id": "N08",
            "title": "Early Step-500 Shared Dominance & Non-Layer-Aligned Internal Redistribution",
            "ledger_ids": ["SPECTRA-D-M78", "SPECTRA-D-E61", "SPECTRA-D-E62", "SPECTRA-D-E65"],
            "sprints": ["Sprint 40", "Sprint 41"],
            "evidence_class": "CONFIRMED_EARLY_DOMINANCE_AND_FALSIFIED_LAYER_BLOCK",
            "novelty_status": "NOT_AUDITED",
            "primary_evidence": [
                ev_entry("results/sprint40/round39_full_scorecard.json"),
                ev_entry("results/sprint41/round40_full_scorecard.json"),
                ev_entry("results/sprint41_colab/probe_d/checkpoint_tangent_responses.json"),
            ],
            "validity_conditions": "Shared-layer dominance is already established by Step 500 (Sprint 41 R40-P02 CONFIRMED 3/3: q_S = 0.9981..0.9990, T_{S/A} = 7.15..12.48) with strong constructive cross-module tangent interference (Sprint 40 R39-P04 CONFIRMED 4/4: I_tan = +0.6528..+0.9626). Layer-block cosine alignment B_layer >= 0.10 in DEEP was FALSIFIED (R39-P03: 0/2).",
            "counterexamples_or_boundaries": "Layer-block alignment hypothesis B_layer >= 0.10 failed on both DEEP seeds (0.0446, 0.0887).",
            "prohibited_generalizations": "Do not claim heads align preferentially within the same transformer layer in DEEP models.",
        },
        {
            "claim_id": "N09",
            "title": "Exact Rational Certificate Pipeline (LDL^T PSD + Exact Rational KKT + Canonical Grams)",
            "ledger_ids": ["SPECTRA-D-M81", "SPECTRA-D-M82", "SPECTRA-D-M86", "SPECTRA-D-M87"],
            "sprints": ["Sprint 41", "Sprint 42"],
            "evidence_class": "FORMAL_EXACT_RATIONAL_ENGINEERING_ASSET",
            "novelty_status": "NOT_AUDITED",
            "primary_evidence": [
                ev_entry("results/sprint42/probe_d/rational_psd_and_kkt_regression_audit.json"),
                ev_entry("results/sprint42/probe_d/sprint41_recertification_audit.json"),
                ev_entry("results/sprint42/probe_d/gradient_span_certificates.json"),
            ],
            "validity_conditions": "Fixed rational LDL^T PSD checker verified against independent all-principal-minors Bareiss determinant across 7 controls; upgrades Sprint 41 from 5/9 full to 36/36 FORMAL_INTERVAL_CERTIFIED & 36/36 Exact Rational KKT, and certifies 32/32 Sprint 42 QPs (total 68/68 Exact Rational KKT) with zero diagonal regularization.",
            "counterexamples_or_boundaries": "Certificates apply strictly to the recorded float64 Gram matrices converted to exact dyadic rationals; they do not eliminate upstream GPU floating-point forward/JVP discretization (bounded separately by gram_add_err <= 2.22e-16 and jvp_recon_rel <= 1.95e-7).",
            "prohibited_generalizations": "Do not conflate exact rational certification of recorded Grams with exact real-arithmetic certification of neural network training.",
        },
        {
            "claim_id": "N10",
            "title": "SGF Four-Level Integration (Coalition Geometry -> Margin/Decay -> Parameter Gram/Regret -> Functional Tangent Span)",
            "ledger_ids": ["SPECTRA-D-C01", "SPECTRA-D-C02", "SPECTRA-D-M74", "SPECTRA-D-M81", "SPECTRA-D-M84", "SPECTRA-D-M89"],
            "sprints": ["Sprint 10", "Sprint 25", "Sprint 28", "Sprint 39", "Sprint 40", "Sprint 41", "Sprint 42"],
            "evidence_class": "SYNTHESIS_FRAMEWORK_WITH_BOUNDED_SCOPE",
            "novelty_status": "NOT_AUDITED",
            "primary_evidence": [
                ev_entry("results/sprint39/round38_full_scorecard.json"),
                ev_entry("results/sprint40/round39_full_scorecard.json"),
                ev_entry("results/sprint41/round40_full_scorecard.json"),
                ev_entry("results/sprint42/round41_full_scorecard.json"),
            ],
            "validity_conditions": "Connects four empirically verified levels on small masked binary-routing transformers (Task_R / Task_X, 8 heads, d_model=64): (1) coalition sufficient sets & skeleton-hole geometry, (2) selective decay & functional stability, (3) exact rational parameter-space common-descent & module dual regret, and (4) direction-selective functional tangent span & FGRA.",
            "counterexamples_or_boundaries": "All experiments are confined to 256-input synthetic boolean routing tasks with 8-head d_model=64 transformers; multiple hypotheses were falsified along the way (R39-P03, R39-P05, R40-P04, R41-P03) and R41-P06 remains NOT_TESTED.",
            "prohibited_generalizations": "Do not extrapolate to large-scale language models, non-boolean tasks, or unmasked architectures without external validation.",
        },
    ]

    return {
        "schema_version": "1.0",
        "audit_tasks": ["F07_FUNCTIONAL_EVALUATION_SCOPE_CLARIFICATION", "F10_NOVELTY_AUDIT_CLAIM_FREEZE_MANIFEST"],
        "novelty_audit_status": "NOT_AUDITED",
        "publication_status": "FROZEN",
        "f07_functional_evaluation_scope": {
            "functional_gram_space": "8 singleton masks x 256 inputs = 2,048 dimensions (K_E, K_M, K_A in R^{8x8} computed from W_m in R^{2048x8}). The full mask is present in the batched 9-mask forward pass but strictly excluded from K_E, K_M, K_A.",
            "jvp_reconstruction_guard_scope": "Basis JVP linear reconstruction guard (max_jvp_recon_rel = 1.95e-07) compares direct JVP against linear combination of basis JVPs on the module-summed response across 4 fixed calibration directions per checkpoint: uniform, nonuniform, signed, and singleton_basis.",
        },
        "claim_count": len(claims),
        "claims": claims,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    t_start = time.perf_counter()
    AUDITS_DIR.mkdir(parents=True, exist_ok=True)

    # Task F01
    f01_report, s41_certs = run_task_f01_round40_crosscheck()
    write_json(AUDITS_DIR / "round40_recertified_scorecard_crosscheck.json", f01_report)

    # Tasks F02..F06
    f02_f03_report, f04_f06_report, f05_report, canonical_grams = run_tasks_f02_f03_f04_f05_f06(s41_certs)
    write_json(AUDITS_DIR / "canonical_gram_consistency_audit.json", f02_f03_report)
    write_json(AUDITS_DIR / "round41_exact_threshold_crosscheck.json", f04_f06_report)
    write_json(AUDITS_DIR / "final_functional_witness_certificates.json", f05_report)

    # Tasks F07 & F10
    f07_f10_manifest = build_task_f07_f10_claim_manifest()
    write_json(AUDITS_DIR / "final_claim_evidence_manifest.json", f07_f10_manifest)

    # Optional Task F08/F09 (within budget only)
    f08_report = run_optional_task_f08_support_scan(canonical_grams, t_start)
    write_json(AUDITS_DIR / "p06_archived_simplex_support_scan.json", f08_report)

    elapsed_sec = time.perf_counter() - t_start

    # Check mandatory task gates
    mandatory_gates = {
        "F01_round40_recomputed_matches_official": bool(
            f01_report["recomputed_matches_official"] and f01_report["all_36_qp_exact_kkt_gate_passed"]
        ),
        "F02_all_68_qp_exact_kkt_gate_passed": bool(
            f02_f03_report["f02_qp_summary"]["all_68_exact_kkt_passed"]
            and f02_f03_report["f02_qp_summary"]["all_17_checkpoints_dual_regret_gate_passed"]
        ),
        "F03_canonical_rational_grams_all_psd": bool(
            f02_f03_report["f03_canonical_functional_gram"]["all_8_canonical_psd_ok"]
        ),
        "F04_round41_exact_rational_P02_P05_match_official": bool(
            f04_f06_report["per_prediction_match"]["R41-P02"]
            and f04_f06_report["per_prediction_match"]["R41-P05"]
        ),
        "F05_witness_certificates_match_official": bool(
            f04_f06_report["per_prediction_match"]["R41-P03"]
            and f04_f06_report["per_prediction_match"]["R41-P04"]
            and f05_report["r41_p03_simplex_counterexample_count_lt_090"] == 2
            and f05_report["r41_p04_signed_counterexample_count_le_080"] == 4
        ),
        "F06_exact_fraction_interval_P06_match_official": bool(
            f04_f06_report["per_prediction_match"]["R41-P06"]
        ),
        "F07_functional_scope_documented": True,
        "F10_claim_freeze_manifest_10_claims": bool(
            f07_f10_manifest["claim_count"] == 10
            and all(c["novelty_status"] == "NOT_AUDITED" for c in f07_f10_manifest["claims"])
        ),
        "cpu_budget_le_120s": bool(elapsed_sec <= HARD_BUDGET_SEC),
    }
    all_mandatory_pass = all(mandatory_gates.values())

    closure_summary = {
        "schema_version": "1.0",
        "audit_name": "SPECTRA-FINAL-EVIDENCE-CLOSURE-AUDIT",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "execution_mode": "CPU_ONLY_APPEND_ONLY",
        "new_training_updates": 0,
        "new_gpu_runs": 0,
        "diagnostic_perturbations": 0,
        "new_exploration_predictions": 0,
        "elapsed_sec": elapsed_sec,
        "hard_budget_sec": HARD_BUDGET_SEC,
        "mandatory_gates": mandatory_gates,
        "all_mandatory_pass": all_mandatory_pass,
        "optional_f08_executed": bool(f08_report.get("executed", False)),
        "optional_f08_timed_out": bool(f08_report.get("timed_out", False)),
        "generated_audit_files": [
            "audits/round40_recertified_scorecard_crosscheck.json",
            "audits/canonical_gram_consistency_audit.json",
            "audits/round41_exact_threshold_crosscheck.json",
            "audits/final_functional_witness_certificates.json",
            "audits/p06_archived_simplex_support_scan.json",
            "audits/final_claim_evidence_manifest.json",
            "audits/final_evidence_closure_audit.json",
            "audits/exploration_closure_verdict.json",
        ],
    }
    write_json(AUDITS_DIR / "final_evidence_closure_audit.json", closure_summary)

    verdict = {
        "schema_version": "1.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "exploration_phase": "CLOSED_FOR_NOVELTY_AUDIT" if all_mandatory_pass else "BLOCKED_AUDIT_FAILURE",
        "sprint43_new_gpu_experiment": "NO_GO" if all_mandatory_pass else "HOLD",
        "novelty_audit_ready": all_mandatory_pass,
        "publication_status": "FROZEN",
        "novelty_status": "NOT_AUDITED",
        "all_mandatory_gates_pass": all_mandatory_pass,
        "elapsed_sec": elapsed_sec,
    }
    write_json(AUDITS_DIR / "exploration_closure_verdict.json", verdict)

    print(
        f"[SPECTRA-CLOSURE-AUDIT] Done in {elapsed_sec:.2f}s | "
        f"all_mandatory_pass={all_mandatory_pass} | "
        f"F01_match={f01_report['recomputed_matches_official']} | "
        f"F02_kkt={f02_f03_report['f02_qp_summary']['exact_rational_kkt_gate_passed_count']}/68 | "
        f"F04_F06_match={f04_f06_report['all_recomputed_match_official']} | "
        f"F08_exec={f08_report.get('executed', False)}"
    )
    if not all_mandatory_pass:
        raise RuntimeError(f"Mandatory closure audit gates failed: {mandatory_gates}")


if __name__ == "__main__":
    main()
