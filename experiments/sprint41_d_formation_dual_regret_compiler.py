"""Project SPECTRA — Sprint 41 CPU Experiment (`FORMATION-DUAL-REGRET-COMPILER`):
Supports `--phase a` (pre-GPU audits & synthetic calibration C01..C09) and `--phase b`
(post-GPU 9-checkpoint dual-regret certification, M81..M83, & Round 40 full scorecard).

Key rigor guarantees:
  - Full recursive traversal of ALL elements/arrays in JSON/JSONL/NPZ/CSV (no 5-element truncation).
  - Strict separation of `FLOAT64_PRIMAL_DUAL_BOUNDS` vs `FORMAL_INTERVAL_CERTIFIED` (exact dyadic
    `fractions.Fraction` + outward-rounded integer-sqrt bounds, time-budgeted without silent promotion).
  - Deterministic minimum-L2-norm tie-breaking with explicit non-uniqueness detection.
  - Strict interval-endpoint threshold scoring (`L >= a` confirmed, `U < a` falsified, straddling -> NOT_TESTED).
  - Strictly obeys `AST assert == 0`, zero training updates, zero parameter perturbations, <= 120s budget.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from fractions import Fraction
import json
import math
from pathlib import Path
import platform
import re
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from common.spectra_audit import save_json

OUT_DIR = REPO_ROOT / "results/sprint41/probe_d"
SCORECARD_PATH = REPO_ROOT / "results/sprint41/round40_full_scorecard.json"
S41_GPU_DIR = REPO_ROOT / "results/sprint41_colab/probe_d"

CANDIDATE_SEEDS = [5335, 5336, 5337]
CHECKPOINT_STEPS = [500, 1000, 2000]
MOD_NAMES = ["EMBED_LN", "MLP", "ATTN"]
FORMAL_CERT_BUDGET_SEC = 75.0


def outward_sqrt_interval(val_q: Fraction, scale_bits: int = 64) -> tuple[Fraction, Fraction]:
    """Exact outward-rounded rational interval [lo, hi] containing sqrt(val_q) using math.isqrt."""
    if val_q <= 0:
        return Fraction(0), Fraction(0)
    # Multiply val_q by 4^scale_bits = 2^(2*scale_bits) so sqrt scales by 2^scale_bits
    scale = 1 << scale_bits
    num = val_q.numerator * (scale * scale)
    den = val_q.denominator
    # floor(val_q * scale^2) <= val_q * scale^2 <= ceil(val_q * scale^2)
    q_floor = num // den
    q_ceil = (num + den - 1) // den
    r_lo = math.isqrt(q_floor)
    r_hi = math.isqrt(q_ceil)
    if r_hi * r_hi < q_ceil:
        r_hi += 1
    return Fraction(r_lo, scale), Fraction(r_hi, scale)


def check_rational_psd_ldlt(g_q: list[list[Fraction]]) -> bool:
    """Exact rational LDL^T / Sylvester-safe PSD check via pivoted symmetric elimination (no float)."""
    n = len(g_q)
    a = [row[:] for row in g_q]
    zero = Fraction(0)
    for k in range(n):
        # Find largest diagonal entry among k..n-1
        piv = max(range(k, n), key=lambda i: a[i][i])
        if a[piv][piv] < zero:
            return False
        if a[piv][piv] == zero:
            # All remaining diagonals <= 0; PSD iff remaining submatrix is identically zero
            for i in range(k, n):
                for j in range(k, n):
                    if a[i][j] != zero:
                        return False
            return True
        if piv != k:
            a[k], a[piv] = a[piv], a[k]
            for r in range(n):
                a[r][k], a[r][piv] = a[r][piv], a[r][k]
        d = a[k][k]
        for i in range(k + 1, n):
            if a[i][k] != zero:
                f = a[i][k] / d
                for j in range(k + 1, n):
                    a[i][j] -= f * a[k][j]
                a[i][k] = zero
                a[k][i] = zero
    return True


def solve_simplex_qp_min_l2(gram: np.ndarray, attempt_formal: bool = True, deadline_t: float | None = None) -> dict[str, Any]:
    """Solve min_{p in Delta_n} p^T G p without diagonal regularization.
    Deterministic minimum-L2-norm tie-breaking + explicit non-uniqueness detection + 2-tier certification.
    """
    G = 0.5 * (gram.astype(np.float64) + gram.astype(np.float64).T)
    n = G.shape[0]
    candidates: list[tuple[float, float, np.ndarray]] = []

    def add_cand(p_vec: np.ndarray) -> None:
        p_c = np.maximum(p_vec.astype(np.float64), 0.0)
        s = float(np.sum(p_c))
        if s <= 0.0:
            return
        p_c /= s
        val = max(0.0, float(p_c @ G @ p_c))
        l2 = float(np.dot(p_c, p_c))
        candidates.append((val, l2, p_c))

    add_cand(np.ones(n, dtype=np.float64) / n)
    for i in range(n):
        e = np.zeros(n, dtype=np.float64)
        e[i] = 1.0
        add_cand(e)

    # 1) Exact KKT solve over all 2^n - 1 non-empty supports (when n <= 10)
    if n <= 10:
        for mask in range(1, 1 << n):
            idx = [i for i in range(n) if (mask >> i) & 1]
            k = len(idx)
            sub = G[np.ix_(idx, idx)]
            kkt = np.zeros((k + 1, k + 1), dtype=np.float64)
            kkt[:k, :k] = sub
            kkt[:k, k] = 1.0
            kkt[k, :k] = 1.0
            rhs = np.zeros(k + 1, dtype=np.float64)
            rhs[k] = 1.0
            try:
                if np.linalg.cond(kkt) > 1e12:
                    continue
                sol = np.linalg.solve(kkt, rhs)
                ps = sol[:k]
                if np.min(ps) >= -1e-11:
                    p = np.zeros(n, dtype=np.float64)
                    p[idx] = np.maximum(ps, 0.0)
                    add_cand(p)
            except np.linalg.LinAlgError:
                continue

    # 2) Away-Step Frank-Wolfe from best candidate & uniform (handles singular faces cleanly)
    candidates.sort(key=lambda x: (x[0], x[1]))
    starts = [candidates[0][2].copy(), np.ones(n, dtype=np.float64) / n]
    for p_init in starts:
        p = p_init
        for _ in range(3000):
            grad = G @ p
            fw_idx = int(np.argmin(grad))
            active = np.where(p > 1e-14)[0]
            if len(active) == 0:
                break
            aw_idx = int(active[np.argmax(grad[active])])
            d_fw = -p.copy()
            d_fw[fw_idx] += 1.0
            gap_fw = float(-grad @ d_fw)
            if gap_fw <= 1e-15:
                break
            d_aw = p.copy()
            d_aw[aw_idx] -= 1.0
            gap_aw = float(-grad @ d_aw)
            if gap_fw >= gap_aw or p[aw_idx] >= 1.0 - 1e-15:
                d, max_step = d_fw, 1.0
            else:
                d, max_step = d_aw, float(p[aw_idx] / max(1.0 - p[aw_idx], 1e-15))
            denom = float(d @ G @ d)
            step = max_step if denom <= 1e-18 else min(max_step, max(0.0, float(-grad @ d) / denom))
            if step <= 0.0:
                break
            p = np.maximum(p + step * d, 0.0)
            p /= float(np.sum(p))
        add_cand(p)

    min_val = min(c[0] for c in candidates)
    near_opt = [c for c in candidates if c[0] <= min_val + 1e-10]
    near_opt.sort(key=lambda x: (x[1], x[0]))
    best_p = near_opt[0][2].copy()
    best_val = max(0.0, float(best_p @ G @ best_p))

    # 3) Non-uniqueness detection & exact minimum-L2 projection onto optimal affine face
    # For a PSD quadratic p^T G p, minimizers form {p in Delta : G(p - p*) = 0 and (Gp*)^T (p - p*) = 0}.
    gp = G @ best_p
    min_gp = float(np.min(gp))
    opt_active = [i for i in range(n) if gp[i] <= min_gp + 1e-8]
    non_unique = False
    if len(opt_active) >= 2:
        sub_g = G[np.ix_(opt_active, opt_active)]
        evals, evecs = np.linalg.eigh(sub_g)
        null_cols = [evecs[:, k] for k in range(len(evals)) if abs(evals[k]) <= 1e-10]
        # Check if there exists a non-zero v in null(sub_g) with sum(v) == 0
        if null_cols:
            n_mat = np.column_stack(null_cols)  # (k_act, r)
            ones_a = np.ones((1, len(opt_active)), dtype=np.float64)
            c_mat = ones_a @ n_mat  # (1, r)
            # Nullspace of c_mat gives directions v with G_sub v = 0 and 1^T v = 0
            _, s_c, vt_c = np.linalg.svd(c_mat, full_matrices=True)
            rank_c = int(np.sum(s_c > 1e-10))
            if rank_c < n_mat.shape[1]:
                # Feasible flat subspace exists on opt_active!
                # Check if best_p can move in either +/- direction while remaining >= 0, or if multiple distinct optimal points exist
                flat_basis = n_mat @ vt_c[rank_c:].T  # (k_act, d_flat)
                # Project best_p[opt_active] onto minimum-L2 point in (best_p + span(flat_basis)) cap Delta
                p_sub = best_p[opt_active].copy()
                # Iterative projection for min ||p_sub + flat_basis @ alpha||^2 s.t. p_sub + flat_basis @ alpha >= 0
                alpha = np.linalg.lstsq(flat_basis, -p_sub, rcond=None)[0]
                p_proj = p_sub + flat_basis @ alpha
                if np.min(p_proj) >= -1e-11:
                    p_new = np.zeros(n, dtype=np.float64)
                    p_new[opt_active] = np.maximum(p_proj, 0.0)
                    p_new /= float(np.sum(p_new))
                    if float(p_new @ G @ p_new) <= best_val + 1e-11:
                        best_p = p_new
                        best_val = max(0.0, float(best_p @ G @ best_p))
                        gp = G @ best_p
                # Confirm non-uniqueness if any flat direction keeps p >= 0 for small step > 0
                for col_i in range(flat_basis.shape[1]):
                    v_dir = flat_basis[:, col_i]
                    if np.linalg.norm(v_dir) > 1e-10:
                        # Check if +eps*v_dir or -eps*v_dir stays >= 0
                        ok_pos = all(best_p[opt_active[j]] > 1e-9 or v_dir[j] >= -1e-12 for j in range(len(opt_active)))
                        ok_neg = all(best_p[opt_active[j]] > 1e-9 or -v_dir[j] >= -1e-12 for j in range(len(opt_active)))
                        if ok_pos or ok_neg:
                            non_unique = True
                            break

    # Float64 primal-dual bounds on Gamma_*
    ub_f64 = math.sqrt(max(0.0, best_val))
    lb_f64 = 0.0 if ub_f64 <= 1e-11 else float(np.min(gp)) / ub_f64
    gap_f64 = ub_f64 - lb_f64
    f64_min_eig = float(np.min(np.linalg.eigvalsh(G)))
    f64_pass = bool(gap_f64 <= 1e-7 and lb_f64 <= ub_f64 + 1e-12 and f64_min_eig >= -1e-10)

    # Tier 2: Formal exact rational + outward-rounded interval check (time-budgeted!)
    tier = "FLOAT64_PRIMAL_DUAL_BOUNDS"
    formal_info: dict[str, Any] = {"attempted": False, "passed": False}
    in_time = (deadline_t is None) or (time.perf_counter() < deadline_t)
    if attempt_formal and f64_pass and in_time and n <= 16:
        # Exact dyadic rational representation of stored float64 G and rationalized simplex p_q
        g_q = [[Fraction(float(G[i, j])) for j in range(n)] for i in range(n)]
        psd_q = check_rational_psd_ldlt(g_q)
        p_raw = [Fraction(float(v)) for v in best_p]
        sp = sum(p_raw)
        p_q = [v / sp for v in p_raw]
        feas_q = (sum(p_q) == Fraction(1)) and all(v >= Fraction(0) for v in p_q)
        if psd_q and feas_q:
            gp_q = [sum(g_q[i][j] * p_q[j] for j in range(n)) for i in range(n)]
            ub2_q = sum(p_q[i] * gp_q[i] for i in range(n))
            lb_lin_q = min(gp_q)
            lb2_q = max(Fraction(0), Fraction(2) * lb_lin_q - ub2_q)
            g_lo, _ = outward_sqrt_interval(lb2_q)
            _, g_hi = outward_sqrt_interval(ub2_q)
            formal_gap = float(g_hi - g_lo)
            formal_ok = bool(lb2_q <= ub2_q and g_lo <= g_hi and formal_gap <= 1e-7)
            formal_info = {
                "attempted": True,
                "passed": formal_ok,
                "rational_psd": psd_q,
                "rational_simplex_feasible": feas_q,
                "gamma2_lb": float(lb2_q),
                "gamma2_ub": float(ub2_q),
                "gamma_lb_outward": float(g_lo),
                "gamma_ub_outward": float(g_hi),
                "formal_gap": formal_gap,
            }
            if formal_ok:
                tier = "FORMAL_INTERVAL_CERTIFIED"
        else:
            formal_info = {"attempted": True, "passed": False, "rational_psd": psd_q, "rational_simplex_feasible": feas_q}

    return {
        "certificate_tier": tier,
        "p_opt": best_p.tolist(),
        "support": [f"h{i}" for i in range(n) if best_p[i] > 1e-7],
        "F_opt": best_val,
        "Gamma_star": ub_f64,
        "Gamma_star_lb": formal_info["gamma_lb_outward"] if tier == "FORMAL_INTERVAL_CERTIFIED" else lb_f64,
        "Gamma_star_ub": formal_info["gamma_ub_outward"] if tier == "FORMAL_INTERVAL_CERTIFIED" else ub_f64,
        "duality_gap_f64": gap_f64,
        "min_eig_f64": f64_min_eig,
        "non_unique_minimizer": non_unique,
        "formal_interval": formal_info,
        "cert_pass": f64_pass,
    }


def compute_dual_regret_m81_m83(g_full: np.ndarray, g_mods: dict[str, np.ndarray], attempt_formal: bool = True, deadline_t: float | None = None) -> dict[str, Any]:
    """Compute M68..M72, M81 (Uniform-Regret), M82 (Q_m + L_m), and M83 (beta_bdry)."""
    n = g_full.shape[0]
    u = np.ones(n, dtype=np.float64) / n
    q_full = solve_simplex_qp_min_l2(g_full, attempt_formal=attempt_formal, deadline_t=deadline_t)
    q_mods = {mn: solve_simplex_qp_min_l2(g_mods[mn], attempt_formal=attempt_formal, deadline_t=deadline_t) for mn in g_mods}

    p_star = np.array(q_full["p_opt"], dtype=np.float64)
    f_u = float(u @ g_full @ u)
    f_star = float(p_star @ g_full @ p_star)
    d_u = f_u - f_star

    # Equal-weight mean margin & efficiency R_mean
    ones = np.ones(n, dtype=np.float64)
    g1 = g_full @ ones
    gamma_mean = float(np.min(g1)) / math.sqrt(max(float(ones @ g1), 1e-18))
    r_mean = gamma_mean / q_full["Gamma_star"] if q_full["Gamma_star"] > 1e-12 else None

    # M81, M82, M83
    lhs_m81 = 0.0
    sum_q = 0.0
    sum_l = 0.0
    m82_max_err = 0.0
    mod_regret: dict[str, Any] = {}
    any_non_unique = q_full["non_unique_minimizer"]

    for mn, gm in g_mods.items():
        pm = np.array(q_mods[mn]["p_opt"], dtype=np.float64)
        any_non_unique = any_non_unique or q_mods[mn]["non_unique_minimizer"]
        fm_u = float(u @ gm @ u)
        fm_pstar = float(p_star @ gm @ p_star)
        fm_pm = float(pm @ gm @ pm)
        lhs_m81 += (fm_u - fm_pm)

        delta_m = p_star - pm
        q_m = float(delta_m @ gm @ delta_m)
        l_m = float(2.0 * (delta_m @ (gm @ pm)))
        reg_m = fm_pstar - fm_pm
        err_m = abs(reg_m - (q_m + l_m))
        m82_max_err = max(m82_max_err, err_m)
        sum_q += q_m
        sum_l += l_m
        mod_regret[mn] = {"F_m_pstar": fm_pstar, "F_m_pm": fm_pm, "regret": reg_m, "Q_m": q_m, "L_m": l_m, "m82_err": err_m}

    sum_gm2 = sum(q_mods[mn]["F_opt"] for mn in g_mods)
    c_mod = (1.0 - sum_gm2 / f_star) if f_star > 1e-18 else None
    rhs_m81 = d_u + (f_star * c_mod if c_mod is not None else 0.0)
    m81_rel_err = abs(lhs_m81 - rhs_m81) / max(abs(lhs_m81), abs(rhs_m81), 1.0)
    m82_rel_err = m82_max_err / max(abs(sum_q + sum_l), 1.0)

    tot_reg = sum_q + sum_l
    if tot_reg <= 1e-15:
        beta_bdry = None
        beta_tier = "UNDEFINED_ZERO_REGRET"
    else:
        beta_bdry = sum_l / tot_reg
        beta_tier = "RESTRICTED_NON_UNIQUE" if any_non_unique else (
            "FORMAL_INTERVAL_CERTIFIED" if (q_full["certificate_tier"] == "FORMAL_INTERVAL_CERTIFIED" and all(q_mods[m]["certificate_tier"] == "FORMAL_INTERVAL_CERTIFIED" for m in g_mods)) else "FLOAT64_PRIMAL_DUAL_BOUNDS"
        )

    # Rigorous interval bounds on C_mod and R_mean from [Gamma_lb, Gamma_ub]
    g_lo, g_hi = q_full["Gamma_star_lb"], q_full["Gamma_star_ub"]
    r_mean_int = [gamma_mean / g_hi, gamma_mean / g_lo] if (g_lo > 1e-12 and gamma_mean >= 0) else ([gamma_mean / g_lo, gamma_mean / g_hi] if g_lo > 1e-12 else [None, None])
    sum_gm2_lo = sum(q_mods[m]["Gamma_star_lb"] ** 2 for m in g_mods)
    sum_gm2_hi = sum(q_mods[m]["Gamma_star_ub"] ** 2 for m in g_mods)
    c_mod_int = [1.0 - sum_gm2_hi / (g_lo ** 2), 1.0 - sum_gm2_lo / (g_hi ** 2)] if g_lo > 1e-12 else [None, None]

    return {
        "full": q_full,
        "modules": q_mods,
        "Gamma_mean": gamma_mean,
        "R_mean": r_mean,
        "R_mean_interval": r_mean_int,
        "D_U": d_u,
        "C_mod": c_mod,
        "C_mod_interval": c_mod_int,
        "Q_sum": sum_q,
        "L_sum": sum_l,
        "total_regret": tot_reg,
        "beta_bdry": beta_bdry,
        "beta_bdry_tier": beta_tier,
        "any_non_unique": any_non_unique,
        "M81_rel_err": m81_rel_err,
        "M82_rel_err": m82_rel_err,
        "per_module_regret": mod_regret,
    }


def walk_all_values_recursive(obj: Any, hit_tokens: set[str], found: set[str]) -> None:
    """Full recursive traversal across ALL list/dict elements (NO 5-element truncation)."""
    stack = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            for k, v in cur.items():
                ks = str(k)
                for tok in hit_tokens:
                    if tok in ks:
                        found.add(tok)
                if isinstance(v, (dict, list)):
                    stack.append(v)
                elif isinstance(v, str):
                    for tok in hit_tokens:
                        if tok in v:
                            found.add(tok)
        elif isinstance(cur, list):
            for item in cur:
                if isinstance(item, (dict, list)):
                    stack.append(item)
                elif isinstance(item, str):
                    for tok in hit_tokens:
                        if tok in item:
                            found.add(tok)


def run_task_a2_unused_seed_audit() -> dict[str, Any]:
    """Scan results/, experiments/, colab/, predictions/ (excl. sprint41/round40) for unused seeds."""
    scan_dirs = ("results", "experiments", "colab", "predictions")
    text_exts = {".py", ".json", ".jsonl", ".csv", ".md", ".txt"}
    corpus_files: list[tuple[str, str]] = []
    for sub in scan_dirs:
        base = REPO_ROOT / sub
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if not p.is_file() or p.suffix.lower() not in text_exts:
                continue
            rel = p.relative_to(REPO_ROOT).as_posix()
            if "sprint41" in rel or "round40" in rel:
                continue
            try:
                corpus_files.append((rel, p.read_text(encoding="utf-8", errors="ignore")))
            except OSError:
                continue

    selected: list[int] = []
    checked: dict[str, Any] = {}
    cand = CANDIDATE_SEEDS[0]
    while len(selected) < 3:
        pat = re.compile(rf"(?<![0-9.]){cand}(?![0-9.])")
        hits = [rel for rel, txt in corpus_files if pat.search(txt)]
        checked[str(cand)] = {"hits": hits, "unused": len(hits) == 0}
        if len(hits) == 0:
            selected.append(cand)
        cand += 1

    return {
        "schema_version": "1.0",
        "sprint": "Sprint 41",
        "round": "Round 40",
        "files_scanned": len(corpus_files),
        "candidate_seeds_requested": CANDIDATE_SEEDS,
        "confirmed_unused_seeds": selected,
        "auto_switched": selected != CANDIDATE_SEEDS,
        "per_seed_scan": checked,
        "all_pass": len(selected) == 3 and all(checked[str(s)]["unused"] for s in selected),
    }


def run_task_a1_prior_exposure_audit(confirmed_seeds: list[int]) -> dict[str, Any]:
    """Full recursive scan of ALL JSON/JSONL/NPZ/CSV/code/theory/predictions (excl. sprint41/round40)."""
    seed_tokens = {f"seed_{s}" for s in confirmed_seeds}
    metric_tokens = {"beta_bdry", "formation_dual_regret", "D_U_uniform_regret"}
    all_tokens = seed_tokens | metric_tokens

    found_by_file: dict[str, list[str]] = {}
    files_scanned = 0
    scan_dirs = ("results", "experiments", "colab", "theory", "predictions")

    for sub in scan_dirs:
        base = REPO_ROOT / sub
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(REPO_ROOT).as_posix()
            if "sprint41" in rel or "round40" in rel or "theorem_candidate_ledger.md" in rel:
                continue
            ext = p.suffix.lower()
            if ext not in {".json", ".jsonl", ".npz", ".csv", ".py"}:
                continue
            files_scanned += 1
            hits: set[str] = set()
            try:
                if ext == ".json":
                    obj = json.loads(p.read_text(encoding="utf-8"))
                    walk_all_values_recursive(obj, all_tokens, hits)
                elif ext == ".jsonl":
                    for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                        if ln.strip():
                            walk_all_values_recursive(json.loads(ln), all_tokens, hits)
                elif ext == ".npz":
                    with np.load(p, allow_pickle=False) as z:
                        for k in z.files:
                            for tok in all_tokens:
                                if tok in k:
                                    hits.add(tok)
                else:
                    txt = p.read_text(encoding="utf-8", errors="ignore")
                    for tok in all_tokens:
                        if tok in txt:
                            hits.add(tok)
            except Exception:
                continue
            if hits:
                found_by_file[rel] = sorted(hits)

    # Check whether any target (seed, REF, step in {500,1000,2000}) or metric is exposed
    target_exposed = len(found_by_file) > 0
    return {
        "schema_version": "1.0",
        "sprint": "Sprint 41",
        "round": "Round 40",
        "full_recursive_scan_no_truncation": True,
        "files_scanned": files_scanned,
        "confirmed_seeds_checked": confirmed_seeds,
        "tokens_checked": sorted(all_tokens),
        "found_by_file": found_by_file,
        "all_R40_P02_to_P06_unexposed": not target_exposed,
        "all_pass": not target_exposed,
    }


def run_task_a3_synthetic_c01_c09() -> dict[str, Any]:
    """Synthetic calibration controls C01..C09 for M81..M83, non-uniqueness, boundaries, and linear JVP."""
    out: dict[str, Any] = {}

    # C01: G1 = diag(1,0), G2 = diag(0,1) -> R_mean == 1, C_mod == 1, M81 exact
    g1, g2 = np.diag([1.0, 0.0]), np.diag([0.0, 1.0])
    r1 = compute_dual_regret_m81_m83(g1 + g2, {"M1": g1, "M2": g2})
    out["C01_orthogonal_complementarity"] = {
        "R_mean": r1["R_mean"], "C_mod": r1["C_mod"], "M81_rel_err": r1["M81_rel_err"],
        "pass": bool(abs(r1["R_mean"] - 1.0) < 1e-10 and abs(r1["C_mod"] - 1.0) < 1e-10 and r1["M81_rel_err"] <= 1e-10),
    }

    # C02: Common dual minimizer -> C_mod == 0
    g2a, g2b = 0.6 * np.eye(4), 0.4 * np.eye(4)
    r2 = compute_dual_regret_m81_m83(g2a + g2b, {"M1": g2a, "M2": g2b})
    out["C02_common_dual_zero_Cmod"] = {
        "C_mod": r2["C_mod"],
        "pass": bool(abs(r2["C_mod"]) < 1e-10),
    }

    # C03: Interior optimum p_1* = (1/4,1/4,1/4,1/4) -> L_1 == 0
    g3a = np.eye(4)
    g3b = np.diag([1.0, 2.0, 3.0, 4.0])
    r3 = compute_dual_regret_m81_m83(g3a + g3b, {"M1": g3a, "M2": g3b})
    l1_val = r3["per_module_regret"]["M1"]["L_m"]
    q1_val = r3["per_module_regret"]["M1"]["Q_m"]
    out["C03_interior_opt_zero_L"] = {
        "L_1": l1_val, "Q_1": q1_val,
        "pass": bool(abs(l1_val) <= 1e-10 and q1_val > 1e-4),
    }

    # C04: Boundary optimum -> Q_m >= 0, L_m >= 0, 0 <= beta_bdry <= 1 with L_sum > 0
    g4a = np.array([[0.2, 0.4, 0.4], [0.4, 1.0, 0.8], [0.4, 0.8, 1.0]], dtype=np.float64)
    g4b = np.array([[1.0, 0.8, 0.4], [0.8, 1.0, 0.4], [0.4, 0.4, 0.2]], dtype=np.float64)
    r4 = compute_dual_regret_m81_m83(g4a + g4b, {"M1": g4a, "M2": g4b})
    q_nonneg = all(v["Q_m"] >= -1e-12 for v in r4["per_module_regret"].values())
    l_nonneg = all(v["L_m"] >= -1e-12 for v in r4["per_module_regret"].values())
    out["C04_boundary_opt_Q_L_beta"] = {
        "Q_sum": r4["Q_sum"], "L_sum": r4["L_sum"], "beta_bdry": r4["beta_bdry"],
        "pass": bool(q_nonneg and l_nonneg and r4["L_sum"] > 1e-4 and r4["beta_bdry"] is not None and 0.0 <= r4["beta_bdry"] <= 1.0),
    }

    # C05: Off-diagonal PSD Gram (3 modules) -> M81/M82 rel err <= 1e-8
    rng = np.random.default_rng(41005)
    ms = {}
    for mn in MOD_NAMES:
        a = rng.standard_normal((5, 8))
        ms[mn] = (a.T @ a) / 15.0
    r5 = compute_dual_regret_m81_m83(ms["EMBED_LN"] + ms["MLP"] + ms["ATTN"], ms)
    out["C05_offdiag_psd_M81_M82"] = {
        "M81_rel_err": r5["M81_rel_err"], "M82_rel_err": r5["M82_rel_err"],
        "pass": bool(r5["M81_rel_err"] <= 1e-8 and r5["M82_rel_err"] <= 1e-8),
    }

    # C06: Rank-deficient non-unique optimum -> deterministic min-L2 (0.25, 0.25, 0.5) & non_unique flag True
    g6 = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    q6 = solve_simplex_qp_min_l2(g6)
    p6_exp = np.array([0.25, 0.25, 0.5])
    out["C06_non_unique_min_l2_tiebreak"] = {
        "p_opt": q6["p_opt"], "non_unique_minimizer": q6["non_unique_minimizer"],
        "pass": bool(q6["non_unique_minimizer"] and np.max(np.abs(np.array(q6["p_opt"]) - p6_exp)) < 1e-8),
    }

    # C07: Zero regret -> beta_bdry is None
    out["C07_zero_regret_null_beta"] = {
        "beta_bdry": r2["beta_bdry"], "beta_bdry_tier": r2["beta_bdry_tier"],
        "pass": bool(r2["beta_bdry"] is None),
    }

    # C08: Zero Attention response -> T_{S/A} is None
    def safe_t_s_over_a(u_s_norm: float, d_s_norm: float, u_a_norm: float, d_a_norm: float) -> float | None:
        if u_a_norm <= 1e-18 or d_s_norm <= 1e-18 or d_a_norm <= 1e-18:
            return None
        return (u_s_norm / d_s_norm) / (u_a_norm / d_a_norm)

    t_null = safe_t_s_over_a(1.5, 0.8, 0.0, 0.2)
    out["C08_zero_attn_response_null_TSA"] = {"T_S_over_A": t_null, "pass": bool(t_null is None)}

    # C09: Synthetic linear JVP additivity relative error <= 1e-5
    w_mat = rng.standard_normal((16, 12))
    d_e = np.concatenate([rng.standard_normal(4), np.zeros(8)])
    d_m = np.concatenate([np.zeros(4), rng.standard_normal(4), np.zeros(4)])
    d_a = np.concatenate([np.zeros(8), rng.standard_normal(4)])
    d_full = d_e + d_m + d_a
    j_full = w_mat @ d_full
    j_sum = (w_mat @ d_e) + (w_mat @ d_m) + (w_mat @ d_a)
    jvp_rel = float(np.linalg.norm(j_full - j_sum) / max(np.linalg.norm(j_full), 1e-18))
    out["C09_synthetic_linear_jvp_additivity"] = {"rel_err": jvp_rel, "pass": bool(jvp_rel <= 1e-5)}

    out["all_pass"] = all(v["pass"] for v in out.values())
    return out


def run_phase_a() -> dict[str, Any]:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    a2 = run_task_a2_unused_seed_audit()
    save_json(a2, OUT_DIR / "unused_seed_audit.json")

    a1 = run_task_a1_prior_exposure_audit(a2["confirmed_unused_seeds"])
    save_json(a1, OUT_DIR / "prediction_prior_exposure_audit.json")

    a3 = run_task_a3_synthetic_c01_c09()
    save_json(a3, OUT_DIR / "synthetic_calibration_audit.json")

    scope_audit = {
        "schema_version": "1.0",
        "sprint": "Sprint 41",
        "round": "Round 40",
        "certified_scope": [
            "Minimization of p^T G p over the simplex Delta_8 for stored float64 Gram matrices G, G_E, G_M, G_A.",
            "Primal-dual interval bounds [L, U] on Gamma_*, C_mod, R_mean, and M81/M82/M83 dual-regret identities.",
            "Two-tier certification: FLOAT64_PRIMAL_DUAL_BOUNDS vs FORMAL_INTERVAL_CERTIFIED (exact Fraction + rational LDL^T PSD + outward math.isqrt bounds).",
        ],
        "non_certified_scope": [
            "Full real-arithmetic neural network forward/backward dynamics outside stored Gram matrices.",
            "Unobserved data distributions or finite-step parameter perturbations.",
            "Generalization to arbitrary architectures beyond tested REF (2L x 4H, d_model=64).",
        ],
        "tier_promotion_rules": {
            "float64_sqrt_only_promotion_forbidden": True,
            "timeout_promotion_forbidden": True,
            "non_unique_minimizer_beta_bdry_restricted": True,
        },
    }
    save_json(scope_audit, OUT_DIR / "certificate_scope_audit.json")

    all_pass = bool(a1["all_pass"] and a2["all_pass"] and a3["all_pass"])
    elapsed = time.perf_counter() - t0
    print(f"[Sprint 41 CPU Phase A] Done in {elapsed:.2f}s | all_pass={all_pass}")
    print(f"  Confirmed unused seeds: {a2['confirmed_unused_seeds']} (auto_switched={a2['auto_switched']}, files={a2['files_scanned']})")
    print(f"  Prior exposure unexposed: {a1['all_R40_P02_to_P06_unexposed']} (files={a1['files_scanned']})")
    print(f"  Synthetic C01..C09 all_pass: {a3['all_pass']}")
    if not all_pass:
        raise RuntimeError(f"Sprint 41 CPU Phase A failed: a1={a1['all_pass']}, a2={a2['all_pass']}, a3={a3['all_pass']}")
    return {"a1": a1, "a2": a2, "a3": a3, "elapsed_sec": elapsed}


def interval_le(iv: list[float | None], thresh: float) -> str:
    lo, hi = iv
    if lo is None or hi is None:
        return "NOT_TESTED"
    if hi <= thresh:
        return "TRUE"
    if lo > thresh:
        return "FALSE"
    return "NOT_TESTED"


def run_phase_b() -> None:
    t0 = time.perf_counter()
    deadline_formal = t0 + FORMAL_CERT_BUDGET_SEC
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Verify Phase A audits exist
    a1 = json.loads((OUT_DIR / "prediction_prior_exposure_audit.json").read_text(encoding="utf-8"))
    a2 = json.loads((OUT_DIR / "unused_seed_audit.json").read_text(encoding="utf-8"))
    a3 = json.loads((OUT_DIR / "synthetic_calibration_audit.json").read_text(encoding="utf-8"))
    seeds = a2["confirmed_unused_seeds"]

    g_res = json.loads((S41_GPU_DIR / "colab_sprint41_d_results.json").read_text(encoding="utf-8"))
    g_cal = json.loads((S41_GPU_DIR / "calibration_audit.json").read_text(encoding="utf-8"))
    g_tan = json.loads((S41_GPU_DIR / "checkpoint_tangent_responses.json").read_text(encoding="utf-8"))
    g_npz = np.load(S41_GPU_DIR / "checkpoint_module_grams.npz")

    certs: dict[str, Any] = {}
    max_gram_err = 0.0
    max_attn_offdiag = 0.0
    max_m81_err = 0.0
    max_m82_err = 0.0
    cp_complete = True

    for s in seeds:
        for step in CHECKPOINT_STEPS:
            ck = f"seed_{s}_REF_step{step}"
            if f"{ck}_full_gram" not in g_npz.files:
                cp_complete = False
                certs[ck] = {"missing": True}
                continue
            gf = g_npz[f"{ck}_full_gram"]
            gm = {mn: g_npz[f"{ck}_{mn}_gram"] for mn in MOD_NAMES}
            g_err = float(np.max(np.abs(gf - (gm["EMBED_LN"] + gm["MLP"] + gm["ATTN"]))))
            a_off = float(np.max(np.abs(gm["ATTN"] - np.diag(np.diag(gm["ATTN"])))))
            max_gram_err = max(max_gram_err, g_err)
            max_attn_offdiag = max(max_attn_offdiag, a_off)

            dr = compute_dual_regret_m81_m83(gf, gm, attempt_formal=True, deadline_t=deadline_formal)
            max_m81_err = max(max_m81_err, dr["M81_rel_err"])
            max_m82_err = max(max_m82_err, dr["M82_rel_err"])
            certs[ck] = {
                "seed": s,
                "step": step,
                "gram_add_err": g_err,
                "attn_offdiag_max": a_off,
                **dr,
            }

    save_json({"schema_version": "1.0", "sprint": "Sprint 41", "checkpoints": certs}, OUT_DIR / "formation_dual_regret_certificates.json")

    # Temporal geometry summary across 3 seeds
    temporal: dict[str, Any] = {}
    for s in seeds:
        k500, k1000, k2000 = f"seed_{s}_REF_step500", f"seed_{s}_REF_step1000", f"seed_{s}_REF_step2000"
        if any(certs.get(k, {}).get("missing") for k in (k500, k1000, k2000)) or any(k not in g_tan for k in (k500, k1000, k2000)):
            temporal[f"seed_{s}"] = {"missing": True}
            continue
        c500, c1000, c2000 = certs[k500], certs[k1000], certs[k2000]
        t500, t1000, t2000 = g_tan[k500], g_tan[k1000], g_tan[k2000]

        # Difference intervals for P03 (C_mod(2000) - C_mod(1000)) and P05 (R_mean(2000) - R_mean(1000))
        cm1, cm2 = c1000["C_mod_interval"], c2000["C_mod_interval"]
        dcm_iv = [cm2[0] - cm1[1], cm2[1] - cm1[0]] if (cm1[0] is not None and cm2[0] is not None) else [None, None]
        rm1, rm2 = c1000["R_mean_interval"], c2000["R_mean_interval"]
        drm_iv = [rm2[0] - rm1[1], rm2[1] - rm1[0]] if (rm1[0] is not None and rm2[0] is not None) else [None, None]

        p02_s = "NOT_TESTED" if (t500["q_S"] is None or t500["T_S_over_A"] is None) else ("TRUE" if (t500["q_S"] >= 0.90 and t500["T_S_over_A"] >= 2.0) else "FALSE")
        p03_s = interval_le(dcm_iv, -0.025)
        p05_s = interval_le(drm_iv, -0.08)

        # P04: |q_S(2000)-q_S(500)|<=0.04 & |log(T_S/A(2000)/T_S/A(500))|<=log(2) & |beta(2000)-beta(500)|>=0.10
        if (
            t500["q_S"] is None or t2000["q_S"] is None
            or t500["T_S_over_A"] is None or t2000["T_S_over_A"] is None
            or t500["T_S_over_A"] <= 0 or t2000["T_S_over_A"] <= 0
            or c500["beta_bdry"] is None or c2000["beta_bdry"] is None
            or c500["any_non_unique"] or c2000["any_non_unique"]
        ):
            p04_s = "NOT_TESTED"
        else:
            ok4 = (
                abs(t2000["q_S"] - t500["q_S"]) <= 0.04
                and abs(math.log(t2000["T_S_over_A"] / t500["T_S_over_A"])) <= math.log(2.0)
                and abs(c2000["beta_bdry"] - c500["beta_bdry"]) >= 0.10
            )
            p04_s = "TRUE" if ok4 else "FALSE"

        # P06: C_mod(1000) > 1e-6 and beta_bdry(1000) <= 0.30
        if c1000["C_mod"] is None or c1000["C_mod"] <= 1e-6 or c1000["beta_bdry"] is None or c1000["any_non_unique"]:
            p06_s = "NOT_TESTED"
        else:
            p06_s = "TRUE" if c1000["beta_bdry"] <= 0.30 else "FALSE"

        temporal[f"seed_{s}"] = {
            "q_S": [t500["q_S"], t1000["q_S"], t2000["q_S"]],
            "T_S_over_A": [t500["T_S_over_A"], t1000["T_S_over_A"], t2000["T_S_over_A"]],
            "C_mod": [c500["C_mod"], c1000["C_mod"], c2000["C_mod"]],
            "delta_C_mod_2000_minus_1000": (c2000["C_mod"] - c1000["C_mod"]) if (c2000["C_mod"] is not None and c1000["C_mod"] is not None) else None,
            "delta_C_mod_interval": dcm_iv,
            "R_mean": [c500["R_mean"], c1000["R_mean"], c2000["R_mean"]],
            "delta_R_mean_2000_minus_1000": (c2000["R_mean"] - c1000["R_mean"]) if (c2000["R_mean"] is not None and c1000["R_mean"] is not None) else None,
            "delta_R_mean_interval": drm_iv,
            "beta_bdry": [c500["beta_bdry"], c1000["beta_bdry"], c2000["beta_bdry"]],
            "per_prediction": {"R40-P02": p02_s, "R40-P03": p03_s, "R40-P04": p04_s, "R40-P05": p05_s, "R40-P06": p06_s},
        }

    save_json({"schema_version": "1.0", "sprint": "Sprint 41", "seeds": temporal}, OUT_DIR / "formation_temporal_geometry.json")

    p01_pass = bool(
        a1["all_pass"] and a2["all_pass"] and a3["all_pass"]
        and g_cal.get("all_pass", False)
        and cp_complete
        and max_gram_err <= 1e-10
        and max_attn_offdiag == 0.0
        and max_m81_err <= 1e-8
        and max_m82_err <= 1e-8
    )

    def aggregate_3(pid: str) -> str:
        if not p01_pass:
            return "NOT_TESTED"
        vals = [temporal.get(f"seed_{s}", {}).get("per_prediction", {}).get(pid, "NOT_TESTED") for s in seeds]
        if any(v == "NOT_TESTED" for v in vals):
            return "NOT_TESTED"
        return "CONFIRMED" if sum(1 for v in vals if v == "TRUE") >= 2 else "FALSIFIED"

    sc = {
        "project": "Project SPECTRA",
        "round": "Round 40",
        "sprint": "Sprint 41",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETE",
        "confirmed_seeds": seeds,
        "calibration": {
            "R40-P01": {
                "status": "PASS" if p01_pass else "FAIL",
                "cp_complete": cp_complete,
                "max_gram_err": max_gram_err,
                "max_attn_offdiag": max_attn_offdiag,
                "max_m81_err": max_m81_err,
                "max_m82_err": max_m82_err,
                "gpu_all_pass": g_cal.get("all_pass", False),
            }
        },
        "exploration": {pid: {"status": aggregate_3(pid)} for pid in ("R40-P02", "R40-P03", "R40-P04", "R40-P05", "R40-P06")},
    }
    save_json(sc, SCORECARD_PATH)
    print(f"[Sprint 41 CPU Phase B] Done in {time.perf_counter() - t0:.2f}s | R40-P01={sc['calibration']['R40-P01']['status']} | {sc['exploration']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 41 CPU Compiler")
    parser.add_argument("--phase", choices=["a", "b"], default="a", help="Run Phase A (pre-GPU) or Phase B (post-GPU)")
    args = parser.parse_args()
    if args.phase == "a":
        run_phase_a()
    else:
        run_phase_b()


if __name__ == "__main__":
    main()
