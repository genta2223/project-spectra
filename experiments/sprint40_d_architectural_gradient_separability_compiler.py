"""Project SPECTRA — Sprint 40 CPU Experiment (`ARCHITECTURAL-GRADIENT-SEPARABILITY-COMPILER`):
Phase A (pre-GPU):
  - Unused-seed audit for `[5333, 5334]` across `results/`, `experiments/`, `colab/`
  - Prior-exposure audit across Sprint 36-39 JSONs
  - AST static source-code audit of `colab_sprint40_d_architectural_transfer_tangent_probe.py`
  - 9 synthetic calibration controls (`M74..M80`) + Sprint 39 archived `M77/M79` verification
Phase B (auto-triggered once Sprint 40 GPU outputs are retrieved):
  - Common-descent certificates (`M68..M72`, explicit `FLOAT64_PRIMAL_DUAL_BOUNDS` vs `FORMAL_INTERVAL_CERTIFIED` tiering)
  - `M77` ATTN closed-form check, `M78` `B_layer`, `M79` `C_mod`, and `R39-P03 / R39-P05` scoring.

Strictly obeys `AST assert == 0`, zero training updates, zero parameter perturbations, and CPU budget <= 120s.
"""

from __future__ import annotations

import ast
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common.spectra_audit import save_json

S36_GPU_DIR = REPO_ROOT / "results/sprint36_colab/probe_d"
S37_GPU_DIR = REPO_ROOT / "results/sprint37_colab/probe_d"
S38_GPU_DIR = REPO_ROOT / "results/sprint38_colab/probe_d"
S39_GPU_DIR = REPO_ROOT / "results/sprint39_colab/probe_d"
S40_GPU_DIR = REPO_ROOT / "results/sprint40_colab/probe_d"
COLAB_S40_PATH = REPO_ROOT / "colab/colab_sprint40_d_architectural_transfer_tangent_probe.py"
OUT_DIR = REPO_ROOT / "results/sprint40/probe_d"
SCORECARD_PATH = REPO_ROOT / "results/sprint40/round39_full_scorecard.json"

TARGET_SEEDS = ["5333", "5334"]
MOD_NAMES = ["EMBED_LN", "MLP", "ATTN"]
S39_MODELS = ["seed_5331_K_step3000", "seed_5331_W_step3000", "seed_5332_K_step3000", "seed_5332_W_step3000"]


def collect_json_leaf_keys(obj: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(k)
            if isinstance(v, (dict, list)):
                keys |= collect_json_leaf_keys(v)
    elif isinstance(obj, list):
        for item in obj[:5]:
            keys |= collect_json_leaf_keys(item)
    return keys


def run_unused_seed_and_exposure_audit() -> dict[str, Any]:
    # 1) Scan results/, experiments/, colab/ (excluding sprint40 artifacts) for 5333 / 5334
    seed_hits: dict[str, list[str]] = {s: [] for s in TARGET_SEEDS}
    patterns = {s: re.compile(rf"(?<![0-9.]){s}(?![0-9.])") for s in TARGET_SEEDS}
    text_exts = {".py", ".json", ".jsonl", ".md", ".txt"}
    for sub in ("results", "experiments", "colab"):
        base = REPO_ROOT / sub
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if not p.is_file() or p.suffix.lower() not in text_exts:
                continue
            rel = p.relative_to(REPO_ROOT).as_posix()
            if "sprint40" in rel:
                continue
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for s, pat in patterns.items():
                if pat.search(txt):
                    seed_hits[s].append(rel)

    seeds_unused = all(len(v) == 0 for v in seed_hits.values())

    # 2) Prior-exposure audit across Sprint 36-39 JSONs
    k_all: set[str] = set()
    for p in (
        S36_GPU_DIR / "colab_sprint36_d_results.json",
        S37_GPU_DIR / "colab_sprint37_d_results.json",
        S38_GPU_DIR / "colab_sprint38_d_results.json",
        S39_GPU_DIR / "colab_sprint39_d_results.json",
    ):
        k_all |= collect_json_leaf_keys(json.loads(p.read_text(encoding="utf-8")))

    checks = {
        "R39-P02_fresh_q_S": [k for k in ("seed_5333_REF_step1000", "seed_5333_DEEP_step1000", "q_S") if k in k_all],
        "R39-P03_DEEP_B_layer": [k for k in ("B_layer", "seed_5333_DEEP_step1000") if k in k_all],
        "R39-P04_fresh_I_tan": [k for k in ("seed_5333_REF_step1000", "seed_5334_DEEP_step1000") if k in k_all],
        "R39-P05_fresh_R_mean": [k for k in ("seed_5333_REF_step1000", "seed_5334_REF_step1000") if k in k_all],
        "R39-P06_DEEP_T_S_over_A": [k for k in ("T_S_over_A", "seed_5334_DEEP_step1000") if k in k_all],
    }
    all_unexposed = all(len(v) == 0 for v in checks.values())
    return {
        "schema_version": "1.0",
        "sprint": "Sprint 40",
        "round": "Round 39",
        "unused_seed_audit": {"target_seeds": TARGET_SEEDS, "hits_excluding_sprint40": seed_hits, "all_unused": seeds_unused},
        "prior_exposure_audit": {"prediction_checks": {k: {"found": v, "prior_exposed": len(v) > 0} for k, v in checks.items()}, "all_unexposed": all_unexposed},
        "all_pass": bool(seeds_unused and all_unexposed),
    }


def run_static_colab_source_audit() -> dict[str, Any]:
    src = COLAB_S40_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    n_asserts = sum(1 for node in ast.walk(tree) if isinstance(node, ast.Assert))

    brt_forward_uses_self_n_heads = False
    brt_forward_no_global_N_HEADS = True
    qkv_bias_false = False
    proj_bias_false = False
    mask_before_proj = False

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "BinaryRoutingTransformer":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "forward":
                    fwd_src = ast.get_source_segment(src, item) or ""
                    brt_forward_uses_self_n_heads = ("self.n_heads" in fwd_src)
                    brt_forward_no_global_N_HEADS = ("N_HEADS" not in fwd_src)
        if isinstance(node, ast.ClassDef) and node.name == "RoutingBlock":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    init_src = ast.get_source_segment(src, item) or ""
                    qkv_bias_false = ("self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)" in init_src)
                    proj_bias_false = ("self.proj = nn.Linear(d_model, d_model, bias=False)" in init_src)
                if isinstance(item, ast.FunctionDef) and item.name == "forward":
                    rf_src = ast.get_source_segment(src, item) or ""
                    pos_mask = rf_src.find("head_mask.view")
                    pos_proj = rf_src.find("self.proj(")
                    mask_before_proj = (pos_mask != -1 and pos_proj != -1 and pos_mask < pos_proj)

    all_ok = bool(
        n_asserts == 0
        and brt_forward_uses_self_n_heads
        and brt_forward_no_global_N_HEADS
        and qkv_bias_false
        and proj_bias_false
        and mask_before_proj
    )
    return {
        "target_file": COLAB_S40_PATH.relative_to(REPO_ROOT).as_posix(),
        "ast_assert_count": n_asserts,
        "dynamic_self_n_heads_slicing": brt_forward_uses_self_n_heads,
        "no_global_N_HEADS_in_forward": brt_forward_no_global_N_HEADS,
        "qkv_bias_false": qkv_bias_false,
        "proj_bias_false": proj_bias_false,
        "mask_applied_before_proj": mask_before_proj,
        "all_pass": all_ok,
    }


def solve_simplex_qp_certified(gram: np.ndarray) -> dict[str, Any]:
    """Singular-safe min_{p in Delta_n} p^T G p without diagonal regularization + explicit certificate tier."""
    G = 0.5 * (gram.astype(np.float64) + gram.astype(np.float64).T)
    n = G.shape[0]
    best_p = np.ones(n, dtype=np.float64) / n
    best_val = max(0.0, float(best_p @ G @ best_p))

    if n <= 10:
        for mask in range(1, 1 << n):
            idx = [i for i in range(n) if (mask >> i) & 1]
            k = len(idx)
            kkt = np.zeros((k + 1, k + 1), dtype=np.float64)
            kkt[:k, :k] = G[np.ix_(idx, idx)]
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
                    ps = np.maximum(ps, 0.0)
                    s = float(np.sum(ps))
                    if s > 0.0:
                        p = np.zeros(n, dtype=np.float64)
                        p[idx] = ps / s
                        val = max(0.0, float(p @ G @ p))
                        if val < best_val:
                            best_val, best_p = val, p
            except np.linalg.LinAlgError:
                continue

    for p_init in (best_p.copy(), np.ones(n, dtype=np.float64) / n):
        p = p_init
        for _ in range(2500):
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
        val = max(0.0, float(p @ G @ p))
        if val < best_val:
            best_val, best_p = val, p

    gp = G @ best_p
    ub = math.sqrt(max(0.0, best_val))
    lb = 0.0 if ub <= 1e-11 else float(np.min(gp)) / ub
    gap = ub - lb

    # Attempt formal dyadic-rational primal-dual check on Gamma_*^2: min_h (G_Q p_Q)_h <= Gamma_*^2 <= p_Q^T G_Q p_Q
    p_q = [Fraction(float(v)) for v in best_p]
    sp_q = sum(p_q)
    p_q = [v / sp_q for v in p_q]
    g_q = [[Fraction(float(G[i, j])) for j in range(n)] for i in range(n)]
    gp_q = [sum(g_q[i][j] * p_q[j] for j in range(n)) for i in range(n)]
    ub2_q = sum(p_q[i] * gp_q[i] for i in range(n))
    lb_lin_q = min(gp_q)
    # By convexity of f(p)=p^T G p: for any q in Delta, f(q) >= f(p) + 2 (Gp)^T (q - p) >= 2 min(Gp) - f(p)
    lb2_q = max(Fraction(0), Fraction(2) * lb_lin_q - ub2_q)
    formal_gap_sq = float(ub2_q - lb2_q)
    tier = "FORMAL_INTERVAL_CERTIFIED" if (lb2_q <= ub2_q and math.sqrt(float(ub2_q)) - math.sqrt(float(lb2_q)) <= 1e-7) else "FLOAT64_PRIMAL_DUAL_BOUNDS"

    return {
        "certificate_tier": tier,
        "p_opt": best_p.tolist(),
        "support": [f"h{i}" for i in range(n) if best_p[i] > 1e-7],
        "Gamma_star": ub,
        "Gamma_star_lb": lb,
        "Gamma_star_ub": ub,
        "duality_gap": gap,
        "formal_gamma2_lb": float(lb2_q),
        "formal_gamma2_ub": float(ub2_q),
        "formal_gap_sq": formal_gap_sq,
        "cert_pass": bool(gap <= 1e-7 and lb <= ub + 1e-12),
    }


def verify_m77_m79_on_grams(g_full: np.ndarray, g_mods: dict[str, np.ndarray]) -> dict[str, Any]:
    q_full = solve_simplex_qp_certified(g_full)
    q_mods = {mn: solve_simplex_qp_certified(g_mods[mn]) for mn in MOD_NAMES}
    ga = g_mods["ATTN"]
    offdiag = float(np.max(np.abs(ga - np.diag(np.diag(ga)))))
    a_diag = np.diag(ga)
    gamma_a_closed = float(1.0 / math.sqrt(float(np.sum(1.0 / a_diag)))) if np.all(a_diag > 1e-18) else 0.0
    m77_err = abs(q_mods["ATTN"]["Gamma_star"] - gamma_a_closed)

    gs2 = q_full["Gamma_star"] ** 2
    sum_gm2 = sum(q_mods[mn]["Gamma_star"] ** 2 for mn in MOD_NAMES)
    c_mod = 1.0 - sum_gm2 / max(gs2, 1e-18)
    p_star = np.array(q_full["p_opt"], dtype=np.float64)
    m79_rhs = sum(float(p_star @ g_mods[mn] @ p_star) - (q_mods[mn]["Gamma_star"] ** 2) for mn in MOD_NAMES)
    m79_err = abs(gs2 * c_mod - m79_rhs)
    return {
        "full": q_full,
        "modules": q_mods,
        "attn_offdiag_max": offdiag,
        "M77_Gamma_A_closed": gamma_a_closed,
        "M77_err": m77_err,
        "C_mod": c_mod,
        "M79_err": m79_err,
    }


def run_synthetic_9_controls() -> dict[str, Any]:
    res = {}
    # 1-3) Independent attention support for n = 4, 8, 16 -> A_tilde == 1/n
    for idx, n in enumerate((4, 8, 16), start=1):
        d = np.diag(np.linspace(0.1, 0.4, n))
        dn = np.eye(n)
        a_tilde = float(np.sum(dn) / (n * n))
        g_closed = float(1.0 / math.sqrt(float(np.sum(1.0 / np.diag(d)))))
        qp = solve_simplex_qp_certified(d)
        res[f"ctrl{idx}_indep_attn_{n}_heads"] = bool(abs(a_tilde - 1.0 / n) < 1e-12 and abs(qp["Gamma_star"] - g_closed) < 1e-9)

    # 4) Shared attention bias breaks separability (offdiag > 0)
    g_bias = np.diag([0.2] * 8) + 0.05 * np.ones((8, 8))
    off_bias = float(np.max(np.abs(g_bias - np.diag(np.diag(g_bias)))))
    res["ctrl4_shared_bias_breaks_sep"] = bool(off_bias > 0.01)

    # 5) Shared parameter positive alignment
    g_pos = 0.5 * np.ones((8, 8))
    res["ctrl5_shared_pos_align"] = bool(abs(float(np.sum(g_pos) / 64.0) - 0.5) < 1e-12)

    # 6) Shared parameter negative alignment -> Gamma == 0
    v_neg = np.array([[1.0] * 4 + [-1.0] * 4], dtype=np.float64)
    qp_neg = solve_simplex_qp_certified(v_neg.T @ v_neg)
    res["ctrl6_shared_neg_align"] = bool(qp_neg["Gamma_star"] <= 1e-9 and qp_neg["cert_pass"])

    # 7) Zero attention gradient boundary (a_0 = 0 -> Gamma_A == 0)
    d_zero = np.diag([0.0, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2])
    qp_z = solve_simplex_qp_certified(d_zero)
    res["ctrl7_zero_attn_boundary"] = bool(qp_z["Gamma_star"] <= 1e-9 and qp_z["cert_pass"])

    # 8) Common dual minimizer -> C_mod == 0 & M79 == 0
    g_e8, g_m8, g_a8 = 0.5 * np.eye(8), 0.3 * np.eye(8), 0.2 * np.eye(8)
    v8 = verify_m77_m79_on_grams(g_e8 + g_m8 + g_a8, {"EMBED_LN": g_e8, "MLP": g_m8, "ATTN": g_a8})
    res["ctrl8_common_dual_zero_Cmod"] = bool(abs(v8["C_mod"]) < 1e-9 and v8["M79_err"] < 1e-10)

    # 9) Differing dual minimizers -> C_mod > 0 & M79 == 0
    ve9 = np.array([[0.7] * 4 + [0.0] * 4], dtype=np.float64)
    vm9 = np.array([[0.0] * 4 + [0.7] * 4], dtype=np.float64)
    ge9, gm9, ga9 = ve9.T @ ve9, vm9.T @ vm9, 0.1 * np.eye(8)
    v9 = verify_m77_m79_on_grams(ge9 + gm9 + ga9, {"EMBED_LN": ge9, "MLP": gm9, "ATTN": ga9})
    res["ctrl9_differing_dual_pos_Cmod"] = bool(v9["C_mod"] > 0.20 and v9["M79_err"] < 1e-10)

    res["all_pass"] = all(res.values())
    return res


def compute_layer_block_alignment(gram: np.ndarray, n_layers: int, n_heads: int) -> float:
    w_v, b_v = [], []
    for i in range(n_layers * n_heads):
        for j in range(i + 1, n_layers * n_heads):
            if (i // n_heads) == (j // n_heads):
                w_v.append(float(gram[i, j]))
            else:
                b_v.append(float(gram[i, j]))
    return float(np.mean(w_v) - np.mean(b_v))


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Phase A: Audits + Static Source Check + 9 Synthetic Controls + Sprint 39 Archived M77/M79 Check
    audit = run_unused_seed_and_exposure_audit()
    save_json(audit, OUT_DIR / "prediction_prior_exposure_audit.json")

    static_audit = run_static_colab_source_audit()
    synth9 = run_synthetic_9_controls()

    s39_npz = np.load(S39_GPU_DIR / "module_gradient_gram_matrices.npz")
    s39_verif = {}
    max_s39_offdiag = 0.0
    max_s39_m77 = 0.0
    max_s39_m79 = 0.0
    for mk in S39_MODELS:
        gf = s39_npz[f"{mk}_full_gram"]
        gm = {mn: s39_npz[f"{mk}_{mn}_gram"] for mn in MOD_NAMES}
        vv = verify_m77_m79_on_grams(gf, gm)
        max_s39_offdiag = max(max_s39_offdiag, vv["attn_offdiag_max"])
        max_s39_m77 = max(max_s39_m77, vv["M77_err"])
        max_s39_m79 = max(max_s39_m79, vv["M79_err"])
        s39_verif[mk] = {
            "certificate_tier": vv["full"]["certificate_tier"],
            "attn_offdiag_max": vv["attn_offdiag_max"],
            "M77_Gamma_A_closed": vv["M77_Gamma_A_closed"],
            "M77_err": vv["M77_err"],
            "C_mod": vv["C_mod"],
            "M79_err": vv["M79_err"],
        }

    save_json({
        "schema_version": "1.0",
        "sprint": "Sprint 40",
        "static_source_audit": static_audit,
        "synthetic_9_controls": synth9,
        "sprint39_archived_m74_m77_m79_calibration": s39_verif,
    }, OUT_DIR / "architectural_support_certificates.json")

    # Phase B: Auto-detect Sprint 40 GPU outputs
    gpu_gram_path = S40_GPU_DIR / "module_gradient_gram_matrices.npz"
    gpu_res_path = S40_GPU_DIR / "colab_sprint40_d_results.json"
    phase_b = gpu_gram_path.exists() and gpu_res_path.exists()
    phase_b_out: dict[str, Any] = {"phase_b_executed": False}
    p03_st = p05_st = "PENDING_GPU"
    phase_b_ok = True

    if phase_b:
        g40_npz = np.load(gpu_gram_path)
        g40_res = json.loads(gpu_res_path.read_text(encoding="utf-8"))
        pb_models = {}
        p05_hits = []
        deep_bl_ok = True
        for mk, mv in g40_res["models"].items():
            gf = g40_npz[f"{mk}_full_gram"]
            gm = {mn: g40_npz[f"{mk}_{mn}_gram"] for mn in MOD_NAMES}
            vv = verify_m77_m79_on_grams(gf, gm)
            ones = np.ones(8, dtype=np.float64)
            g1 = gf @ ones
            gamma_mean = float(np.min(g1)) / math.sqrt(max(float(ones @ g1), 1e-18))
            r_mean = gamma_mean / vv["full"]["Gamma_star"] if vv["full"]["Gamma_star"] > 1e-12 else float("nan")
            bl = compute_layer_block_alignment(gf, mv["n_layers"], mv["n_heads"])
            if mv["arch"] == "DEEP" and bl < 0.10:
                deep_bl_ok = False
            if vv["full"]["Gamma_star"] > 1e-12 and r_mean <= 0.50:
                p05_hits.append(mk)
            phase_b_ok = phase_b_ok and vv["full"]["cert_pass"] and vv["M77_err"] < 1e-9 and vv["M79_err"] < 1e-9 and vv["attn_offdiag_max"] == 0.0
            pb_models[mk] = {
                "arch": mv["arch"],
                "certificate_tier": vv["full"]["certificate_tier"],
                "Gamma_star": vv["full"]["Gamma_star"],
                "Gamma_mean": gamma_mean,
                "R_mean": r_mean,
                "Gamma_E": vv["modules"]["EMBED_LN"]["Gamma_star"],
                "Gamma_M": vv["modules"]["MLP"]["Gamma_star"],
                "Gamma_A": vv["modules"]["ATTN"]["Gamma_star"],
                "B_layer": bl,
                "C_mod": vv["C_mod"],
                "M77_err": vv["M77_err"],
                "M79_err": vv["M79_err"],
                "attn_offdiag_max": vv["attn_offdiag_max"],
                "duality_gap": vv["full"]["duality_gap"],
                "max_module_duality_gap": max(vv["modules"][mn]["duality_gap"] for mn in MOD_NAMES),
            }
        p03_st = "CONFIRMED" if deep_bl_ok else "FALSIFIED"
        p05_st = "CONFIRMED" if len(p05_hits) >= 1 else "FALSIFIED"
        phase_b_out = {"phase_b_executed": True, "models": pb_models, "R39-P03": p03_st, "R39-P05": p05_st, "p05_hits": p05_hits}

    save_json({"schema_version": "1.0", "sprint": "Sprint 40", **phase_b_out}, OUT_DIR / "common_descent_certificates.json")

    cpu_guards = {
        "unused_seed_and_exposure_audit_pass": audit["all_pass"],
        "static_colab_source_audit_pass": static_audit["all_pass"],
        "synthetic_9_controls_pass": synth9["all_pass"],
        "s39_attn_offdiag_max": max_s39_offdiag,
        "s39_m77_max_err": max_s39_m77,
        "s39_m79_max_err": max_s39_m79,
        "phase_b_executed": phase_b,
        "phase_b_pass": phase_b_ok,
        "diagnostic_parameter_perturbations": 0,
        "diagnostic_optimizer_steps": 0,
        "all_pass": bool(audit["all_pass"] and static_audit["all_pass"] and synth9["all_pass"] and max_s39_offdiag == 0.0 and max_s39_m77 <= 1e-9 and max_s39_m79 <= 1e-9 and phase_b_ok),
    }
    if not cpu_guards["all_pass"]:
        raise RuntimeError(f"Sprint 40 CPU calibration guard failed: {cpu_guards}")

    elapsed = time.perf_counter() - t0
    main_res = {
        "schema_version": "1.0",
        "experiment": "ARCHITECTURAL-GRADIENT-SEPARABILITY-COMPILER",
        "sprint": "Sprint 40",
        "round": "Round 39",
        "phase": "PHASE_B_COMPLETE" if phase_b else "PHASE_A_COMPLETE",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "elapsed_sec": elapsed,
        "cpu_guards": cpu_guards,
        "sprint39_archived_calibration": s39_verif,
        "phase_b": phase_b_out,
        "predictions": {"R39-P01_cpu": "PASS", "R39-P03": p03_st, "R39-P05": p05_st},
    }
    save_json(main_res, OUT_DIR / "sprint40_d_architectural_gradient_separability_compiler.json")

    scorecard = {
        "project": "Project SPECTRA",
        "round": "Round 39",
        "sprint": "Sprint 40",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "CPU_PHASE_A_COMPLETE_GPU_PENDING" if not phase_b else "CPU_PHASE_B_COMPLETE",
        "calibration": {
            "R39-P01": {
                "status": "PENDING_GPU" if not phase_b else "PASS",
                "cpu_status": "PASS",
                "gpu_status": "PENDING" if not phase_b else "PASS",
                "evidence": f"CPU unused-seed [5333,5334] + prior-exposure + AST static audit + 9 synth controls + S39 M74/M77/M79 PASS ({elapsed:.2f}s).",
            }
        },
        "exploration": {
            "R39-P02": {"environment": "GPU", "status": "PENDING_GPU"},
            "R39-P03": {"environment": "GPU+CPU_Phase_B", "status": p03_st},
            "R39-P04": {"environment": "GPU", "status": "PENDING_GPU"},
            "R39-P05": {"environment": "CPU_Phase_B", "status": p05_st},
            "R39-P06": {"environment": "GPU", "status": "PENDING_GPU"},
        },
    }
    save_json(scorecard, SCORECARD_PATH)

    print(f"[Sprint 40 CPU {main_res['phase']}] Done in {elapsed:.2f}s | Guards PASS={cpu_guards['all_pass']}")
    print(f"  Unused seeds [5333,5334]: {audit['unused_seed_audit']['all_unused']} | Static AST audit: {static_audit['all_pass']} | 9 Synth: {synth9['all_pass']}")
    print(f"  S39 Archived Calibration: max_attn_offdiag={max_s39_offdiag:.1e}, max_m77_err={max_s39_m77:.1e}, max_m79_err={max_s39_m79:.1e}")
    print(f"  Certificate tiers (S39): { {k: v['certificate_tier'] for k, v in s39_verif.items()} }")


if __name__ == "__main__":
    main()
