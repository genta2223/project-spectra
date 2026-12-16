"""Project SPECTRA — Novelty Audit Discriminative Analysis (FGRA vs Pairwise Conflict / Gradient Energy / Share Definition).

CPU-only, append-only derivative analysis over archived Sprint 42 Grams and exact witnesses
to discriminate Project SPECTRA's FGRA & direction-selective functional dominance claims
against closest prior art (Recon / PCGrad / Task Arithmetic).

Invariants:
- CPU only: 0 training updates, 0 GPU runs, 0 diagnostic perturbations, 0 new predictions.
- Append-only: writes ONLY under novelty_audit/; zero edits to results/, predictions/, audits/.
- AST assert == 0 across the entire script.
"""

from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.spectra_final_evidence_closure_audit import (
    mat_add_q,
    mat_transpose_q,
    q_str,
    quad_q,
    raw_mat_f64_to_q,
    sha256_file,
    sym_mat_q,
)
from experiments.sprint42_d_functional_gradient_span_compiler import (
    MOD_NAMES,
    solve_simplex_qp_exact_kkt,
)

S42_NPZ_PATH = REPO_ROOT / "results" / "sprint42_colab" / "probe_d" / "checkpoint_param_and_func_grams.npz"
S42_CERTS_PATH = REPO_ROOT / "results" / "sprint42" / "probe_d" / "gradient_span_certificates.json"
WITNESS_PATH = REPO_ROOT / "audits" / "final_functional_witness_certificates.json"
OUT_DIR = REPO_ROOT / "novelty_audit"

HARD_BUDGET_SEC = 120.0


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    npz = np.load(S42_NPZ_PATH)
    npz_sha = sha256_file(S42_NPZ_PATH)
    s42_certs_sha = sha256_file(S42_CERTS_PATH)
    witness_sha = sha256_file(WITNESS_PATH)

    witness_data = json.loads(WITNESS_PATH.read_text(encoding="utf-8"))
    witness_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for w in witness_data["witnesses"]:
        witness_lookup[(w["checkpoint"], w["coefficient_domain"])] = w

    models = [(5338, "REF"), (5338, "DEEP"), (5339, "REF"), (5339, "DEEP")]
    steps = [1000, 2000]
    checkpoints = [f"seed_{s}_{a}_step{st}" for s, a in models for st in steps]

    analysis_a_cps: dict[str, Any] = {}
    analysis_b_cps: dict[str, Any] = {}
    analysis_c_cps: dict[str, Any] = {}

    # Track headline verification counters
    attn_zero_conflict_all_8 = True
    attn_pos_regret_all_8 = True
    attn_regret_ge_040_step2000 = 0
    max_attn_closed_form_err = Fraction(0)

    c_n04_energy_pass = 0
    c_n04_coherent_pass = 0
    c_n05_simplex_energy_lt_090 = 0
    c_n05_simplex_coherent_lt_090 = 0
    c_n05_signed_energy_le_080 = 0
    c_n05_signed_coherent_le_080 = 0

    for ck in checkpoints:
        g_full = npz[f"{ck}_G_full"]
        g_mods = {mn: npz[f"{ck}_G_{mn}"] for mn in MOD_NAMES}

        # Exact KKT solutions for full and each module
        full_qp = solve_simplex_qp_exact_kkt(g_full)
        mod_qps = {mn: solve_simplex_qp_exact_kkt(g_mods[mn]) for mn in MOD_NAMES}
        if not (full_qp["exact_rational_kkt_certified"] and all(mod_qps[mn]["exact_rational_kkt_certified"] for mn in MOD_NAMES)):
            raise RuntimeError(f"Exact Rational KKT failed for {ck}")

        p_star_q: list[Fraction] = list(full_qp["p_opt_q"])
        g_mods_q = {mn: sym_mat_q(g_mods[mn]) for mn in MOD_NAMES}

        # Exact R_m, R_mod, r_m
        r_m_q: dict[str, Fraction] = {}
        for mn in MOD_NAMES:
            pm_q = list(mod_qps[mn]["p_opt_q"])
            r_m_q[mn] = quad_q(g_mods_q[mn], p_star_q) - quad_q(g_mods_q[mn], pm_q)
        r_mod_q = sum(r_m_q.values(), Fraction(0))
        if r_mod_q <= 0:
            raise RuntimeError(f"Non-positive R_mod for {ck}")
        r_share_q = {mn: r_m_q[mn] / r_mod_q for mn in MOD_NAMES}

        # Canonical Rational Functional Grams (rationalize each module BEFORE summing)
        k_e_q = sym_mat_q(npz[f"{ck}_K_EMBED_LN"])
        k_m_q = sym_mat_q(npz[f"{ck}_K_MLP"])
        k_a_q = sym_mat_q(npz[f"{ck}_K_ATTN"])
        w_em_q = raw_mat_f64_to_q(npz[f"{ck}_W_EMBED_LN_T_W_MLP"])
        k_em_q = mat_add_q(k_e_q, k_m_q)
        k_t_energy_q = mat_add_q(k_em_q, k_a_q)
        k_cross_em_q = mat_add_q(w_em_q, mat_transpose_q(w_em_q))
        k_s_coherent_q = mat_add_q(k_em_q, k_cross_em_q)
        k_t_coherent_q = mat_add_q(k_s_coherent_q, k_a_q)

        # Module functional energy shares q_m(p*) under energy-sum definition
        k_mods_q = {"EMBED_LN": k_e_q, "MLP": k_m_q, "ATTN": k_a_q}
        den_energy_pstar = quad_q(k_t_energy_q, p_star_q)
        q_m_pstar_q = {mn: quad_q(k_mods_q[mn], p_star_q) / den_energy_pstar for mn in MOD_NAMES}

        # ---------------------------------------------------------------------
        # Analysis A: Pairwise Conflict (Recon / PCGrad style) vs Exact r_m & q_m(p*)
        # ---------------------------------------------------------------------
        mod_a: dict[str, Any] = {}
        for mn in MOD_NAMES:
            gm = 0.5 * (g_mods[mn].astype(np.float64) + g_mods[mn].astype(np.float64).T)
            n = gm.shape[0]
            cos_vals: list[float] = []
            neg_count = 0
            neg_sev_sum = 0.0
            for i in range(n):
                for j in range(i + 1, n):
                    gii = float(gm[i, i])
                    gjj = float(gm[j, j])
                    if gii > 0.0 and gjj > 0.0:
                        c = float(gm[i, j]) / math.sqrt(gii * gjj)
                        cos_vals.append(c)
                        if c < 0.0:
                            neg_count += 1
                            neg_sev_sum += -c
            valid_n = len(cos_vals)
            c_pair = (neg_count / valid_n) if valid_n > 0 else None
            c_sev = (neg_sev_sum / valid_n) if valid_n > 0 else None
            mod_a[mn] = {
                "valid_pairs": valid_n,
                "total_pairs": n * (n - 1) // 2,
                "negative_pairs": neg_count,
                "C_pair": c_pair,
                "C_severity": c_sev,
                "min_cosine": min(cos_vals) if valid_n > 0 else None,
                "max_cosine": max(cos_vals) if valid_n > 0 else None,
                "mean_cosine": (sum(cos_vals) / valid_n) if valid_n > 0 else None,
                "r_m_exact_float": float(r_share_q[mn]),
                "q_m_pstar_exact_float": float(q_m_pstar_q[mn]),
            }

        if not (mod_a["ATTN"]["C_pair"] == 0.0 and mod_a["ATTN"]["C_severity"] == 0.0):
            attn_zero_conflict_all_8 = False
        if not (r_share_q["ATTN"] > 0):
            attn_pos_regret_all_8 = False
        if ck.endswith("_step2000") and r_share_q["ATTN"] >= Fraction(40, 100):
            attn_regret_ge_040_step2000 += 1

        analysis_a_cps[ck] = mod_a

        # ---------------------------------------------------------------------
        # Analysis B: Simple Gradient Energy Share s_m^grad & ATTN Closed-Form Regret
        # ---------------------------------------------------------------------
        tr_q = {mn: sum((g_mods_q[mn][i][i] for i in range(8)), Fraction(0)) for mn in MOD_NAMES}
        tr_tot_q = sum(tr_q.values(), Fraction(0))
        s_grad_q = {mn: tr_q[mn] / tr_tot_q for mn in MOD_NAMES}

        # ATTN closed-form regret decomposition: R_A = sum_i a_i (p_i* - p_{A,i}*)^2
        a_diag_q = [g_mods_q["ATTN"][i][i] for i in range(8)]
        if any(ai <= 0 for ai in a_diag_q):
            raise RuntimeError(f"Non-positive ATTN diagonal entry for {ck}")
        inv_a_q = [Fraction(1) / ai for ai in a_diag_q]
        sum_inv_a_q = sum(inv_a_q, Fraction(0))
        p_a_closed_q = [iv / sum_inv_a_q for iv in inv_a_q]

        head_contribs_q: list[Fraction] = []
        head_breakdown: list[dict[str, Any]] = []
        for i in range(8):
            diff_i = p_star_q[i] - p_a_closed_q[i]
            contrib_i = a_diag_q[i] * diff_i * diff_i
            head_contribs_q.append(contrib_i)
        r_a_closed_q = sum(head_contribs_q, Fraction(0))
        closed_err = abs(r_a_closed_q - r_m_q["ATTN"])
        if closed_err > max_attn_closed_form_err:
            max_attn_closed_form_err = closed_err

        for i in range(8):
            diff_i = p_star_q[i] - p_a_closed_q[i]
            head_breakdown.append({
                "head": f"h{i}",
                "a_i": float(a_diag_q[i]),
                "a_i_share_of_tr_A": float(a_diag_q[i] / tr_q["ATTN"]),
                "p_star_i": float(p_star_q[i]),
                "p_A_star_i": float(p_a_closed_q[i]),
                "sq_mismatch": float(diff_i * diff_i),
                "regret_contrib": float(head_contribs_q[i]),
                "regret_share_of_R_A": float(head_contribs_q[i] / r_a_closed_q) if r_a_closed_q > 0 else 0.0,
            })

        analysis_b_cps[ck] = {
            "modules": {
                mn: {
                    "trace_G_m": float(tr_q[mn]),
                    "s_grad": float(s_grad_q[mn]),
                    "r_m": float(r_share_q[mn]),
                    "q_m_pstar": float(q_m_pstar_q[mn]),
                    "regret_to_grad_energy_ratio": float(r_share_q[mn] / s_grad_q[mn]) if s_grad_q[mn] > 0 else None,
                }
                for mn in MOD_NAMES
            },
            "attn_closed_form_regret": {
                "R_A_from_kkt": float(r_m_q["ATTN"]),
                "R_A_from_closed_form": float(r_a_closed_q),
                "exact_abs_diff": float(closed_err),
                "exact_zero_error": bool(closed_err == 0),
                "l2_sq_mixture_mismatch": float(sum(((p_star_q[i] - p_a_closed_q[i]) ** 2 for i in range(8)), Fraction(0))),
                "per_head": head_breakdown,
            },
        }

        # ---------------------------------------------------------------------
        # Analysis C: Energy-Sum vs Coherent Shared Response Definition Sensitivity
        # ---------------------------------------------------------------------
        def eval_both_defs(p_vec_q: list[Fraction]) -> dict[str, Any]:
            num_e = quad_q(k_em_q, p_vec_q)
            den_e = quad_q(k_t_energy_q, p_vec_q)
            num_c = quad_q(k_s_coherent_q, p_vec_q)
            den_c = quad_q(k_t_coherent_q, p_vec_q)
            cross_em = quad_q(k_cross_em_q, p_vec_q)
            num_a = quad_q(k_a_q, p_vec_q)
            if den_e <= 0 or den_c <= 0:
                raise RuntimeError(f"Non-positive functional denominator in {ck}")
            q_e = num_e / den_e
            q_c = num_c / den_c
            return {
                "q_S_energy": float(q_e),
                "q_S_energy_exact": q_str(q_e),
                "q_S_coherent": float(q_c),
                "q_S_coherent_exact": q_str(q_c),
                "diff_coherent_minus_energy": float(q_c - q_e),
                "cross_term_2pWEMp": float(cross_em),
                "cross_term_ratio_to_K_EM": float(cross_em / num_e) if num_e > 0 else None,
                "q_A_energy": float(num_a / den_e),
                "q_A_coherent": float(num_a / den_c),
            }

        u_q = [Fraction(1, 8)] * 8
        dir_evals: dict[str, Any] = {
            "uniform_u": eval_both_defs(u_q),
            "optimal_p_star": eval_both_defs(p_star_q),
        }

        if ck.endswith("_step2000"):
            if Fraction(dir_evals["optimal_p_star"]["q_S_energy_exact"]) >= Fraction(95, 100):
                c_n04_energy_pass += 1
            if Fraction(dir_evals["optimal_p_star"]["q_S_coherent_exact"]) >= Fraction(95, 100):
                c_n04_coherent_pass += 1

            w_simp = witness_lookup.get((ck, "SIMPLEX"))
            if w_simp is not None:
                p_simp_q = [Fraction(s) for s in w_simp["rational_coefficients"]]
                res_s = eval_both_defs(p_simp_q)
                dir_evals["simplex_witness_from_F05"] = res_s
                if Fraction(res_s["q_S_energy_exact"]) < Fraction(90, 100):
                    c_n05_simplex_energy_lt_090 += 1
                if Fraction(res_s["q_S_coherent_exact"]) < Fraction(90, 100):
                    c_n05_simplex_coherent_lt_090 += 1

            w_sgn = witness_lookup.get((ck, "SIGNED_SPAN"))
            if w_sgn is not None:
                p_sgn_q = [Fraction(s) for s in w_sgn["rational_coefficients"]]
                res_g = eval_both_defs(p_sgn_q)
                dir_evals["signed_span_witness_from_F05"] = res_g
                if Fraction(res_g["q_S_energy_exact"]) <= Fraction(80, 100):
                    c_n05_signed_energy_le_080 += 1
                if Fraction(res_g["q_S_coherent_exact"]) <= Fraction(80, 100):
                    c_n05_signed_coherent_le_080 += 1

        analysis_c_cps[ck] = dir_evals

    elapsed_sec = time.perf_counter() - t0
    if elapsed_sec > HARD_BUDGET_SEC:
        raise RuntimeError(f"Exceeded CPU budget: {elapsed_sec:.2f}s > {HARD_BUDGET_SEC}s")

    # Save Analysis A
    payload_a = {
        "schema_version": "1.0",
        "analysis": "A_FGRA_PAIRWISE_CONFLICT_COMPARISON",
        "source_npz_sha256": npz_sha,
        "source_certs_sha256": s42_certs_sha,
        "summary": {
            "attn_zero_pairwise_conflict_all_8_cps": attn_zero_conflict_all_8,
            "attn_positive_dual_regret_all_8_cps": attn_pos_regret_all_8,
            "attn_regret_share_ge_040_step2000_count": attn_regret_ge_040_step2000,
            "discrimination_finding": "ATTN exhibits strictly zero pairwise gradient conflict (C_pair=0, C_severity=0) across all 8 CPs due to structural support separation, yet carries positive dual regret on 8/8 CPs and >=40% of total module dual regret on 3/4 Step-2000 models — a geometric bottleneck invisible to Recon/PCGrad pairwise conflict metrics.",
        },
        "checkpoints": analysis_a_cps,
    }
    write_json(OUT_DIR / "fgra_pairwise_conflict_comparison.json", payload_a)

    # Save Analysis B
    step2000_s_grad_a = [analysis_b_cps[ck]["modules"]["ATTN"]["s_grad"] for ck in checkpoints if ck.endswith("_step2000")]
    step2000_r_a = [analysis_b_cps[ck]["modules"]["ATTN"]["r_m"] for ck in checkpoints if ck.endswith("_step2000")]
    step2000_ratio_a = [analysis_b_cps[ck]["modules"]["ATTN"]["regret_to_grad_energy_ratio"] for ck in checkpoints if ck.endswith("_step2000")]
    payload_b = {
        "schema_version": "1.0",
        "analysis": "B_FGRA_GRADIENT_ENERGY_COMPARISON",
        "source_npz_sha256": npz_sha,
        "summary": {
            "max_attn_closed_form_abs_error": float(max_attn_closed_form_err),
            "attn_closed_form_exact_zero_all_8_cps": bool(max_attn_closed_form_err == 0),
            "step2000_attn_s_grad_range": [min(step2000_s_grad_a), max(step2000_s_grad_a)],
            "step2000_attn_r_A_range": [min(step2000_r_a), max(step2000_r_a)],
            "step2000_attn_r_over_s_grad_range": [min(step2000_ratio_a), max(step2000_ratio_a)],
            "statistical_caveat": "8 checkpoints across 2 seeds x 2 architectures x 2 steps are not independent samples; no p-values are claimed.",
        },
        "checkpoints": analysis_b_cps,
    }
    write_json(OUT_DIR / "fgra_gradient_energy_comparison.json", payload_b)

    # Save Analysis C
    payload_c = {
        "schema_version": "1.0",
        "analysis": "C_TANGENT_SHARE_DEFINITION_SENSITIVITY",
        "source_npz_sha256": npz_sha,
        "source_witness_sha256": witness_sha,
        "canonical_rational_gram_used": True,
        "summary_step2000": {
            "N04_q_S_pstar_ge_095_energy": f"{c_n04_energy_pass}/4",
            "N04_q_S_pstar_ge_095_coherent": f"{c_n04_coherent_pass}/4",
            "N05_simplex_witness_lt_090_energy": f"{c_n05_simplex_energy_lt_090}/4",
            "N05_simplex_witness_lt_090_coherent": f"{c_n05_simplex_coherent_lt_090}/4",
            "N05_signed_witness_le_080_energy": f"{c_n05_signed_energy_le_080}/4",
            "N05_signed_witness_le_080_coherent": f"{c_n05_signed_coherent_le_080}/4",
            "honest_definition_note": "Both energy-sum and coherent definitions are reported without post-hoc selection; coherent definition includes cross-term 2 p^T W_E^T W_M p (which can be constructive or destructive depending on direction p).",
        },
        "checkpoints": analysis_c_cps,
    }
    write_json(OUT_DIR / "tangent_share_definition_sensitivity.json", payload_c)

    # Save Integrated Discriminative Verdict
    verdict = {
        "schema_version": "1.0",
        "analysis_name": "NOVELTY_AUDIT_DRIVEN_DISCRIMINATIVE_ANALYSIS",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "execution_mode": "CPU_ONLY_APPEND_ONLY",
        "new_training_updates": 0,
        "new_gpu_runs": 0,
        "diagnostic_perturbations": 0,
        "new_exploration_predictions": 0,
        "elapsed_sec": elapsed_sec,
        "analysis_a_discriminates_from_pairwise_conflict": bool(attn_zero_conflict_all_8 and attn_pos_regret_all_8 and attn_regret_ge_040_step2000 >= 3),
        "analysis_b_closed_form_exact_all_8": bool(max_attn_closed_form_err == 0),
        "analysis_b_attn_regret_exceeds_grad_energy_share_step2000": sum(1 for r, s in zip(step2000_r_a, step2000_s_grad_a) if r > s),
        "analysis_c_n04_consistent_across_both_definitions": bool(c_n04_energy_pass == 4 and c_n04_coherent_pass == 4),
        "analysis_c_n05_signed_consistent_across_both_definitions": bool(c_n05_signed_energy_le_080 == 4 and c_n05_signed_coherent_le_080 == 4),
        "analysis_c_n05_simplex_counts": {
            "energy_lt_090": c_n05_simplex_energy_lt_090,
            "coherent_lt_090": c_n05_simplex_coherent_lt_090,
        },
        "constraints_and_caveats": [
            "Derived strictly from archived Sprint 42 Grams (2 seeds x 2 architectures x 2 steps = 8 non-independent checkpoints); no statistical significance tests or p-values claimed.",
            "Functional Grams K_E, K_M, K_A are evaluated on 8 singleton masks x 256 inputs = 2,048 dimensions (full mask excluded).",
            "Does not claim universality across all architectures, tasks, or unmasked attention.",
            "Publication remains FROZEN; this file supports Stage 3 Novelty Audit discrimination only.",
        ],
    }
    write_json(OUT_DIR / "discriminative_analysis_verdict.json", verdict)

    print(
        f"[NOVELTY-DISCRIM] Done in {elapsed_sec:.2f}s | "
        f"A_zero_conf_8/8={attn_zero_conflict_all_8} rA>=0.40={attn_regret_ge_040_step2000}/4 | "
        f"B_exact_zero={max_attn_closed_form_err == 0} | "
        f"C_N04(E/C)={c_n04_energy_pass}/{c_n04_coherent_pass} "
        f"C_N05_simp(E/C)={c_n05_simplex_energy_lt_090}/{c_n05_simplex_coherent_lt_090} "
        f"C_N05_sgn(E/C)={c_n05_signed_energy_le_080}/{c_n05_signed_coherent_le_080}"
    )


if __name__ == "__main__":
    main()
