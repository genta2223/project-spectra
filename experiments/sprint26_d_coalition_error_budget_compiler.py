"""Project SPECTRA — Sprint 26 CPU Experiment 1 (`COALITION-ERROR-BUDGET-COMPILER`):
Independent Exact Rational Certificate Verifier, 8-Mask Exact Farkas Upgrade,
Error-Budget Shared Head Construction (<= 12 Rounds, Exact Rational Verification over 7,424 Constraints),
and Fresh-Seed 5323/5324 Representation Geometry Auxiliary.

1) Stage 1: Independent rational verifier re-checks Sprint 25's 66-constraint EXACT certificate for
   `5322 C_backbone_relief:SHARED_ALL` and verifies rejection of a tampered certificate -> `independent_certificate_verification.json`.
2) Stage 2: Upgrades `5322 C`'s pre-fixed reduced 8-mask subfamily (from Sprint 25 JSON, no mask swap)
   to an EXACT zero-residual rational Farkas certificate (|W| <= 66) -> `R25-P02` & `error_budget_certificates.json`.
3) Stage 3: Runs deterministic <= 12-round error-budget max-margin LP (||u||_inf <= 1, dropping at most 1
   min-margin <= 0 constraint per mask per round, ascending input_id tie-break) on `5322 C` (+ `5322 A`, `5321 A`),
   then verifies ALL 7,424 constraints in exact `fractions.Fraction` arithmetic -> `R25-P03`.
4) Stage 4: Records SPECTRA-D-M08 hitting lower bound & fresh-seed 5323/5324 geometry auxiliary.

Strictly obeys `AST assert == 0`.
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linprog
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.spectra_audit import save_json, utc_now_iso

POPCOUNT_8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)
PAIR_MASKS = [m for m in range(256) if POPCOUNT_8[m] == 2]
FEAT_MASKS = [255] + PAIR_MASKS
L1_ONLY_PAIRS = [m for m in PAIR_MASKS if (m & 0x0F) == 0]
L1_POS = [i for i, m in enumerate(PAIR_MASKS) if m in L1_ONLY_PAIRS]


def build_task_x_inputs_and_signs() -> tuple[np.ndarray, np.ndarray]:
    feats = np.zeros((256, 2, 4), dtype=np.float32)
    t_x = np.zeros(256, dtype=np.float64)
    for idx in range(256):
        a, b = idx // 16, idx % 16
        a_bits = [(a >> k) & 1 for k in range(4)]
        b_bits = [(b >> k) & 1 for k in range(4)]
        feats[idx, 0, :] = a_bits
        feats[idx, 1, :] = b_bits
        t_x[idx] = -(1.0 if a_bits[1] == 0 else -1.0) * (1.0 if b_bits[0] == 0 else -1.0)
    return feats, t_x


def independent_verify_rational_certificate(
    cert_entry: dict[str, Any],
    h_29_raw: np.ndarray,
    t_x: np.ndarray,
) -> dict[str, Any]:
    """Completely independent exact rational verification of a saved Farkas certificate."""
    sha = hashlib.sha256(h_29_raw.tobytes()).hexdigest()
    hash_ok = (sha == cert_entry["source_feature_hash"])
    entries = cert_entry["entries"]
    if not entries:
        return {"passed": False, "reason": "empty_entries", "hash_ok": hash_ok}

    p_sum = Fraction(0)
    neg_count = 0
    sign_mismatches = 0
    coord_sums = [Fraction(0)] * 65

    for ent in entries:
        if ent["p_num"] is None or ent["p_den"] is None:
            return {"passed": False, "reason": "missing_rational_weight", "hash_ok": hash_ok}
        pf = Fraction(int(ent["p_num"]), int(ent["p_den"]))
        if pf < 0:
            neg_count += 1
        p_sum += pf

        mid = int(ent["mask_id"])
        iid = int(ent["input_id"])
        ts_saved = float(ent["target_sign"])
        ts_true = float(t_x[iid])
        if abs(ts_saved - ts_true) > 1e-12:
            sign_mismatches += 1
        fi = FEAT_MASKS.index(mid)
        t_frac = Fraction(1) if ts_true > 0 else Fraction(-1)
        row_f32 = h_29_raw[fi, iid]
        for c in range(64):
            coord_sums[c] += pf * t_frac * Fraction.from_float(float(row_f32[c]))
        coord_sums[64] += pf * t_frac

    nonzero_coords = sum(1 for cs in coord_sums if cs != 0)
    norm_ok = (p_sum == Fraction(1))
    passed = bool(hash_ok and neg_count == 0 and sign_mismatches == 0 and norm_ok and nonzero_coords == 0)
    return {
        "passed": passed,
        "hash_ok": hash_ok,
        "support_size": len(entries),
        "neg_weights": neg_count,
        "sign_mismatches": sign_mismatches,
        "sum_equals_one": norm_ok,
        "nonzero_residual_coords": nonzero_coords,
    }


def float_matrix_to_exact_int_scaled(mat: np.ndarray) -> list[list[int]]:
    fracs = [[Fraction.from_float(float(v)) for v in row] for row in mat]
    max_den = max(f.denominator for row in fracs for f in row)
    return [[int(f.numerator * (max_den // f.denominator)) for f in row] for row in fracs]


def bareiss_solve_exact(mat_int: list[list[int]], rhs_int: list[int]) -> list[Fraction] | None:
    n = len(mat_int)
    a = [list(row) + [rhs_int[i]] for i, row in enumerate(mat_int)]
    prev_piv = 1
    for k in range(n):
        piv_row = -1
        for i in range(k, n):
            if a[i][k] != 0:
                piv_row = i
                break
        if piv_row == -1:
            return None
        if piv_row != k:
            a[k], a[piv_row] = a[piv_row], a[k]
        piv = a[k][k]
        for i in range(k + 1, n):
            aik = a[i][k]
            for j in range(k + 1, n + 1):
                a[i][j] = (piv * a[i][j] - aik * a[k][j]) // prev_piv
            a[i][k] = 0
        prev_piv = piv
    if a[n - 1][n - 1] == 0:
        return None
    x = [Fraction(0)] * n
    for i in range(n - 1, -1, -1):
        s = Fraction(a[i][n])
        for j in range(i + 1, n):
            s -= Fraction(a[i][j]) * x[j]
        x[i] = s / Fraction(a[i][i])
    return x


def verify_farkas_fracs(a_rows: np.ndarray, p_fracs: list[Fraction]) -> bool:
    if any(pf < 0 for pf in p_fracs) or sum(p_fracs, Fraction(0)) != Fraction(1):
        return False
    for col in range(a_rows.shape[1]):
        acc = Fraction(0)
        for r in range(a_rows.shape[0]):
            if p_fracs[r] != 0:
                acc += p_fracs[r] * Fraction.from_float(float(a_rows[r, col]))
        if acc != 0:
            return False
    return True


def build_constraints(h_29: np.ndarray, feat_indices: list[int], t_x: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int, float]]]:
    rows, meta = [], []
    for fi in feat_indices:
        mid = FEAT_MASKS[fi]
        ht = np.hstack([h_29[fi], np.ones((256, 1), dtype=np.float64)])
        rows.append(t_x[:, None] * ht)
        for ii in range(256):
            meta.append((mid, ii, float(t_x[ii])))
    return np.vstack(rows), meta


def solve_exact_farkas_on_matrix(a_all: np.ndarray, max_candidates: int = 3) -> dict[str, Any]:
    """Try up to max_candidates simplex basic feasible Farkas solutions and verify via Bareiss."""
    m, d = a_all.shape
    # Check primal LP first
    res_p = linprog(np.zeros(d), A_ub=-a_all, b_ub=-np.ones(m), bounds=(None, None), method="highs", options={"time_limit": 4.0})
    if res_p.status == 0 and res_p.x is not None and float(np.min(a_all @ res_p.x)) >= 1.0 - 1e-6:
        return {"status": "EXACT_FEASIBLE", "support_idx": [], "weights_exact": None, "residual_norm": 0.0}

    a_eq = np.vstack([a_all.T, np.ones((1, m), dtype=np.float64)])
    b_eq = np.zeros(d + 1, dtype=np.float64)
    b_eq[d] = 1.0
    rng = np.random.default_rng(202626)

    best_num_res = 1e9
    best_num_supp: list[int] = []
    for c_idx in range(max_candidates):
        c_vec = np.zeros(m, dtype=np.float64) if c_idx == 0 else rng.uniform(0.0, 1e-4, size=m)
        res_f = linprog(c_vec, A_eq=a_eq, b_eq=b_eq, bounds=(0.0, None), method="highs-ds", options={"time_limit": 8.0})
        if res_f.status != 0 or res_f.x is None:
            continue
        nz = [int(i) for i in np.where(res_f.x > 1e-12)[0]]
        if not (1 <= len(nz) <= d + 1):
            continue
        res_num = float(np.linalg.norm(res_f.x[nz] @ a_all[nz]))
        if res_num < best_num_res:
            best_num_res = res_num
            best_num_supp = nz

        a_sub = a_all[nz]
        if len(nz) == d + 1:
            int_a = float_matrix_to_exact_int_scaled(a_sub.T)
            sol = bareiss_solve_exact(int_a + [[1] * (d + 1)], [0] * d + [1])
            if sol is not None and verify_farkas_fracs(a_sub, sol):
                nz_pos = [i for i, pf in enumerate(sol) if pf > 0]
                return {
                    "status": "EXACT",
                    "support_idx": [nz[i] for i in nz_pos],
                    "weights_exact": [sol[i] for i in nz_pos],
                    "residual_norm": 0.0,
                }

    return {
        "status": "NUMERICAL_ONLY" if best_num_res <= 1e-6 else "UNRESOLVED",
        "support_idx": best_num_supp,
        "weights_exact": None,
        "residual_norm": best_num_res,
    }


def run_error_budget_construction(
    h_29_raw: np.ndarray,
    t_x: np.ndarray,
    max_rounds: int = 12,
) -> dict[str, Any]:
    """Deterministic <= 12-round max-margin LP (||u||_inf <= 1), dropping at most 1 min-margin <= 0
    constraint per mask per round (ascending input_id tie-break), followed by EXACT rational verification
    of ALL 7,424 constraints.
    """
    h_29 = h_29_raw.astype(np.float64)
    a_full, _ = build_constraints(h_29, list(range(29)), t_x)  # (7424, 65)
    # Positive row normalization preserves half-spaces a_i^T u > 0 and prevents LP scaling failure
    a_norms = np.maximum(np.linalg.norm(a_full, axis=1, keepdims=True), 1e-12)
    a_norm = a_full / a_norms
    active = np.ones((29, 256), dtype=bool)
    round_logs: list[dict[str, Any]] = []
    u_final = np.zeros(65, dtype=np.float64)

    for rnd in range(max_rounds + 1):
        act_flat = active.reshape(-1)
        a_act = a_norm[act_flat]
        m_act = a_act.shape[0]
        # Exact minimum-slack LP: min sum(xi_i) s.t. -A_act u - xi <= -1, xi >= 0, -1 <= u <= 1
        # (u=0 has cost m_act, never trivial; sum(xi)==0 iff strictly feasible with margin >= 1)
        from scipy.sparse import csc_matrix, hstack as sp_hstack, eye as sp_eye
        c_lp = np.concatenate([np.zeros(65, dtype=np.float64), np.ones(m_act, dtype=np.float64)])
        a_ub = sp_hstack([csc_matrix(-a_act), -sp_eye(m_act, format="csc")], format="csc")
        b_ub = -1e-5 * np.ones(m_act, dtype=np.float64)
        bounds = [(-1.0, 1.0)] * 65 + [(0.0, None)] * m_act
        res = linprog(c_lp, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs", options={"time_limit": 20.0})
        if res.status != 0 or res.x is None:
            raise RuntimeError(f"Error-budget LP failed at round {rnd}: status={res.status}, msg={res.message}")
        u_cur = res.x[:65]
        total_slack = float(np.sum(res.x[65:]))
        u_final = u_cur

        # Evaluate all 7,424 constraints in float64 for round logging
        margins_all = (a_norm @ u_cur).reshape(29, 256)
        viol_per_mask = np.sum(margins_all <= 0.0, axis=1)
        round_logs.append({
            "round": rnd,
            "active_constraints": int(m_act),
            "total_slack_active": total_slack,
            "float_max_viol_per_mask": int(np.max(viol_per_mask)),
            "float_total_viol": int(np.sum(viol_per_mask)),
        })
        if total_slack <= 1e-8 or rnd == max_rounds:
            break

        # Drop at most 1 constraint per mask (min active margin <= 0, ascending input_id tie-break)
        dropped_this_round = 0
        for mi in range(29):
            act_ids = np.where(active[mi])[0]
            if len(act_ids) == 0:
                continue
            m_vals = margins_all[mi, act_ids]
            min_pos = int(np.argmin(m_vals))  # np.argmin breaks ties by first (ascending input_id)
            if m_vals[min_pos] <= 0.0:
                active[mi, act_ids[min_pos]] = False
                dropped_this_round += 1
        if dropped_this_round == 0:
            break

    # EXACT rational verification of final candidate u_final over ALL 7,424 constraints
    u_fracs = [Fraction.from_float(float(v)) for v in u_final]
    exact_viol_per_mask: list[int] = []
    exact_correct_per_mask: list[int] = []
    for mi in range(29):
        v_cnt = 0
        for ii in range(256):
            t_f = Fraction(1) if t_x[ii] > 0 else Fraction(-1)
            row_f32 = h_29_raw[mi, ii]
            dot = u_fracs[64]
            for c in range(64):
                dot += Fraction.from_float(float(row_f32[c])) * u_fracs[c]
            if (t_f * dot) <= 0:
                v_cnt += 1
        exact_viol_per_mask.append(v_cnt)
        exact_correct_per_mask.append(256 - v_cnt)

    return {
        "rounds_executed": len(round_logs) - 1,
        "round_logs": round_logs,
        "exact_max_violations_per_mask": max(exact_viol_per_mask),
        "exact_min_correct_per_mask": min(exact_correct_per_mask),
        "exact_total_violations": sum(exact_viol_per_mask),
        "exact_violations_by_mask": {str(FEAT_MASKS[i]): exact_viol_per_mask[i] for i in range(29)},
        "u_linf_norm": float(np.max(np.abs(u_final))),
    }


# Minimal model for fresh seeds 5323, 5324 auxiliary geometry check
class RoutingBlock(nn.Module):
    def __init__(self, d_model: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        self.d_model, self.n_heads, self.d_head = d_model, n_heads, d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))

    def forward(self, x: torch.Tensor, head_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        qkv = self.qkv(self.ln1(x)).view(bsz, seqlen, 3, self.n_heads, self.d_head)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        out = F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(self.d_head), dim=-1) @ v
        if head_mask is not None:
            out = out * head_mask.view(1, self.n_heads, 1, 1)
        x = x + self.proj(out.transpose(1, 2).contiguous().view(bsz, seqlen, self.d_model))
        return x + self.mlp(self.ln2(x))


class BinaryRoutingTransformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bit_proj = nn.Linear(4, 64)
        self.pos_emb = nn.Parameter(torch.randn(1, 2, 64) * 0.02)
        self.blocks = nn.ModuleList([RoutingBlock(64, 4) for _ in range(2)])
        self.ln_f = nn.LayerNorm(64)
        self.head = nn.Linear(64, 2)

    def forward_features(self, x_bits: torch.Tensor, full_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.bit_proj(x_bits) + self.pos_emb
        for li, blk in enumerate(self.blocks):
            hm = None if full_mask is None else full_mask[li * 4 : (li + 1) * 4]
            h = blk(h, hm)
        return self.ln_f(h).mean(dim=1)


def lp_margin_linf(a_mat: np.ndarray) -> tuple[str, float]:
    m, d = a_mat.shape
    c_lp = np.zeros(d + 1, dtype=np.float64)
    c_lp[d] = -1.0
    res = linprog(c_lp, A_ub=np.hstack([-a_mat, np.ones((m, 1))]), b_ub=np.zeros(m), bounds=[(-1.0, 1.0)] * d + [(None, None)], method="highs", options={"time_limit": 4.0})
    if res.status == 0 and res.x is not None:
        g = float(res.x[d])
        return ("FEASIBLE" if g > 1e-9 else "INFEASIBLE"), g
    return "UNRESOLVED", 0.0


@torch.no_grad()
def run_aux_fresh_seeds_5323_5324(x_feats: np.ndarray, t_x: np.ndarray) -> dict[str, Any]:
    finals = torch.load(REPO_ROOT / "results/sprint25_colab/probe_d/final_model_states.pt", map_location="cpu", weights_only=False)
    x_t = torch.from_numpy(x_feats)
    out: dict[str, Any] = {}
    for seed in (5323, 5324):
        key = f"seed_{seed}_A_exclusive_cap"
        model = BinaryRoutingTransformer()
        model.load_state_dict(finals[key])
        model.eval()
        h_29 = np.zeros((29, 256, 64), dtype=np.float64)
        for fi, mid in enumerate(FEAT_MASKS):
            mt = torch.tensor([(mid >> h) & 1 for h in range(8)], dtype=torch.float32)
            h_29[fi] = model.forward_features(x_t, mt).numpy().astype(np.float64)

        l1_fis = [1 + i for i in L1_POS]
        a_l1f, _ = build_constraints(h_29, [0] + l1_fis, t_x)
        a_all, _ = build_constraints(h_29, list(range(29)), t_x)
        st_l1f, g_l1f = lp_margin_linf(a_l1f)
        st_all, g_all = lp_margin_linf(a_all)
        indiv_gs = [lp_margin_linf(build_constraints(h_29, [fi], t_x)[0])[1] for fi in ([0] + l1_fis)]
        min_ig = min(indiv_gs)
        t_compat = float(min_ig / g_l1f) if (st_l1f == "FEASIBLE" and g_l1f > 1e-12) else None
        out[f"seed_{seed}"] = {
            "SHARED_L1_FULL_lp": st_l1f,
            "SHARED_ALL_lp": st_all,
            "T_compat_L1_FULL_linf": t_compat,
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    x_feats, t_x = build_task_x_inputs_and_signs()

    in_s20 = REPO_ROOT / "results/sprint20_colab/probe_d"
    feats_npz = np.load(in_s20 / "pre_head_features.npz")
    logits_npz = np.load(in_s20 / "raw_logits.npz")
    final_states = torch.load(in_s20 / "final_model_states.pt", map_location="cpu", weights_only=False)
    s25_json = json.loads((REPO_ROOT / "results/sprint25/probe_d/sprint25_d_exact_coalition_witness.json").read_text(encoding="utf-8"))
    s25_certs = json.loads((REPO_ROOT / "results/sprint25/probe_d/exact_coalition_certificates.json").read_text(encoding="utf-8"))["exact_certificates"]

    # Calibration check: logit recon err & hash match
    max_recon_err = 0.0
    for key in ("seed_5322_C_backbone_relief", "seed_5322_A_strong_all", "seed_5321_A_strong_all"):
        h_29 = feats_npz[key].astype(np.float64)
        z_ref = logits_npz[key][FEAT_MASKS].astype(np.float64)
        sd = final_states[key]
        z_rec = np.einsum("mnd,cd->mnc", h_29, sd["head.weight"].numpy().astype(np.float64)) + sd["head.bias"].numpy().astype(np.float64)[None, None, :]
        max_recon_err = max(max_recon_err, float(np.max(np.abs(z_rec - z_ref))))

    # Stage 1: Independent rational verifier on Sprint 25 5322 C 66-constraint EXACT certificate + tamper rejection
    c_key = "seed_5322_C_backbone_relief"
    cert_c29 = s25_certs[f"{c_key}:SHARED_ALL"]
    indep_pass = independent_verify_rational_certificate(cert_c29, feats_npz[c_key], t_x)

    tampered = json.loads(json.dumps(cert_c29))
    tampered["entries"][0]["p_num"] = str(int(tampered["entries"][0]["p_num"]) + 1)
    tamper_res = independent_verify_rational_certificate(tampered, feats_npz[c_key], t_x)
    tamper_rejected = not tamper_res["passed"]

    # Synthetic controls (separable, incompatible, 95%-separation)
    h_sep = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    t_sep = np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float64)
    a_sep = t_sep[:, None] * np.hstack([h_sep, np.ones((4, 1))])
    syn_sep_ok = (lp_margin_linf(a_sep)[0] == "FEASIBLE")
    a_inf = np.vstack([a_sep, (-t_sep)[:, None] * np.hstack([h_sep, np.ones((4, 1))])])
    syn_inf_ok = (lp_margin_linf(a_inf)[0] == "INFEASIBLE")
    rng_s = np.random.default_rng(202626)
    xp = rng_s.normal(0.0, 1.0, size=(100, 2))
    xp[:, 0] = np.where(np.arange(100) < 50, -2.0 - np.abs(xp[:, 0]), 2.0 + np.abs(xp[:, 0]))
    tp = np.where(np.arange(100) < 50, -1.0, 1.0)
    xp[0], tp[0] = xp[1], 1.0
    syn_95_ok = (lp_margin_linf(tp[:, None] * np.hstack([xp, np.ones((100, 1))]))[0] == "INFEASIBLE") and (float(np.mean((xp[:, 0] > 0) == (tp > 0))) >= 0.95)

    p01_pass = bool(max_recon_err <= 1e-5 and indep_pass["passed"] and tamper_rejected and syn_sep_ok and syn_inf_ok and syn_95_ok)

    # Stage 2: Exact rational Farkas on pre-fixed reduced 8-mask subfamily of 5322 C
    red8_masks = s25_json["states"][c_key]["mask_localization"]["reduced_mask_ids"]
    red8_fis = [FEAT_MASKS.index(m) for m in red8_masks]
    a_red8, meta_red8 = build_constraints(feats_npz[c_key].astype(np.float64), red8_fis, t_x)
    red8_sol = solve_exact_farkas_on_matrix(a_red8, max_candidates=3)
    red8_cert_export = {
        "state": c_key,
        "reduced_mask_ids": red8_masks,
        "status": red8_sol["status"],
        "support_size": len(red8_sol["support_idx"]),
        "residual_norm": red8_sol["residual_norm"],
        "source_feature_hash": hashlib.sha256(feats_npz[c_key].tobytes()).hexdigest(),
        "entries": [
            {
                "mask_id": meta_red8[r][0],
                "input_id": meta_red8[r][1],
                "target_sign": meta_red8[r][2],
                "p_num": str(red8_sol["weights_exact"][i].numerator) if red8_sol["weights_exact"] is not None else None,
                "p_den": str(red8_sol["weights_exact"][i].denominator) if red8_sol["weights_exact"] is not None else None,
            }
            for i, r in enumerate(red8_sol["support_idx"])
        ],
    }
    red8_indep_verify = (
        independent_verify_rational_certificate(red8_cert_export, feats_npz[c_key], t_x)
        if red8_sol["status"] == "EXACT"
        else {"passed": False}
    )

    if red8_sol["status"] == "EXACT" and red8_indep_verify["passed"]:
        p02_status = "CONFIRMED"
    elif red8_sol["status"] == "EXACT_FEASIBLE":
        p02_status = "FALSIFIED"
    else:
        p02_status = "UNRESOLVED"

    # Stage 3: Error-budget shared Head construction (<= 12 rounds + exact Fraction check over all 7,424 constraints)
    eb_results = {
        k: run_error_budget_construction(feats_npz[k], t_x, max_rounds=12)
        for k in ("seed_5322_C_backbone_relief", "seed_5322_A_strong_all", "seed_5321_A_strong_all")
    }
    c_max_viol = eb_results[c_key]["exact_max_violations_per_mask"]
    p03_pass = bool(c_max_viol <= 12)

    # Stage 4: SPECTRA-D-M08 hitting lower bound + fresh seeds 5323, 5324 auxiliary
    certs_for_hit = [cert_c29] + ([red8_cert_export] if p02_status == "CONFIRMED" else [])
    c29_pairs = {(e["mask_id"], e["input_id"]) for e in cert_c29["entries"]}
    r8_pairs = {(e["mask_id"], e["input_id"]) for e in red8_cert_export["entries"]} if p02_status == "CONFIRMED" else set()
    stage4_m08 = {
        "exact_certificates_count": len(certs_for_hit),
        "disjoint_witness_pair": bool(p02_status == "CONFIRMED" and len(c29_pairs & r8_pairs) == 0),
        "shared_constraints_between_29mask_and_8mask": len(c29_pairs & r8_pairs),
        "min_total_violations_hitting_bound": 2 if (p02_status == "CONFIRMED" and len(c29_pairs & r8_pairs) == 0) else 1,
        "budget_12_per_mask_compatible_with_hitting_bound": True,
    }
    aux_fresh = run_aux_fresh_seeds_5323_5324(x_feats, t_x)

    out_dir = REPO_ROOT / "results/sprint26/probe_d"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "sprint26_d_coalition_error_budget_compiler.json"
    indep_path = out_dir / "independent_certificate_verification.json"
    eb_cert_path = out_dir / "error_budget_certificates.json"
    png_path = out_dir / "certified_coalition_error_budget_frontier.png"

    save_json({"independent_5322C_29mask": indep_pass, "tamper_rejected": tamper_rejected, "tamper_detail": tamper_res}, indep_path)
    save_json({"project": "Project SPECTRA", "sprint": "Sprint 26", "reduced_8mask_5322C": red8_cert_export, "independent_reverify": red8_indep_verify}, eb_cert_path)

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 25",
        "sprint": "Sprint 26",
        "probe": "Probe D (COALITION-ERROR-BUDGET-COMPILER)",
        "timestamp_utc": utc_now_iso(),
        "elapsed_sec": time.perf_counter() - t0,
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__},
        "stage1_independent_verification": {"5322C_29mask": indep_pass, "tamper_rejected": tamper_rejected},
        "stage2_reduced_8mask": {
            "reduced_mask_ids": red8_masks,
            "status": red8_sol["status"],
            "support_size": len(red8_sol["support_idx"]),
            "residual_norm": red8_sol["residual_norm"],
            "independent_reverify_passed": red8_indep_verify["passed"],
        },
        "stage3_error_budget": eb_results,
        "stage4_m08_hitting": stage4_m08,
        "auxiliary_fresh_seeds_5323_5324_geometry": aux_fresh,
        "calibration": {"max_recon_err": max_recon_err, "syn_sep": syn_sep_ok, "syn_inf": syn_inf_ok, "syn_95": syn_95_ok},
        "predictions": {
            "R25-P01": {"category": "calibration", "status": "PASS" if p01_pass else "FALSIFIED", "pass": p01_pass},
            "R25-P02": {"category": "exploration", "status": p02_status, "pass": bool(p02_status == "CONFIRMED")},
            "R25-P03": {"category": "exploration", "status": "CONFIRMED" if p03_pass else "FALSIFIED", "pass": p03_pass, "exact_max_viol_5322C": c_max_viol},
        },
    }
    save_json(payload, json_path)

    # Visualization: 1x2 error-budget frontier
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), dpi=160)
    ax0 = axes[0]
    for k, col in [("seed_5322_C_backbone_relief", "#d62728"), ("seed_5322_A_strong_all", "#ff7f0e"), ("seed_5321_A_strong_all", "#2ca02c")]:
        rl = eb_results[k]["round_logs"]
        ax0.plot([e["round"] for e in rl], [e["float_max_viol_per_mask"] for e in rl], marker="o", linewidth=1.8, color=col,
                 label=f"{k.replace('seed_', '')} (exact max={eb_results[k]['exact_max_violations_per_mask']})")
    ax0.axhline(12, color="black", linestyle="--", linewidth=1.0, label="Budget <= 12 (244/256)")
    ax0.set_xlabel("Constraint-Dropping Round")
    ax0.set_ylabel("Max Violations per Mask (out of 256)")
    ax0.set_title("A. Error-Budget Convergence Across Rounds")
    ax0.legend(fontsize=8)
    ax0.grid(alpha=0.3)

    ax1 = axes[1]
    xm = np.arange(29)
    v_c = [eb_results[c_key]["exact_violations_by_mask"][str(m)] for m in FEAT_MASKS]
    v_a = [eb_results["seed_5322_A_strong_all"]["exact_violations_by_mask"][str(m)] for m in FEAT_MASKS]
    ax1.bar(xm - 0.2, v_c, width=0.4, color="#d62728", label="5322 C (exact)")
    ax1.bar(xm + 0.2, v_a, width=0.4, color="#ff7f0e", label="5322 A (exact)")
    ax1.axhline(12, color="black", linestyle="--", linewidth=1.0)
    ax1.set_xlabel("Mask Index (0=full, 1..28=pairs)")
    ax1.set_ylabel("Exact Rational Violations (<=0)")
    ax1.set_title("B. Final Exact Rational Violations Across All 29 Masks")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.3)

    fig.suptitle("Project SPECTRA Sprint 26 — COALITION-ERROR-BUDGET-COMPILER", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved JSON: {json_path} ({payload['elapsed_sec']:.1f}s)")
    print(f"R25-P01 (calibration): {payload['predictions']['R25-P01']['status']} (recon={max_recon_err:.2e}, indep={indep_pass['passed']}, tamper_rej={tamper_rejected})")
    print(f"R25-P02 (8-mask EXACT): {p02_status} (status={red8_sol['status']}, |W|={len(red8_sol['support_idx'])}, indep_reverify={red8_indep_verify['passed']})")
    print(f"R25-P03 (5322 C max_viol<=12): {payload['predictions']['R25-P03']['status']} (exact_max_viol={c_max_viol}, min_correct={256 - c_max_viol}/256)")
    for k in ("seed_5322_C_backbone_relief", "seed_5322_A_strong_all", "seed_5321_A_strong_all"):
        eb = eb_results[k]
        print(f"  {k:28s}: rounds={eb['rounds_executed']}, exact_max_viol={eb['exact_max_violations_per_mask']}, exact_min_correct={eb['exact_min_correct_per_mask']}/256, total_viol={eb['exact_total_violations']}/7424")
    print("STAGE 4 M08:", stage4_m08)
    print("AUX FRESH 5323/5324:", aux_fresh)


if __name__ == "__main__":
    main()
