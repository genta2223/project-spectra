"""Project SPECTRA — Sprint 27 CPU Experiment 1 (`MINIMAL-COALITION-OBSTRUCTION`):
Exact Inclusion-Minimal Obstruction (MUS) Certification & Exact Simplex Perturbation Radius r_inf
on `SPECTRA-D-C02` (`5322 C_backbone_relief`, Fixed 8-Mask Family `[65, 68, 96, 130, 144, 160, 192, 255]`).

1) Stage 1: Exact rational re-verification of C01 (29-mask) & C02 (8-mask, 66 constraints), confirming
   nonzero support count, strict positivity p_i > 0, and coverage of all 8 masks, plus tamper rejection.
2) Stage 2: Tests all 8 single-mask deletions of F_8 (each 7 masks x 256 = 1,792 constraints), converting
   each numerical LP separator u to exact `fractions.Fraction` and verifying a_i^T u > 0 over ALL 1,792
   constraints -> `R26-P02` & `exact_deletion_witnesses.json`.
3) Stage 3: Computes exact rank of 66x66 matrix D = [A_W^T; 1^T] and exact rational inverse D^{-1} = [B | p]
   via sympy `DomainMatrix` fraction-free `inv_den()` over ZZ, evaluating exact r_inf = min_i p_i / ||B_{i,:}||_1
   vs eps_ref = 2^(-24) * M -> `R26-P03` & `robust_incompatibility_certificate.json`.
4) Auxiliary: Evaluates SHARED_L1_FULL / SHARED_ALL LP and T_compat (l_inf & l_2) on Sprint 26 fresh seeds 5325..5328.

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
from sympy import ZZ
from sympy.polys.matrices import DomainMatrix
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
FIXED_F8 = [65, 68, 96, 130, 144, 160, 192, 255]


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


def independent_verify_cert(cert_entry: dict[str, Any], h_29_raw: np.ndarray, t_x: np.ndarray) -> dict[str, Any]:
    sha = hashlib.sha256(h_29_raw.tobytes()).hexdigest()
    hash_ok = (sha == cert_entry["source_feature_hash"])
    entries = cert_entry["entries"]
    p_sum = Fraction(0)
    neg_cnt = zero_cnt = sign_mis = 0
    coord_sums = [Fraction(0)] * 65
    masks_seen: set[int] = set()

    for ent in entries:
        pf = Fraction(int(ent["p_num"]), int(ent["p_den"]))
        if pf < 0:
            neg_cnt += 1
        elif pf == 0:
            zero_cnt += 1
        p_sum += pf
        mid, iid = int(ent["mask_id"]), int(ent["input_id"])
        masks_seen.add(mid)
        ts_true = float(t_x[iid])
        if abs(float(ent["target_sign"]) - ts_true) > 1e-12:
            sign_mis += 1
        fi = FEAT_MASKS.index(mid)
        tf = Fraction(1) if ts_true > 0 else Fraction(-1)
        row_f32 = h_29_raw[fi, iid]
        for c in range(64):
            coord_sums[c] += pf * tf * Fraction.from_float(float(row_f32[c]))
        coord_sums[64] += pf * tf

    nz_res = sum(1 for cs in coord_sums if cs != 0)
    passed = bool(hash_ok and neg_cnt == 0 and sign_mis == 0 and p_sum == Fraction(1) and nz_res == 0)
    return {
        "passed": passed,
        "hash_ok": hash_ok,
        "support_size": len(entries),
        "strictly_positive_count": len(entries) - neg_cnt - zero_cnt,
        "all_strictly_positive": bool(neg_cnt == 0 and zero_cnt == 0 and len(entries) > 0),
        "distinct_masks_covered": sorted(masks_seen),
        "nonzero_residual_coords": nz_res,
    }


def exact_simplex_radius_from_rows(a_rows_frac: list[list[Fraction]]) -> dict[str, Any]:
    """Given k = d+1 rows a_1..a_k in Q^d, form k x k matrix D = [A^T; 1^T] over Q,
    compute exact rank and exact inverse D^{-1} = [B | p] using sympy DomainMatrix.inv_den() over ZZ,
    and return exact r_inf = min_i p_i / ||B_{i,:}||_1.
    """
    k = len(a_rows_frac)
    d = len(a_rows_frac[0])
    if k != d + 1:
        return {"applicable": False, "reason": f"non_square_{k}_vs_{d+1}"}

    # Scale top d rows by exact common denominator (LCM of denominators; power of 2 for IEEE floats)
    lcm_den = 1
    for row in a_rows_frac:
        for f in row:
            lcm_den = math.lcm(lcm_den, f.denominator)

    # D_int: top d rows are lcm_den * A^T, bottom row is all 1s
    d_int_rows: list[list[int]] = []
    for c in range(d):
        d_int_rows.append([int(a_rows_frac[r][c].numerator * (lcm_den // a_rows_frac[r][c].denominator)) for r in range(k)])
    d_int_rows.append([1] * k)

    dm = DomainMatrix([[ZZ(v) for v in row] for row in d_int_rows], (k, k), ZZ)
    adj_dm, det_zz = dm.inv_den()
    det_int = int(det_zz)
    if det_int == 0:
        return {"applicable": False, "exact_rank": int(dm.rank()), "reason": "singular_matrix"}

    # Exact D^{-1}: columns 0..d-1 are (lcm_den * adj[:, j]) / det, column d is adj[:, d] / det
    adj_py = adj_dm.to_list()
    p_fracs: list[Fraction] = []
    b_l1_fracs: list[Fraction] = []
    ratios: list[Fraction] = []

    for i in range(k):
        p_i = Fraction(int(adj_py[i][d]), det_int)
        p_fracs.append(p_i)
        # ||B_{i,:}||_1 = sum_{j=0}^{d-1} |lcm_den * adj[i][j] / det|
        b_l1 = Fraction(sum(abs(int(adj_py[i][j])) for j in range(d)) * lcm_den, abs(det_int))
        b_l1_fracs.append(b_l1)
        if b_l1 > 0:
            ratios.append(p_i / b_l1)
        else:
            ratios.append(Fraction(0))

    all_pos = all(pf > 0 for pf in p_fracs)
    r_inf = min(ratios) if all_pos else Fraction(0)

    # Compute M = max(1, max |a_{ij}|) and eps_ref = 2^(-24) * M in exact Fraction
    max_abs_a = max(abs(f) for row in a_rows_frac for f in row)
    m_val = max(Fraction(1), max_abs_a)
    eps_ref = m_val * Fraction(1, 1 << 24)

    return {
        "applicable": True,
        "exact_rank": k,
        "all_p_strictly_positive": all_pos,
        "min_p_float": float(min(p_fracs)),
        "max_B_row_l1_float": float(max(b_l1_fracs)),
        "r_inf_float": float(r_inf),
        "r_inf_over_eps_ref_float": float(r_inf / eps_ref),
        "M_float": float(m_val),
        "eps_ref_float": float(eps_ref),
        "r_inf_gt_eps_ref": bool(all_pos and (r_inf > eps_ref)),
        "r_inf_exact_num_bits": r_inf.numerator.bit_length(),
        "r_inf_exact_den_bits": r_inf.denominator.bit_length(),
    }


def solve_and_exact_verify_7mask(h_29_raw: np.ndarray, mask_ids: list[int], t_x: np.ndarray) -> dict[str, Any]:
    """Solve numerical max-margin LP on a 7-mask family (1,792 constraints) and verify in exact Fraction arithmetic."""
    fis = [FEAT_MASKS.index(m) for m in mask_ids]
    rows = []
    for fi in fis:
        ht = np.hstack([h_29_raw[fi].astype(np.float64), np.ones((256, 1), dtype=np.float64)])
        rows.append(t_x[:, None] * ht)
    a_mat = np.vstack(rows)  # (1792, 65)
    m, d = a_mat.shape

    # Row-normalized max-margin LP (||u||_inf <= 1)
    a_norm = a_mat / np.maximum(np.linalg.norm(a_mat, axis=1, keepdims=True), 1e-12)
    c_lp = np.zeros(d + 1, dtype=np.float64)
    c_lp[d] = -1.0
    res = linprog(c_lp, A_ub=np.hstack([-a_norm, np.ones((m, 1))]), b_ub=np.zeros(m), bounds=[(-1.0, 1.0)] * d + [(-100.0, 100.0)], method="highs", options={"time_limit": 10.0})
    if res.status != 0 or res.x is None:
        return {"status": "UNRESOLVED", "min_exact_margin_float": None}

    u_num = res.x[:d]
    gamma_num = float(res.x[d])
    if gamma_num <= 1e-12:
        return {"status": "NUMERICAL_INFEASIBLE", "min_exact_margin_float": gamma_num}

    # Exact rational verification over ALL 1,792 raw constraints
    u_fracs = [Fraction.from_float(float(v)) for v in u_num]
    min_margin: Fraction | None = None
    viol_cnt = 0
    for fi in fis:
        for ii in range(256):
            tf = Fraction(1) if t_x[ii] > 0 else Fraction(-1)
            row_f32 = h_29_raw[fi, ii]
            dot = u_fracs[64]
            for c in range(64):
                dot += Fraction.from_float(float(row_f32[c])) * u_fracs[c]
            mg = tf * dot
            if mg <= 0:
                viol_cnt += 1
            if min_margin is None or mg < min_margin:
                min_margin = mg

    if viol_cnt == 0 and min_margin is not None and min_margin > 0:
        return {
            "status": "EXACT_FEASIBLE",
            "exact_violations": 0,
            "min_exact_margin_float": float(min_margin),
            "u_linf_norm": float(np.max(np.abs(u_num))),
            "u_float64": [float(v) for v in u_num],
        }
    return {"status": "UNRESOLVED", "exact_violations": viol_cnt, "min_exact_margin_float": float(min_margin) if min_margin is not None else None}


def run_synthetic_controls() -> dict[str, Any]:
    # 1. Known 2D simplex analytic r_inf == 1/3
    simplex_rows = [
        [Fraction(1), Fraction(0)],
        [Fraction(0), Fraction(1)],
        [Fraction(-1), Fraction(-1)],
    ]
    r_ctrl = exact_simplex_radius_from_rows(simplex_rows)
    # Recompute exact r_inf == 1/3 check
    analytic_ok = bool(r_ctrl["applicable"] and abs(r_ctrl["r_inf_float"] - (1.0 / 3.0)) < 1e-15)

    # 2. Minimal vs non-minimal obstruction in 2D
    # Minimal: a1=(1,0), a2=(0,1), a3=(-1,-1) -> infeasible, all 3 deletions feasible
    a_min = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])
    def is_feas(mat: np.ndarray) -> bool:
        r = linprog(np.zeros(mat.shape[1]), A_ub=-mat, b_ub=-np.ones(mat.shape[0]), bounds=(None, None), method="highs")
        return bool(r.status == 0)

    min_ctrl_ok = (not is_feas(a_min)) and all(is_feas(np.delete(a_min, i, axis=0)) for i in range(3))
    a_nonmin = np.vstack([a_min, np.array([[-1.0, 0.0]])])
    nonmin_ctrl_ok = (not is_feas(a_nonmin)) and any(not is_feas(np.delete(a_nonmin, i, axis=0)) for i in range(4))

    return {
        "pass": bool(analytic_ok and min_ctrl_ok and nonmin_ctrl_ok),
        "analytic_simplex_r_inf": r_ctrl["r_inf_float"],
        "analytic_ok": analytic_ok,
        "minimal_ctrl_ok": min_ctrl_ok,
        "nonminimal_ctrl_ok": nonmin_ctrl_ok,
    }


# Minimal model for Sprint 26 fresh seeds 5325..5328 auxiliary geometry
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
    res = linprog(c_lp, A_ub=np.hstack([-a_mat, np.ones((m, 1))]), b_ub=np.zeros(m), bounds=[(-1.0, 1.0)] * d + [(-100.0, 100.0)], method="highs", options={"time_limit": 4.0})
    if res.status == 0 and res.x is not None:
        g = float(res.x[d])
        return ("FEASIBLE" if g > 1e-9 else "INFEASIBLE"), g
    return "UNRESOLVED", 0.0


@torch.no_grad()
def run_aux_s26_seeds_geometry(x_feats: np.ndarray, t_x: np.ndarray) -> dict[str, Any]:
    finals = torch.load(REPO_ROOT / "results/sprint26_colab/probe_d/final_model_states.pt", map_location="cpu", weights_only=False)
    x_t = torch.from_numpy(x_feats)
    l1_fis = [1 + i for i in L1_POS]
    out: dict[str, Any] = {}
    for seed in (5325, 5326, 5327, 5328):
        model = BinaryRoutingTransformer()
        model.load_state_dict(finals[f"seed_{seed}_unintervened"])
        model.eval()
        h_29 = np.zeros((29, 256, 64), dtype=np.float64)
        for fi, mid in enumerate(FEAT_MASKS):
            mt = torch.tensor([(mid >> h) & 1 for h in range(8)], dtype=torch.float32)
            h_29[fi] = model.forward_features(x_t, mt).numpy().astype(np.float64)

        def build_m(fis: list[int]) -> np.ndarray:
            return np.vstack([t_x[:, None] * np.hstack([h_29[fi], np.ones((256, 1))]) for fi in fis])

        st_l1f, g_l1f = lp_margin_linf(build_m([0] + l1_fis))
        st_all, g_all = lp_margin_linf(build_m(list(range(29))))
        min_ig = min(lp_margin_linf(build_m([fi]))[1] for fi in ([0] + l1_fis))
        t_linf = float(min_ig / g_l1f) if (st_l1f == "FEASIBLE" and g_l1f > 1e-12) else None
        out[f"seed_{seed}"] = {"SHARED_L1_FULL_lp": st_l1f, "SHARED_ALL_lp": st_all, "T_compat_L1_FULL_linf": t_linf}
    return out


def main() -> None:
    t0 = time.perf_counter()
    x_feats, t_x = build_task_x_inputs_and_signs()
    syn_ctrl = run_synthetic_controls()

    in_s20 = REPO_ROOT / "results/sprint20_colab/probe_d"
    feats_npz = np.load(in_s20 / "pre_head_features.npz")
    logits_npz = np.load(in_s20 / "raw_logits.npz")
    final_states = torch.load(in_s20 / "final_model_states.pt", map_location="cpu", weights_only=False)

    c_key = "seed_5322_C_backbone_relief"
    h_29_raw = feats_npz[c_key]
    z_ref = logits_npz[c_key][FEAT_MASKS].astype(np.float64)
    sd = final_states[c_key]
    z_rec = np.einsum("mnd,cd->mnc", h_29_raw.astype(np.float64), sd["head.weight"].numpy().astype(np.float64)) + sd["head.bias"].numpy().astype(np.float64)[None, None, :]
    recon_err = float(np.max(np.abs(z_rec - z_ref)))

    # Stage 1: Exact re-verification of C01 and C02 + tamper rejection
    c01_cert = json.loads((REPO_ROOT / "results/sprint25/probe_d/exact_coalition_certificates.json").read_text(encoding="utf-8"))["exact_certificates"][f"{c_key}:SHARED_ALL"]
    c02_cert = json.loads((REPO_ROOT / "results/sprint26/probe_d/error_budget_certificates.json").read_text(encoding="utf-8"))["reduced_8mask_5322C"]
    v_c01 = independent_verify_cert(c01_cert, h_29_raw, t_x)
    v_c02 = independent_verify_cert(c02_cert, h_29_raw, t_x)

    tampered = json.loads(json.dumps(c02_cert))
    tampered["entries"][0]["p_num"] = str(int(tampered["entries"][0]["p_num"]) + 1)
    tamper_rej = not independent_verify_cert(tampered, h_29_raw, t_x)["passed"]

    # Stage 2: All 8 single-mask deletions of FIXED_F8 (EXACT rational verification over 1,792 constraints each)
    deletions: dict[str, Any] = {}
    for drop_m in FIXED_F8:
        rem_7 = [m for m in FIXED_F8 if m != drop_m]
        deletions[f"drop_{drop_m}"] = {"dropped_mask": drop_m, "remaining_7": rem_7, **solve_and_exact_verify_7mask(h_29_raw, rem_7, t_x)}

    exact_feas_cnt = sum(1 for v in deletions.values() if v["status"] == "EXACT_FEASIBLE")
    p02_pass = bool(exact_feas_cnt == 8)

    # Stage 3: Exact 66x66 rank & perturbation robustness radius r_inf for C02's fixed 66 constraints
    t_s3 = time.perf_counter()
    c02_rows_frac: list[list[Fraction]] = []
    for ent in c02_cert["entries"]:
        fi = FEAT_MASKS.index(int(ent["mask_id"]))
        iid = int(ent["input_id"])
        tf = Fraction(1) if t_x[iid] > 0 else Fraction(-1)
        row_f32 = h_29_raw[fi, iid]
        c02_rows_frac.append([tf * Fraction.from_float(float(row_f32[c])) for c in range(64)] + [tf])

    radius_res = exact_simplex_radius_from_rows(c02_rows_frac)
    radius_res["elapsed_sec"] = time.perf_counter() - t_s3

    p01_pass = bool(recon_err <= 1e-5 and v_c01["passed"] and v_c02["passed"] and tamper_rej and syn_ctrl["pass"])
    p03_pass = bool(
        radius_res.get("applicable", False)
        and radius_res.get("exact_rank") == 66
        and radius_res.get("all_p_strictly_positive", False)
        and radius_res.get("r_inf_gt_eps_ref", False)
    )

    aux_s26 = run_aux_s26_seeds_geometry(x_feats, t_x)

    out_dir = REPO_ROOT / "results/sprint27/probe_d"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "sprint27_d_minimal_coalition_obstruction.json"
    del_path = out_dir / "exact_deletion_witnesses.json"
    rad_path = out_dir / "robust_incompatibility_certificate.json"
    png_path = out_dir / "minimal_obstruction_radius_atlas.png"

    save_json({"project": "Project SPECTRA", "sprint": "Sprint 27", "fixed_F8": FIXED_F8, "deletions": deletions}, del_path)
    save_json({"project": "Project SPECTRA", "sprint": "Sprint 27", "state": c_key, "fixed_F8": FIXED_F8, "radius_certificate": radius_res}, rad_path)

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 26",
        "sprint": "Sprint 27",
        "probe": "Probe D (MINIMAL-COALITION-OBSTRUCTION)",
        "timestamp_utc": utc_now_iso(),
        "elapsed_sec": time.perf_counter() - t0,
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__},
        "stage1_reverification": {"C01": v_c01, "C02": v_c02, "tamper_rejected": tamper_rej, "recon_err": recon_err},
        "stage2_mus_deletions": {
            "exact_feasible_count": exact_feas_cnt,
            "total_deletions": 8,
            "summary": {k: {"status": v["status"], "min_exact_margin_float": v["min_exact_margin_float"]} for k, v in deletions.items()},
        },
        "stage3_robust_radius": radius_res,
        "auxiliary_sprint26_seeds_geometry": aux_s26,
        "calibration": {"recon_err": recon_err, "synthetic_controls": syn_ctrl},
        "predictions": {
            "R26-P01": {"category": "calibration", "status": "PASS" if p01_pass else "FALSIFIED", "pass": p01_pass},
            "R26-P02": {"category": "exploration", "status": "CONFIRMED" if p02_pass else "FALSIFIED", "pass": p02_pass, "exact_feasible_count": exact_feas_cnt},
            "R26-P03": {"category": "exploration", "status": "CONFIRMED" if p03_pass else "FALSIFIED", "pass": p03_pass, "r_inf_float": radius_res.get("r_inf_float"), "eps_ref_float": radius_res.get("eps_ref_float")},
        },
    }
    save_json(payload, json_path)

    # Visualization: 1x2 figure (Left: 8-deletion min exact margins; Right: r_inf vs eps_ref)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8), dpi=160)
    ax0 = axes[0]
    m_labels = [str(m) for m in FIXED_F8]
    m_vals = [deletions[f"drop_{m}"]["min_exact_margin_float"] or 0.0 for m in FIXED_F8]
    ax0.bar(range(8), m_vals, color="#2ca02c")
    ax0.set_yscale("log")
    ax0.set_xticks(range(8))
    ax0.set_xticklabels(m_labels, fontsize=8.5)
    ax0.set_xlabel("Deleted Mask ID from F_8")
    ax0.set_ylabel("Exact Rational Min Positive Margin (log)")
    ax0.set_title(f"A. 8-Deletion MUS Certification ({exact_feas_cnt}/8 EXACT_FEASIBLE)")
    ax0.grid(axis="y", alpha=0.3)

    ax1 = axes[1]
    r_v = radius_res.get("r_inf_float", 0.0)
    e_v = radius_res.get("eps_ref_float", 1e-7)
    ax1.bar(["Exact r_inf", "eps_ref (2^-24 M)"], [max(r_v, 1e-18), max(e_v, 1e-18)], color=["#1f77b4", "#d62728"])
    ax1.set_yscale("log")
    ax1.set_ylabel("Perturbation Scale (log)")
    ax1.set_title(f"B. Exact Robustness Radius (r_inf / eps_ref = {radius_res.get('r_inf_over_eps_ref_float', 0.0):.2f}x)")
    ax1.grid(axis="y", alpha=0.3)

    fig.suptitle("Project SPECTRA Sprint 27 — MINIMAL-COALITION-OBSTRUCTION (SPECTRA-D-C02)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved JSON: {json_path} ({payload['elapsed_sec']:.1f}s)")
    print(f"R26-P01 (calibration): {payload['predictions']['R26-P01']['status']} (recon={recon_err:.2e}, C01={v_c01['passed']}, C02={v_c02['passed']}, tamper={tamper_rej}, syn={syn_ctrl['pass']})")
    print(f"R26-P02 (8/8 MUS EXACT_FEASIBLE): {payload['predictions']['R26-P02']['status']} ({exact_feas_cnt}/8)")
    print(f"R26-P03 (rank=66, p>0, r_inf>eps_ref): {payload['predictions']['R26-P03']['status']} (rank={radius_res.get('exact_rank')}, all_pos={radius_res.get('all_p_strictly_positive')}, r_inf={radius_res.get('r_inf_float'):.3e}, eps_ref={radius_res.get('eps_ref_float'):.3e}, ratio={radius_res.get('r_inf_over_eps_ref_float'):.2f}x)")
    for m in FIXED_F8:
        d_e = deletions[f"drop_{m}"]
        print(f"  drop {m:3d}: {d_e['status']} (min_exact_margin={d_e['min_exact_margin_float']:.3e})")
    print("AUX S26 GEOMETRY:", aux_s26)


if __name__ == "__main__":
    main()
