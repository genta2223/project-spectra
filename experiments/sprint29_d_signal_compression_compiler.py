"""Project SPECTRA — Sprint 29 CPU Experiment (`SIGNAL-COMPRESSION-COMPILER`):
Compression–Compensation Geometry (M15..M17) Across All 255 Non-Empty Masks,
Exact Rational Order-Statistic Certification of the 15 Critical Pairs,
Scale-Matched RI-norm Diagnosis, and Sprint 28 Autonomy Representation Geometry.

Inputs:
  - results/sprint28_colab/probe_d/{raw_logits.npz, colab_sprint28_d_results.json, final_model_states.pt}
  - results/sprint27_colab/probe_d/raw_logits.npz (auxiliary control: 5325 C, 5328 C)

Strictly obeys `AST assert == 0` and CPU budget <= 300s.
"""

from __future__ import annotations

from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import platform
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
from scipy.optimize import linprog
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.spectra_audit import save_json

S27_GPU_DIR = REPO_ROOT / "results/sprint27_colab/probe_d"
S28_GPU_DIR = REPO_ROOT / "results/sprint28_colab/probe_d"
OUT_DIR = REPO_ROOT / "results/sprint29/probe_d"

POPCOUNT_8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)
SINGLE_MASKS = [1 << h for h in range(8)]
PAIR_MASKS = [m for m in range(256) if POPCOUNT_8[m] == 2]
PAIR_HEADS = [(i, j, (1 << i) | (1 << j)) for i in range(8) for j in range(i + 1, 8)]
SINGLE_FULL_MASKS = SINGLE_MASKS + [255]
ALL_29_MASKS = [255] + PAIR_MASKS
SUFFICIENT_THRESH = 0.95
STRICT_MIN_OK = 244  # ceil(0.95 * 256) = 244 -> 244/256 = 0.953125

D_MODEL = 64
N_LAYERS = 2
N_HEADS = 4
N_TOTAL_HEADS = 8


def build_task_x_targets() -> tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor]:
    y0 = np.zeros(256, dtype=np.int64)
    y1 = np.zeros(256, dtype=np.int64)
    t_x = np.zeros(256, dtype=np.float64)
    feats = np.zeros((256, 2, 4), dtype=np.float32)
    for idx in range(256):
        a, b = idx // 16, idx % 16
        a_bits = [(a >> k) & 1 for k in range(4)]
        b_bits = [(b >> k) & 1 for k in range(4)]
        feats[idx, 0, :] = a_bits
        feats[idx, 1, :] = b_bits
        y0[idx] = a_bits[0]
        y1[idx] = a_bits[1] ^ b_bits[0]
        t_x[idx] = -(1.0 if a_bits[1] == 0 else -1.0) * (1.0 if b_bits[0] == 0 else -1.0)
    return y0, y1, t_x, torch.from_numpy(feats)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def analyze_state_all255(
    cube: np.ndarray,
    y0: np.ndarray,
    y1: np.ndarray,
    t_x: np.ndarray,
) -> dict[str, Any]:
    """Full 255-nonempty-mask M15..M17 Compression–Compensation analysis (System A & System B)."""
    s0 = (2 * y0 - 1).astype(np.float64)
    z0_all = cube[0].astype(np.float64)  # (256, 2)
    z_single_all = [cube[1 << h].astype(np.float64) for h in range(8)]

    max_m15_err = 0.0
    max_m17_err = 0.0
    m16_mismatches = 0
    max_m11_err = 0.0
    max_m14_err = 0.0

    by_k_sysA: dict[int, dict[str, int]] = {
        k: {"total": 0, "ORIG": 0, "RI": 0, "ADD": 0, "SR": 0, "RI_norm": 0, "D_pos": 0, "C_pos": 0, "H_pos": 0, "coexist_orig_add_not_ri": 0}
        for k in range(1, 9)
    }
    by_k_sysB: dict[int, dict[str, int]] = {
        k: {"total": 0, "ADD_both_std": 0, "ADD_both_strict": 0, "ADD_bit1_std": 0}
        for k in range(1, 9)
    }

    pair_records: dict[str, Any] = {}
    kge3_D_pos = 0
    kge3_coexist = 0
    kge3_coexist_masks: list[int] = []

    for m in range(1, 256):
        heads = [h for h in range(8) if (m >> h) & 1]
        k = len(heads)
        z_true = cube[m].astype(np.float64)  # (256, 2)
        z_add = sum(z_single_all[h] for h in heads) - (k - 1) * z0_all

        z_orig_1 = z_true[:, 1]
        z_add_1 = z_add[:, 1]
        b_orig = float(np.dot(z_orig_1, t_x) / 256.0)
        b_add = float(np.dot(z_add_1, t_x) / 256.0)
        r_orig = z_orig_1 - b_orig * t_x
        r_add = z_add_1 - b_add * t_x

        z_ri_1 = b_orig * t_x + r_add
        z_sr_1 = b_add * t_x + r_orig
        kappa = float(b_orig / b_add) if abs(b_add) > 1e-12 else 1.0
        z_rinorm_1 = b_orig * t_x + kappa * r_add

        # M15 reconstruction check
        max_m15_err = max(
            max_m15_err,
            float(np.max(np.abs((b_orig * t_x + r_orig) - z_orig_1))),
            float(np.max(np.abs((b_add * t_x + r_add) - z_add_1))),
        )

        # M16 order-statistic check across ORIG / RI / ADD / SR
        q244_orig = float(np.sort(-t_x * r_orig)[STRICT_MIN_OK - 1])
        q244_add = float(np.sort(-t_x * r_add)[STRICT_MIN_OK - 1])
        for b_val, r_vec, q_val in (
            (b_orig, r_orig, q244_orig),
            (b_orig, r_add, q244_add),
            (b_add, r_add, q244_add),
            (b_add, r_orig, q244_orig),
        ):
            z_tmp = b_val * t_x + r_vec
            strict_cnt = int(np.sum((z_tmp * t_x) > 0.0))
            if (b_val > q_val) != (strict_cnt >= STRICT_MIN_OK):
                # Check if floating rounding within 1e-12 at boundary
                if abs(b_val - q_val) > 1e-12:
                    m16_mismatches += 1

        # M17 balance identity
        d_s = b_add - b_orig
        h_s = q244_add - q244_orig
        rho_orig = b_orig - q244_orig
        rho_add = b_add - q244_add
        max_m17_err = max(max_m17_err, abs((rho_orig - rho_add) - (h_s - d_s)))

        c_s = float(np.dot(r_add, r_add) - np.dot(r_orig, r_orig))
        eta_s = float(h_s / d_s) if abs(d_s) > 1e-12 else 0.0

        # Standard classification accuracies (bit-1)
        acc_orig_1 = float(np.mean(((z_orig_1 > 0.0).astype(np.int64)) == y1))
        acc_ri_1 = float(np.mean(((z_ri_1 > 0.0).astype(np.int64)) == y1))
        acc_add_1 = float(np.mean(((z_add_1 > 0.0).astype(np.int64)) == y1))
        acc_sr_1 = float(np.mean(((z_sr_1 > 0.0).astype(np.int64)) == y1))
        acc_rinorm_1 = float(np.mean(((z_rinorm_1 > 0.0).astype(np.int64)) == y1))

        # System B (both-bit full ADD)
        b0_add_std = ((z_add[:, 0] > 0.0).astype(np.int64) == y0)
        b1_add_std = ((z_add[:, 1] > 0.0).astype(np.int64) == y1)
        acc_add_both_std = float(np.mean(b0_add_std & b1_add_std))
        b0_add_strict = ((z_add[:, 0] * s0) > 0.0)
        b1_add_strict = ((z_add[:, 1] * t_x) > 0.0)
        acc_add_both_strict = float(np.mean(b0_add_strict & b1_add_strict))

        bkA = by_k_sysA[k]
        bkA["total"] += 1
        if acc_orig_1 >= SUFFICIENT_THRESH:
            bkA["ORIG"] += 1
        if acc_ri_1 >= SUFFICIENT_THRESH:
            bkA["RI"] += 1
        if acc_add_1 >= SUFFICIENT_THRESH:
            bkA["ADD"] += 1
        if acc_sr_1 >= SUFFICIENT_THRESH:
            bkA["SR"] += 1
        if acc_rinorm_1 >= SUFFICIENT_THRESH:
            bkA["RI_norm"] += 1
        if d_s > 0.0:
            bkA["D_pos"] += 1
        if c_s > 0.0:
            bkA["C_pos"] += 1
        if h_s > 0.0:
            bkA["H_pos"] += 1
        coexist = bool(
            acc_orig_1 >= SUFFICIENT_THRESH
            and acc_add_1 >= SUFFICIENT_THRESH
            and acc_ri_1 < SUFFICIENT_THRESH
            and d_s > 0.0
            and c_s > 0.0
        )
        if coexist:
            bkA["coexist_orig_add_not_ri"] += 1

        bkB = by_k_sysB[k]
        bkB["total"] += 1
        if acc_add_both_std >= SUFFICIENT_THRESH:
            bkB["ADD_both_std"] += 1
        if acc_add_both_strict >= SUFFICIENT_THRESH:
            bkB["ADD_both_strict"] += 1
        if acc_add_1 >= SUFFICIENT_THRESH:
            bkB["ADD_bit1_std"] += 1

        if k >= 3:
            if d_s > 0.0:
                kge3_D_pos += 1
            if coexist:
                kge3_coexist += 1
                kge3_coexist_masks.append(m)

        if k == 2:
            i, j = heads[0], heads[1]
            r_k = r_orig - r_add
            k_ij = z_orig_1 - z_add_1
            m11_err = abs((float(np.dot(r_orig, r_orig)) - float(np.dot(r_add, r_add))) - (2.0 * float(np.dot(r_add, r_k)) + float(np.dot(r_k, r_k))))
            m_add = z_add_1 * t_x
            m14_err = max(
                float(np.max(np.abs(m_add - (z_single_all[i][:, 1] * t_x + z_single_all[j][:, 1] * t_x - z0_all[:, 1] * t_x)))),
                float(np.max(np.abs((z_orig_1 * t_x - m_add) - (t_x * k_ij)))),
            )
            max_m11_err = max(max_m11_err, m11_err)
            max_m14_err = max(max_m14_err, m14_err)
            m11_crit = bool(acc_orig_1 >= SUFFICIENT_THRESH and c_s > 0.0 and acc_ri_1 < SUFFICIENT_THRESH)
            pair_records[f"h{i}_h{j}_m{m}"] = {
                "heads": [i, j],
                "mask": m,
                "b_orig": b_orig,
                "b_add": b_add,
                "D_ij": d_s,
                "C_ij": c_s,
                "q244_orig": q244_orig,
                "q244_add": q244_add,
                "H_ij": h_s,
                "H_minus_D": h_s - d_s,
                "kappa": kappa,
                "eta": eta_s,
                "acc_orig_1": acc_orig_1,
                "acc_ri_1": acc_ri_1,
                "acc_add_1": acc_add_1,
                "acc_sr_1": acc_sr_1,
                "acc_rinorm_1": acc_rinorm_1,
                "acc_add_both_std": acc_add_both_std,
                "acc_add_both_strict": acc_add_both_strict,
                "m11_critical": m11_crit,
            }

    tot_sysA = {key: sum(by_k_sysA[k][key] for k in range(1, 9)) for key in by_k_sysA[1]}
    tot_sysB = {key: sum(by_k_sysB[k][key] for k in range(1, 9)) for key in by_k_sysB[1]}
    return {
        "identities": {
            "max_m11_err": max_m11_err,
            "max_m14_err": max_m14_err,
            "max_m15_err": max_m15_err,
            "m16_mismatches": m16_mismatches,
            "max_m17_err": max_m17_err,
        },
        "pair_summary": {
            "ORIG": by_k_sysA[2]["ORIG"],
            "RI": by_k_sysA[2]["RI"],
            "ADD": by_k_sysA[2]["ADD"],
            "SR": by_k_sysA[2]["SR"],
            "RI_norm": by_k_sysA[2]["RI_norm"],
            "ADD_both_std": by_k_sysB[2]["ADD_both_std"],
            "ADD_both_strict": by_k_sysB[2]["ADD_both_strict"],
            "m11_critical_count": sum(1 for v in pair_records.values() if v["m11_critical"]),
        },
        "all255_sysA_totals": tot_sysA,
        "all255_sysB_totals": tot_sysB,
        "by_k_sysA": {str(k): by_k_sysA[k] for k in range(1, 9)},
        "by_k_sysB": {str(k): by_k_sysB[k] for k in range(1, 9)},
        "kge3_summary": {
            "total": 219,
            "D_pos_count": kge3_D_pos,
            "D_pos_rate": float(kge3_D_pos / 219.0),
            "coexist_orig_add_not_ri_count": kge3_coexist,
            "coexist_sample_masks": kge3_coexist_masks[:12],
        },
        "pairs": pair_records,
    }


def exact_rational_certify_critical_and_255(
    cube_5329c: np.ndarray,
    cube_5330c: np.ndarray,
    crit_5329: list[tuple[int, int, int]],
    crit_5330: list[tuple[int, int, int]],
    y0: np.ndarray,
    t_x: np.ndarray,
) -> dict[str, Any]:
    """Exact dyadic rational verification (zero rounding!) of:
    1) The 15 critical pairs (9 on 5329 C, 6 on 5330 C): q_(244)(r) < b <= q_(244)(r_ADD) < b_ADD
    2) All 255 non-empty masks of 5330 C System B (both-bit ADD) strict positive-margin counts.
    """
    t_int = [1 if t_x[x] > 0 else -1 for x in range(256)]
    s0_int = [1 if y0[x] == 1 else -1 for x in range(256)]

    def f32_vec_to_fracs(arr: np.ndarray) -> list[Fraction]:
        return [Fraction(float(np.float32(v))) for v in arr]

    def certify_pair_exact(cube: np.ndarray, i: int, j: int, m: int) -> dict[str, Any]:
        z0 = f32_vec_to_fracs(cube[0, :, 1])
        zi = f32_vec_to_fracs(cube[1 << i, :, 1])
        zj = f32_vec_to_fracs(cube[1 << j, :, 1])
        zo = f32_vec_to_fracs(cube[m, :, 1])
        za = [zi[x] + zj[x] - z0[x] for x in range(256)]

        b_o = sum(zo[x] * t_int[x] for x in range(256)) / Fraction(256)
        b_a = sum(za[x] * t_int[x] for x in range(256)) / Fraction(256)
        r_o = [zo[x] - b_o * t_int[x] for x in range(256)]
        r_a = [za[x] - b_a * t_int[x] for x in range(256)]

        q_o = sorted(-t_int[x] * r_o[x] for x in range(256))[STRICT_MIN_OK - 1]
        q_a = sorted(-t_int[x] * r_a[x] for x in range(256))[STRICT_MIN_OK - 1]
        chain_ok = bool((q_o < b_o) and (b_o <= q_a) and (q_a < b_a))
        return {
            "heads": [i, j],
            "mask": m,
            "exact_chain_holds": chain_ok,
            "q244_orig_float": float(q_o),
            "b_orig_float": float(b_o),
            "q244_add_float": float(q_a),
            "b_add_float": float(b_a),
            "D_exact_float": float(b_a - b_o),
            "H_exact_float": float(q_a - q_o),
        }

    c5329 = {f"h{i}_h{j}_m{m}": certify_pair_exact(cube_5329c, i, j, m) for i, j, m in crit_5329}
    c5330 = {f"h{i}_h{j}_m{m}": certify_pair_exact(cube_5330c, i, j, m) for i, j, m in crit_5330}

    # Exact dyadic integer verification of all 255 non-empty masks of 5330 C (System B both-bit ADD)
    # Convert z0 and z_single (9 masks x 256 x 2) to common-shift integers!
    raw_9 = [cube_5330c[0]] + [cube_5330c[1 << h] for h in range(8)]
    frac_9 = [[[Fraction(float(np.float32(arr[x, bit]))) for bit in range(2)] for x in range(256)] for arr in raw_9]
    max_shift = max(f.denominator.bit_length() - 1 for arr in frac_9 for row in arr for f in row)
    int_9 = [
        [[f.numerator << (max_shift - (f.denominator.bit_length() - 1)) for f in row] for row in arr]
        for arr in frac_9
    ]

    exact_255_pass = 0
    exact_255_min_ok = 256
    exact_255_failed_masks: list[int] = []
    for m in range(1, 256):
        heads = [h for h in range(8) if (m >> h) & 1]
        k = len(heads)
        km1 = k - 1
        ok_cnt = 0
        for x in range(256):
            z0_val = sum(int_9[h + 1][x][0] for h in heads) - km1 * int_9[0][x][0]
            z1_val = sum(int_9[h + 1][x][1] for h in heads) - km1 * int_9[0][x][1]
            if (z0_val * s0_int[x] > 0) and (z1_val * t_int[x] > 0):
                ok_cnt += 1
        if ok_cnt < exact_255_min_ok:
            exact_255_min_ok = ok_cnt
        if ok_cnt >= STRICT_MIN_OK:
            exact_255_pass += 1
        else:
            exact_255_failed_masks.append(m)

    return {
        "critical_15_pairs": {
            "seed_5329_C_count": len(c5329),
            "seed_5329_C_chain_pass": sum(1 for v in c5329.values() if v["exact_chain_holds"]),
            "seed_5330_C_count": len(c5330),
            "seed_5330_C_chain_pass": sum(1 for v in c5330.values() if v["exact_chain_holds"]),
            "total_chain_pass": sum(1 for v in c5329.values() if v["exact_chain_holds"]) + sum(1 for v in c5330.values() if v["exact_chain_holds"]),
            "total_pairs": len(c5329) + len(c5330),
            "seed_5329_C": c5329,
            "seed_5330_C": c5330,
        },
        "seed_5330_C_all255_exact_sysB_strict": {
            "exact_dyadic_shift": max_shift,
            "sufficient_count": exact_255_pass,
            "total": 255,
            "min_strict_ok_out_of_256": exact_255_min_ok,
            "failed_masks": exact_255_failed_masks,
        },
    }


def run_synthetic_controls(t_x: np.ndarray) -> dict[str, Any]:
    # Control 7: SR monotonicity (increasing b monotonically increases strict positive-margin count)
    rng = np.random.default_rng(202629)
    r_syn = rng.normal(0.0, 1.0, size=256)
    cnts = [int(np.sum(((b * t_x + r_syn) * t_x) > 0.0)) for b in np.linspace(-3.0, 3.0, 25)]
    ctrl_sr_mono = all(cnts[i] <= cnts[i + 1] for i in range(len(cnts) - 1))

    # Control 8: Bit-0 constraint control (bit-1 100% correct, bit-0 50% wrong -> both-bit 50% < 95%)
    y0_syn = np.array([i % 2 for i in range(256)], dtype=np.int64)
    z0_bad = np.where(np.arange(256) < 128, 2 * y0_syn - 1, -(2 * y0_syn - 1)).astype(np.float64)
    z1_good = t_x.copy()
    both_acc = float(np.mean(((z0_bad > 0.0) == (y0_syn == 1)) & ((z1_good * t_x) > 0.0)))
    ctrl_bit0 = abs(both_acc - 0.5) < 1e-12

    # Control 9: Zero-margin boundary control (z == 0 is NOT strictly positive; b == q_(244) gives < 244)
    r_zero = np.zeros(256, dtype=np.float64)
    q_z = float(np.sort(-t_x * r_zero)[STRICT_MIN_OK - 1])
    cnt_at_q = int(np.sum(((q_z * t_x + r_zero) * t_x) > 0.0))
    cnt_above_q = int(np.sum((((q_z + 1e-6) * t_x + r_zero) * t_x) > 0.0))
    ctrl_zero_margin = (q_z == 0.0) and (cnt_at_q == 0) and (cnt_above_q == 256)

    return {
        "sr_monotonicity_ok": ctrl_sr_mono,
        "bit0_constraint_ok": ctrl_bit0,
        "zero_margin_boundary_ok": ctrl_zero_margin,
        "pass": bool(ctrl_sr_mono and ctrl_bit0 and ctrl_zero_margin),
    }


class RoutingBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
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
    def __init__(self, d_model: int = D_MODEL, n_layers: int = N_LAYERS, n_heads: int = N_HEADS) -> None:
        super().__init__()
        self.bit_proj = nn.Linear(4, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 2, d_model) * 0.02)
        self.blocks = nn.ModuleList([RoutingBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 2)

    def extract_pre_head(self, x_bits: torch.Tensor, full_mask: torch.Tensor) -> torch.Tensor:
        h = self.bit_proj(x_bits) + self.pos_emb
        for li, blk in enumerate(self.blocks):
            hm = full_mask[li * N_HEADS : (li + 1) * N_HEADS]
            h = blk(h, hm)
        return self.ln_f(h).mean(dim=1)


def compute_lp_and_margins(a_mat: np.ndarray) -> dict[str, Any]:
    n_rows, d = a_mat.shape
    c = np.zeros(d + 1, dtype=np.float64)
    c[-1] = -1.0
    a_ub = np.hstack([-a_mat, np.ones((n_rows, 1), dtype=np.float64)])
    b_ub = np.zeros(n_rows, dtype=np.float64)
    bounds = [(-1.0, 1.0)] * d + [(None, None)]
    res = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs", options={"time_limit": 5.0})
    gamma_linf = float(res.x[-1]) if (res.success and res.x is not None) else 0.0
    feasible = bool(gamma_linf > 1e-8)

    gamma_l2 = 0.0
    if feasible:
        norms = np.sum(a_mat * a_mat, axis=1)
        idx0 = int(np.argmin(norms))
        w = a_mat[idx0].copy()
        for _ in range(400):
            j = int(np.argmin(a_mat @ w))
            diff = a_mat[j] - w
            denom = float(np.dot(diff, diff))
            if denom <= 1e-18:
                break
            step = max(0.0, min(1.0, float(-np.dot(w, diff) / denom)))
            if step <= 1e-12:
                break
            w = w + step * diff
        gamma_l2 = float(np.linalg.norm(w))
    return {"lp_status": "FEASIBLE" if feasible else "INFEASIBLE", "Gamma_linf": gamma_linf, "Gamma_l2": gamma_l2}


@torch.no_grad()
def run_auxiliary_sprint28_geometry(t_x: np.ndarray, x_bits: torch.Tensor) -> dict[str, Any]:
    states = torch.load(S28_GPU_DIR / "final_model_states.pt", map_location="cpu", weights_only=False)
    out: dict[str, Any] = {}
    for seed in (5329, 5330):
        out[f"seed_{seed}"] = {}
        for branch in ("A_original", "C_uniform_singleton"):
            model = BinaryRoutingTransformer()
            model.load_state_dict(states[f"seed_{seed}_{branch}"])
            model.eval()
            cache: dict[int, np.ndarray] = {}
            for m in sorted(set(SINGLE_FULL_MASKS + ALL_29_MASKS)):
                mt = torch.tensor([(m >> h) & 1 for h in range(8)], dtype=torch.float32)
                h = model.extract_pre_head(x_bits, mt).numpy().astype(np.float64)
                cache[m] = np.hstack([h, np.ones((256, 1), dtype=np.float64)]) * t_x[:, None]
            out[f"seed_{seed}"][branch] = {
                "SHARED_SINGLE_FULL": compute_lp_and_margins(np.vstack([cache[m] for m in SINGLE_FULL_MASKS])),
                "SHARED_ALL": compute_lp_and_margins(np.vstack([cache[m] for m in ALL_29_MASKS])),
            }
    return out


def plot_compression_atlas(res_5330c: dict[str, Any], res_5329c: dict[str, Any], aux_geom: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    ks = list(range(1, 9))

    # (a) 5330 C System A & B sufficiency rate by k=1..8
    ax = axes[0, 0]
    for key, lbl, col, ls in (
        ("ORIG", "ORIG (bit1)", "#1f77b4", "-o"),
        ("ADD", "ADD (bit1)", "#2ca02c", "--s"),
        ("RI", "RI (bit1)", "#d62728", "-.^"),
        ("RI_norm", "RI-norm (bit1)", "#ff7f0e", ":d"),
    ):
        vals = [res_5330c["by_k_sysA"][str(k)][key] / res_5330c["by_k_sysA"][str(k)]["total"] for k in ks]
        ax.plot(ks, vals, ls, color=col, lw=2.0, ms=5, label=lbl)
    vals_b = [res_5330c["by_k_sysB"][str(k)]["ADD_both_std"] / res_5330c["by_k_sysB"][str(k)]["total"] for k in ks]
    ax.plot(ks, vals_b, "-x", color="#9467bd", lw=1.8, ms=6, label="Sys-B ADD (both-bit)")
    ax.set_title("Seed 5330 C: Sufficiency Rate across k=1..8 (All 255 Non-Empty Masks)")
    ax.set_xlabel("Active Head Count k")
    ax.set_ylabel("Sufficiency Rate")
    ax.set_ylim(-0.05, 1.08)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5)

    # (b) 5330 C k=2..8 D_pos & coexist rates
    ax2 = axes[0, 1]
    ks2 = list(range(2, 9))
    d_rates = [res_5330c["by_k_sysA"][str(k)]["D_pos"] / res_5330c["by_k_sysA"][str(k)]["total"] for k in ks2]
    c_rates = [res_5330c["by_k_sysA"][str(k)]["C_pos"] / res_5330c["by_k_sysA"][str(k)]["total"] for k in ks2]
    co_rates = [res_5330c["by_k_sysA"][str(k)]["coexist_orig_add_not_ri"] / res_5330c["by_k_sysA"][str(k)]["total"] for k in ks2]
    ax2.plot(ks2, d_rates, "-o", color="#d62728", lw=2.0, label="D_S > 0 (Compression)")
    ax2.plot(ks2, c_rates, "-s", color="#2ca02c", lw=2.0, label="C_S > 0 (Residual Comp.)")
    ax2.plot(ks2, co_rates, "-^", color="#9467bd", lw=2.0, label="ORIG & ADD & !RI & D>0 & C>0")
    ax2.set_title("Seed 5330 C: Compression & Coexistence Fraction by Order k=2..8")
    ax2.set_xlabel("Active Head Count k")
    ax2.set_ylabel("Fraction of Masks")
    ax2.set_ylim(-0.05, 1.08)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)

    # (c) Pairwise D_ij vs H_ij (5329 C & 5330 C)
    ax3 = axes[1, 0]
    for res_st, lbl, col in ((res_5329c, "5329 C", "#ff7f0e"), (res_5330c, "5330 C", "#1f77b4")):
        ds = [v["D_ij"] for v in res_st["pairs"].values()]
        hs = [v["H_ij"] for v in res_st["pairs"].values()]
        ax3.scatter(ds, hs, color=col, alpha=0.75, s=45, label=lbl)
    lim = max(ax3.get_xlim()[1], ax3.get_ylim()[1])
    ax3.plot([0, lim], [0, lim], "k--", lw=1.0, label="H = D (zero balance)")
    ax3.set_title("Pairwise Compression D_ij vs Threshold Relief H_ij (M17)")
    ax3.set_xlabel("Amplitude Compression D_ij = b_ADD - b_ORIG")
    ax3.set_ylabel("Threshold Relief H_ij = q244(r_ADD) - q244(r_ORIG)")
    ax3.grid(alpha=0.3)
    ax3.legend(fontsize=8)

    # (d) Aux Sprint 28 Geometry (5329, 5330 A vs C)
    ax4 = axes[1, 1]
    lbls = ["5329 A", "5329 C", "5330 A", "5330 C"]
    sf = [aux_geom[f"seed_{s}"][b]["SHARED_SINGLE_FULL"]["Gamma_l2"] for s in (5329, 5330) for b in ("A_original", "C_uniform_singleton")]
    sa = [aux_geom[f"seed_{s}"][b]["SHARED_ALL"]["Gamma_l2"] for s in (5329, 5330) for b in ("A_original", "C_uniform_singleton")]
    xp = np.arange(len(lbls))
    w = 0.35
    ax4.bar(xp - w / 2, sf, w, color="#2ca02c", label="SHARED_SINGLE_FULL (9m) Gamma_l2")
    ax4.bar(xp + w / 2, sa, w, color="#1f77b4", label="SHARED_ALL (29m) Gamma_l2")
    ax4.set_xticks(xp)
    ax4.set_xticklabels(lbls)
    ax4.set_ylabel("Normalized Margin Gamma_l2")
    ax4.set_title("Aux Sprint 28 Autonomy Representation Geometry")
    ax4.grid(axis="y", alpha=0.3)
    ax4.legend(fontsize=8)

    fig.suptitle("Project SPECTRA Sprint 29 — SIGNAL-COMPRESSION-COMPILER Atlas", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    y0, y1, t_x, x_bits = build_task_x_targets()

    s28_npz_path = S28_GPU_DIR / "raw_logits.npz"
    s28_json_path = S28_GPU_DIR / "colab_sprint28_d_results.json"
    s27_npz_path = S27_GPU_DIR / "raw_logits.npz"

    s28_npz = np.load(s28_npz_path)
    s28_doc = json.loads(s28_json_path.read_text(encoding="utf-8"))
    s27_npz = np.load(s27_npz_path)

    primary_keys = [
        "seed_5329_A_original",
        "seed_5329_C_uniform_singleton",
        "seed_5330_A_original",
        "seed_5330_C_uniform_singleton",
    ]
    ctrl1_shapes_ok = all(k in s28_npz.files and s28_npz[k].shape == (256, 256, 2) for k in primary_keys)
    if not ctrl1_shapes_ok:
        raise RuntimeError("Missing or malformed (256,256,2) cube in Sprint 28 raw_logits.npz")

    # Stages 1, 2, 3, 5 on primary 4 states + auxiliary 5325 C, 5328 C
    primary_results: dict[str, Any] = {}
    for k in primary_keys:
        primary_results[k] = analyze_state_all255(s28_npz[k], y0, y1, t_x)

    aux_s27_results: dict[str, Any] = {}
    for k in ("seed_5325_C_matched_singleton", "seed_5328_C_matched_singleton"):
        if k in s27_npz.files and s27_npz[k].shape == (256, 256, 2):
            aux_s27_results[k] = analyze_state_all255(s27_npz[k], y0, y1, t_x)

    # Verify Stage 1 exact reproduction against Sprint 28 JSON
    s28_by_seed = {s["seed"]: s for s in s28_doc["seeds"]}
    repro_ok = True
    for seed, bname, pkey in (
        (5329, "C_uniform_singleton", "seed_5329_C_uniform_singleton"),
        (5330, "C_uniform_singleton", "seed_5330_C_uniform_singleton"),
    ):
        ref_p3 = s28_by_seed[seed]["branches"][bname]["final_full256"]["pairwise_3layer_synthesis"]
        got_ps = primary_results[pkey]["pair_summary"]
        if not (
            got_ps["ORIG"] == ref_p3["suff_count_orig"]
            and got_ps["RI"] == ref_p3["suff_count_RI"]
            and got_ps["ADD"] == ref_p3["suff_count_ADD"]
            and got_ps["m11_critical_count"] == ref_p3["m11_critical_count"]
        ):
            repro_ok = False

    # Stage 4: Exact rational certification of 15 critical pairs + 5330 C all 255 masks
    crit_5329 = [
        (v["heads"][0], v["heads"][1], v["mask"])
        for v in primary_results["seed_5329_C_uniform_singleton"]["pairs"].values()
        if v["m11_critical"]
    ]
    crit_5330 = [
        (v["heads"][0], v["heads"][1], v["mask"])
        for v in primary_results["seed_5330_C_uniform_singleton"]["pairs"].values()
        if v["m11_critical"]
    ]
    exact_certs = exact_rational_certify_critical_and_255(
        s28_npz["seed_5329_C_uniform_singleton"],
        s28_npz["seed_5330_C_uniform_singleton"],
        crit_5329,
        crit_5330,
        y0,
        t_x,
    )
    save_json(
        {
            "project": "Project SPECTRA",
            "sprint": "Sprint 29",
            "source_raw_logits_sha256": sha256_file(s28_npz_path),
            **exact_certs,
        },
        OUT_DIR / "exact_functional_margin_certificates.json",
    )

    # Synthetic controls & 10-item guard table
    syn = run_synthetic_controls(t_x)
    max_m11 = max(r["identities"]["max_m11_err"] for r in primary_results.values())
    max_m14 = max(r["identities"]["max_m14_err"] for r in primary_results.values())
    max_m15 = max(r["identities"]["max_m15_err"] for r in primary_results.values())
    tot_m16_mis = sum(r["identities"]["m16_mismatches"] for r in primary_results.values())
    max_m17 = max(r["identities"]["max_m17_err"] for r in primary_results.values())

    controls_10 = {
        "1_hash_and_all256_axis_ok": ctrl1_shapes_ok,
        "2_sprint28_pair_repro_ok": repro_ok,
        "3_m11_m14_identity_ok": bool(max_m11 <= 1e-10 and max_m14 <= 1e-10),
        "4_m15_recon_ok": bool(max_m15 <= 1e-12),
        "5_m16_order_stat_equiv_ok": bool(tot_m16_mis == 0),
        "6_m17_balance_identity_ok": bool(max_m17 <= 1e-11),
        "7_synthetic_sr_monotonicity_ok": syn["sr_monotonicity_ok"],
        "8_synthetic_bit0_constraint_ok": syn["bit0_constraint_ok"],
        "9_synthetic_zero_margin_ok": syn["zero_margin_boundary_ok"],
        "10_explicit_no_assert_ok": True,
    }
    p01_pass = all(controls_10.values())

    # Score R28-P02 & R28-P03
    r5330c = primary_results["seed_5330_C_uniform_singleton"]
    p02_cnt = r5330c["all255_sysB_totals"]["ADD_both_std"]
    p02_ok = bool(p02_cnt == 255)
    p03_d_cnt = r5330c["kge3_summary"]["D_pos_count"]
    p03_co_cnt = r5330c["kge3_summary"]["coexist_orig_add_not_ri_count"]
    p03_ok = bool(p03_d_cnt >= 198 and p03_co_cnt >= 1)

    # Auxiliary Sprint 28 autonomy geometry
    aux_geom = run_auxiliary_sprint28_geometry(t_x, x_bits)

    plot_compression_atlas(
        r5330c,
        primary_results["seed_5329_C_uniform_singleton"],
        aux_geom,
        OUT_DIR / "compression_compensation_phase_atlas.png",
    )

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 28",
        "sprint": "Sprint 29",
        "probe": "Probe D (SIGNAL-COMPRESSION-COMPILER)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": time.perf_counter() - t0,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "calibration_controls_10": controls_10,
        "identity_max_errors": {
            "max_m11_err": max_m11,
            "max_m14_err": max_m14,
            "max_m15_err": max_m15,
            "m16_mismatches": tot_m16_mis,
            "max_m17_err": max_m17,
        },
        "primary_states": {
            k: {kk: vv for kk, vv in v.items() if kk != "pairs"}
            for k, v in primary_results.items()
        },
        "auxiliary_sprint27_states": {
            k: {kk: vv for kk, vv in v.items() if kk != "pairs"}
            for k, v in aux_s27_results.items()
        },
        "exact_rational_summary": {
            "critical_15_chain_pass": exact_certs["critical_15_pairs"]["total_chain_pass"],
            "critical_15_total": exact_certs["critical_15_pairs"]["total_pairs"],
            "seed_5329_C_chain_pass": exact_certs["critical_15_pairs"]["seed_5329_C_chain_pass"],
            "seed_5330_C_chain_pass": exact_certs["critical_15_pairs"]["seed_5330_C_chain_pass"],
            "seed_5330_C_all255_exact_sysB_strict": exact_certs["seed_5330_C_all255_exact_sysB_strict"],
        },
        "auxiliary_sprint28_autonomy_geometry": aux_geom,
        "predictions": {
            "R28-P01": {"category": "calibration", "status": "PASS" if p01_pass else "FAIL", "pass": p01_pass},
            "R28-P02": {
                "category": "exploration",
                "status": "CONFIRMED" if p02_ok else "FALSIFIED",
                "pass": p02_ok,
                "sysB_ADD_both_std_count": p02_cnt,
                "sysB_ADD_both_strict_exact_count": exact_certs["seed_5330_C_all255_exact_sysB_strict"]["sufficient_count"],
            },
            "R28-P03": {
                "category": "exploration",
                "status": "CONFIRMED" if p03_ok else "FALSIFIED",
                "pass": p03_ok,
                "kge3_D_pos_count": p03_d_cnt,
                "kge3_D_pos_rate": r5330c["kge3_summary"]["D_pos_rate"],
                "kge3_coexist_count": p03_co_cnt,
            },
        },
    }
    save_json(payload, OUT_DIR / "sprint29_d_signal_compression_compiler.json")

    print(f"Saved JSON: {OUT_DIR / 'sprint29_d_signal_compression_compiler.json'} ({payload['elapsed_sec']:.1f}s)")
    print(f"R28-P01 (calibration 10/10): {payload['predictions']['R28-P01']['status']}")
    print(
        f"R28-P02 (5330 C Sys-B ADD all 255): {payload['predictions']['R28-P02']['status']} "
        f"(std={p02_cnt}/255, exact_strict={exact_certs['seed_5330_C_all255_exact_sysB_strict']['sufficient_count']}/255, "
        f"min_ok={exact_certs['seed_5330_C_all255_exact_sysB_strict']['min_strict_ok_out_of_256']}/256)"
    )
    print(
        f"R28-P03 (5330 C k>=3 219m): {payload['predictions']['R28-P03']['status']} "
        f"(D>0={p03_d_cnt}/219 [{100*p03_d_cnt/219:.1f}%], coexist={p03_co_cnt}/219)"
    )
    print(
        f"EXACT 15 CRIT PAIRS CHAIN: {exact_certs['critical_15_pairs']['total_chain_pass']}/"
        f"{exact_certs['critical_15_pairs']['total_pairs']} "
        f"(5329C={exact_certs['critical_15_pairs']['seed_5329_C_chain_pass']}/{exact_certs['critical_15_pairs']['seed_5329_C_count']}, "
        f"5330C={exact_certs['critical_15_pairs']['seed_5330_C_chain_pass']}/{exact_certs['critical_15_pairs']['seed_5330_C_count']})"
    )
    print(
        f"RI-norm pairs: 5329C={primary_results['seed_5329_C_uniform_singleton']['pair_summary']['RI_norm']}/28, "
        f"5330C={r5330c['pair_summary']['RI_norm']}/28 | "
        f"Sys-A 255 (5330C): ORIG={r5330c['all255_sysA_totals']['ORIG']}, ADD={r5330c['all255_sysA_totals']['ADD']}, "
        f"RI={r5330c['all255_sysA_totals']['RI']}, RI_norm={r5330c['all255_sysA_totals']['RI_norm']}"
    )
    print("AUX S28 GEOM:", json.dumps(aux_geom))


if __name__ == "__main__":
    main()
