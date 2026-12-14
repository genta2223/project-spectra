"""Project SPECTRA — Sprint 09 Colab GPU Experiment (`DUAL-PRISM`):
Double Spectroscopy (Head Mask x Input State) on Conditional Routing (Task F vs Task R).

Key guarantees:
  1. Runs the 4-circuit `CIRCUIT-PRISM` self-calibration test using the exact same 2D Walsh function
     at startup; aborts immediately if calibration or axis-swap guard fails.
  2. Builds explicit `cube.shape == (256, 256, 4)` (axis 0 = head masks, axis 1 = input states, axis 2 = classes).
  3. Computes 2D Walsh spectrum E_{p,q}, C_p, 64-test-input head spectroscopy P_{>=2}^{head} (for R8-P04),
     canonical within/cross-layer H_2 in [0, 1], and canonical hidden-state Q_fiber in [0, 1].
  4. Evaluates at most 3 checkpoints per run (initial, sustained generalization onset, final high-acc >= 0.95)
     and scores R8-P03..P06 strictly on post-sustained checkpoints with test_acc >= 0.95.

Strictly obeys `AST assert == 0`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import random
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEEDS = [5309, 5310]
D_MODEL = 64
N_LAYERS = 2
N_HEADS = 4
N_TOTAL_HEADS = N_LAYERS * N_HEADS  # 8
N_MASKS = 1 << N_TOTAL_HEADS  # 256
LR = 0.0015
WD = 1.0
MAX_STEPS = 3000
EVAL_EVERY = 100
SUSTAINED_ACC = 0.95
SUSTAINED_STREAK = 5
POST_SUSTAINED_STEPS = 500

POPCOUNT_8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)
WITHIN_PAIR_MASK = np.array(
    [(POPCOUNT_8[m] == 2) and (((m & 0xF0) == 0) or ((m & 0x0F) == 0)) for m in range(256)],
    dtype=bool,
)
CROSS_PAIR_MASK = np.array(
    [(POPCOUNT_8[m] == 2) and ((m & 0x0F) != 0) and ((m & 0xF0) != 0) for m in range(256)],
    dtype=bool,
)

# Orthogonal contrasts for y = 2*y_0 + y_1 (y=0:(0,0), 1:(0,1), 2:(1,0), 3:(1,1))
CONTRAST_U = np.array([
    [0.5, 0.5, -0.5, -0.5],   # u0
    [0.5, -0.5, 0.5, -0.5],   # u1
    [0.5, -0.5, -0.5, 0.5],   # u01
], dtype=np.float64)


def resolve_out_dir(dry_run: bool) -> Path:
    if dry_run:
        return Path("/tmp/spectra_sprint09_dry_run") if os.name != "nt" else Path("results/sprint09_colab/probe_d_dry_run")
    drive_root = Path("/content/drive/MyDrive/project-spectra/results/sprint09_colab/probe_d")
    if Path("/content/drive/MyDrive").exists():
        return drive_root
    return Path("results/sprint09_colab/probe_d")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fwht_axis0(arr: np.ndarray) -> np.ndarray:
    """Normalized 8-bit Walsh-Hadamard transform along axis 0 (length 256)."""
    out = arr.astype(np.float64, copy=True)
    h = 1
    while h < 256:
        out = out.reshape(-1, 2, h, *out.shape[1:])
        a = out[:, 0].copy()
        b = out[:, 1].copy()
        out[:, 0] = a + b
        out[:, 1] = a - b
        out = out.reshape(256, *arr.shape[1:])
        h *= 2
    return out / 16.0


def fwht_2d(grid_256x256: np.ndarray) -> np.ndarray:
    """2D normalized Walsh-Hadamard transform: axis 0 = head masks (q), axis 1 = input states (p)."""
    tmp = fwht_axis0(grid_256x256)
    return fwht_axis0(tmp.T).T


def analyze_2d_grid(grid: np.ndarray) -> dict[str, Any]:
    """Compute E_{p,q}, C_p, P_{>=2}^{head}, canonical H_2, and Parseval error on (256 head x 256 input)."""
    if grid.shape != (256, 256):
        raise ValueError(f"Expected (256, 256) grid, got {grid.shape}")
    w2 = fwht_2d(grid)
    sq = w2 ** 2

    e_pq = np.zeros((9, 9), dtype=np.float64)
    for q in range(9):
        qm = POPCOUNT_8 == q
        for p in range(9):
            pm = POPCOUNT_8 == p
            e_pq[p, q] = float(np.sum(sq[np.ix_(qm, pm)]))

    head_e_by_q = np.sum(e_pq, axis=0)
    head_nonconst = float(np.sum(head_e_by_q[1:]))
    p_ge2_head = float(np.sum(head_e_by_q[2:]) / head_nonconst) if head_nonconst > 1e-15 else 0.0

    # C_p = sum_{q>=2} E_{p,q} / sum_{q>=1} E_{p,q}
    c_p: list[float] = []
    deg1_share_p: list[float] = []
    for p in range(9):
        denom = float(np.sum(e_pq[p, 1:]))
        if denom > 1e-15:
            c_p.append(float(np.sum(e_pq[p, 2:]) / denom))
            deg1_share_p.append(float(e_pq[p, 1] / denom))
        else:
            c_p.append(0.0)
            deg1_share_p.append(0.0)

    # Canonical H_2 on head-mask degree 2 (12 within-layer pairs vs 16 cross-layer pairs)
    e2_within = float(np.sum(sq[WITHIN_PAIR_MASK, :]))
    e2_cross = float(np.sum(sq[CROSS_PAIR_MASK, :]))
    w_norm = e2_within / 12.0
    c_norm = e2_cross / 16.0
    h2_canonical = float(w_norm / (w_norm + c_norm)) if (w_norm + c_norm) > 1e-15 else 0.5

    spatial_e = float(np.sum(grid.astype(np.float64) ** 2))
    spectral_e = float(np.sum(e_pq))
    parseval_rel_err = abs(spatial_e - spectral_e) / max(spatial_e, 1e-15)

    return {
        "E_pq": e_pq.tolist(),
        "head_energy_by_q": head_e_by_q.tolist(),
        "P_ge2_head": p_ge2_head,
        "C_p": c_p,
        "deg1_head_share_p": deg1_share_p,
        "H2_canonical": h2_canonical,
        "parseval_rel_err": parseval_rel_err,
    }


def analyze_head_axis_only(mat_256xN: np.ndarray) -> dict[str, Any]:
    """Compute head-mask-only Walsh spectroscopy along axis 0 for (256 masks x N samples)."""
    if mat_256xN.shape[0] != 256:
        raise ValueError(f"Expected axis 0 length 256, got {mat_256xN.shape}")
    w_head = fwht_axis0(mat_256xN)
    sq = np.sum(w_head ** 2, axis=1)
    head_e_by_q = np.array([float(np.sum(sq[POPCOUNT_8 == q])) for q in range(9)], dtype=np.float64)
    nonconst = float(np.sum(head_e_by_q[1:]))
    p_ge2 = float(np.sum(head_e_by_q[2:]) / nonconst) if nonconst > 1e-15 else 0.0

    e2_within = float(np.sum(sq[WITHIN_PAIR_MASK]))
    e2_cross = float(np.sum(sq[CROSS_PAIR_MASK]))
    w_norm = e2_within / 12.0
    c_norm = e2_cross / 16.0
    h2_canonical = float(w_norm / (w_norm + c_norm)) if (w_norm + c_norm) > 1e-15 else 0.5

    spatial_e = float(np.sum(mat_256xN.astype(np.float64) ** 2))
    spectral_e = float(np.sum(head_e_by_q))
    parseval_rel_err = abs(spatial_e - spectral_e) / max(spatial_e, 1e-15)
    return {
        "P_ge2_head": p_ge2,
        "H2_canonical": h2_canonical,
        "head_energy_by_q": head_e_by_q.tolist(),
        "parseval_rel_err": parseval_rel_err,
    }


def run_startup_self_calibration() -> dict[str, Any]:
    """Run CIRCUIT-PRISM 4-circuit self-test + axis-swap guard; raise RuntimeError on failure."""
    m_idx = np.arange(256, dtype=np.int64)[:, None]
    x_idx = np.arange(256, dtype=np.int64)[None, :]
    m1 = ((m_idx >> 0) & 1).astype(np.float64)
    m2 = ((m_idx >> 1) & 1).astype(np.float64)
    a_sig = np.where(((x_idx >> 0) & 1) == 0, 1.0, -1.0)
    b_sig = np.where(((x_idx >> 1) & 1) == 0, 1.0, -1.0)

    circuits = {
        "I": (m1 * a_sig * b_sig, 0.0),
        "II": ((m1 * m2) * a_sig * b_sig, 1.0 / 3.0),
        "III": ((m1 + m2 - m1 * m2) * a_sig * b_sig, 1.0 / 3.0),
        "IV": ((m1 * m2) * a_sig, 1.0 / 3.0),
    }

    max_err = 0.0
    res_map: dict[str, dict[str, Any]] = {}
    for k, (grid, target) in circuits.items():
        res = analyze_2d_grid(grid)
        err = abs(res["P_ge2_head"] - target)
        max_err = max(max_err, err)
        res_map[k] = res

    if max_err > 1e-10:
        raise RuntimeError(f"CIRCUIT-PRISM self-calibration failed: max_err={max_err}")

    # Verify II vs III identical non-constant head energy & opposite double-ablation J_12
    spec_diff = float(np.max(np.abs(
        np.array(res_map["II"]["head_energy_by_q"][1:]) - np.array(res_map["III"]["head_energy_by_q"][1:])
    )))
    if spec_diff > 1e-10:
        raise RuntimeError(f"Circuit II/III spectrum mismatch: {spec_diff}")

    def calc_j12(g: np.ndarray) -> float:
        zf = g[255, :]
        k12 = g[255 ^ 3, :] - g[255 ^ 1, :] - g[255 ^ 2, :] + zf
        return float(np.dot(k12, zf) / np.dot(zf, zf))

    j2 = calc_j12(circuits["II"][0])
    j3 = calc_j12(circuits["III"][0])
    if not (j2 > 0.99 and j3 < -0.99):
        raise RuntimeError(f"Circuit II/III J_12 sign check failed: j2={j2}, j3={j3}")

    # Axis-swap guard
    sw_i = analyze_2d_grid(circuits["I"][0].T)["P_ge2_head"]
    sw_iv = analyze_2d_grid(circuits["IV"][0].T)["P_ge2_head"]
    if not (abs(sw_i - 0.0) > 0.5 and abs(sw_iv - 1.0 / 3.0) > 0.2):
        raise RuntimeError(f"Axis-swap guard did not trigger: sw_i={sw_i}, sw_iv={sw_iv}")

    return {
        "passed": True,
        "max_p_ge2_err": max_err,
        "c2_J12": j2,
        "c3_J12": j3,
        "axis_swap_guard_detected": True,
    }


def build_dataset() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build 256 (a, b) pairs, explicit 2x4 bit features, Task F/R labels, and shared stratified 192/64 split."""
    feats = np.zeros((256, 2, 4), dtype=np.float32)
    y_f = np.zeros(256, dtype=np.int64)
    y_r = np.zeros(256, dtype=np.int64)
    strata: dict[tuple[int, int, int], list[int]] = {}

    for idx in range(256):
        a = idx // 16
        b = idx % 16
        a_bits = [(a >> k) & 1 for k in range(4)]
        b_bits = [(b >> k) & 1 for k in range(4)]
        feats[idx, 0, :] = a_bits
        feats[idx, 1, :] = b_bits

        y0_f, y1_f = a_bits[0], b_bits[0]
        y0_r, y1_r = a_bits[0], (b_bits[0] if a_bits[0] == 0 else b_bits[1])
        y_f[idx] = 2 * y0_f + y1_f
        y_r[idx] = 2 * y0_r + y1_r

        key = (a_bits[0], b_bits[0], b_bits[1])
        strata.setdefault(key, []).append(idx)

    rng = np.random.default_rng(202608)
    train_idx: list[int] = []
    test_idx: list[int] = []
    for key in sorted(strata.keys()):
        bucket = np.array(strata[key], dtype=np.int64)
        rng.shuffle(bucket)
        train_idx.extend(bucket[:24].tolist())
        test_idx.extend(bucket[24:].tolist())

    return (
        torch.from_numpy(feats),
        torch.from_numpy(y_f),
        torch.from_numpy(y_r),
        torch.tensor(sorted(train_idx), dtype=torch.long),
        torch.tensor(sorted(test_idx), dtype=torch.long),
    )


class RoutingBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor, head_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(bsz, seqlen, 3, self.n_heads, self.d_head)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        att = F.softmax(att, dim=-1)
        out = att @ v
        if head_mask is not None:
            out = out * head_mask.view(1, self.n_heads, 1, 1)
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, self.d_model)
        x = x + self.proj(out)
        x = x + self.mlp(self.ln2(x))
        return x


class RoutingTransformer(nn.Module):
    def __init__(self, d_model: int = D_MODEL, n_layers: int = N_LAYERS, n_heads: int = N_HEADS) -> None:
        super().__init__()
        self.bit_proj = nn.Linear(4, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 2, d_model) * 0.02)
        self.blocks = nn.ModuleList([RoutingBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 4)

    def forward_with_hidden(self, x_bits: torch.Tensor, full_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.bit_proj(x_bits) + self.pos_emb
        for li, blk in enumerate(self.blocks):
            hm = None if full_mask is None else full_mask[li * N_HEADS : (li + 1) * N_HEADS]
            h = blk(h, hm)
        h_pool = self.ln_f(h).mean(dim=1)
        return self.head(h_pool), h_pool

    def forward(self, x_bits: torch.Tensor, full_mask: torch.Tensor | None = None) -> torch.Tensor:
        logits, _ = self.forward_with_hidden(x_bits, full_mask)
        return logits


@torch.no_grad()
def evaluate_checkpoint_dual_prism(
    model: RoutingTransformer,
    x_all: torch.Tensor,
    y_all: torch.Tensor,
    test_idx: torch.Tensor,
) -> dict[str, Any]:
    """Build exact (256 head masks, 256 inputs, 4 classes) cube and compute double spectroscopy + canonical metrics."""
    model.eval()
    device = x_all.device
    masks = torch.tensor(
        [[(m >> h) & 1 for h in range(N_TOTAL_HEADS)] for m in range(N_MASKS)],
        dtype=torch.float32,
        device=device,
    )

    # Full-head hidden representation for canonical Q_fiber
    logits_full, h_pool = model.forward_with_hidden(x_all, masks[255])
    h_np = h_pool.detach().cpu().numpy().astype(np.float64)
    y_np = y_all.detach().cpu().numpy()
    mu_all = h_np.mean(axis=0, keepdims=True)
    total_var = float(np.sum((h_np - mu_all) ** 2))
    within_var = 0.0
    for c in range(4):
        hc = h_np[y_np == c]
        if len(hc) > 0:
            within_var += float(np.sum((hc - hc.mean(axis=0, keepdims=True)) ** 2))
    q_fiber_canonical = float(within_var / total_var) if total_var > 1e-15 else 0.0

    # Build exact (256, 256, 4) cube: axis 0 = head masks, axis 1 = input states, axis 2 = classes
    cube = np.zeros((256, 256, 4), dtype=np.float64)
    for m_idx in range(256):
        logits_m = model(x_all, masks[m_idx]).detach().cpu().numpy()
        cube[m_idx, :, :] = logits_m

    if cube.shape != (256, 256, 4):
        raise RuntimeError(f"Cube shape mismatch: {cube.shape}")

    centered = cube - cube.mean(axis=2, keepdims=True)
    # Project onto 3 orthogonal contrasts: shape (256, 256, 3)
    proj = np.einsum("mic,kc->mik", centered, CONTRAST_U)
    test_idx_np = test_idx.detach().cpu().numpy()

    contrast_names = ["u0", "u1", "u01"]
    full_2d: dict[str, Any] = {}
    test64_head: dict[str, Any] = {}
    max_parseval = 0.0

    for ci, cname in enumerate(contrast_names):
        grid_256x256 = proj[:, :, ci]
        res_2d = analyze_2d_grid(grid_256x256)
        full_2d[cname] = res_2d
        max_parseval = max(max_parseval, res_2d["parseval_rel_err"])

        mat_256x64 = grid_256x256[:, test_idx_np]
        res_te = analyze_head_axis_only(mat_256x64)
        test64_head[cname] = res_te
        max_parseval = max(max_parseval, res_te["parseval_rel_err"])

    return {
        "cube_shape": list(cube.shape),
        "Q_fiber_canonical": q_fiber_canonical,
        "max_parseval_rel_err": max_parseval,
        "full_2d": full_2d,
        "test64_head": test64_head,
    }


def train_one_run(
    task_name: str,
    seed: int,
    x_all: torch.Tensor,
    y_all: torch.Tensor,
    train_idx: torch.Tensor,
    test_idx: torch.Tensor,
    max_steps: int,
) -> dict[str, Any]:
    set_seed(seed)
    device = x_all.device
    model = RoutingTransformer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)

    x_tr, y_tr = x_all[train_idx], y_all[train_idx]
    x_te, y_te = x_all[test_idx], y_all[test_idx]

    checkpoints: dict[str, Any] = {}
    streak = 0
    sustained_step: int | None = None
    stop_step: int | None = None
    last_high_acc_step: int | None = None
    last_high_acc_te: float = 0.0
    last_high_acc_state: dict[str, torch.Tensor] | None = None
    eval_curve: list[dict[str, Any]] = []

    for step in range(1, max_steps + 1):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(x_tr), y_tr)
        loss.backward()
        opt.step()

        if step == 1:
            model.eval()
            with torch.no_grad():
                tr_acc = float((model(x_tr).argmax(dim=-1) == y_tr).float().mean().item())
                te_acc = float((model(x_te).argmax(dim=-1) == y_te).float().mean().item())
            checkpoints["initial"] = {
                "step": 1,
                "train_acc": tr_acc,
                "test_acc": te_acc,
                "dual_prism": evaluate_checkpoint_dual_prism(model, x_all, y_all, test_idx),
            }

        if step % EVAL_EVERY == 0 or step == max_steps:
            model.eval()
            with torch.no_grad():
                tr_acc = float((model(x_tr).argmax(dim=-1) == y_tr).float().mean().item())
                te_acc = float((model(x_te).argmax(dim=-1) == y_te).float().mean().item())
            eval_curve.append({"step": step, "train_acc": tr_acc, "test_acc": te_acc})

            if te_acc >= SUSTAINED_ACC:
                streak += 1
                if streak >= SUSTAINED_STREAK and sustained_step is None:
                    sustained_step = step
                    stop_step = min(max_steps, step + POST_SUSTAINED_STEPS)
                    checkpoints["sustained_onset"] = {
                        "step": step,
                        "train_acc": tr_acc,
                        "test_acc": te_acc,
                        "dual_prism": evaluate_checkpoint_dual_prism(model, x_all, y_all, test_idx),
                    }
                if sustained_step is not None:
                    last_high_acc_step = step
                    last_high_acc_te = te_acc
                    last_high_acc_state = copy.deepcopy(model.state_dict())
            else:
                streak = 0

            if stop_step is not None and step >= stop_step:
                break

    if last_high_acc_state is not None and last_high_acc_step is not None:
        model.load_state_dict(last_high_acc_state)
        model.eval()
        with torch.no_grad():
            tr_acc = float((model(x_tr).argmax(dim=-1) == y_tr).float().mean().item())
            te_acc = float((model(x_te).argmax(dim=-1) == y_te).float().mean().item())
        checkpoints["final_high_acc"] = {
            "step": last_high_acc_step,
            "train_acc": tr_acc,
            "test_acc": te_acc,
            "dual_prism": evaluate_checkpoint_dual_prism(model, x_all, y_all, test_idx),
        }

    # Select scoring checkpoint strictly among post-sustained with test_acc >= 0.95
    scoring_ckpt = checkpoints.get("final_high_acc") or checkpoints.get("sustained_onset")
    if scoring_ckpt is not None and scoring_ckpt["test_acc"] < SUSTAINED_ACC:
        scoring_ckpt = None

    return {
        "task": task_name,
        "seed": seed,
        "sustained_generalization": sustained_step is not None,
        "sustained_step": sustained_step,
        "final_eval_step": eval_curve[-1]["step"] if eval_curve else 1,
        "scoring_checkpoint_step": scoring_ckpt["step"] if scoring_ckpt else None,
        "scoring_checkpoint_test_acc": scoring_ckpt["test_acc"] if scoring_ckpt else None,
        "checkpoints": checkpoints,
        "eval_curve": eval_curve,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 09 Probe D (DUAL-PRISM)")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test")
    args = parser.parse_args()

    # 1. Mandatory startup self-calibration
    cal_report = run_startup_self_calibration()
    print(f"[DUAL-PRISM] Startup self-calibration PASS (max_err={cal_report['max_p_ge2_err']:.3e})")

    max_steps = 40 if args.dry_run else MAX_STEPS
    seeds = [SEEDS[0]] if args.dry_run else SEEDS
    device = torch.device("cpu" if args.dry_run or not torch.cuda.is_available() else "cuda")

    x_all, y_f, y_r, train_idx, test_idx = build_dataset()
    x_all = x_all.to(device)
    y_f = y_f.to(device)
    y_r = y_r.to(device)
    train_idx = train_idx.to(device)
    test_idx = test_idx.to(device)

    runs: list[dict[str, Any]] = []
    for seed in seeds:
        runs.append(train_one_run("Task_F", seed, x_all, y_f, train_idx, test_idx, max_steps))
        runs.append(train_one_run("Task_R", seed, x_all, y_r, train_idx, test_idx, max_steps))

    # Score R8-P03..P06 strictly on post-sustained checkpoints with test_acc >= 0.95
    paired_seeds_sustained: list[int] = []
    p04_diffs: list[float] = []
    p05_diffs: list[float] = []
    p06_shares: list[float] = []

    for seed in seeds:
        rf = next((r for r in runs if r["task"] == "Task_F" and r["seed"] == seed), None)
        rr = next((r for r in runs if r["task"] == "Task_R" and r["seed"] == seed), None)
        if rf and rr and rf["scoring_checkpoint_step"] is not None and rr["scoring_checkpoint_step"] is not None:
            paired_seeds_sustained.append(seed)
            cf = rf["checkpoints"].get("final_high_acc") or rf["checkpoints"]["sustained_onset"]
            cr = rr["checkpoints"].get("final_high_acc") or rr["checkpoints"]["sustained_onset"]

            pf_te = cf["dual_prism"]["test64_head"]["u1"]["P_ge2_head"]
            pr_te = cr["dual_prism"]["test64_head"]["u1"]["P_ge2_head"]
            p04_diffs.append(pr_te - pf_te)

            c_p_r = cr["dual_prism"]["full_2d"]["u1"]["C_p"]
            p05_diffs.append(c_p_r[2] - c_p_r[1])

            deg1_share_r = cr["dual_prism"]["full_2d"]["u1"]["deg1_head_share_p"][2]
            p06_shares.append(deg1_share_r)

    p03_pass = bool(len(paired_seeds_sustained) >= 1)
    p04_pass = bool(len(p04_diffs) > 0 and (sum(p04_diffs) / len(p04_diffs)) >= 0.10)
    p05_pass = bool(len(p05_diffs) > 0 and (sum(p05_diffs) / len(p05_diffs)) >= 0.10)
    p06_pass = bool(any(s >= 0.50 for s in p06_shares))

    all_parseval = [
        ckpt["dual_prism"]["max_parseval_rel_err"]
        for r in runs
        for ckpt in r["checkpoints"].values()
    ]
    max_parseval_err = max(all_parseval) if all_parseval else 0.0

    out_dir = resolve_out_dir(args.dry_run)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "colab_sprint09_d_results.json"
    png_path = out_dir / "neural_function_mechanism_heatmap.png"

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 8",
        "sprint": "Sprint 09",
        "probe": "Probe D (DUAL-PRISM)",
        "dry_run": args.dry_run,
        "device": str(device),
        "startup_calibration": cal_report,
        "max_parseval_rel_err": max_parseval_err,
        "runs": runs,
        "predictions": {
            "R8-P03": {"category": "exploration", "pass": p03_pass, "paired_sustained_seeds": paired_seeds_sustained},
            "R8-P04": {"category": "exploration", "pass": p04_pass, "per_seed_diff": p04_diffs, "mean_diff": (sum(p04_diffs) / len(p04_diffs)) if p04_diffs else None},
            "R8-P05": {"category": "exploration", "pass": p05_pass, "per_seed_c2_minus_c1": p05_diffs, "mean_diff": (sum(p05_diffs) / len(p05_diffs)) if p05_diffs else None},
            "R8-P06": {"category": "exploration", "pass": p06_pass, "per_seed_deg1_head_share_p2": p06_shares},
        },
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Plot neural_function_mechanism_heatmap.png (common color scale across runs)
    n_runs = len(runs)
    ncols = 2 if n_runs >= 2 else 1
    nrows = math.ceil(n_runs / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.8 * ncols, 4.2 * nrows), dpi=150)
    axes_list = np.atleast_1d(axes).ravel().tolist()

    mats: list[np.ndarray] = []
    for r in runs:
        ckpt = r["checkpoints"].get("final_high_acc") or r["checkpoints"].get("sustained_onset") or r["checkpoints"]["initial"]
        mats.append(np.array(ckpt["dual_prism"]["full_2d"]["u1"]["E_pq"])[:5, :5])
    vmax = max(float(np.max(m)) for m in mats) if mats else 1.0
    if vmax <= 0.0:
        vmax = 1.0

    im = None
    for ax, r, mat in zip(axes_list, runs, mats):
        ckpt = r["checkpoints"].get("final_high_acc") or r["checkpoints"].get("sustained_onset") or r["checkpoints"]["initial"]
        u1_2d = ckpt["dual_prism"]["full_2d"]["u1"]
        u1_te = ckpt["dual_prism"]["test64_head"]["u1"]
        im = ax.imshow(mat, origin="lower", cmap="magma", vmin=0.0, vmax=vmax, aspect="auto")
        ax.set_title(
            f"{r['task']} s{r['seed']} (step {ckpt['step']}, te={ckpt['test_acc']:.2f})\n"
            f"P>=2(te64)={u1_te['P_ge2_head']:.3f}, H2={u1_2d['H2_canonical']:.2f}, Qfib={ckpt['dual_prism']['Q_fiber_canonical']:.2f}",
            fontsize=8.5,
        )
        ax.set_xlabel("Head Mask Degree q")
        ax.set_ylabel("Input Bit Degree p")
        ax.set_xticks(range(5))
        ax.set_yticks(range(5))

    if im is not None:
        fig.colorbar(im, ax=axes_list, shrink=0.85, label="Double Walsh Energy E_{p,q} (u1)")
    fig.suptitle("DUAL-PRISM: Neural Function (p) x Mechanism (q) Spectrum (Contrast u1)", fontsize=10.5)
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {json_path}")
    print(f"Saved: {png_path}")
    print(f"Max Parseval rel_err = {max_parseval_err:.3e}")
    print(f"R8-P03={p03_pass}, R8-P04={p04_pass}, R8-P05={p05_pass}, R8-P06={p06_pass}")


if __name__ == "__main__":
    main()
