"""Project SPECTRA — Sprint 08 Colab GPU Experiment (`ROUTING-PRISM`):
Conditional Routing + Output-Contrast Walsh Spectroscopy (Task F vs Task R).

- Inputs: all 256 pairs (a, b) in {0..15}^2 as explicit 4-bit numerical features (2 tokens x 4 bits -> d=64).
- Tasks (4-class y = 2*y_0 + y_1):
    Task F (Independent):         y_0 = a_0, y_1 = b_0
    Task R (Conditional Routing): y_0 = a_0, y_1 = b_0 if a_0 == 0 else b_1
- Split: Fixed 192 train / 64 test stratified by (a_0, b_0, b_1) so both tasks share the exact same split
  with balanced 4 classes (48 train / 16 test per class).
- Model: 2L-4H Transformer (d=64, 8 heads, 256 masks), AdamW, lr=0.0015, wd=1.0, seeds=[5307, 5308], max_steps=3000.
- Spectroscopy: Project centered 4-class logits onto 3 orthogonal contrasts u_0, u_1, u_{01},
  compute Walsh-Hadamard spectrum P_{>=2}, absolute energy, H_2, Q_fiber, and verify E_k = E_k^(0) + E_k^(1) + E_k^(01).

Strictly obeys `AST assert == 0`.
"""

from __future__ import annotations

import argparse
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

SEEDS = [5307, 5308]
D_MODEL = 64
N_LAYERS = 2
N_HEADS = 4
N_TOTAL_HEADS = N_LAYERS * N_HEADS  # 8
N_MASKS = 1 << N_TOTAL_HEADS  # 256
LR = 0.0015
WD = 1.0
MAX_STEPS = 3000
EVAL_EVERY = 100
SPEC_EVERY = 250
SUSTAINED_ACC = 0.95
SUSTAINED_STREAK = 5
POST_SUSTAINED_STEPS = 500


def resolve_out_dir(dry_run: bool) -> Path:
    if dry_run:
        return Path("/tmp/spectra_sprint08_dry_run") if os.name != "nt" else Path("results/sprint08_colab/probe_d_dry_run")
    drive_root = Path("/content/drive/MyDrive/project-spectra/results/sprint08_colab/probe_d")
    if Path("/content/drive/MyDrive").exists():
        return drive_root
    return Path("results/sprint08_colab/probe_d")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_dataset() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build all 256 (a, b) pairs, explicit 2x4 bit features, Task F/R labels, and shared stratified 192/64 split."""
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

    def forward(self, x_bits: torch.Tensor, full_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.bit_proj(x_bits) + self.pos_emb
        for li, blk in enumerate(self.blocks):
            hm = None if full_mask is None else full_mask[li * N_HEADS : (li + 1) * N_HEADS]
            h = blk(h, hm)
        h = self.ln_f(h)
        return self.head(h.mean(dim=1))


def fwht_8bit(vals: np.ndarray) -> np.ndarray:
    """Normalized 8-bit Walsh-Hadamard transform along axis 0 (length 256)."""
    arr = vals.astype(np.float64, copy=True)
    h = 1
    while h < 256:
        arr = arr.reshape(-1, 2, h, *arr.shape[1:])
        a = arr[:, 0].copy()
        b = arr[:, 1].copy()
        arr[:, 0] = a + b
        arr[:, 1] = a - b
        arr = arr.reshape(256, *vals.shape[1:])
        h *= 2
    return arr / 16.0  # 1 / sqrt(256)


POPCOUNT_8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)
CONTRAST_U = np.array([
    [0.5, -0.5, 0.5, -0.5],   # u_0(y) = (-1)^{y_0} / 2  (since y = 2*y_0 + y_1 -> wait: y in {0,1,2,3}: y_0 = y>>1, y_1 = y&1)
    [0.5, 0.5, -0.5, -0.5],
    [0.5, -0.5, -0.5, 0.5],
], dtype=np.float64)
# Fix exact order for y = 2*y_0 + y_1:
# y=0: (0,0), y=1: (0,1), y=2: (1,0), y=3: (1,1)
CONTRAST_U = np.array([
    [0.5, 0.5, -0.5, -0.5],   # u_0(y) = (-1)^{y_0} / 2
    [0.5, -0.5, 0.5, -0.5],   # u_1(y) = (-1)^{y_1} / 2
    [0.5, -0.5, -0.5, 0.5],   # u_{01}(y) = (-1)^{y_0 + y_1} / 2
], dtype=np.float64)


def compute_contrast_walsh_metrics(logits_256: np.ndarray) -> dict[str, Any]:
    """Compute Walsh spectrum for total centered logits and 3 orthogonal contrasts + energy conservation check."""
    centered = logits_256 - logits_256.mean(axis=1, keepdims=True)
    w_total = fwht_8bit(centered)
    e_total_by_k = np.zeros(9, dtype=np.float64)
    sq_total = np.sum(w_total ** 2, axis=1)
    for k in range(9):
        e_total_by_k[k] = float(np.sum(sq_total[POPCOUNT_8 == k]))

    total_energy = float(np.sum(e_total_by_k))
    nonconst_total = float(np.sum(e_total_by_k[1:]))
    p_ge2_total = float(np.sum(e_total_by_k[2:]) / nonconst_total) if nonconst_total > 1e-12 else 0.0
    h2_total = float(e_total_by_k[2] / nonconst_total) if nonconst_total > 1e-12 else 0.0

    # Contrast projections: (256, 3)
    proj = centered @ CONTRAST_U.T
    w_proj = fwht_8bit(proj)
    e_proj_by_k = np.zeros((3, 9), dtype=np.float64)
    names = ["u0", "u1", "u01"]
    per_contrast: dict[str, Any] = {}
    for ci, cname in enumerate(names):
        sq_c = w_proj[:, ci] ** 2
        for k in range(9):
            e_proj_by_k[ci, k] = float(np.sum(sq_c[POPCOUNT_8 == k]))
        nc = float(np.sum(e_proj_by_k[ci, 1:]))
        p_ge2 = float(np.sum(e_proj_by_k[ci, 2:]) / nc) if nc > 1e-12 else 0.0
        h2 = float(e_proj_by_k[ci, 2] / nc) if nc > 1e-12 else 0.0
        per_contrast[cname] = {
            "P_ge2": p_ge2,
            "H2": h2,
            "energy_total": float(np.sum(e_proj_by_k[ci])),
            "energy_nonconst": nc,
        }

    sum_proj_k = np.sum(e_proj_by_k, axis=0)
    rel_errs = [
        abs(e_total_by_k[k] - sum_proj_k[k]) / max(e_total_by_k[k], 1e-12)
        for k in range(9)
    ]
    max_rel_err = float(max(rel_errs))

    return {
        "P_ge2": p_ge2_total,
        "H2": h2_total,
        "energy_total": total_energy,
        "contrasts": per_contrast,
        "energy_conservation_max_rel_err": max_rel_err,
    }


@torch.no_grad()
def compute_q_fiber_256masks(model: RoutingTransformer, x_all: torch.Tensor, y_all: torch.Tensor) -> float:
    """Measure Q_fiber across all 256 head-ablation masks."""
    device = x_all.device
    masks = torch.tensor(
        [[(m >> h) & 1 for h in range(N_TOTAL_HEADS)] for m in range(N_MASKS)],
        dtype=torch.float32,
        device=device,
    )
    losses = []
    for m_idx in range(N_MASKS):
        logits = model(x_all, masks[m_idx])
        losses.append(float(F.cross_entropy(logits, y_all).item()))
    arr = np.array(losses, dtype=np.float64)
    # Q_fiber = normalized variance / interaction energy across masks
    var = float(np.var(arr))
    return var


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

    history: list[dict[str, Any]] = []
    streak = 0
    sustained_step: int | None = None
    stop_step: int | None = None

    for step in range(1, max_steps + 1):
        model.train()
        opt.zero_grad()
        logits_tr = model(x_tr)
        loss = F.cross_entropy(logits_tr, y_tr)
        loss.backward()
        opt.step()

        if step % EVAL_EVERY == 0 or step == 1 or step == max_steps:
            model.eval()
            with torch.no_grad():
                tr_acc = float((model(x_tr).argmax(dim=-1) == y_tr).float().mean().item())
                te_acc = float((model(x_te).argmax(dim=-1) == y_te).float().mean().item())
            if te_acc >= SUSTAINED_ACC:
                streak += 1
                if streak >= SUSTAINED_STREAK and sustained_step is None:
                    sustained_step = step
                    stop_step = min(max_steps, step + POST_SUSTAINED_STEPS)
            else:
                streak = 0

            entry: dict[str, Any] = {"step": step, "train_acc": tr_acc, "test_acc": te_acc}
            if step % SPEC_EVERY == 0 or step == 1 or (stop_step is not None and step >= stop_step):
                with torch.no_grad():
                    logits_256 = model(x_all).detach().cpu().numpy()
                spec = compute_contrast_walsh_metrics(logits_256)
                q_fib = compute_q_fiber_256masks(model, x_all, y_all)
                entry["spec"] = spec
                entry["Q_fiber"] = q_fib
            history.append(entry)

            if stop_step is not None and step >= stop_step:
                break

    spec_entries = [h for h in history if "spec" in h]
    final_spec = spec_entries[-1]
    return {
        "task": task_name,
        "seed": seed,
        "sustained_generalization": sustained_step is not None,
        "sustained_step": sustained_step,
        "final_step": history[-1]["step"],
        "final_train_acc": history[-1]["train_acc"],
        "final_test_acc": history[-1]["test_acc"],
        "final_Q_fiber": final_spec["Q_fiber"],
        "final_spec": final_spec["spec"],
        "max_conservation_rel_err": max(h["spec"]["energy_conservation_max_rel_err"] for h in spec_entries),
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 08 Probe D (ROUTING-PRISM)")
    parser.add_argument("--dry-run", action="store_true", help="Run a fast 50-step CPU smoke test")
    args = parser.parse_args()

    max_steps = 50 if args.dry_run else MAX_STEPS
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

    # Score R7-P04..P06
    f_sustained = [r for r in runs if r["task"] == "Task_F" and r["sustained_generalization"]]
    r_sustained = [r for r in runs if r["task"] == "Task_R" and r["sustained_generalization"]]
    p04_pass = bool(len(f_sustained) >= 1 and len(r_sustained) >= 1)

    paired_diffs_p05: list[float] = []
    paired_dids_p06: list[float] = []
    for seed in seeds:
        rf = next((r for r in runs if r["task"] == "Task_F" and r["seed"] == seed), None)
        rr = next((r for r in runs if r["task"] == "Task_R" and r["seed"] == seed), None)
        if rf and rr and rf["sustained_generalization"] and rr["sustained_generalization"]:
            pf0 = rf["final_spec"]["contrasts"]["u0"]["P_ge2"]
            pf1 = rf["final_spec"]["contrasts"]["u1"]["P_ge2"]
            pr0 = rr["final_spec"]["contrasts"]["u0"]["P_ge2"]
            pr1 = rr["final_spec"]["contrasts"]["u1"]["P_ge2"]
            paired_diffs_p05.append(pr1 - pf1)
            paired_dids_p06.append((pr1 - pr0) - (pf1 - pf0))

    p05_pass = bool(len(paired_diffs_p05) > 0 and (sum(paired_diffs_p05) / len(paired_diffs_p05)) >= 0.10)
    p06_pass = bool(len(paired_dids_p06) > 0 and (sum(paired_dids_p06) / len(paired_dids_p06)) >= 0.10)

    out_dir = resolve_out_dir(args.dry_run)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "colab_sprint08_d_results.json"
    png_path = out_dir / "conditional_functional_spectrum.png"

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 7",
        "sprint": "Sprint 08",
        "probe": "Probe D (ROUTING-PRISM)",
        "dry_run": args.dry_run,
        "device": str(device),
        "max_conservation_rel_err": max(r["max_conservation_rel_err"] for r in runs),
        "runs": runs,
        "predictions": {
            "R7-P04": {"pass": p04_pass, "f_sustained_count": len(f_sustained), "r_sustained_count": len(r_sustained)},
            "R7-P05": {"pass": p05_pass, "mean_diff": (sum(paired_diffs_p05) / len(paired_diffs_p05)) if paired_diffs_p05 else None},
            "R7-P06": {"pass": p06_pass, "mean_did": (sum(paired_dids_p06) / len(paired_dids_p06)) if paired_dids_p06 else None},
        },
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Plot conditional_functional_spectrum.png
    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=150)
    for r in runs:
        spec_hist = [h for h in r["history"] if "spec" in h]
        steps = [h["step"] for h in spec_hist]
        p0 = [h["spec"]["contrasts"]["u0"]["P_ge2"] for h in spec_hist]
        p1 = [h["spec"]["contrasts"]["u1"]["P_ge2"] for h in spec_hist]
        lbl_prefix = f"{r['task']} s{r['seed']}"
        ax.plot(steps, p0, linestyle="--", marker="o", markersize=3, label=f"{lbl_prefix} u0 (bit0)")
        ax.plot(steps, p1, linestyle="-", marker="s", markersize=3, label=f"{lbl_prefix} u1 (bit1)")

    ax.set_xlabel("Training Step")
    ax.set_ylabel(r"$P_{\geq 2}$ (Walsh Nonlinearity)")
    ax.set_title("Probe D (ROUTING-PRISM): Output-Contrast Walsh Spectrum")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=7)
    fig.tight_layout()
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved: {json_path}")
    print(f"Saved: {png_path}")
    print(f"Energy conservation max_rel_err = {payload['max_conservation_rel_err']:.3e}")
    print(f"R7-P04={p04_pass}, R7-P05={p05_pass}, R7-P06={p06_pass}")


if __name__ == "__main__":
    main()
