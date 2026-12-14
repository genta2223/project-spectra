"""Project SPECTRA — Sprint 10 Colab GPU Experiment (`COALITION-ATLAS`):
Functional Coalition Geometry of Task R Across 4 Seeds (5309, 5310, 5311, 5312).

1) Trains 2L-4H Transformer (d=64, AdamW lr=0.0015, wd=1.0, max_steps=3000) on Task R
   using the exact Sprint 09 stratified 192/64 split across 4 seeds [5309, 5310, 5311, 5312].
2) Verifies exact cross-token additive separation at all-heads-ablated (m=0) (R9-P04).
3) Enumerates all 256 head masks on test 64 inputs (and auxiliary full 256 inputs), computes
   bit-1 accuracy v_1(S), extracts non-monotone-safe minimal sufficient coalitions M_{0.95},
   retention reliability curves R_k (k=0..8), canonical P_{>=2}^{head}, H_2, Q_fiber,
   and all 28 signed pairwise double-ablation interactions J_{ij}.
4) Auto-scores R9-P04..P06 and plots `neural_coalition_reliability_atlas.png`.

Strictly obeys `AST assert == 0`.
"""

from __future__ import annotations

import argparse
import copy
import itertools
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

SEEDS = [5309, 5310, 5311, 5312]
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
SUFFICIENT_THRESH = 0.95

POPCOUNT_8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)
COMB_8 = [math.comb(8, k) for k in range(9)]
WITHIN_PAIR_MASK = np.array(
    [(POPCOUNT_8[m] == 2) and (((m & 0xF0) == 0) or ((m & 0x0F) == 0)) for m in range(256)],
    dtype=bool,
)
CROSS_PAIR_MASK = np.array(
    [(POPCOUNT_8[m] == 2) and ((m & 0x0F) != 0) and ((m & 0xF0) != 0) for m in range(256)],
    dtype=bool,
)
CROSS_TOKEN_INPUT_MASK = np.array(
    [((x & 0xF0) != 0) and ((x & 0x0F) != 0) for x in range(256)],
    dtype=bool,
)

# u1 contrast for y = 2*y_0 + y_1: y=0:(0,0), 1:(0,1), 2:(1,0), 3:(1,1)
U1_CONTRAST = np.array([0.5, -0.5, 0.5, -0.5], dtype=np.float64)


def resolve_out_dir(dry_run: bool) -> Path:
    if dry_run:
        return Path("/tmp/spectra_sprint10_dry_run") if os.name != "nt" else Path("results/sprint10_colab/probe_d_dry_run")
    drive_root = Path("/content/drive/MyDrive/project-spectra/results/sprint10_colab/probe_d")
    if Path("/content/drive/MyDrive").exists():
        return drive_root
    return Path("results/sprint10_colab/probe_d")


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


def extract_minimal_sufficient_coalitions(v1_by_mask: np.ndarray, thresh: float = SUFFICIENT_THRESH) -> dict[str, Any]:
    """Non-monotone-safe extraction of M_{thresh}: v1(S) >= thresh and ALL proper subsets T < S have v1(T) < thresh."""
    suff = v1_by_mask >= thresh
    min_sets: list[list[int]] = []
    n_cross = 0
    for s in range(256):
        if not suff[s]:
            continue
        is_minimal = True
        # Check EVERY proper subset t of s (handles non-monotone v1 safely)
        t = (s - 1) & s
        while True:
            if suff[t]:
                is_minimal = False
                break
            if t == 0:
                break
            t = (t - 1) & s
        if is_minimal:
            heads = [h for h in range(8) if (s >> h) & 1]
            min_sets.append(heads)
            if ((s & 0x0F) != 0) and ((s & 0xF0) != 0):
                n_cross += 1

    min_sets.sort(key=lambda h_list: (len(h_list), h_list))
    k_min = min((len(h_list) for h_list in min_sets), default=None)
    r_k = []
    for k in range(9):
        mask_k = POPCOUNT_8 == k
        r_k.append(float(np.sum(suff[mask_k]) / COMB_8[k]))

    return {
        "k_min": k_min,
        "N_min": len(min_sets),
        "N_cross": n_cross,
        "R_k": r_k,
        "minimal_coalitions": min_sets,
    }


def self_test_non_monotone_coalition_extractor() -> None:
    """Verify non-monotone-safe minimal coalition extraction logic."""
    v = np.zeros(256, dtype=np.float64)
    # Suppose {0} is sufficient, {0,1} is NOT sufficient (non-monotone dip), {0,1,2} IS sufficient.
    # {0,1,2} must NOT be minimal because its proper subset {0} is already sufficient!
    v[1 << 0] = 0.98
    v[(1 << 0) | (1 << 1)] = 0.50
    v[(1 << 0) | (1 << 1) | (1 << 2)] = 0.99
    # Also {3, 4} is genuinely minimal (cross-layer)
    v[(1 << 3) | (1 << 4)] = 0.96
    res = extract_minimal_sufficient_coalitions(v, thresh=0.95)
    if res["minimal_coalitions"] != [[0], [3, 4]] or res["N_cross"] != 1 or res["k_min"] != 1:
        raise RuntimeError(f"Non-monotone extractor self-test failed: {res}")


def build_task_r_dataset() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build 256 (a, b) pairs, explicit 2x4 bit features, Task R labels, and exact Sprint 09 192/64 split."""
    feats = np.zeros((256, 2, 4), dtype=np.float32)
    y_r = np.zeros(256, dtype=np.int64)
    strata: dict[tuple[int, int, int], list[int]] = {}

    for idx in range(256):
        a = idx // 16
        b = idx % 16
        a_bits = [(a >> k) & 1 for k in range(4)]
        b_bits = [(b >> k) & 1 for k in range(4)]
        feats[idx, 0, :] = a_bits
        feats[idx, 1, :] = b_bits

        y0_r = a_bits[0]
        y1_r = b_bits[0] if a_bits[0] == 0 else b_bits[1]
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
def evaluate_coalition_atlas(
    model: RoutingTransformer,
    x_all: torch.Tensor,
    y_all: torch.Tensor,
    test_idx: torch.Tensor,
) -> dict[str, Any]:
    model.eval()
    device = x_all.device
    masks = torch.tensor(
        [[(m >> h) & 1 for h in range(N_TOTAL_HEADS)] for m in range(N_MASKS)],
        dtype=torch.float32,
        device=device,
    )

    # 1. Canonical Q_fiber at full heads (m=255)
    _, h_pool = model.forward_with_hidden(x_all, masks[255])
    h_np = h_pool.detach().cpu().numpy().astype(np.float64)
    y_np = y_all.detach().cpu().numpy()
    mu_all = h_np.mean(axis=0, keepdims=True)
    total_var = float(np.sum((h_np - mu_all) ** 2))
    within_var = sum(
        float(np.sum((h_np[y_np == c] - h_np[y_np == c].mean(axis=0, keepdims=True)) ** 2))
        for c in range(4)
        if np.any(y_np == c)
    )
    q_fiber = float(within_var / total_var) if total_var > 1e-15 else 0.0

    # 2. Full (256 masks, 256 inputs, 4 classes) cube
    cube = np.zeros((256, 256, 4), dtype=np.float64)
    for m_idx in range(256):
        cube[m_idx] = model(x_all, masks[m_idx]).detach().cpu().numpy()

    # 3. All-heads-ablated (m=0) cross-token additive separation check (R9-P04)
    logits_m0 = cube[0]  # (256, 4)
    centered_m0 = logits_m0 - logits_m0.mean(axis=1, keepdims=True)
    w_m0 = fwht_axis0(centered_m0)
    sq_m0 = np.sum(w_m0 ** 2, axis=1)
    nonconst_m0 = float(np.sum(sq_m0[1:]))
    cross_token_e = float(np.sum(sq_m0[CROSS_TOKEN_INPUT_MASK]))
    cross_token_ratio = float(cross_token_e / nonconst_m0) if nonconst_m0 > 1e-15 else 0.0

    pred_m0 = np.argmax(logits_m0, axis=1)
    m0_acc_full = float(np.mean(pred_m0 == y_np))
    m0_acc_y0 = float(np.mean((pred_m0 >> 1) == (y_np >> 1)))
    m0_acc_y1 = float(np.mean((pred_m0 & 1) == (y_np & 1)))

    # 4. All 256 masks accuracies & minimal sufficient coalitions (test 64 & auxiliary full 256)
    test_idx_np = test_idx.detach().cpu().numpy()
    y_te_np = y_np[test_idx_np]

    preds_all = np.argmax(cube, axis=2)  # (256, 256)
    v1_all = np.mean((preds_all & 1) == (y_np[None, :] & 1), axis=1)
    v1_te = np.mean((preds_all[:, test_idx_np] & 1) == (y_te_np[None, :] & 1), axis=1)
    full_acc_te = np.mean(preds_all[:, test_idx_np] == y_te_np[None, :], axis=1)

    coal_te = extract_minimal_sufficient_coalitions(v1_te, thresh=SUFFICIENT_THRESH)
    coal_all = extract_minimal_sufficient_coalitions(v1_all, thresh=SUFFICIENT_THRESH)

    # 5. Canonical test-64 u1 P_{>=2}^{head}, H_2, and 28 signed pairwise J_{ij}
    centered_te = cube[:, test_idx_np, :] - cube[:, test_idx_np, :].mean(axis=2, keepdims=True)
    u1_te = np.einsum("mic,c->mi", centered_te, U1_CONTRAST)  # (256, 64)

    w_head = fwht_axis0(u1_te)
    sq_head = np.sum(w_head ** 2, axis=1)
    e_by_q = np.array([float(np.sum(sq_head[POPCOUNT_8 == q])) for q in range(9)], dtype=np.float64)
    nonconst_q = float(np.sum(e_by_q[1:]))
    p_ge2_head = float(np.sum(e_by_q[2:]) / nonconst_q) if nonconst_q > 1e-15 else 0.0

    w_norm = float(np.sum(sq_head[WITHIN_PAIR_MASK])) / 12.0
    c_norm = float(np.sum(sq_head[CROSS_PAIR_MASK])) / 16.0
    h2_canonical = float(w_norm / (w_norm + c_norm)) if (w_norm + c_norm) > 1e-15 else 0.5

    z_full = u1_te[255]
    z_norm_sq = float(np.dot(z_full, z_full))
    j_mat = np.zeros((8, 8), dtype=np.float64)
    j_pairs: dict[str, float] = {}
    for i in range(8):
        for j in range(i + 1, 8):
            k_ij = u1_te[255 ^ (1 << i) ^ (1 << j)] - u1_te[255 ^ (1 << i)] - u1_te[255 ^ (1 << j)] + z_full
            val = float(np.dot(k_ij, z_full) / z_norm_sq) if z_norm_sq > 1e-15 else 0.0
            j_mat[i, j] = val
            j_mat[j, i] = val
            j_pairs[f"{i}-{j}"] = val

    return {
        "Q_fiber_canonical": q_fiber,
        "P_ge2_head_te64_u1": p_ge2_head,
        "H2_canonical_te64_u1": h2_canonical,
        "m0_additive_check": {
            "cross_token_energy_abs": cross_token_e,
            "nonconst_input_energy": nonconst_m0,
            "cross_token_energy_ratio": cross_token_ratio,
            "acc_full": m0_acc_full,
            "acc_y0": m0_acc_y0,
            "acc_y1": m0_acc_y1,
        },
        "coalitions_test64_v1": coal_te,
        "coalitions_all256_v1": coal_all,
        "full_head_test64_acc": float(full_acc_te[255]),
        "full_head_test64_v1": float(v1_te[255]),
        "J_matrix": j_mat.tolist(),
        "J_pairs": j_pairs,
    }


def train_one_seed(
    seed: int,
    x_all: torch.Tensor,
    y_r: torch.Tensor,
    train_idx: torch.Tensor,
    test_idx: torch.Tensor,
    max_steps: int,
) -> dict[str, Any]:
    set_seed(seed)
    device = x_all.device
    model = RoutingTransformer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)

    x_tr, y_tr = x_all[train_idx], y_r[train_idx]
    x_te, y_te = x_all[test_idx], y_r[test_idx]

    streak = 0
    sustained_step: int | None = None
    stop_step: int | None = None
    best_step: int | None = None
    best_state: dict[str, torch.Tensor] | None = None

    for step in range(1, max_steps + 1):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(x_tr), y_tr)
        loss.backward()
        opt.step()

        if step % EVAL_EVERY == 0 or step == max_steps:
            model.eval()
            with torch.no_grad():
                te_acc = float((model(x_te).argmax(dim=-1) == y_te).float().mean().item())
            if te_acc >= SUSTAINED_ACC:
                streak += 1
                if streak >= SUSTAINED_STREAK and sustained_step is None:
                    sustained_step = step
                    stop_step = min(max_steps, step + POST_SUSTAINED_STEPS)
                if sustained_step is not None:
                    best_step = step
                    best_state = copy.deepcopy(model.state_dict())
            else:
                streak = 0
            if stop_step is not None and step >= stop_step:
                break

    eval_step = best_step if best_step is not None else max_steps
    if best_state is not None:
        model.load_state_dict(best_state)

    atlas = evaluate_coalition_atlas(model, x_all, y_r, test_idx)
    return {
        "seed": seed,
        "sustained_generalization": sustained_step is not None,
        "sustained_step": sustained_step,
        "evaluated_step": eval_step,
        "atlas": atlas,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 10 Probe D (COALITION-ATLAS)")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test")
    args = parser.parse_args()

    self_test_non_monotone_coalition_extractor()
    print("[COALITION-ATLAS] Non-monotone minimal coalition extractor self-test PASS")

    max_steps = 40 if args.dry_run else MAX_STEPS
    seeds = [SEEDS[0], SEEDS[1]] if args.dry_run else SEEDS
    device = torch.device("cpu" if args.dry_run or not torch.cuda.is_available() else "cuda")

    x_all, y_r, train_idx, test_idx = build_task_r_dataset()
    x_all = x_all.to(device)
    y_r = y_r.to(device)
    train_idx = train_idx.to(device)
    test_idx = test_idx.to(device)

    runs = [train_one_seed(s, x_all, y_r, train_idx, test_idx, max_steps) for s in seeds]

    # Score R9-P04..P06
    sustained_runs = [r for r in runs if r["sustained_generalization"] and r["atlas"]["full_head_test64_acc"] >= 0.95]
    eval_for_p04 = sustained_runs if sustained_runs else runs
    max_cross_ratio = max(r["atlas"]["m0_additive_check"]["cross_token_energy_ratio"] for r in eval_for_p04)
    p04_pass = bool(max_cross_ratio <= 1e-10)

    p05_pairs: list[dict[str, Any]] = []
    p06_pairs: list[dict[str, Any]] = []
    for ra, rb in itertools.combinations(sustained_runs, 2):
        pa = ra["atlas"]["P_ge2_head_te64_u1"]
        pb = rb["atlas"]["P_ge2_head_te64_u1"]
        p_diff = abs(pa - pb)
        if p_diff <= 0.03:
            ca = ra["atlas"]["coalitions_test64_v1"]
            cb = rb["atlas"]["coalitions_test64_v1"]
            ka, kb = ca["k_min"], cb["k_min"]
            na, nb = ca["N_min"], cb["N_min"]
            k_diff = abs(ka - kb) if (ka is not None and kb is not None) else 0
            n_ratio = max(na, nb) / max(1, min(na, nb))
            if k_diff >= 2 or n_ratio >= 2.0:
                p05_pairs.append({
                    "seeds": [ra["seed"], rb["seed"]],
                    "P_ge2_diff": p_diff,
                    "k_min": [ka, kb],
                    "N_min": [na, nb],
                    "N_ratio": n_ratio,
                })
            rk_diffs = [abs(ca["R_k"][k] - cb["R_k"][k]) for k in range(1, 8)]
            max_rk_diff = max(rk_diffs)
            if max_rk_diff >= 0.25:
                p06_pairs.append({
                    "seeds": [ra["seed"], rb["seed"]],
                    "P_ge2_diff": p_diff,
                    "max_Rk_diff": max_rk_diff,
                    "best_k": 1 + int(np.argmax(rk_diffs)),
                })

    p05_pass = bool(len(p05_pairs) >= 1)
    p06_pass = bool(len(p06_pairs) >= 1)

    out_dir = resolve_out_dir(args.dry_run)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "colab_sprint10_d_results.json"
    png_path = out_dir / "neural_coalition_reliability_atlas.png"

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 9",
        "sprint": "Sprint 10",
        "probe": "Probe D (COALITION-ATLAS)",
        "dry_run": args.dry_run,
        "device": str(device),
        "runs": runs,
        "predictions": {
            "R9-P04": {
                "category": "calibration",
                "pass": p04_pass,
                "max_cross_token_energy_ratio": max_cross_ratio,
            },
            "R9-P05": {
                "category": "exploration",
                "pass": p05_pass,
                "matching_pairs": p05_pairs,
            },
            "R9-P06": {
                "category": "exploration",
                "pass": p06_pass,
                "matching_pairs": p06_pairs,
            },
        },
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Plot neural_coalition_reliability_atlas.png
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=150)
    ks = list(range(9))
    markers = ["o", "s", "^", "D"]
    for idx, r in enumerate(runs):
        at = r["atlas"]
        c = at["coalitions_test64_v1"]
        lbl = (
            f"seed {r['seed']} (P>=2={at['P_ge2_head_te64_u1']:.3f}, "
            f"H2={at['H2_canonical_te64_u1']:.2f}, k_min={c['k_min']}, N_min={c['N_min']})"
        )
        ax.plot(ks, c["R_k"], marker=markers[idx % len(markers)], linewidth=2.0, label=lbl)

    ax.set_xlabel("Retained Heads k")
    ax.set_ylabel("Sufficient Coalition Fraction R_k (v_1 >= 0.95)")
    ax.set_title("COALITION-ATLAS: Task R Neural Coalition Reliability Across Seeds")
    ax.set_xticks(ks)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved: {json_path}")
    print(f"Saved: {png_path}")
    print(f"m=0 max_cross_token_ratio = {max_cross_ratio:.3e}")
    print(f"R9-P04={p04_pass}, R9-P05={p05_pass}, R9-P06={p06_pass}")


if __name__ == "__main__":
    main()
