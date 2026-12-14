"""Project SPECTRA — Sprint 20 Colab GPU Experiment (`ASYMMETRY-TRANSFER`):
External Replication of Representation–Readout Asymmetry on Brand-New Seeds (5321, 5322) on `Task_X`.

1) Trains brand-new seeds [5321, 5322] from scratch (step 0 -> 1000) on Task_X (y0=a0, y1=a1 XOR b0)
   with identical architecture (2L-4H d=64), dataset split (192/64/256), and coalition training
   (AdamW lr=0.0015, wd=1.0), verifying pre-fork formation criteria every 100 steps.
2) Forks exact model, 2-group AdamW moments, and full RNG state at step 1000 into 3 branches
   over step 1000 -> 2000 (identical mask sequence across branches):
     - A_strong_all:      backbone_wd=1.0, head_wd=1.0
     - C_backbone_relief: backbone_wd=0.1, head_wd=1.0
     - D_weak_all:        backbone_wd=0.1, head_wd=0.1
3) Logs 25-step diagnostics (41 points: b_X, V_X, te, 5-comp energies, FSNR, margin_min,
   normalized margin 13th-smallest, I_instability), step-1000/2000 full 256-mask coalitions,
   and 64D pre-head features (full + 28 pairs = 29 masks) with exact logit reconstruction guard <= 1e-5.
4) Saves `colab_sprint20_d_results.json`, `representation_readout_transfer_atlas.png`,
   `raw_logits.npz`, `fork_checkpoints.pt`, `final_model_states.pt`, and `pre_head_features.npz`.

Strictly obeys `AST assert == 0`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEEDS = [5321, 5322]
D_MODEL = 64
N_LAYERS = 2
N_HEADS = 4
N_TOTAL_HEADS = N_LAYERS * N_HEADS  # 8
N_MASKS = 1 << N_TOTAL_HEADS  # 256
LR = 0.0015
INIT_WD = 1.0
FORK_STEP = 1000
END_STEP = 2000
PRE_EVAL_EVERY = 100
EVAL_EVERY = 25
SUFFICIENT_THRESH = 0.95

# (branch_name, backbone_wd, head_wd)
BRANCH_SPECS = [
    ("A_strong_all", 1.0, 1.0),
    ("C_backbone_relief", 0.1, 1.0),
    ("D_weak_all", 0.1, 0.1),
]

POPCOUNT_8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)
COMB_8 = [math.comb(8, k) for k in range(9)]
PAIR_MASKS = [m for m in range(256) if POPCOUNT_8[m] == 2]
FEAT_MASKS = [255] + PAIR_MASKS  # 29 masks: full + 28 pairs
CROSS_TOKEN_INPUT_MASK = np.array(
    [((x & 0xF0) != 0) and ((x & 0x0F) != 0) for x in range(256)],
    dtype=bool,
)
H4_NORM = np.array(
    [[1.0 if (bin(u & x).count("1") % 2 == 0) else -1.0 for x in range(16)] for u in range(16)],
    dtype=np.float64,
) / 4.0


def resolve_out_dir(dry_run: bool) -> Path:
    drive_base = Path("/content/drive/MyDrive/project-spectra")
    if drive_base.exists():
        return Path("/tmp/spectra_sprint20_dry_run") if dry_run else (drive_base / "results/sprint20_colab/probe_d")
    return Path("results/sprint20_colab/probe_d_dry_run") if dry_run else Path("results/sprint20_colab/probe_d")


def set_all_seeds(seed: int) -> np.random.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return np.random.default_rng(seed + 10000)


def capture_rng_state(mask_rng: np.random.Generator) -> dict[str, Any]:
    state: dict[str, Any] = {
        "py": random.getstate(),
        "np": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "mask_bitgen": copy.deepcopy(mask_rng.bit_generator.state),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> np.random.Generator:
    random.setstate(state["py"])
    np.random.set_state(state["np"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])
    mask_rng = np.random.default_rng()
    mask_rng.bit_generator.state = copy.deepcopy(state["mask_bitgen"])
    return mask_rng


def fwht_axis0(arr: np.ndarray) -> np.ndarray:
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


def decompose_5comp_single(z1_256: np.ndarray, t_x: np.ndarray) -> dict[str, float]:
    z_grid = z1_256.reshape(16, 16)
    c_s = float(z_grid.mean())
    g_s = z_grid.mean(axis=1) - c_s
    h_s = z_grid.mean(axis=0) - c_s
    add_vec = (c_s + g_s[:, None] + h_s[None, :]).reshape(256)
    m_vec = z1_256 - add_vec
    b_x = float(np.dot(m_vec, t_x) / float(np.dot(t_x, t_x)))
    r_m = m_vec - b_x * t_x

    g_hat = g_s @ H4_NORM
    h_hat = h_s @ H4_NORM

    e_dc = float(256.0 * (c_s ** 2))
    e_a = float(16.0 * np.sum(g_s ** 2))
    e_b = float(16.0 * np.sum(h_s ** 2))
    e_add = e_dc + e_a + e_b
    e_mix_res = float(np.sum(r_m ** 2))
    e_task_bits = float(16.0 * (g_hat[1] ** 2 + g_hat[2] ** 2 + h_hat[1] ** 2))

    res_var = (e_add + e_mix_res) / 256.0
    fsnr = float((b_x ** 2) / res_var) if res_var > 1e-18 else 1e18

    return {
        "b_X": b_x,
        "E_DC": e_dc,
        "E_A": e_a,
        "E_B": e_b,
        "E_add": e_add,
        "E_mix_res": e_mix_res,
        "E_task_bits": e_task_bits,
        "FSNR": fsnr,
    }


def decompose_coalitions(v_by_mask: np.ndarray, thresh: float = SUFFICIENT_THRESH) -> dict[str, Any]:
    suff = v_by_mask >= thresh
    min_masks: list[int] = []
    for s in range(256):
        if not suff[s]:
            continue
        is_minimal = True
        if s > 0:
            t = (s - 1) & s
            while True:
                if suff[t]:
                    is_minimal = False
                    break
                if t == 0:
                    break
                t = (t - 1) & s
        if is_minimal:
            min_masks.append(s)

    r_k = [float(np.sum(suff[POPCOUNT_8 == k]) / COMB_8[k]) for k in range(9)]
    a_mid = float((r_k[4] + r_k[5] + r_k[6]) / 3.0)
    if not min_masks:
        return {
            "coalition_family_empty": True,
            "k_min": None,
            "N_min": 0,
            "n_core": None,
            "D_hole": None,
            "A_mid": a_mid,
            "R_k": r_k,
            "suff_bool": suff,
        }
    up_m = np.zeros(256, dtype=bool)
    for s in range(256):
        for m in min_masks:
            if (s & m) == m:
                up_m[s] = True
                break
    hole = up_m & (~suff)
    d_hole = float(np.sum(hole) / np.sum(up_m))
    core_mask = 255
    for m in min_masks:
        core_mask &= m
    return {
        "coalition_family_empty": False,
        "k_min": min(int(POPCOUNT_8[m]) for m in min_masks),
        "N_min": len(min_masks),
        "n_core": bin(core_mask).count("1"),
        "D_hole": d_hole,
        "A_mid": a_mid,
        "R_k": r_k,
        "suff_bool": suff,
    }


def build_task_x_dataset() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    feats = np.zeros((256, 2, 4), dtype=np.float32)
    y_bits = np.zeros((256, 2), dtype=np.float32)
    t_x = np.zeros(256, dtype=np.float64)
    strata: dict[tuple[int, int, int], list[int]] = {}

    for idx in range(256):
        a = idx // 16
        b = idx % 16
        a_bits = [(a >> k) & 1 for k in range(4)]
        b_bits = [(b >> k) & 1 for k in range(4)]
        feats[idx, 0, :] = a_bits
        feats[idx, 1, :] = b_bits

        y0 = a_bits[0]
        y1 = a_bits[1] ^ b_bits[0]
        y_bits[idx, 0] = float(y0)
        y_bits[idx, 1] = float(y1)
        t_x[idx] = -(1.0 if a_bits[1] == 0 else -1.0) * (1.0 if b_bits[0] == 0 else -1.0)

        key = (a_bits[0], a_bits[1], b_bits[0])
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
        torch.from_numpy(y_bits),
        torch.tensor(sorted(train_idx), dtype=torch.long),
        torch.tensor(sorted(test_idx), dtype=torch.long),
        t_x,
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


class BinaryRoutingTransformer(nn.Module):
    def __init__(self, d_model: int = D_MODEL, n_layers: int = N_LAYERS, n_heads: int = N_HEADS) -> None:
        super().__init__()
        self.bit_proj = nn.Linear(4, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 2, d_model) * 0.02)
        self.blocks = nn.ModuleList([RoutingBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 2)

    def forward_features(self, x_bits: torch.Tensor, full_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.bit_proj(x_bits) + self.pos_emb
        for li, blk in enumerate(self.blocks):
            hm = None if full_mask is None else full_mask[li * N_HEADS : (li + 1) * N_HEADS]
            h = blk(h, hm)
        return self.ln_f(h).mean(dim=1)

    def forward(self, x_bits: torch.Tensor, full_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.head(self.forward_features(x_bits, full_mask))


def build_transplanted_2group_adamw(
    model: BinaryRoutingTransformer,
    old_opt_snap: dict[str, Any],
    backbone_wd: float,
    head_wd: float,
    device: torch.device,
) -> torch.optim.AdamW:
    named = list(model.named_parameters())
    head_named = [(n, p) for n, p in named if n.startswith("head.")]
    bb_named = [(n, p) for n, p in named if not n.startswith("head.")]

    head_ids = {id(p) for _, p in head_named}
    bb_ids = {id(p) for _, p in bb_named}
    if (head_ids & bb_ids) or (len(head_named) + len(bb_named) != len(named)):
        raise RuntimeError("Parameter partition overlap or omission detected!")

    old_pg = old_opt_snap["param_groups"][0]
    old_states = old_opt_snap["state"]
    state_by_name: dict[str, dict[str, Any]] = {}
    for idx, (n, _) in enumerate(named):
        if idx not in old_states:
            raise RuntimeError(f"Missing optimizer state for param idx={idx} ({n})")
        state_by_name[n] = old_states[idx]

    opt = torch.optim.AdamW(
        [
            {"params": [p for _, p in bb_named], "weight_decay": backbone_wd},
            {"params": [p for _, p in head_named], "weight_decay": head_wd},
        ],
        lr=LR,
        betas=old_pg.get("betas", (0.9, 0.999)),
        eps=old_pg.get("eps", 1e-8),
    )

    for n, p in bb_named + head_named:
        st_old = state_by_name[n]
        st_new: dict[str, Any] = {}
        for k, v in st_old.items():
            if isinstance(v, torch.Tensor):
                st_new[k] = v.detach().clone().to(device if k != "step" else v.device)
            else:
                st_new[k] = copy.deepcopy(v)
        opt.state[p] = st_new
    return opt


@torch.no_grad()
def eval_25step_diag(
    model: BinaryRoutingTransformer,
    x_all: torch.Tensor,
    x_te: torch.Tensor,
    y_te_np: np.ndarray,
    t_x: np.ndarray,
    b_x_ref: float,
) -> dict[str, Any]:
    model.eval()
    z1_full = model(x_all)[:, 1].detach().cpu().numpy().astype(np.float64)
    lg_te = model(x_te).detach().cpu().numpy()
    pred_te = (lg_te > 0.0).astype(np.int64)
    te_both = float(np.mean((pred_te[:, 0] == y_te_np[:, 0]) & (pred_te[:, 1] == y_te_np[:, 1])))

    dc = decompose_5comp_single(z1_full, t_x)
    margins = np.sort(z1_full * t_x)
    b_x = dc["b_X"]
    v_x = float(b_x / b_x_ref) if abs(b_x_ref) > 1e-12 else 1.0
    norm_m13 = float(margins[12] / b_x) if b_x > 1e-10 else 0.0

    return {
        "test_both_acc": te_both,
        "V_X": v_x,
        **dc,
        "margin_min": float(margins[0]),
        "margin_13th": float(margins[12]),
        "norm_margin_13th": norm_m13,
    }


@torch.no_grad()
def eval_full_256_and_features(
    model: BinaryRoutingTransformer,
    x_all: torch.Tensor,
    y_bits: torch.Tensor,
    test_idx: torch.Tensor,
    ref_pair_set: set[int] | None = None,
    capture_features: bool = False,
) -> tuple[dict[str, Any], np.ndarray, set[int], np.ndarray | None, float]:
    model.eval()
    device = x_all.device
    masks = torch.tensor(
        [[(m >> h) & 1 for h in range(N_TOTAL_HEADS)] for m in range(N_MASKS)],
        dtype=torch.float32,
        device=device,
    )
    cube = np.zeros((256, 256, 2), dtype=np.float32)
    feat_29 = np.zeros((len(FEAT_MASKS), 256, D_MODEL), dtype=np.float32) if capture_features else None
    feat_pos = {m: idx for idx, m in enumerate(FEAT_MASKS)}

    for m_idx in range(256):
        if capture_features and m_idx in feat_pos:
            h_feat = model.forward_features(x_all, masks[m_idx])
            feat_29[feat_pos[m_idx]] = h_feat.detach().cpu().numpy()
            cube[m_idx] = model.head(h_feat).detach().cpu().numpy()
        else:
            cube[m_idx] = model(x_all, masks[m_idx]).detach().cpu().numpy()

    feat_recon_err = 0.0
    if capture_features and feat_29 is not None:
        w_hd = model.head.weight.detach().cpu().numpy().astype(np.float64)  # (2, 64)
        b_hd = model.head.bias.detach().cpu().numpy().astype(np.float64)  # (2,)
        recon_logits = np.einsum("mnd,cd->mnc", feat_29.astype(np.float64), w_hd) + b_hd[None, None, :]
        ref_logits = cube[FEAT_MASKS].astype(np.float64)
        feat_recon_err = float(np.max(np.abs(recon_logits - ref_logits)))

    y_np = y_bits.detach().cpu().numpy().astype(np.int64)
    test_idx_np = test_idx.detach().cpu().numpy()
    p0 = (cube[:, :, 0] > 0.0).astype(np.int64)
    p1 = (cube[:, :, 1] > 0.0).astype(np.int64)
    v1_all = np.mean(p1 == y_np[None, :, 1], axis=1)
    both_te = float(np.mean((p0[255, test_idx_np] == y_np[test_idx_np, 0]) & (p1[255, test_idx_np] == y_np[test_idx_np, 1])))

    w_m0 = fwht_axis0(cube[0].astype(np.float64))
    sq_m0 = np.sum(w_m0 ** 2, axis=1)
    nonconst_m0 = float(np.sum(sq_m0[1:]))
    cross_ratio_m0 = float(np.sum(sq_m0[CROSS_TOKEN_INPUT_MASK]) / max(nonconst_m0, 1e-15))

    coal = decompose_coalitions(v1_all, thresh=SUFFICIENT_THRESH)
    suff_bool = coal.pop("suff_bool")
    cur_pairs = {m for m in PAIR_MASKS if suff_bool[m]}

    pair_stats: dict[str, Any] = {}
    if ref_pair_set is not None:
        preserved = len(ref_pair_set & cur_pairs)
        lost = len(ref_pair_set - cur_pairs)
        gained = len(cur_pairs - ref_pair_set)
        pair_stats = {
            "ref_pairs_count": len(ref_pair_set),
            "preserved_pairs": preserved,
            "lost_pairs": lost,
            "gained_pairs": gained,
            "pair_preservation_rate": float(preserved / len(ref_pair_set)) if ref_pair_set else 1.0,
            "delta_R2": float(coal["R_k"][2] - len(ref_pair_set) / 28.0),
        }

    return {
        "full_head_test64_both_acc": both_te,
        "k0_v1_all256": float(v1_all[0]),
        "k0_cross_token_ratio": cross_ratio_m0,
        "coalitions_all256": coal,
        "pair_preservation": pair_stats,
        "feature_logit_recon_err": feat_recon_err,
    }, cube, cur_pairs, feat_29, feat_recon_err


def max_consecutive_ge(vals: list[float], thresh: float) -> int:
    best = 0
    cur = 0
    for v in vals:
        if v >= thresh:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 20 Probe D (ASYMMETRY-TRANSFER)")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test")
    args = parser.parse_args()

    out_dir = resolve_out_dir(args.dry_run)
    pre_steps = 20 if args.dry_run else FORK_STEP
    post_steps = 20 if args.dry_run else (END_STEP - FORK_STEP)
    pre_eval_every = 10 if args.dry_run else PRE_EVAL_EVERY
    eval_every = 10 if args.dry_run else EVAL_EVERY
    seeds = [SEEDS[0]] if args.dry_run else SEEDS
    device = torch.device("cpu" if args.dry_run or not torch.cuda.is_available() else "cuda")

    x_all, y_bits, train_idx, test_idx, t_x = build_task_x_dataset()
    x_all = x_all.to(device)
    y_bits = y_bits.to(device)
    train_idx = train_idx.to(device)
    test_idx = test_idx.to(device)
    x_tr, y_tr = x_all[train_idx], y_bits[train_idx]
    x_te = x_all[test_idx]
    y_te_np = y_bits[test_idx].detach().cpu().numpy().astype(np.int64)

    seed_reports: list[dict[str, Any]] = []
    all_cubes: dict[str, np.ndarray] = {}
    all_features: dict[str, np.ndarray] = {}
    fork_ckpts: dict[str, Any] = {}
    final_models: dict[str, Any] = {}
    max_feat_recon_err = 0.0
    max_fork_clone_diff = 0.0

    for seed in seeds:
        mask_rng = set_all_seeds(seed)
        model = BinaryRoutingTransformer().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=INIT_WD)

        # Stage 1: shared training step 0 -> pre_steps
        t0_pre = time.perf_counter()
        pre_series: list[dict[str, Any]] = []
        for step in range(1, pre_steps + 1):
            k_keep = 4 if int(mask_rng.integers(0, 2)) == 0 else 6
            chosen = mask_rng.choice(N_TOTAL_HEADS, size=k_keep, replace=False)
            m_vec = np.zeros(N_TOTAL_HEADS, dtype=np.float32)
            m_vec[chosen] = 1.0
            m_tensor = torch.from_numpy(m_vec).to(device)

            model.train()
            opt.zero_grad()
            loss = (
                0.5 * F.binary_cross_entropy_with_logits(model(x_tr), y_tr)
                + 0.5 * F.binary_cross_entropy_with_logits(model(x_tr, m_tensor), y_tr)
            )
            loss.backward()
            opt.step()

            if step % pre_eval_every == 0 or step == pre_steps:
                model.eval()
                with torch.no_grad():
                    lg_te = model(x_te).detach().cpu().numpy()
                pred_te = (lg_te > 0.0).astype(np.int64)
                te_both = float(np.mean((pred_te[:, 0] == y_te_np[:, 0]) & (pred_te[:, 1] == y_te_np[:, 1])))
                pre_series.append({"step": step, "test_both_acc": te_both})

        # Capture exact fork state
        model_snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        opt_snap = copy.deepcopy(opt.state_dict())
        rng_snap = capture_rng_state(mask_rng)
        fork_ckpts[f"seed_{seed}"] = {
            "seed": seed,
            "fork_step": pre_steps,
            "model_state_dict": model_snap,
            "optimizer_state_dict": opt_snap,
            "rng_state": rng_snap,
        }

        fork_256, cube_1000, ref_pairs, _, _ = eval_full_256_and_features(
            model, x_all, y_bits, test_idx, ref_pair_set=None, capture_features=False
        )
        all_cubes[f"seed_{seed}_step1000"] = cube_1000
        b_x_1000 = decompose_5comp_single(cube_1000[255, :, 1].astype(np.float64), t_x)["b_X"]
        init_25 = eval_25step_diag(model, x_all, x_te, y_te_np, t_x, b_x_ref=b_x_1000)

        max_consec = max_consecutive_ge([e["test_both_acc"] for e in pre_series], 0.95)
        formation_passed = bool(
            max_consec >= 5
            and fork_256["full_head_test64_both_acc"] >= 0.95
            and fork_256["coalitions_all256"]["A_mid"] >= 0.90
            and b_x_1000 > 1e-6
        )

        # Stage 2: 3 branches from identical fork state
        branches: dict[str, Any] = {}
        mask_seqs: dict[str, list[int]] = {}

        for b_name, bb_wd, hd_wd in BRANCH_SPECS:
            b_model = BinaryRoutingTransformer().to(device)
            b_model.load_state_dict(copy.deepcopy(model_snap))
            b_opt = build_transplanted_2group_adamw(b_model, opt_snap, bb_wd, hd_wd, device)
            b_rng = restore_rng_state(rng_snap)

            # Verify exact fork-point logit agreement
            b_model.eval()
            with torch.no_grad():
                z_chk = b_model(x_all).detach().cpu().numpy()
            clone_diff = float(np.max(np.abs(z_chk - cube_1000[255])))
            max_fork_clone_diff = max(max_fork_clone_diff, clone_diff)
            if clone_diff > 1e-5:
                raise RuntimeError(f"Fork clone mismatch on {seed}/{b_name}: {clone_diff}")

            t0_b = time.perf_counter()
            series_25: list[dict[str, Any]] = [{"step": pre_steps, **init_25}]
            seq: list[int] = []

            for offset in range(1, post_steps + 1):
                step = pre_steps + offset
                k_keep = 4 if int(b_rng.integers(0, 2)) == 0 else 6
                chosen = b_rng.choice(N_TOTAL_HEADS, size=k_keep, replace=False)
                seq.append(sum(1 << int(h) for h in chosen))

                m_vec = np.zeros(N_TOTAL_HEADS, dtype=np.float32)
                m_vec[chosen] = 1.0
                m_tensor = torch.from_numpy(m_vec).to(device)

                b_model.train()
                b_opt.zero_grad()
                loss = (
                    0.5 * F.binary_cross_entropy_with_logits(b_model(x_tr), y_tr)
                    + 0.5 * F.binary_cross_entropy_with_logits(b_model(x_tr, m_tensor), y_tr)
                )
                loss.backward()
                b_opt.step()

                if offset % eval_every == 0 or offset == post_steps:
                    series_25.append({"step": step, **eval_25step_diag(b_model, x_all, x_te, y_te_np, t_x, b_x_ref=b_x_1000)})

            end_256, cube_end, _, feat_29, f_err = eval_full_256_and_features(
                b_model, x_all, y_bits, test_idx, ref_pair_set=ref_pairs, capture_features=True
            )
            max_feat_recon_err = max(max_feat_recon_err, f_err)
            if f_err > 1e-5:
                raise RuntimeError(f"Pre-head feature reconstruction guard failed on {seed}/{b_name}: {f_err}")

            all_cubes[f"seed_{seed}_{b_name}"] = cube_end
            if feat_29 is not None:
                all_features[f"seed_{seed}_{b_name}"] = feat_29
            final_models[f"seed_{seed}_{b_name}"] = {k: v.detach().cpu().clone() for k, v in b_model.state_dict().items()}
            mask_seqs[b_name] = seq

            unstable_cnt = sum(1 for e in series_25 if (e["V_X"] < 0.50 or e["test_both_acc"] < 0.95))
            branches[b_name] = {
                "backbone_wd": bb_wd,
                "head_wd": hd_wd,
                "elapsed_sec": time.perf_counter() - t0_b,
                "unstable_count": unstable_cnt,
                "I_instability": float(unstable_cnt / len(series_25)),
                "min_V_X": min(e["V_X"] for e in series_25),
                "min_test_both_acc": min(e["test_both_acc"] for e in series_25),
                "max_E_add": max(e["E_add"] for e in series_25),
                "final_FSNR": float(series_25[-1]["FSNR"]),
                "final_norm_margin_13th": float(series_25[-1]["norm_margin_13th"]),
                "series_25": series_25,
                "final_full256": end_256,
            }

        ref_seq = mask_seqs["A_strong_all"]
        mask_identical = all(mask_seqs[b] == ref_seq for b in mask_seqs)
        if not mask_identical:
            raise RuntimeError(f"Mask sequences diverged on seed {seed}!")

        seed_reports.append({
            "seed": seed,
            "pre_fork_elapsed_sec": time.perf_counter() - t0_pre,
            "pre_fork_100step_series": pre_series,
            "pre_fork_max_consec_ge95": max_consec,
            "formation_passed": formation_passed,
            "mask_seq_identical": mask_identical,
            "fork_step_b_X": b_x_1000,
            "fork_step_full256": fork_256,
            "branches": branches,
        })

    # Guards
    max_k0_v1 = max(
        max(rep["fork_step_full256"]["k0_v1_all256"], *(b["final_full256"]["k0_v1_all256"] for b in rep["branches"].values()))
        for rep in seed_reports
    )
    max_k0_ratio = max(
        max(rep["fork_step_full256"]["k0_cross_token_ratio"], *(b["final_full256"]["k0_cross_token_ratio"] for b in rep["branches"].values()))
        for rep in seed_reports
    )
    guards_pass = bool(
        max_k0_v1 <= 0.75 + 1e-9
        and max_k0_ratio <= 1e-10
        and max_feat_recon_err <= 1e-5
        and max_fork_clone_diff <= 1e-5
    )

    # Strict scoring: R19-P04, R19-P05, R19-P06
    formed = [r for r in seed_reports if r["formation_passed"]]

    # R19-P04
    if not formed:
        p04_status = "NOT_TESTED"
        p04_hits: list[int] = []
    else:
        p04_hits = []
        for rep in formed:
            br_a = rep["branches"]["A_strong_all"]
            br_c = rep["branches"]["C_backbone_relief"]
            if (
                br_a["unstable_count"] >= 1
                and br_c["unstable_count"] == 0
                and br_c["final_full256"]["coalitions_all256"]["A_mid"] >= 0.90
            ):
                p04_hits.append(rep["seed"])
        p04_status = "CONFIRMED" if len(p04_hits) >= 1 else "FALSIFIED"

    # R19-P05: BOTH new seeds formed AND C & D maintain te>=0.95 & V_X>=0.80 across all 41 pts -> FSNR_C/FSNR_D >= 1.10 on BOTH
    p05_ratios: dict[str, float] = {}
    p05_cd_stable: dict[str, bool] = {}
    for rep in seed_reports:
        br_c = rep["branches"]["C_backbone_relief"]
        br_d = rep["branches"]["D_weak_all"]
        stable_cd = (
            rep["formation_passed"]
            and br_c["min_test_both_acc"] >= 0.95 and br_c["min_V_X"] >= 0.80
            and br_d["min_test_both_acc"] >= 0.95 and br_d["min_V_X"] >= 0.80
        )
        p05_cd_stable[str(rep["seed"])] = bool(stable_cd)
        p05_ratios[str(rep["seed"])] = float(br_c["final_FSNR"] / max(br_d["final_FSNR"], 1e-12))

    if len(seed_reports) < 2 or not all(p05_cd_stable.values()):
        p05_status = "NOT_TESTED"
    else:
        p05_status = "CONFIRMED" if all(v >= 1.10 for v in p05_ratios.values()) else "FALSIFIED"

    # R19-P06: >= 1 formed seed where C maintains te>=0.95 & V_X>=0.80 AND P_pres_C >= 0.80 AND P_pres_C >= P_pres_D
    if not formed:
        p06_status = "NOT_TESTED"
        p06_hits: list[int] = []
    else:
        p06_hits = []
        for rep in formed:
            br_c = rep["branches"]["C_backbone_relief"]
            br_d = rep["branches"]["D_weak_all"]
            pc = br_c["final_full256"]["pair_preservation"]["pair_preservation_rate"]
            pd = br_d["final_full256"]["pair_preservation"]["pair_preservation_rate"]
            if br_c["min_test_both_acc"] >= 0.95 and br_c["min_V_X"] >= 0.80 and pc >= 0.80 and pc >= pd:
                p06_hits.append(rep["seed"])
        p06_status = "CONFIRMED" if len(p06_hits) >= 1 else "FALSIFIED"

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "colab_sprint20_d_results.json"
    png_path = out_dir / "representation_readout_transfer_atlas.png"
    npz_path = out_dir / "raw_logits.npz"
    feat_path = out_dir / "pre_head_features.npz"
    fork_path = out_dir / "fork_checkpoints.pt"
    final_path = out_dir / "final_model_states.pt"

    np.savez_compressed(npz_path, **all_cubes)
    np.savez_compressed(feat_path, **all_features)
    torch.save(fork_ckpts, fork_path)
    torch.save(final_models, final_path)

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 19",
        "sprint": "Sprint 20",
        "probe": "Probe D (ASYMMETRY-TRANSFER)",
        "dry_run": args.dry_run,
        "device": str(device),
        "feature_mask_order": FEAT_MASKS,
        "guards": {
            "pass": guards_pass,
            "max_k0_v1_all256": max_k0_v1,
            "max_k0_cross_token_ratio": max_k0_ratio,
            "max_feature_logit_recon_err": max_feat_recon_err,
            "max_fork_clone_diff": max_fork_clone_diff,
        },
        "seeds": seed_reports,
        "predictions": {
            "R19-P04": {
                "category": "exploration",
                "status": p04_status,
                "pass": bool(p04_status == "CONFIRMED"),
                "matching_seeds": p04_hits,
                "formed_seeds": [r["seed"] for r in formed],
            },
            "R19-P05": {
                "category": "exploration",
                "status": p05_status,
                "pass": bool(p05_status == "CONFIRMED"),
                "fsnr_c_over_d": p05_ratios,
                "cd_both_stable": p05_cd_stable,
            },
            "R19-P06": {
                "category": "exploration",
                "status": p06_status,
                "pass": bool(p06_status == "CONFIRMED"),
                "matching_seeds": p06_hits,
            },
        },
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 3-row x N_seeds atlas
    n_cols = len(seed_reports)
    fig, axes = plt.subplots(3, n_cols, figsize=(6.8 * n_cols, 11.2), dpi=160, squeeze=False)
    colors = {
        "A_strong_all": "#d62728",
        "C_backbone_relief": "#2ca02c",
        "D_weak_all": "#1f77b4",
    }

    for col, rep in enumerate(seed_reports):
        seed = rep["seed"]
        # Row 0: V_X & test_both_acc
        ax0 = axes[0, col]
        for b_name, _, _ in BRANCH_SPECS:
            s25 = rep["branches"][b_name]["series_25"]
            steps = [e["step"] for e in s25]
            vx = [e["V_X"] for e in s25]
            ax0.plot(steps, vx, marker="o", markersize=2.5, linewidth=1.7, color=colors[b_name], label=f"{b_name} (I={rep['branches'][b_name]['I_instability']:.3f})")
        ax0.axhline(0.80, color="gray", linestyle="--", linewidth=0.9)
        ax0.axhline(0.50, color="red", linestyle=":", linewidth=0.9)
        ax0.set_title(f"Seed {seed} — Amplitude Retention V_X (formed={rep['formation_passed']})")
        ax0.set_ylabel("V_X = b_X(t) / b_X(fork)")
        ax0.legend(fontsize=7.5, loc="best")
        ax0.grid(alpha=0.3)

        # Row 1: Additive leakage energy E_add (log) & FSNR annotation
        ax1 = axes[1, col]
        for b_name, _, _ in BRANCH_SPECS:
            s25 = rep["branches"][b_name]["series_25"]
            steps = [e["step"] for e in s25]
            e_add = [max(e["E_add"], 1e-4) for e in s25]
            ax1.semilogy(steps, e_add, linewidth=1.7, color=colors[b_name], label=f"{b_name} (FSNR={rep['branches'][b_name]['final_FSNR']:.1f})")
        ax1.set_title(f"Seed {seed} — Additive Leakage E_add & Final FSNR")
        ax1.set_ylabel("E_add (log scale)")
        ax1.legend(fontsize=7.5, loc="best")
        ax1.grid(alpha=0.3)

        # Row 2: Final R_k vs step-1000 R_k
        ax2 = axes[2, col]
        ks = list(range(9))
        ax2.plot(ks, rep["fork_step_full256"]["coalitions_all256"]["R_k"], linestyle="--", color="black", linewidth=1.5, label="step1000")
        for b_name, _, _ in BRANCH_SPECS:
            rk = rep["branches"][b_name]["final_full256"]["coalitions_all256"]["R_k"]
            pr = rep["branches"][b_name]["final_full256"]["pair_preservation"]["pair_preservation_rate"]
            ax2.plot(ks, rk, marker="s", markersize=3.5, linewidth=1.7, color=colors[b_name], label=f"{b_name} (P={pr:.2f})")
        ax2.set_title(f"Seed {seed} — Coalition Reliability R_k & Pair Preservation")
        ax2.set_xlabel("Kept Heads k")
        ax2.set_ylabel("Sufficiency Rate R_k")
        ax2.set_ylim(-0.05, 1.05)
        ax2.legend(fontsize=7.5, loc="lower right")
        ax2.grid(alpha=0.3)

    fig.suptitle("Project SPECTRA Sprint 20 — ASYMMETRY-TRANSFER (New Seeds 5321, 5322)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved JSON: {json_path}")
    print(f"Saved PNG:  {png_path}")
    print(f"Saved NPZ:  {npz_path} & {feat_path}")
    print(f"Saved PT:   {fork_path} & {final_path}")
    print(
        f"Guards PASS={guards_pass} (max_k0_v1={max_k0_v1:.4f}, ratio={max_k0_ratio:.3e}, "
        f"feat_recon={max_feat_recon_err:.3e}, fork_diff={max_fork_clone_diff:.3e})"
    )
    print(f"R19-P04={p04_status} ({p04_hits}), R19-P05={p05_status} ({p05_ratios}), R19-P06={p06_status} ({p06_hits})")
    for rep in seed_reports:
        print(f"  Seed {rep['seed']} (formed={rep['formation_passed']}, max_consec={rep['pre_fork_max_consec_ge95']}, b_X_fork={rep['fork_step_b_X']:.3f})")
        for b_name, _, _ in BRANCH_SPECS:
            br = rep["branches"][b_name]
            pr = br["final_full256"]["pair_preservation"]["pair_preservation_rate"]
            r2 = br["final_full256"]["coalitions_all256"]["R_k"][2]
            amid = br["final_full256"]["coalitions_all256"]["A_mid"]
            print(
                f"    {b_name:18s}: I={br['I_instability']:.4f} min_VX={br['min_V_X']:.4f} "
                f"min_te={br['min_test_both_acc']:.4f} A_mid={amid:.4f} R2={r2:.4f} "
                f"pair_pres={pr:.4f} FSNR={br['final_FSNR']:.1f} g13={br['final_norm_margin_13th']:.3f}"
            )


if __name__ == "__main__":
    main()
