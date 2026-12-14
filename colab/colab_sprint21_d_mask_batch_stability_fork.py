"""Project SPECTRA — Sprint 21 Colab GPU Experiment (`MASK-BATCH-STABILITY-FORK`):
Causal Test of Independent Multi-Mask Gradient Averaging vs Sham Double-Forward
from Archived Sprint 20 Step-1000 Checkpoints (Seeds 5321, 5322).

1) Loads `results/sprint20_colab/probe_d/fork_checkpoints.pt` (fork_step=1000, seeds 5321, 5322)
   with exact model, 2-group AdamW moments (backbone_wd=0.1, head_wd=1.0), and primary RNG state.
2) Runs 3 branches per seed over step 1000 -> 2000 (6,000 total update steps):
     - M1_single:      0.5 * L_full + 0.5 * L_S1
     - M2_independent: 0.5 * L_full + 0.25 * (L_S1 + L_S2)  [S2 from independent RNG(seed+200000)]
     - M2_sham:        0.5 * L_full + 0.25 * (L_S1 + L_S1)  [explicit double forward on S1]
3) Measures:
     - Standard 25-step grid (41 points) for I_instability (dense window excluded from denominator)
     - Dense 1-step window Step 1175..1275 (101 points: te, V_X, E_add, g13, masks, losses, update norms)
     - Non-intrusive 8-mask diagnostic local gradient variance (Backbone vs Head) at fixed checkpoints
     - Step-1000 & Step-2000 full 256-mask geometry (R_k, R_2, A_mid, pair_pres, J_pair, FSNR)
4) Verifies guards (step-1000 agreement, primary mask identity, M1 vs M2_sham first-step diff,
   k=0 ceiling <= 0.75 & cross-token ratio <= 1e-10), scores R20-P04..P06, and saves outputs.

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
BACKBONE_WD = 0.1
HEAD_WD = 1.0
FORK_STEP = 1000
END_STEP = 2000
EVAL_EVERY = 25
DENSE_START = 1175
DENSE_END = 1275
GRAD_VAR_STEPS = [1000, 1175, 1200, 1225, 1250, 1500, 2000]
SUFFICIENT_THRESH = 0.95

BRANCH_NAMES = ["M1_single", "M2_independent", "M2_sham"]

POPCOUNT_8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)
COMB_8 = [math.comb(8, k) for k in range(9)]
PAIR_MASKS = [m for m in range(256) if POPCOUNT_8[m] == 2]
CROSS_TOKEN_INPUT_MASK = np.array(
    [((x & 0xF0) != 0) and ((x & 0x0F) != 0) for x in range(256)],
    dtype=bool,
)


def resolve_paths(dry_run: bool) -> tuple[Path, Path]:
    drive_base = Path("/content/drive/MyDrive/project-spectra")
    if drive_base.exists():
        in_dir = drive_base / "results/sprint20_colab/probe_d"
        out_dir = Path("/tmp/spectra_sprint21_dry_run") if dry_run else (drive_base / "results/sprint21_colab/probe_d")
        return in_dir, out_dir
    in_dir = Path("results/sprint20_colab/probe_d")
    out_dir = Path("results/sprint21_colab/probe_d_dry_run") if dry_run else Path("results/sprint21_colab/probe_d")
    return in_dir, out_dir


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


def decompose_single(z1_256: np.ndarray, t_x: np.ndarray) -> dict[str, float]:
    zg = z1_256.reshape(16, 16)
    c = float(zg.mean())
    g = zg.mean(axis=1) - c
    h = zg.mean(axis=0) - c
    add = (c + g[:, None] + h[None, :]).reshape(256)
    m = z1_256 - add
    b_x = float(np.dot(m, t_x) / float(np.dot(t_x, t_x)))
    r = m - b_x * t_x
    e_add = float(np.sum(add ** 2))
    e_mix = float(np.sum(r ** 2))
    res_var = (e_add + e_mix) / 256.0
    fsnr = float((b_x ** 2) / res_var) if res_var > 1e-18 else 1e18
    margins = np.sort(z1_256 * t_x)
    g13 = float(margins[12] / b_x) if b_x > 1e-10 else 0.0
    return {
        "b_X": b_x,
        "E_add": e_add,
        "E_mix_res": e_mix,
        "FSNR": fsnr,
        "g13": g13,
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
        y_bits[idx, 0] = float(a_bits[0])
        y_bits[idx, 1] = float(a_bits[1] ^ b_bits[0])
        t_x[idx] = -(1.0 if a_bits[1] == 0 else -1.0) * (1.0 if b_bits[0] == 0 else -1.0)
        strata.setdefault((a_bits[0], a_bits[1], b_bits[0]), []).append(idx)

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

    def forward(self, x_bits: torch.Tensor, full_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.bit_proj(x_bits) + self.pos_emb
        for li, blk in enumerate(self.blocks):
            hm = None if full_mask is None else full_mask[li * N_HEADS : (li + 1) * N_HEADS]
            h = blk(h, hm)
        return self.head(self.ln_f(h).mean(dim=1))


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


def build_fixed_diag_masks(device: torch.device) -> tuple[list[int], list[torch.Tensor]]:
    """8 fixed diagnostic masks (4 with k=4, 4 with k=6) independent of training RNG."""
    rng = np.random.default_rng(999901)
    ids: list[int] = []
    tensors: list[torch.Tensor] = []
    for k_keep in [4, 4, 4, 4, 6, 6, 6, 6]:
        while True:
            chosen = rng.choice(N_TOTAL_HEADS, size=k_keep, replace=False)
            mid = sum(1 << int(h) for h in chosen)
            if mid not in ids:
                ids.append(mid)
                vec = np.zeros(N_TOTAL_HEADS, dtype=np.float32)
                vec[chosen] = 1.0
                tensors.append(torch.from_numpy(vec).to(device))
                break
    return ids, tensors


def eval_local_grad_variance(
    model: BinaryRoutingTransformer,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    diag_masks: list[torch.Tensor],
) -> dict[str, float]:
    """Non-intrusive local mask-gradient variance across 8 diagnostic masks (Backbone vs Head)."""
    model.eval()
    named = list(model.named_parameters())
    params = [p for _, p in named]
    is_head = [n.startswith("head.") for n, _ in named]

    bb_vecs: list[torch.Tensor] = []
    hd_vecs: list[torch.Tensor] = []
    for mt in diag_masks:
        loss_m = F.binary_cross_entropy_with_logits(model(x_tr, mt), y_tr)
        grads = torch.autograd.grad(loss_m, params, retain_graph=False, create_graph=False)
        bb_vecs.append(torch.cat([g.detach().reshape(-1) for g, ih in zip(grads, is_head) if not ih]))
        hd_vecs.append(torch.cat([g.detach().reshape(-1) for g, ih in zip(grads, is_head) if ih]))

    bb_mat = torch.stack(bb_vecs, dim=0)  # (8, P_bb)
    hd_mat = torch.stack(hd_vecs, dim=0)  # (8, P_hd)
    bb_var = float(torch.mean(torch.sum((bb_mat - bb_mat.mean(dim=0, keepdim=True)) ** 2, dim=1)).item())
    hd_var = float(torch.mean(torch.sum((hd_mat - hd_mat.mean(dim=0, keepdim=True)) ** 2, dim=1)).item())
    bb_mean_sq = float(torch.mean(torch.sum(bb_mat ** 2, dim=1)).item())
    hd_mean_sq = float(torch.mean(torch.sum(hd_mat ** 2, dim=1)).item())
    return {
        "backbone_grad_var": bb_var,
        "head_grad_var": hd_var,
        "backbone_grad_mean_sq": bb_mean_sq,
        "head_grad_mean_sq": hd_mean_sq,
    }


@torch.no_grad()
def eval_point_diag(
    model: BinaryRoutingTransformer,
    x_all: torch.Tensor,
    x_te: torch.Tensor,
    y_te_np: np.ndarray,
    t_x: np.ndarray,
    b_x_ref: float,
) -> dict[str, float]:
    model.eval()
    z1_full = model(x_all)[:, 1].detach().cpu().numpy().astype(np.float64)
    lg_te = model(x_te).detach().cpu().numpy()
    pred_te = (lg_te > 0.0).astype(np.int64)
    te_both = float(np.mean((pred_te[:, 0] == y_te_np[:, 0]) & (pred_te[:, 1] == y_te_np[:, 1])))
    dc = decompose_single(z1_full, t_x)
    v_x = float(dc["b_X"] / b_x_ref) if abs(b_x_ref) > 1e-12 else 1.0
    return {"test_both_acc": te_both, "V_X": v_x, **dc}


@torch.no_grad()
def eval_full_256(
    model: BinaryRoutingTransformer,
    x_all: torch.Tensor,
    y_bits: torch.Tensor,
    test_idx: torch.Tensor,
    ref_pair_set: set[int] | None = None,
) -> tuple[dict[str, Any], np.ndarray, set[int]]:
    model.eval()
    device = x_all.device
    masks = torch.tensor(
        [[(m >> h) & 1 for h in range(N_TOTAL_HEADS)] for m in range(N_MASKS)],
        dtype=torch.float32,
        device=device,
    )
    cube = np.zeros((256, 256, 2), dtype=np.float32)
    for m_idx in range(256):
        cube[m_idx] = model(x_all, masks[m_idx]).detach().cpu().numpy()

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
        union_cnt = len(ref_pair_set | cur_pairs)
        pair_stats = {
            "ref_pairs_count": len(ref_pair_set),
            "preserved_pairs": preserved,
            "lost_pairs": len(ref_pair_set - cur_pairs),
            "gained_pairs": len(cur_pairs - ref_pair_set),
            "pair_preservation_rate": float(preserved / len(ref_pair_set)) if ref_pair_set else 1.0,
            "J_pair": float(preserved / union_cnt) if union_cnt > 0 else 1.0,
            "delta_R2": float(coal["R_k"][2] - len(ref_pair_set) / 28.0),
        }

    return {
        "full_head_test64_both_acc": both_te,
        "k0_v1_all256": float(v1_all[0]),
        "k0_cross_token_ratio": cross_ratio_m0,
        "coalitions_all256": coal,
        "pair_preservation": pair_stats,
    }, cube, cur_pairs


def sample_mask(rng: np.random.Generator, device: torch.device) -> tuple[int, torch.Tensor]:
    k_keep = 4 if int(rng.integers(0, 2)) == 0 else 6
    chosen = rng.choice(N_TOTAL_HEADS, size=k_keep, replace=False)
    mid = sum(1 << int(h) for h in chosen)
    vec = np.zeros(N_TOTAL_HEADS, dtype=np.float32)
    vec[chosen] = 1.0
    return mid, torch.from_numpy(vec).to(device)


def main() -> None:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 21 Probe D (MASK-BATCH-STABILITY-FORK)")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test")
    args = parser.parse_args()

    in_dir, out_dir = resolve_paths(args.dry_run)
    ckpt_in = torch.load(in_dir / "fork_checkpoints.pt", map_location="cpu", weights_only=False)
    npz_in = np.load(in_dir / "raw_logits.npz")

    n_steps = 10 if args.dry_run else (END_STEP - FORK_STEP)
    eval_every = 5 if args.dry_run else EVAL_EVERY
    dense_start = (FORK_STEP + 2) if args.dry_run else DENSE_START
    dense_end = (FORK_STEP + 6) if args.dry_run else DENSE_END
    gv_steps = {FORK_STEP, FORK_STEP + n_steps} if args.dry_run else set(GRAD_VAR_STEPS)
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
    diag_mask_ids, diag_mask_tensors = build_fixed_diag_masks(device)

    seed_reports: list[dict[str, Any]] = []
    all_cubes: dict[str, np.ndarray] = {}
    final_models: dict[str, Any] = {}

    for seed in seeds:
        ck = ckpt_in[f"seed_{seed}"]
        model_snap = ck["model_state_dict"]
        opt_snap = ck["optimizer_state_dict"]
        rng_snap = ck["rng_state"]

        model = BinaryRoutingTransformer().to(device)
        model.load_state_dict(copy.deepcopy(model_snap))

        fork_256, cube_1000, ref_pairs = eval_full_256(model, x_all, y_bits, test_idx, ref_pair_set=None)
        step1000_diff = float(np.max(np.abs(cube_1000 - npz_in[f"seed_{seed}_step1000"])))
        if step1000_diff > 1e-3:
            raise RuntimeError(f"Step-1000 mismatch on seed {seed}: {step1000_diff}")

        b_x_1000 = decompose_single(cube_1000[255, :, 1].astype(np.float64), t_x)["b_X"]
        init_pt = eval_point_diag(model, x_all, x_te, y_te_np, t_x, b_x_ref=b_x_1000)
        init_gv = eval_local_grad_variance(model, x_tr, y_tr, diag_mask_tensors)

        branches: dict[str, Any] = {}
        primary_seqs: dict[str, list[int]] = {}
        step1_params: dict[str, dict[str, torch.Tensor]] = {}

        for b_name in BRANCH_NAMES:
            model.load_state_dict(copy.deepcopy(model_snap))
            opt = build_transplanted_2group_adamw(model, opt_snap, BACKBONE_WD, HEAD_WD, device)
            prim_rng = restore_rng_state(rng_snap)
            sec_rng = np.random.default_rng(seed + 200000)

            t0 = time.perf_counter()
            series_25: list[dict[str, Any]] = [{"step": FORK_STEP, **init_pt}]
            dense_series: list[dict[str, Any]] = []
            gv_series: list[dict[str, Any]] = [{"step": FORK_STEP, **init_gv}]
            seq1: list[int] = []

            for offset in range(1, n_steps + 1):
                step = FORK_STEP + offset
                m1_id, m1_t = sample_mask(prim_rng, device)
                seq1.append(m1_id)

                if b_name == "M2_independent":
                    m2_id, m2_t = sample_mask(sec_rng, device)
                elif b_name == "M2_sham":
                    m2_id, m2_t = m1_id, m1_t
                else:
                    m2_id, m2_t = -1, None

                in_dense = (dense_start <= step <= dense_end)
                if in_dense:
                    pre_bb = torch.cat([p.detach().reshape(-1) for n, p in model.named_parameters() if not n.startswith("head.")])
                    pre_hd = torch.cat([p.detach().reshape(-1) for n, p in model.named_parameters() if n.startswith("head.")])

                model.train()
                opt.zero_grad()
                l_full = F.binary_cross_entropy_with_logits(model(x_tr), y_tr)
                if b_name == "M1_single":
                    l_m1 = F.binary_cross_entropy_with_logits(model(x_tr, m1_t), y_tr)
                    l_masked = l_m1
                    loss = 0.5 * l_full + 0.5 * l_m1
                elif b_name == "M2_independent":
                    l_m1 = F.binary_cross_entropy_with_logits(model(x_tr, m1_t), y_tr)
                    l_m2 = F.binary_cross_entropy_with_logits(model(x_tr, m2_t), y_tr)
                    l_masked = 0.5 * (l_m1 + l_m2)
                    loss = 0.5 * l_full + 0.25 * l_m1 + 0.25 * l_m2
                else:  # M2_sham: explicit double forward on m1_t
                    l_m1a = F.binary_cross_entropy_with_logits(model(x_tr, m1_t), y_tr)
                    l_m1b = F.binary_cross_entropy_with_logits(model(x_tr, m1_t), y_tr)
                    l_masked = 0.5 * (l_m1a + l_m1b)
                    loss = 0.5 * l_full + 0.25 * l_m1a + 0.25 * l_m1b

                loss.backward()
                opt.step()

                if offset == 1:
                    step1_params[b_name] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

                pt_cache: dict[str, float] | None = None
                if in_dense:
                    post_bb = torch.cat([p.detach().reshape(-1) for n, p in model.named_parameters() if not n.startswith("head.")])
                    post_hd = torch.cat([p.detach().reshape(-1) for n, p in model.named_parameters() if n.startswith("head.")])
                    pt_cache = eval_point_diag(model, x_all, x_te, y_te_np, t_x, b_x_ref=b_x_1000)
                    dense_series.append({
                        "step": step,
                        **pt_cache,
                        "mask_s1": m1_id,
                        "mask_s2": m2_id,
                        "pre_loss_full": float(l_full.item()),
                        "pre_loss_masked": float(l_masked.item()),
                        "backbone_update_norm": float(torch.linalg.norm(post_bb - pre_bb).item()),
                        "head_update_norm": float(torch.linalg.norm(post_hd - pre_hd).item()),
                    })

                if offset % eval_every == 0 or offset == n_steps:
                    if pt_cache is None:
                        pt_cache = eval_point_diag(model, x_all, x_te, y_te_np, t_x, b_x_ref=b_x_1000)
                    series_25.append({"step": step, **pt_cache})

                if step in gv_steps:
                    gv_series.append({"step": step, **eval_local_grad_variance(model, x_tr, y_tr, diag_mask_tensors)})

            end_256, cube_end, _ = eval_full_256(model, x_all, y_bits, test_idx, ref_pair_set=ref_pairs)
            all_cubes[f"seed_{seed}_{b_name}"] = cube_end
            final_models[f"seed_{seed}_{b_name}"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            primary_seqs[b_name] = seq1

            unstable_25 = sum(1 for e in series_25 if (e["V_X"] < 0.50 or e["test_both_acc"] < 0.95))
            dense_lt95 = sum(1 for e in dense_series if e["test_both_acc"] < 0.95)
            branches[b_name] = {
                "elapsed_sec": time.perf_counter() - t0,
                "unstable_count_25step": unstable_25,
                "I_instability": float(unstable_25 / len(series_25)),
                "min_V_X_25step": min(e["V_X"] for e in series_25),
                "min_te_25step": min(e["test_both_acc"] for e in series_25),
                "dense_lt95_count": dense_lt95,
                "dense_min_te": min(e["test_both_acc"] for e in dense_series) if dense_series else 1.0,
                "dense_min_V_X": min(e["V_X"] for e in dense_series) if dense_series else 1.0,
                "final_FSNR": float(series_25[-1]["FSNR"]),
                "series_25": series_25,
                "dense_series": dense_series,
                "grad_var_series": gv_series,
                "final_full256": end_256,
            }

        mask_s1_identical = all(primary_seqs[b] == primary_seqs["M1_single"] for b in BRANCH_NAMES)
        if not mask_s1_identical:
            raise RuntimeError(f"Primary mask sequence diverged on seed {seed}!")

        m1_sham_step1_diff = max(
            float(torch.max(torch.abs(step1_params["M1_single"][k] - step1_params["M2_sham"][k])).item())
            for k in step1_params["M1_single"]
        )

        seed_reports.append({
            "seed": seed,
            "step1000_logit_max_abs_diff": step1000_diff,
            "mask_s1_identical": mask_s1_identical,
            "m1_vs_m2_sham_step1_max_abs_diff": m1_sham_step1_diff,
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
    guards_pass = bool(max_k0_v1 <= 0.75 + 1e-9 and max_k0_ratio <= 1e-10)

    # Strict scoring: R20-P04, R20-P05, R20-P06 (targeted on seed 5321)
    rep_5321 = next((r for r in seed_reports if r["seed"] == 5321), None)
    if rep_5321 is None:
        p04_status = p05_status = p06_status = "NOT_TESTED"
    else:
        b_m1 = rep_5321["branches"]["M1_single"]
        b_m2 = rep_5321["branches"]["M2_independent"]
        b_sh = rep_5321["branches"]["M2_sham"]

        p04_ok = bool(b_m1["dense_lt95_count"] >= 1 and b_sh["dense_lt95_count"] >= 1)
        p04_status = "CONFIRMED" if p04_ok else "FALSIFIED"

        if not p04_ok:
            p05_status = "NOT_TESTED"
        else:
            p05_ok = bool(b_m2["dense_lt95_count"] == 0 and b_m2["I_instability"] == 0.0)
            p05_status = "CONFIRMED" if p05_ok else "FALSIFIED"

        m2_coal = b_m2["final_full256"]["coalitions_all256"]
        m2_pp = b_m2["final_full256"]["pair_preservation"]
        p06_ok = bool(
            m2_pp["pair_preservation_rate"] >= 0.95
            and m2_coal["R_k"][2] >= 0.90
            and m2_coal["A_mid"] >= 0.95
        )
        p06_status = "CONFIRMED" if p06_ok else "FALSIFIED"

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "colab_sprint21_d_results.json"
    png_path = out_dir / "mask_gradient_averaging_stability_atlas.png"
    npz_path = out_dir / "raw_logits.npz"
    pt_path = out_dir / "final_model_states.pt"

    np.savez_compressed(npz_path, **all_cubes)
    torch.save(final_models, pt_path)

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 20",
        "sprint": "Sprint 21",
        "probe": "Probe D (MASK-BATCH-STABILITY-FORK)",
        "dry_run": args.dry_run,
        "device": str(device),
        "config": {
            "lr": LR,
            "backbone_wd": BACKBONE_WD,
            "head_wd": HEAD_WD,
            "dense_window": [dense_start, dense_end],
            "diag_mask_ids": diag_mask_ids,
        },
        "guards": {
            "pass": guards_pass,
            "max_k0_v1_all256": max_k0_v1,
            "max_k0_cross_token_ratio": max_k0_ratio,
        },
        "seeds": seed_reports,
        "predictions": {
            "R20-P04": {"category": "exploration", "status": p04_status, "pass": bool(p04_status == "CONFIRMED")},
            "R20-P05": {"category": "exploration", "status": p05_status, "pass": bool(p05_status == "CONFIRMED")},
            "R20-P06": {"category": "exploration", "status": p06_status, "pass": bool(p06_status == "CONFIRMED")},
        },
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 3-row x N_seeds atlas
    n_cols = len(seed_reports)
    fig, axes = plt.subplots(3, n_cols, figsize=(7.0 * n_cols, 11.4), dpi=160, squeeze=False)
    colors = {"M1_single": "#d62728", "M2_independent": "#2ca02c", "M2_sham": "#ff7f0e"}

    for col, rep in enumerate(seed_reports):
        seed = rep["seed"]
        # Row 0: 25-step V_X & test_both_acc
        ax0 = axes[0, col]
        for b_name in BRANCH_NAMES:
            s25 = rep["branches"][b_name]["series_25"]
            steps = [e["step"] for e in s25]
            ax0.plot(steps, [e["V_X"] for e in s25], linewidth=1.6, color=colors[b_name], label=f"{b_name} V_X (I={rep['branches'][b_name]['I_instability']:.3f})")
            ax0.plot(steps, [e["test_both_acc"] for e in s25], linewidth=1.1, linestyle="--", color=colors[b_name], alpha=0.75)
        ax0.axvspan(dense_start, dense_end, color="#fff3cd", alpha=0.45)
        ax0.axhline(0.95, color="gray", linestyle=":", linewidth=0.9)
        ax0.set_title(f"Seed {seed} — 25-Step V_X (solid) & Test Acc (dashed)")
        ax0.set_ylabel("V_X / Test Acc")
        ax0.legend(fontsize=7.3, loc="best")
        ax0.grid(alpha=0.3)

        # Row 1: Dense window E_add (log) & backbone update norm
        ax1 = axes[1, col]
        for b_name in BRANCH_NAMES:
            ds = rep["branches"][b_name]["dense_series"]
            if ds:
                ax1.semilogy([e["step"] for e in ds], [max(e["E_add"], 1e-4) for e in ds], linewidth=1.5, color=colors[b_name], label=f"{b_name} (lt95={rep['branches'][b_name]['dense_lt95_count']})")
        ax1.set_title(f"Seed {seed} — Dense Window ({dense_start}..{dense_end}) E_add")
        ax1.set_ylabel("E_add (log scale)")
        ax1.legend(fontsize=7.3, loc="best")
        ax1.grid(alpha=0.3)

        # Row 2: Final R_k vs step-1000 R_k
        ax2 = axes[2, col]
        ks = list(range(9))
        ax2.plot(ks, rep["fork_step_full256"]["coalitions_all256"]["R_k"], linestyle="--", color="black", linewidth=1.5, label="step1000")
        for b_name in BRANCH_NAMES:
            br = rep["branches"][b_name]
            rk = br["final_full256"]["coalitions_all256"]["R_k"]
            pp = br["final_full256"]["pair_preservation"]
            ax2.plot(ks, rk, marker="s", markersize=3.5, linewidth=1.6, color=colors[b_name],
                     label=f"{b_name} (P={pp['pair_preservation_rate']:.2f}, J={pp['J_pair']:.2f})")
        ax2.set_title(f"Seed {seed} — Final R_k, Pair Preservation & J_pair")
        ax2.set_xlabel("Kept Heads k")
        ax2.set_ylabel("Sufficiency Rate R_k")
        ax2.set_ylim(-0.05, 1.05)
        ax2.legend(fontsize=7.2, loc="lower right")
        ax2.grid(alpha=0.3)

    fig.suptitle("Project SPECTRA Sprint 21 — MASK-BATCH-STABILITY-FORK (M1 vs M2_independent vs M2_sham)", fontsize=12.2, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved JSON: {json_path}")
    print(f"Saved PNG:  {png_path}")
    print(f"Saved NPZ:  {npz_path} & PT: {pt_path}")
    print(f"Guards PASS={guards_pass} (max_k0_v1={max_k0_v1:.4f}, ratio={max_k0_ratio:.3e})")
    print(f"R20-P04={p04_status}, R20-P05={p05_status}, R20-P06={p06_status}")
    for rep in seed_reports:
        print(f"  Seed {rep['seed']} (diff={rep['step1000_logit_max_abs_diff']:.2e}, m1_sham_step1_diff={rep['m1_vs_m2_sham_step1_max_abs_diff']:.2e})")
        for b_name in BRANCH_NAMES:
            br = rep["branches"][b_name]
            pp = br["final_full256"]["pair_preservation"]
            coal = br["final_full256"]["coalitions_all256"]
            print(
                f"    {b_name:15s}: I={br['I_instability']:.4f} dense_lt95={br['dense_lt95_count']:3d} "
                f"dense_min_te={br['dense_min_te']:.4f} R2={coal['R_k'][2]:.4f} A_mid={coal['A_mid']:.4f} "
                f"pair_pres={pp['pair_preservation_rate']:.4f} J_pair={pp['J_pair']:.4f} FSNR={br['final_FSNR']:.1f}"
            )


if __name__ == "__main__":
    main()
