"""Project SPECTRA — Sprint 22 Colab GPU Experiment (`LAYER-EXCLUSIVE-MASK-FORK`):
Causal Intervention on Layer-Exclusive k=4 Masks (mask=15, 240) vs Matched Non-Exclusive k=4 Replacement
from Archived Sprint 20 Step-1000 Checkpoints (Seeds 5321, 5322).

1) Loads `results/sprint20_colab/probe_d/fork_checkpoints.pt` (fork_step=1000, seeds 5321, 5322)
   with exact model, 2-group AdamW moments (backbone_wd=0.1, head_wd=1.0), and primary RNG state.
2) Runs 3 branches per seed over step 1000 -> 2000 (M1 single-mask, 6,000 total update steps):
     - A_original:          exact original mask sequence
     - B_exclusive_replace: replaces ONLY mask_id in {15, 240} with balanced 2+2 masks (seed+300000)
     - C_matched_replace:   replaces matched count of non-exclusive k=4 masks with balanced 2+2 masks (seed+300001)
3) Measures:
     - Standard 25-step grid (41 points) for I_instability (strictly separated from dense windows)
     - Two 1-step dense windows: Step 1175..1275 & Step 1950..2000
     - All-1000-step mask-type loss & backbone update norm statistics
     - Non-intrusive local counterfactual 1-step test at Step 1224 (5321 A_original: mask=15 vs balanced 2+2)
     - Intermediate 28-pair atlas at [1000, 1250, 1500, 1750, 1975, 2000]
     - Final Step-2000 full 256-mask geometry + direct evaluation on excluded masks 15 & 240
4) Scores R21-P04..P06 and saves JSON, PNG, `raw_logits.npz`, and `final_model_states.pt`.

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
DENSE_W1 = (1175, 1275)
DENSE_W2 = (1950, 2000)
PAIR_ATLAS_STEPS = [1000, 1250, 1500, 1750, 1975, 2000]
EXCLUSIVE_MASKS = {15, 240}
SUFFICIENT_THRESH = 0.95

BRANCH_NAMES = ["A_original", "B_exclusive_replace", "C_matched_replace"]

POPCOUNT_8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)
COMB_8 = [math.comb(8, k) for k in range(9)]
PAIR_MASKS = [m for m in range(256) if POPCOUNT_8[m] == 2]
BALANCED_22_MASKS = [m for m in range(256) if bin(m & 0x0F).count("1") == 2 and bin(m & 0xF0).count("1") == 2]
CROSS_TOKEN_INPUT_MASK = np.array(
    [((x & 0xF0) != 0) and ((x & 0x0F) != 0) for x in range(256)],
    dtype=bool,
)


def resolve_paths(dry_run: bool) -> tuple[Path, Path]:
    drive_base = Path("/content/drive/MyDrive/project-spectra")
    if drive_base.exists():
        in_dir = drive_base / "results/sprint20_colab/probe_d"
        out_dir = Path("/tmp/spectra_sprint22_dry_run") if dry_run else (drive_base / "results/sprint22_colab/probe_d")
        return in_dir, out_dir
    in_dir = Path("results/sprint20_colab/probe_d")
    out_dir = Path("results/sprint22_colab/probe_d_dry_run") if dry_run else Path("results/sprint22_colab/probe_d")
    return in_dir, out_dir


def classify_mask(mask_id: int) -> tuple[str, int, int]:
    l0 = bin(mask_id & 0x0F).count("1")
    l1 = bin(mask_id & 0xF0).count("1")
    k = l0 + l1
    if k == 6:
        return "k=6", l0, l1
    if l0 == 4 and l1 == 0:
        return "L0_only", l0, l1
    if l0 == 0 and l1 == 4:
        return "L1_only", l0, l1
    if l0 == 2 and l1 == 2:
        return "2+2", l0, l1
    return "3+1", l0, l1


def mask_id_to_tensor(mask_id: int, device: torch.device) -> torch.Tensor:
    vec = np.array([(mask_id >> h) & 1 for h in range(N_TOTAL_HEADS)], dtype=np.float32)
    return torch.from_numpy(vec).to(device)


def restore_torch_rng(state: dict[str, Any]) -> None:
    random.setstate(state["py"])
    np.random.set_state(state["np"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def pregenerate_mask_sequences(
    rng_state: dict[str, Any],
    seed: int,
    n_steps: int,
) -> tuple[dict[str, list[int]], dict[str, Any]]:
    mask_rng = np.random.default_rng()
    mask_rng.bit_generator.state = copy.deepcopy(rng_state["mask_bitgen"])
    orig_seq: list[int] = []
    for _ in range(n_steps):
        k_keep = 4 if int(mask_rng.integers(0, 2)) == 0 else 6
        chosen = mask_rng.choice(N_TOTAL_HEADS, size=k_keep, replace=False)
        orig_seq.append(sum(1 << int(h) for h in chosen))

    excl_pos = [i for i, m in enumerate(orig_seq) if m in EXCLUSIVE_MASKS]
    non_excl_k4_pos = [i for i, m in enumerate(orig_seq) if POPCOUNT_8[m] == 4 and m not in EXCLUSIVE_MASKS]

    rng_b = np.random.default_rng(seed + 300000)
    b_seq = list(orig_seq)
    b_log: list[dict[str, int]] = []
    for pos in excl_pos:
        new_m = int(BALANCED_22_MASKS[int(rng_b.integers(0, len(BALANCED_22_MASKS)))])
        b_log.append({"step": FORK_STEP + 1 + pos, "before": orig_seq[pos], "after": new_m})
        b_seq[pos] = new_m

    rng_c = np.random.default_rng(seed + 300001)
    c_seq = list(orig_seq)
    c_log: list[dict[str, int]] = []
    n_c = min(len(excl_pos), len(non_excl_k4_pos))
    if n_c > 0:
        chosen_pos = sorted(rng_c.choice(non_excl_k4_pos, size=n_c, replace=False).tolist())
        for pos in chosen_pos:
            new_m = int(BALANCED_22_MASKS[int(rng_c.integers(0, len(BALANCED_22_MASKS)))])
            c_log.append({"step": FORK_STEP + 1 + pos, "before": orig_seq[pos], "after": new_m})
            c_seq[pos] = new_m

    # Verify guards: B has 0 exclusive masks, identical k-sequence across A/B/C
    if any(m in EXCLUSIVE_MASKS for m in b_seq):
        raise RuntimeError("B_exclusive_replace still contains exclusive masks!")
    k_orig = [int(POPCOUNT_8[m]) for m in orig_seq]
    if [int(POPCOUNT_8[m]) for m in b_seq] != k_orig or [int(POPCOUNT_8[m]) for m in c_seq] != k_orig:
        raise RuntimeError("k-sequence mismatch across A/B/C!")

    seqs = {"A_original": orig_seq, "B_exclusive_replace": b_seq, "C_matched_replace": c_seq}
    meta = {
        "exclusive_count_in_A": len(excl_pos),
        "B_replacement_count": len(b_log),
        "C_replacement_count": len(c_log),
        "B_replacements": b_log,
        "C_replacements": c_log,
    }
    return seqs, meta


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
    return {"b_X": b_x, "E_add": e_add, "E_mix_res": e_mix, "FSNR": fsnr, "g13": g13}


def decompose_coalitions(v_by_mask: np.ndarray, thresh: float = SUFFICIENT_THRESH) -> dict[str, Any]:
    suff = v_by_mask >= thresh
    min_masks: list[int] = []
    for s in range(256):
        if not suff[s]:
            continue
        is_min = True
        if s > 0:
            t = (s - 1) & s
            while True:
                if suff[t]:
                    is_min = False
                    break
                if t == 0:
                    break
                t = (t - 1) & s
        if is_min:
            min_masks.append(s)
    r_k = [float(np.sum(suff[POPCOUNT_8 == k]) / COMB_8[k]) for k in range(9)]
    a_mid = float((r_k[4] + r_k[5] + r_k[6]) / 3.0)
    if not min_masks:
        return {"coalition_family_empty": True, "k_min": None, "N_min": 0, "n_core": None, "D_hole": None, "A_mid": a_mid, "R_k": r_k, "suff_bool": suff}
    up_m = np.zeros(256, dtype=bool)
    for s in range(256):
        for m in min_masks:
            if (s & m) == m:
                up_m[s] = True
                break
    d_hole = float(np.sum(up_m & (~suff)) / np.sum(up_m))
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
        a, b = idx // 16, idx % 16
        a_bits = [(a >> k) & 1 for k in range(4)]
        b_bits = [(b >> k) & 1 for k in range(4)]
        feats[idx, 0, :] = a_bits
        feats[idx, 1, :] = b_bits
        y_bits[idx, 0] = float(a_bits[0])
        y_bits[idx, 1] = float(a_bits[1] ^ b_bits[0])
        t_x[idx] = -(1.0 if a_bits[1] == 0 else -1.0) * (1.0 if b_bits[0] == 0 else -1.0)
        strata.setdefault((a_bits[0], a_bits[1], b_bits[0]), []).append(idx)

    rng = np.random.default_rng(202608)
    train_idx, test_idx = [], []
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
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        att = F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(self.d_head), dim=-1)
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
    old_pg = old_opt_snap["param_groups"][0]
    old_states = old_opt_snap["state"]
    state_by_name = {n: old_states[idx] for idx, (n, _) in enumerate(named)}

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
        opt.state[p] = {
            k: (v.detach().clone().to(device if k != "step" else v.device) if isinstance(v, torch.Tensor) else copy.deepcopy(v))
            for k, v in st_old.items()
        }
    return opt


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
def eval_28pair_atlas(
    model: BinaryRoutingTransformer,
    x_all: torch.Tensor,
    y_bits: torch.Tensor,
    t_x: np.ndarray,
    ref_pair_set: set[int],
) -> dict[str, Any]:
    model.eval()
    device = x_all.device
    y1 = y_bits[:, 1].detach().cpu().numpy().astype(np.int64)
    z1_full = model(x_all)[:, 1].detach().cpu().numpy().astype(np.float64)
    full_dc = decompose_single(z1_full, t_x)

    cur_pairs: set[int] = set()
    l0_ok = l1_ok = x_ok = 0
    pair_fsnrs: list[float] = []
    for m in PAIR_MASKS:
        mt = mask_id_to_tensor(m, device)
        z1_m = model(x_all, mt)[:, 1].detach().cpu().numpy().astype(np.float64)
        v1 = float(np.mean(((z1_m > 0.0).astype(np.int64)) == y1))
        dc_m = decompose_single(z1_m, t_x)
        if dc_m["b_X"] > 0.0:
            pair_fsnrs.append(dc_m["FSNR"])
        if v1 >= SUFFICIENT_THRESH:
            cur_pairs.add(m)
            if (m & 0xF0) == 0:
                l0_ok += 1
            elif (m & 0x0F) == 0:
                l1_ok += 1
            else:
                x_ok += 1

    pres = len(ref_pair_set & cur_pairs)
    union = len(ref_pair_set | cur_pairs)
    return {
        "R_2": float(len(cur_pairs) / 28.0),
        "R_2_L0": float(l0_ok / 6.0),
        "R_2_L1": float(l1_ok / 6.0),
        "R_2_cross": float(x_ok / 16.0),
        "pair_pres": float(pres / len(ref_pair_set)) if ref_pair_set else 1.0,
        "J_pair": float(pres / union) if union > 0 else 1.0,
        "FSNR_full": full_dc["FSNR"],
        "median_FSNR_pairs": float(np.median(pair_fsnrs)) if pair_fsnrs else 0.0,
    }


def run_local_counterfactual_1step(
    model: BinaryRoutingTransformer,
    opt: torch.optim.AdamW,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_all: torch.Tensor,
    x_te: torch.Tensor,
    y_te_np: np.ndarray,
    t_x: np.ndarray,
    b_x_ref: float,
    orig_mask_id: int,
    alt_mask_id: int,
    device: torch.device,
) -> dict[str, Any]:
    """Strictly non-intrusive 1-step counterfactual comparison on cloned model & optimizer."""
    pre_pt = eval_point_diag(model, x_all, x_te, y_te_np, t_x, b_x_ref)
    out: dict[str, Any] = {"orig_mask_id": orig_mask_id, "alt_mask_id": alt_mask_id, "pre": pre_pt}

    for tag, mid in [("original_step", orig_mask_id), ("balanced22_step", alt_mask_id)]:
        m_clone = copy.deepcopy(model)
        opt_clone = torch.optim.AdamW(
            [
                {"params": [p for n, p in m_clone.named_parameters() if not n.startswith("head.")], "weight_decay": BACKBONE_WD},
                {"params": [p for n, p in m_clone.named_parameters() if n.startswith("head.")], "weight_decay": HEAD_WD},
            ],
            lr=LR,
            betas=opt.param_groups[0]["betas"],
            eps=opt.param_groups[0]["eps"],
        )
        # Copy optimizer state by parameter index
        old_params = list(model.parameters())
        new_params = list(m_clone.parameters())
        for po, pn in zip(old_params, new_params):
            if po in opt.state:
                opt_clone.state[pn] = {
                    k: (v.detach().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
                    for k, v in opt.state[po].items()
                }
        pre_bb = torch.cat([p.detach().reshape(-1) for n, p in m_clone.named_parameters() if not n.startswith("head.")])
        m_clone.train()
        opt_clone.zero_grad()
        l_f = F.binary_cross_entropy_with_logits(m_clone(x_tr), y_tr)
        l_m = F.binary_cross_entropy_with_logits(m_clone(x_tr, mask_id_to_tensor(mid, device)), y_tr)
        (0.5 * l_f + 0.5 * l_m).backward()
        opt_clone.step()
        post_bb = torch.cat([p.detach().reshape(-1) for n, p in m_clone.named_parameters() if not n.startswith("head.")])
        post_pt = eval_point_diag(m_clone, x_all, x_te, y_te_np, t_x, b_x_ref)
        out[tag] = {
            "pre_loss_masked": float(l_m.item()),
            "backbone_update_norm": float(torch.linalg.norm(post_bb - pre_bb).item()),
            "delta_V_X": float(post_pt["V_X"] - pre_pt["V_X"]),
            "delta_E_add": float(post_pt["E_add"] - pre_pt["E_add"]),
            "delta_g13": float(post_pt["g13"] - pre_pt["g13"]),
            "post_test_both_acc": post_pt["test_both_acc"],
        }
    return out


@torch.no_grad()
def eval_full_256(
    model: BinaryRoutingTransformer,
    x_all: torch.Tensor,
    y_bits: torch.Tensor,
    test_idx: torch.Tensor,
    t_x: np.ndarray,
    ref_pair_set: set[int] | None = None,
) -> tuple[dict[str, Any], np.ndarray, set[int]]:
    model.eval()
    device = x_all.device
    masks = torch.tensor([[(m >> h) & 1 for h in range(N_TOTAL_HEADS)] for m in range(N_MASKS)], dtype=torch.float32, device=device)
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
    cross_ratio_m0 = float(np.sum(sq_m0[CROSS_TOKEN_INPUT_MASK]) / max(float(np.sum(sq_m0[1:])), 1e-15))

    coal = decompose_coalitions(v1_all, thresh=SUFFICIENT_THRESH)
    suff_bool = coal.pop("suff_bool")
    cur_pairs = {m for m in PAIR_MASKS if suff_bool[m]}

    pair_stats: dict[str, Any] = {}
    if ref_pair_set is not None:
        pres = len(ref_pair_set & cur_pairs)
        union = len(ref_pair_set | cur_pairs)
        pair_stats = {
            "ref_pairs_count": len(ref_pair_set),
            "preserved_pairs": pres,
            "lost_pairs": len(ref_pair_set - cur_pairs),
            "gained_pairs": len(cur_pairs - ref_pair_set),
            "pair_preservation_rate": float(pres / len(ref_pair_set)) if ref_pair_set else 1.0,
            "J_pair": float(pres / union) if union > 0 else 1.0,
        }

    # Direct evaluation on excluded masks 15 & 240
    excl_eval: dict[str, Any] = {}
    for em in (15, 240):
        z1_em = cube[em, :, 1].astype(np.float64)
        dc_em = decompose_single(z1_em, t_x)
        excl_eval[f"mask_{em}"] = {
            "acc_all256": float(v1_all[em]),
            "acc_test64": float(np.mean(p1[em, test_idx_np] == y_np[test_idx_np, 1])),
            "b_S": dc_em["b_X"],
            "g13": dc_em["g13"],
            "FSNR": dc_em["FSNR"],
        }

    return {
        "full_head_test64_both_acc": both_te,
        "k0_v1_all256": float(v1_all[0]),
        "k0_cross_token_ratio": cross_ratio_m0,
        "coalitions_all256": coal,
        "pair_preservation": pair_stats,
        "excluded_masks_eval": excl_eval,
    }, cube, cur_pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 22 Probe D (LAYER-EXCLUSIVE-MASK-FORK)")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test")
    args = parser.parse_args()

    in_dir, out_dir = resolve_paths(args.dry_run)
    ckpt_in = torch.load(in_dir / "fork_checkpoints.pt", map_location="cpu", weights_only=False)
    npz_in = np.load(in_dir / "raw_logits.npz")

    n_steps = 10 if args.dry_run else (END_STEP - FORK_STEP)
    eval_every = 5 if args.dry_run else EVAL_EVERY
    w1 = (FORK_STEP + 2, FORK_STEP + 6) if args.dry_run else DENSE_W1
    w2 = (FORK_STEP + 7, FORK_STEP + 10) if args.dry_run else DENSE_W2
    atlas_steps = {FORK_STEP, FORK_STEP + n_steps} if args.dry_run else set(PAIR_ATLAS_STEPS)
    cf_step = (FORK_STEP + 4) if args.dry_run else 1224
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
    final_models: dict[str, Any] = {}

    for seed in seeds:
        ck = ckpt_in[f"seed_{seed}"]
        model_snap = ck["model_state_dict"]
        opt_snap = ck["optimizer_state_dict"]
        rng_snap = ck["rng_state"]

        seqs, seq_meta = pregenerate_mask_sequences(rng_snap, seed, n_steps)

        model = BinaryRoutingTransformer().to(device)
        model.load_state_dict(copy.deepcopy(model_snap))
        fork_256, cube_1000, ref_pairs = eval_full_256(model, x_all, y_bits, test_idx, t_x, ref_pair_set=None)
        step1000_diff = float(np.max(np.abs(cube_1000 - npz_in[f"seed_{seed}_step1000"])))
        if step1000_diff > 1e-3:
            raise RuntimeError(f"Step-1000 mismatch on seed {seed}: {step1000_diff}")

        b_x_1000 = decompose_single(cube_1000[255, :, 1].astype(np.float64), t_x)["b_X"]
        init_pt = eval_point_diag(model, x_all, x_te, y_te_np, t_x, b_x_ref=b_x_1000)
        init_atlas = eval_28pair_atlas(model, x_all, y_bits, t_x, ref_pairs)

        branches: dict[str, Any] = {}
        cf_1224: dict[str, Any] | None = None

        for b_name in BRANCH_NAMES:
            model.load_state_dict(copy.deepcopy(model_snap))
            opt = build_transplanted_2group_adamw(model, opt_snap, BACKBONE_WD, HEAD_WD, device)
            restore_torch_rng(rng_snap)

            t0 = time.perf_counter()
            series_25: list[dict[str, Any]] = [{"step": FORK_STEP, **init_pt}]
            dense_w1_list: list[dict[str, Any]] = []
            dense_w2_list: list[dict[str, Any]] = []
            pair_atlas: list[dict[str, Any]] = [{"step": FORK_STEP, **init_atlas}]
            by_type_losses: dict[str, list[float]] = {k: [] for k in ("L0_only", "L1_only", "2+2", "3+1", "k=6")}
            by_type_norms: dict[str, list[float]] = {k: [] for k in ("L0_only", "L1_only", "2+2", "3+1", "k=6")}

            for offset in range(1, n_steps + 1):
                step = FORK_STEP + offset
                mid = seqs[b_name][offset - 1]
                mtype, l0_k, l1_k = classify_mask(mid)
                m_t = mask_id_to_tensor(mid, device)

                # Non-intrusive counterfactual 1-step check on 5321 A_original at cf_step
                if seed == 5321 and b_name == "A_original" and step == cf_step:
                    cf_1224 = run_local_counterfactual_1step(
                        model, opt, x_tr, y_tr, x_all, x_te, y_te_np, t_x, b_x_1000,
                        orig_mask_id=mid, alt_mask_id=BALANCED_22_MASKS[0], device=device,
                    )

                pre_bb = torch.cat([p.detach().reshape(-1) for n, p in model.named_parameters() if not n.startswith("head.")])
                pre_hd = torch.cat([p.detach().reshape(-1) for n, p in model.named_parameters() if n.startswith("head.")])

                model.train()
                opt.zero_grad()
                l_full = F.binary_cross_entropy_with_logits(model(x_tr), y_tr)
                l_mask = F.binary_cross_entropy_with_logits(model(x_tr, m_t), y_tr)
                (0.5 * l_full + 0.5 * l_mask).backward()
                opt.step()

                post_bb = torch.cat([p.detach().reshape(-1) for n, p in model.named_parameters() if not n.startswith("head.")])
                post_hd = torch.cat([p.detach().reshape(-1) for n, p in model.named_parameters() if n.startswith("head.")])
                bb_norm = float(torch.linalg.norm(post_bb - pre_bb).item())
                hd_norm = float(torch.linalg.norm(post_hd - pre_hd).item())
                by_type_losses[mtype].append(float(l_mask.item()))
                by_type_norms[mtype].append(bb_norm)

                in_w1 = (w1[0] <= step <= w1[1])
                in_w2 = (w2[0] <= step <= w2[1])
                pt_cache: dict[str, float] | None = None
                if in_w1 or in_w2:
                    pt_cache = eval_point_diag(model, x_all, x_te, y_te_np, t_x, b_x_ref=b_x_1000)
                    rec = {
                        "step": step, "mask_id": mid, "mask_type": mtype, "l0_kept": l0_k, "l1_kept": l1_k,
                        "pre_loss_full": float(l_full.item()), "pre_loss_masked": float(l_mask.item()),
                        "backbone_update_norm": bb_norm, "head_update_norm": hd_norm, **pt_cache,
                    }
                    if in_w1:
                        dense_w1_list.append(rec)
                    if in_w2:
                        dense_w2_list.append(rec)

                if offset % eval_every == 0 or offset == n_steps:
                    if pt_cache is None:
                        pt_cache = eval_point_diag(model, x_all, x_te, y_te_np, t_x, b_x_ref=b_x_1000)
                    series_25.append({"step": step, **pt_cache})

                if step in atlas_steps and step != FORK_STEP:
                    pair_atlas.append({"step": step, **eval_28pair_atlas(model, x_all, y_bits, t_x, ref_pairs)})

            end_256, cube_end, _ = eval_full_256(model, x_all, y_bits, test_idx, t_x, ref_pair_set=ref_pairs)
            all_cubes[f"seed_{seed}_{b_name}"] = cube_end
            final_models[f"seed_{seed}_{b_name}"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            unstable_25 = sum(1 for e in series_25 if (e["V_X"] < 0.50 or e["test_both_acc"] < 0.95))
            w1_lt95 = sum(1 for e in dense_w1_list if e["test_both_acc"] < 0.95)
            w2_lt95 = sum(1 for e in dense_w2_list if e["test_both_acc"] < 0.95)

            type_summary = {}
            for mt in ("L0_only", "L1_only", "2+2", "3+1", "k=6"):
                ls, ns = by_type_losses[mt], by_type_norms[mt]
                type_summary[mt] = {
                    "count": len(ls),
                    "median_loss": float(np.median(ls)) if ls else None,
                    "median_bb_norm": float(np.median(ns)) if ns else None,
                    "max_bb_norm": float(np.max(ns)) if ns else None,
                }

            branches[b_name] = {
                "elapsed_sec": time.perf_counter() - t0,
                "unstable_count_25step": unstable_25,
                "I_instability": float(unstable_25 / len(series_25)),
                "w1_lt95_count": w1_lt95,
                "w1_min_te": min(e["test_both_acc"] for e in dense_w1_list) if dense_w1_list else 1.0,
                "w2_lt95_count": w2_lt95,
                "w2_min_te": min(e["test_both_acc"] for e in dense_w2_list) if dense_w2_list else 1.0,
                "final_FSNR": float(series_25[-1]["FSNR"]),
                "mask_type_summary_1000steps": type_summary,
                "series_25": series_25,
                "dense_w1": dense_w1_list,
                "dense_w2": dense_w2_list,
                "pair_atlas": pair_atlas,
                "final_full256": end_256,
            }

        seed_reports.append({
            "seed": seed,
            "step1000_logit_max_abs_diff": step1000_diff,
            "replacement_meta": seq_meta,
            "counterfactual_step1224": cf_1224,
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

    # Strict scoring: R21-P04, R21-P05, R21-P06
    rep_5321 = next((r for r in seed_reports if r["seed"] == 5321), None)
    p04_detail: dict[str, Any] = {}
    if rep_5321 is None:
        p04_status = p05_status = "NOT_TESTED"
    else:
        br_a = rep_5321["branches"]["A_original"]
        br_b = rep_5321["branches"]["B_exclusive_replace"]
        br_c = rep_5321["branches"]["C_matched_replace"]

        excl_norms = [e["backbone_update_norm"] for e in br_a["dense_w1"] if e["mask_id"] in EXCLUSIVE_MASKS]
        other_k4_norms = [e["backbone_update_norm"] for e in br_a["dense_w1"] if POPCOUNT_8[e["mask_id"]] == 4 and e["mask_id"] not in EXCLUSIVE_MASKS]
        p04_detail = {
            "w1_lt95_A": br_a["w1_lt95_count"],
            "excl_count_in_w1": len(excl_norms),
            "median_excl_norm": float(np.median(excl_norms)) if excl_norms else None,
            "median_other_k4_norm": float(np.median(other_k4_norms)) if other_k4_norms else None,
        }
        if len(excl_norms) < 3 or not other_k4_norms:
            p04_status = "NOT_TESTED"
        else:
            ratio = float(np.median(excl_norms) / max(float(np.median(other_k4_norms)), 1e-12))
            p04_detail["norm_ratio"] = ratio
            p04_status = "CONFIRMED" if (br_a["w1_lt95_count"] >= 1 and ratio >= 3.0) else "FALSIFIED"

        if br_a["w1_lt95_count"] == 0:
            p05_status = "NOT_TESTED"
        else:
            red = 1.0 - (br_b["w1_lt95_count"] / br_a["w1_lt95_count"])
            p05_status = "CONFIRMED" if (red >= 0.80 and br_b["w1_lt95_count"] < br_c["w1_lt95_count"]) else "FALSIFIED"

    p06_hits: list[int] = []
    for rep in seed_reports:
        br_b = rep["branches"]["B_exclusive_replace"]
        br_c = rep["branches"]["C_matched_replace"]
        pb = br_b["final_full256"]["pair_preservation"]["pair_preservation_rate"]
        pc = br_c["final_full256"]["pair_preservation"]["pair_preservation_rate"]
        amid_b = br_b["final_full256"]["coalitions_all256"]["A_mid"]
        if br_b["I_instability"] == 0.0 and amid_b >= 0.95 and pb >= 0.90 and pb >= pc:
            p06_hits.append(rep["seed"])
    p06_status = "CONFIRMED" if len(p06_hits) >= 1 else "FALSIFIED"

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "colab_sprint22_d_results.json"
    png_path = out_dir / "layer_exclusive_shock_atlas.png"
    npz_path = out_dir / "raw_logits.npz"
    pt_path = out_dir / "final_model_states.pt"

    np.savez_compressed(npz_path, **all_cubes)
    torch.save(final_models, pt_path)

    payload = {
        "project": "Project SPECTRA",
        "round": "Round 21",
        "sprint": "Sprint 22",
        "probe": "Probe D (LAYER-EXCLUSIVE-MASK-FORK)",
        "dry_run": args.dry_run,
        "device": str(device),
        "guards": {"pass": guards_pass, "max_k0_v1_all256": max_k0_v1, "max_k0_cross_token_ratio": max_k0_ratio},
        "seeds": seed_reports,
        "predictions": {
            "R21-P04": {"category": "exploration", "status": p04_status, "pass": bool(p04_status == "CONFIRMED"), **p04_detail},
            "R21-P05": {"category": "exploration", "status": p05_status, "pass": bool(p05_status == "CONFIRMED")},
            "R21-P06": {"category": "exploration", "status": p06_status, "pass": bool(p06_status == "CONFIRMED"), "matching_seeds": p06_hits},
        },
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 3-row x N_seeds atlas
    n_cols = len(seed_reports)
    fig, axes = plt.subplots(3, n_cols, figsize=(7.0 * n_cols, 11.4), dpi=160, squeeze=False)
    colors = {"A_original": "#d62728", "B_exclusive_replace": "#2ca02c", "C_matched_replace": "#1f77b4"}

    for col, rep in enumerate(seed_reports):
        seed = rep["seed"]
        ax0 = axes[0, col]
        for b_name in BRANCH_NAMES:
            s25 = rep["branches"][b_name]["series_25"]
            ax0.plot([e["step"] for e in s25], [e["V_X"] for e in s25], linewidth=1.6, color=colors[b_name],
                     label=f"{b_name} (I={rep['branches'][b_name]['I_instability']:.3f}, w1_lt95={rep['branches'][b_name]['w1_lt95_count']})")
        ax0.axvspan(w1[0], w1[1], color="#fff3cd", alpha=0.45)
        ax0.set_title(f"Seed {seed} — 25-Step V_X & Instability")
        ax0.set_ylabel("V_X")
        ax0.legend(fontsize=7.2, loc="best")
        ax0.grid(alpha=0.3)

        ax1 = axes[1, col]
        for b_name in BRANCH_NAMES:
            dw = rep["branches"][b_name]["dense_w1"]
            if dw:
                ax1.plot([e["step"] for e in dw], [e["backbone_update_norm"] for e in dw], linewidth=1.3, color=colors[b_name], label=b_name)
        ax1.set_title(f"Seed {seed} — Dense Window ({w1[0]}..{w1[1]}) Backbone Update Norm")
        ax1.set_ylabel("||Delta theta_BB||_2")
        ax1.legend(fontsize=7.2, loc="best")
        ax1.grid(alpha=0.3)

        ax2 = axes[2, col]
        ks = list(range(9))
        ax2.plot(ks, rep["fork_step_full256"]["coalitions_all256"]["R_k"], linestyle="--", color="black", linewidth=1.5, label="step1000")
        for b_name in BRANCH_NAMES:
            br = rep["branches"][b_name]
            rk = br["final_full256"]["coalitions_all256"]["R_k"]
            pp = br["final_full256"]["pair_preservation"]
            ax2.plot(ks, rk, marker="s", markersize=3.5, linewidth=1.6, color=colors[b_name],
                     label=f"{b_name} (P={pp['pair_preservation_rate']:.2f}, J={pp['J_pair']:.2f})")
        ax2.set_title(f"Seed {seed} — Final R_k & Pair Preservation")
        ax2.set_xlabel("Kept Heads k")
        ax2.set_ylabel("R_k")
        ax2.set_ylim(-0.05, 1.05)
        ax2.legend(fontsize=7.2, loc="lower right")
        ax2.grid(alpha=0.3)

    fig.suptitle("Project SPECTRA Sprint 22 — LAYER-EXCLUSIVE-MASK-FORK (A_orig vs B_excl vs C_matched)", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved JSON: {json_path}")
    print(f"Saved PNG:  {png_path}")
    print(f"Saved NPZ:  {npz_path} & PT: {pt_path}")
    print(f"Guards PASS={guards_pass} (max_k0_v1={max_k0_v1:.4f}, ratio={max_k0_ratio:.3e})")
    print(f"R21-P04={p04_status} ({p04_detail}), R21-P05={p05_status}, R21-P06={p06_status} ({p06_hits})")
    for rep in seed_reports:
        rm = rep["replacement_meta"]
        print(f"  Seed {rep['seed']} (diff={rep['step1000_logit_max_abs_diff']:.2e}, excl={rm['exclusive_count_in_A']}, B_rep={rm['B_replacement_count']}, C_rep={rm['C_replacement_count']})")
        for b_name in BRANCH_NAMES:
            br = rep["branches"][b_name]
            pp = br["final_full256"]["pair_preservation"]
            coal = br["final_full256"]["coalitions_all256"]
            print(
                f"    {b_name:20s}: I={br['I_instability']:.4f} w1_lt95={br['w1_lt95_count']:2d} "
                f"R2={coal['R_k'][2]:.4f} A_mid={coal['A_mid']:.4f} pair_pres={pp['pair_preservation_rate']:.4f} "
                f"J={pp['J_pair']:.4f} FSNR={br['final_FSNR']:.1f}"
            )


if __name__ == "__main__":
    main()
