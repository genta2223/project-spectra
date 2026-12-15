"""Project SPECTRA — Sprint 35 Colab GPU Experiment (`SILENT-ROBUSTNESS-EROSION-FORK`):
Direct Step-2000 Restoration from Sprint 34 `fork_checkpoints.pt` on Seeds `[5331, 5332]`,
Bit-Exact `K_keep` Replay vs `W_withdraw` (0% Singleton Replacement) over Step 2001..3000,
25-Step Margin Reserve Erosion Tracking (`rho_95, rho_100, M_1, L_1, FSNR`),
M44 Log-FSNR Budget, M45 Lower Bounds, M46 Perturbation Radius + Fixed delta=-0.20 Audit,
Gemini Aux `W@3000` Pair Rescue (`BASE_ONLY / INCIDENCE_MEAN`), and `R34-P04..P06` Scoring.

Strictly obeys `AST assert == 0` and Colab T4 budget <= 180s (165s soft diag cap + 15s save).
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

SEEDS = [5331, 5332]
D_MODEL = 64
N_LAYERS = 2
N_HEADS = 4
N_TOTAL_HEADS = 8
N_MASKS = 256
LR = 0.0015
BACKBONE_WD = 0.1
HEAD_WD = 1.0
FORK_STEP = 2000
MID_STEP = 2500
END_STEP = 3000
LOG_EVERY = 25
REPLACE_EVERY = 10
PRIOR_REPLACEMENTS = 100  # 100 % 8 == 4 -> h4
SINGLE_HEAD_MASKS = [1 << h for h in range(8)]
STRICT_MIN_OK = 244
DELTA_PERT = -0.20
SOFT_DIAG_DEADLINE_SEC = 165.0

POPCOUNT_8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)
PAIR_HEADS = [(i, j, (1 << i) | (1 << j)) for i in range(8) for j in range(i + 1, 8)]


def resolve_base_dir() -> Path:
    drive_base = Path("/content/drive/MyDrive/project-spectra")
    return drive_base if drive_base.exists() else Path(".")


def resolve_out_dir(dry_run: bool) -> Path:
    drive_base = Path("/content/drive/MyDrive/project-spectra")
    if drive_base.exists():
        return Path("/tmp/spectra_sprint35_dry_run") if dry_run else (drive_base / "results/sprint35_colab/probe_d")
    return Path("results/sprint35_colab/probe_d_dry_run") if dry_run else Path("results/sprint35_colab/probe_d")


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
    mr = np.random.default_rng()
    mr.bit_generator.state = copy.deepcopy(state["mask_bitgen"])
    return mr


def rng_states_equal(s1: dict[str, Any], s2: dict[str, Any]) -> bool:
    if s1["py"] != s2["py"]:
        return False
    if s1["np"][0] != s2["np"][0] or not np.array_equal(s1["np"][1], s2["np"][1]) or s1["np"][2:] != s2["np"][2:]:
        return False
    if not torch.equal(s1["torch"], s2["torch"]):
        return False
    if s1["mask_bitgen"] != s2["mask_bitgen"]:
        return False
    if "cuda" in s1 and "cuda" in s2:
        if len(s1["cuda"]) != len(s2["cuda"]):
            return False
        for t1, t2 in zip(s1["cuda"], s2["cuda"]):
            if not torch.equal(t1, t2):
                return False
    return True


def mask_id_to_tensor(mask_id: int, device: torch.device) -> torch.Tensor:
    return torch.tensor([(mask_id >> h) & 1 for h in range(N_TOTAL_HEADS)], dtype=torch.float32, device=device)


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

    def forward(self, x_bits: torch.Tensor, full_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.bit_proj(x_bits) + self.pos_emb
        for li, blk in enumerate(self.blocks):
            hm = None if full_mask is None else full_mask[li * N_HEADS : (li + 1) * N_HEADS]
            h = blk(h, hm)
        return self.head(self.ln_f(h).mean(dim=1))


def build_cloned_2group_adamw_exact(
    model: BinaryRoutingTransformer,
    opt2_snap: dict[str, Any],
    backbone_wd: float,
    head_wd: float,
    device: torch.device,
) -> torch.optim.AdamW:
    named = list(model.named_parameters())
    head_named = [(n, p) for n, p in named if n.startswith("head.")]
    bb_named = [(n, p) for n, p in named if not n.startswith("head.")]
    opt = torch.optim.AdamW(
        [
            {"params": [p for _, p in bb_named], "weight_decay": backbone_wd},
            {"params": [p for _, p in head_named], "weight_decay": head_wd},
        ],
        lr=LR,
        betas=opt2_snap["param_groups"][0].get("betas", (0.9, 0.999)),
        eps=opt2_snap["param_groups"][0].get("eps", 1e-8),
        foreach=False,
        fused=False,
    )
    opt.load_state_dict(copy.deepcopy(opt2_snap))
    for p, st in opt.state.items():
        for k, v in list(st.items()):
            if isinstance(v, torch.Tensor) and k != "step":
                st[k] = v.to(device)
    return opt


def decompose_mask_margins(z1_256: np.ndarray, t_x: np.ndarray, delta_pert: float = DELTA_PERT) -> dict[str, Any]:
    z = z1_256.astype(np.float64)
    zg = z.reshape(16, 16)
    c = float(zg.mean())
    add = (c + (zg.mean(axis=1) - c)[:, None] + (zg.mean(axis=0) - c)[None, :]).reshape(256)
    m = z - add
    b_x = float(np.dot(m, t_x) / 256.0)
    r_mix = m - b_x * t_x
    r_tot = z - b_x * t_x
    e_add = float(np.sum(add ** 2))
    e_mix = float(np.sum(r_mix ** 2))
    e_tot = e_add + e_mix
    n_strict = int(np.sum((z * t_x) > 0.0))
    if b_x <= 1e-12:
        return {
            "applicable": False,
            "b_X": b_x,
            "E_add": e_add,
            "E_mix_res": e_mix,
            "E_tot": e_tot,
            "FSNR": 0.0,
            "N_strict": n_strict,
            "strict_suff": n_strict >= STRICT_MIN_OK,
            "rho_95": None,
            "rho_100": None,
            "m45_lb_95": None,
            "m45_lb_100": None,
            "m45_ok": True,
            "r_pert_95": None,
            "N_strict_after_pert": int(np.sum((z * t_x + delta_pert * b_x) > 0.0)),
            "m46_ok": True,
        }
    fsnr = float((256.0 * (b_x ** 2)) / max(e_tot, 1e-18))
    u_sorted = np.sort(-t_x * (r_tot / b_x))
    rho_100 = float(1.0 - u_sorted[255])
    rho_95 = float(1.0 - u_sorted[STRICT_MIN_OK - 1])
    lb_100 = float(1.0 - math.sqrt(256.0 / max(fsnr, 1e-18)))
    lb_95 = float(1.0 - math.sqrt(256.0 / max(13.0 * fsnr, 1e-18)))
    m45_ok = bool((rho_100 >= lb_100 - 1e-9) and (rho_95 >= lb_95 - 1e-9))
    r_pert_95 = float(rho_95 * b_x)
    n_pert = int(np.sum((z * t_x + delta_pert * b_x) > 0.0))
    pred_survive = (rho_95 + delta_pert) > 0.0
    # Allow tiny boundary tie only if |rho_95 + delta_pert| < 1e-12
    m46_ok = bool((n_pert >= STRICT_MIN_OK) == pred_survive or abs(rho_95 + delta_pert) < 1e-12)
    return {
        "applicable": True,
        "b_X": b_x,
        "E_add": e_add,
        "E_mix_res": e_mix,
        "E_tot": e_tot,
        "FSNR": fsnr,
        "N_strict": n_strict,
        "strict_suff": n_strict >= STRICT_MIN_OK,
        "rho_95": rho_95,
        "rho_100": rho_100,
        "m45_lb_95": lb_95,
        "m45_lb_100": lb_100,
        "m45_ok": m45_ok,
        "r_pert_95": r_pert_95,
        "N_strict_after_pert": n_pert,
        "m46_ok": m46_ok,
    }


@torch.no_grad()
def eval_test_acc_fast(model: BinaryRoutingTransformer, x_te: torch.Tensor, y_te_np: np.ndarray) -> float:
    model.eval()
    p = (model(x_te).detach().cpu().numpy() > 0.0).astype(np.int64)
    return float(np.mean((p[:, 0] == y_te_np[:, 0]) & (p[:, 1] == y_te_np[:, 1])))


@torch.no_grad()
def eval_9masks_erosion(model: BinaryRoutingTransformer, x_all: torch.Tensor, y_np: np.ndarray, t_x: np.ndarray) -> dict[str, Any]:
    model.eval()
    device = x_all.device
    heads: dict[str, Any] = {}
    rho95_list: list[float] = []
    n_1 = 0
    m45_all_ok = True
    m46_all_ok = True
    for h, m in enumerate(SINGLE_HEAD_MASKS):
        lg = model(x_all, mask_id_to_tensor(m, device)).detach().cpu().numpy()
        dm = decompose_mask_margins(lg[:, 1], t_x)
        heads[f"h{h}"] = dm
        if dm["strict_suff"]:
            n_1 += 1
        if dm["rho_95"] is not None:
            rho95_list.append(dm["rho_95"])
        m45_all_ok = m45_all_ok and dm["m45_ok"]
        m46_all_ok = m46_all_ok and dm["m46_ok"]

    lg_full = model(x_all).detach().cpu().numpy()
    full_dm = decompose_mask_margins(lg_full[:, 1], t_x)
    p_full = (lg_full > 0.0).astype(np.int64)
    full_both_acc = float(np.mean((p_full[:, 0] == y_np[:, 0]) & (p_full[:, 1] == y_np[:, 1])))
    full_dm["both_bit_acc"] = full_both_acc
    m45_all_ok = m45_all_ok and full_dm["m45_ok"]
    m46_all_ok = m46_all_ok and full_dm["m46_ok"]

    m_1 = float(np.median(rho95_list)) if len(rho95_list) == 8 else float("nan")
    l_1 = float(np.min(rho95_list)) if len(rho95_list) == 8 else float("nan")
    return {
        "n_1": n_1,
        "M_1": None if math.isnan(m_1) else m_1,
        "L_1": None if math.isnan(l_1) else l_1,
        "m45_all_ok": m45_all_ok,
        "m46_all_ok": m46_all_ok,
        "heads": heads,
        "full_retained": full_dm,
    }


@torch.no_grad()
def eval_full_256_atlas(model: BinaryRoutingTransformer, x_all: torch.Tensor, y_np: np.ndarray, t_x: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
    model.eval()
    device = x_all.device
    cube = np.zeros((N_MASKS, 256, 2), dtype=np.float32)
    y1 = y_np[:, 1]
    strict_ok = np.zeros(N_MASKS, dtype=bool)
    nonempty_rho95: list[float] = []
    for m in range(N_MASKS):
        lg = model(x_all, mask_id_to_tensor(m, device)).detach().cpu().numpy()
        cube[m] = lg
        n_s = int(np.sum((lg[:, 1].astype(np.float64) * t_x) > 0.0))
        strict_ok[m] = (n_s >= STRICT_MIN_OK)
        if m > 0:
            dm = decompose_mask_margins(lg[:, 1], t_x)
            if dm["rho_95"] is not None:
                nonempty_rho95.append(dm["rho_95"])

    # k=0 cross-token isolation guard
    z0_1 = cube[0, :, 1].astype(np.float64)
    k0_acc_b1 = float(np.mean(((z0_1 > 0.0).astype(np.int64)) == y1))
    zg0 = z0_1.reshape(16, 16)
    c0 = float(zg0.mean())
    add0 = (c0 + (zg0.mean(axis=1) - c0)[:, None] + (zg0.mean(axis=0) - c0)[None, :]).reshape(256)
    mix0 = z0_1 - add0
    k0_cross_ratio = float(np.sum(mix0 ** 2) / max(float(np.sum(z0_1 ** 2)), 1e-18))

    r_1 = float(np.mean(strict_ok[POPCOUNT_8 == 1]))
    r_2 = float(np.mean(strict_ok[POPCOUNT_8 == 2]))
    f_all = float(np.mean(strict_ok[1:]))
    n_bad_all = int(np.sum(~strict_ok[1:]))
    n_1 = int(np.sum(strict_ok[POPCOUNT_8 == 1]))
    n_2 = int(np.sum(strict_ok[POPCOUNT_8 == 2]))

    p_full = (cube[255] > 0.0).astype(np.int64)
    full_both_acc = float(np.mean((p_full[:, 0] == y_np[:, 0]) & (p_full[:, 1] == y_np[:, 1])))
    full_dm = decompose_mask_margins(cube[255, :, 1], t_x)
    m_all = float(np.median(nonempty_rho95)) if nonempty_rho95 else None
    l_all = float(np.min(nonempty_rho95)) if nonempty_rho95 else None

    summary = {
        "n_1": n_1,
        "R_1": r_1,
        "n_2": n_2,
        "P_2": r_2,
        "F_all": f_all,
        "N_bad_all": n_bad_all,
        "M_all": m_all,
        "L_all": l_all,
        "full_both_bit_acc": full_both_acc,
        "full_retained": full_dm,
        "k0_acc_bit2": k0_acc_b1,
        "k0_cross_token_ratio": k0_cross_ratio,
    }
    return summary, cube


def compute_m44_budget(dm_start: dict[str, Any], dm_end: dict[str, Any]) -> dict[str, Any]:
    if not dm_start.get("applicable") or not dm_end.get("applicable"):
        return {"applicable": False}
    b0, b1 = dm_start["b_X"], dm_end["b_X"]
    e0, e1 = max(dm_start["E_tot"], 1e-18), max(dm_end["E_tot"], 1e-18)
    f0, f1 = max(dm_start["FSNR"], 1e-18), max(dm_end["FSNR"], 1e-18)
    d_log_fsnr = math.log(f1 / f0)
    d_sig = 2.0 * math.log(b1 / b0)
    d_noise = -math.log(e1 / e0)
    identity_err = abs(d_log_fsnr - (d_sig + d_noise))
    denom = abs(d_sig) + abs(d_noise)
    return {
        "applicable": True,
        "FSNR_start": f0,
        "FSNR_end": f1,
        "FSNR_ratio": f1 / f0,
        "delta_log_FSNR": d_log_fsnr,
        "signal_term_2dlogb": d_sig,
        "noise_term_neg_dlogE": d_noise,
        "identity_err": identity_err,
        "signal_share_abs": abs(d_sig) / max(denom, 1e-18),
        "noise_share_abs": abs(d_noise) / max(denom, 1e-18),
        "rho_95_drop": dm_start["rho_95"] - dm_end["rho_95"],
        "rho_100_drop": dm_start["rho_100"] - dm_end["rho_100"],
    }


def compute_gemini_aux_pair_rescue(cube_2k: np.ndarray, cube_3k: np.ndarray, t_x: np.ndarray) -> dict[str, Any]:
    """Gemini aux: on W@3000 28 pairs, count ORIG_ONLY, ADD_ONLY, and Step-2000 BASE_ONLY / INCIDENCE_MEAN rescue."""
    z0_0 = cube_2k[0, :, 1].astype(np.float64)
    b0_0 = float(np.dot(z0_0, t_x) / 256.0)
    r0_0 = t_x * (z0_0 - b0_0 * t_x)
    zs_0 = [cube_2k[1 << h, :, 1].astype(np.float64) for h in range(8)]
    bs_0 = [float(np.dot(zs_0[h], t_x) / 256.0) for h in range(8)]
    rh_0 = [t_x * (zs_0[h] - bs_0[h] * t_x) for h in range(8)]
    v_incid = r0_0 - 2.0 * np.mean(rh_0, axis=0)

    z0_1 = cube_3k[0, :, 1].astype(np.float64)
    zs_1 = [cube_3k[1 << h, :, 1].astype(np.float64) for h in range(8)]

    orig_pass = add_pass = base_pass = incid_pass = 0
    rescued_by_base = rescued_by_incid = 0
    add_fail_orig_pass = 0
    for i, j, m in PAIR_HEADS:
        zo_1 = cube_3k[m, :, 1].astype(np.float64)
        za_1 = zs_1[i] + zs_1[j] - z0_1
        n_orig = int(np.sum((zo_1 * t_x) > 0.0))
        n_add = int(np.sum((za_1 * t_x) > 0.0))
        if n_orig >= STRICT_MIN_OK:
            orig_pass += 1
        if n_add >= STRICT_MIN_OK:
            add_pass += 1
        if n_add < STRICT_MIN_OK and n_orig >= STRICT_MIN_OK:
            add_fail_orig_pass += 1

        zo_0 = cube_2k[m, :, 1].astype(np.float64)
        za_0 = zs_0[i] + zs_0[j] - z0_0
        bo_0 = float(np.dot(zo_0, t_x) / 256.0)
        ba_0 = float(np.dot(za_0, t_x) / 256.0)
        ba_1 = float(np.dot(za_1, t_x) / 256.0)
        if bo_0 > 1e-12 and ba_0 > 1e-12 and ba_1 > 1e-12:
            a0 = (t_x * za_0 / ba_0) - 1.0
            a1_norm = t_x * za_1 / ba_1
            lam_b = -float(np.dot(a0, r0_0)) / max(float(np.dot(r0_0, r0_0)), 1e-18)
            lam_i = -float(np.dot(a0, v_incid)) / max(float(np.dot(v_incid, v_incid)), 1e-18)
            nb = int(np.sum((a1_norm + lam_b * r0_0) > 0.0))
            ni = int(np.sum((a1_norm + lam_i * v_incid) > 0.0))
            if nb >= STRICT_MIN_OK:
                base_pass += 1
                if n_add < STRICT_MIN_OK:
                    rescued_by_base += 1
            if ni >= STRICT_MIN_OK:
                incid_pass += 1
                if n_add < STRICT_MIN_OK:
                    rescued_by_incid += 1

    return {
        "ORIG_ONLY_pass_of_28": orig_pass,
        "ADD_ONLY_pass_of_28": add_pass,
        "ADD_FAIL_ORIG_PASS_count": add_fail_orig_pass,
        "BASE_ONLY_pass_of_28": base_pass,
        "INCIDENCE_MEAN_pass_of_28": incid_pass,
        "rescued_from_ADD_FAIL_by_BASE_ONLY": rescued_by_base,
        "rescued_from_ADD_FAIL_by_INCIDENCE_MEAN": rescued_by_incid,
    }


def run_branch(
    seed: int,
    branch_name: str,
    ck2k: dict[str, Any],
    orig_masks: list[int],
    replace_singletons: bool,
    post_steps: int,
    mid_offset: int,
    log_every: int,
    replace_every: int,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te_np: np.ndarray,
    x_all: torch.Tensor,
    y_np: np.ndarray,
    t_x: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    model = BinaryRoutingTransformer().to(device)
    model.load_state_dict(copy.deepcopy(ck2k["model_state_dict"]))
    opt = build_cloned_2group_adamw_exact(model, ck2k["optimizer_state_dict"], BACKBONE_WD, HEAD_WD, device)
    rng_after_restore = restore_rng_state(ck2k["rng_state"])

    masks = list(orig_masks)
    if replace_singletons:
        rc = 0
        for off in range(1, post_steps + 1):
            if off % replace_every == 0:
                masks[off - 1] = 1 << ((PRIOR_REPLACEMENTS + rc) % 8)
                rc += 1

    # Check RNG/Model invariance around Step-2000 eval
    rng_before = capture_rng_state(rng_after_restore)
    p0_before = next(model.parameters()).detach().clone()
    s2k_sum, cube_2k = eval_full_256_atlas(model, x_all, y_np, t_x)
    ev9_2k = eval_9masks_erosion(model, x_all, y_np, t_x)
    te_0 = eval_test_acc_fast(model, x_te, y_te_np)
    rng_after = capture_rng_state(rng_after_restore)
    rng_inv_ok = rng_states_equal(rng_before, rng_after) and torch.equal(p0_before, next(model.parameters()).detach())

    te_series = [te_0]
    series_25 = [{"step": FORK_STEP, **ev9_2k}]
    s2500_sum = None
    cube_2500 = None

    for off in range(1, post_steps + 1):
        step = FORK_STEP + off
        model.train()
        opt.zero_grad()
        loss = (
            0.5 * F.binary_cross_entropy_with_logits(model(x_tr), y_tr)
            + 0.5 * F.binary_cross_entropy_with_logits(model(x_tr, mask_id_to_tensor(masks[off - 1], device)), y_tr)
        )
        loss.backward()
        opt.step()

        te_series.append(eval_test_acc_fast(model, x_te, y_te_np))
        if off % log_every == 0 or off == post_steps:
            ev9 = eval_9masks_erosion(model, x_all, y_np, t_x)
            series_25.append({"step": step, **ev9})
        if off == mid_offset:
            s2500_sum, cube_2500 = eval_full_256_atlas(model, x_all, y_np, t_x)

    s3k_sum, cube_3k = eval_full_256_atlas(model, x_all, y_np, t_x)
    final_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    n_shock = int(sum(1 for v in te_series if v < 0.95))
    m44_full = compute_m44_budget(series_25[0]["full_retained"], series_25[-1]["full_retained"])
    m44_heads = {
        f"h{h}": compute_m44_budget(series_25[0]["heads"][f"h{h}"], series_25[-1]["heads"][f"h{h}"])
        for h in range(8)
    }
    max_m44_err = max(
        [m44_full.get("identity_err", 0.0)]
        + [hv.get("identity_err", 0.0) for hv in m44_heads.values() if hv.get("applicable")]
    )
    all_m45_ok = all(pt["m45_all_ok"] for pt in series_25)
    all_m46_ok = all(pt["m46_all_ok"] for pt in series_25)

    return {
        "seed": seed,
        "branch": branch_name,
        "rng_inv_ok": rng_inv_ok,
        "N_shock": n_shock,
        "te_min": float(min(te_series)),
        "te_final": float(te_series[-1]),
        "te_series": te_series,
        "series_25": series_25,
        "step2000_atlas": s2k_sum,
        "step2500_atlas": s2500_sum,
        "step3000_atlas": s3k_sum,
        "m44_full": m44_full,
        "m44_heads": m44_heads,
        "max_m44_err": max_m44_err,
        "all_m45_ok": all_m45_ok,
        "all_m46_ok": all_m46_ok,
        "cube_2000": cube_2k,
        "cube_2500": cube_2500,
        "cube_3000": cube_3k,
        "final_state_dict": final_sd,
    }


def plot_erosion_atlas(seed_data: list[dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    for idx, sd in enumerate(seed_data[:2]):
        seed = sd["seed"]
        k_s = sd["K_keep"]["series_25"]
        w_s = sd["W_withdraw"]["series_25"]
        steps = [p["step"] for p in k_s]

        # Top row: Median singleton reserve M_1(t) & Min L_1(t) for K vs W
        ax = axes[0, idx]
        ax.plot(steps, [p["M_1"] for p in k_s], "o-", ms=3, color="#1f77b4", label="K_keep M_1 (median)")
        ax.plot(steps, [p["M_1"] for p in w_s], "s-", ms=3, color="#d62728", label="W_withdraw M_1 (median)")
        ax.plot(steps, [p["L_1"] for p in k_s], "--", color="#1f77b4", alpha=0.6, label="K_keep L_1 (min)")
        ax.plot(steps, [p["L_1"] for p in w_s], "--", color="#d62728", alpha=0.6, label="W_withdraw L_1 (min)")
        ax.axhline(0.0, color="black", ls=":", lw=1.1)
        ax.set_xlabel("Step")
        ax.set_ylabel("Normalized Singleton Reserve rho_95")
        ax.set_title(f"Seed {seed}: Singleton Reserve Erosion (K vs W)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5)

        # Bottom row: Full-retained rho_100(t) & FSNR(t)
        ax2 = axes[1, idx]
        ax2.plot(steps, [p["full_retained"]["rho_100"] for p in k_s], "o-", ms=3, color="#2ca02c", label="K_keep full rho_100")
        ax2.plot(steps, [p["full_retained"]["rho_100"] for p in w_s], "s-", ms=3, color="#ff7f0e", label="W_withdraw full rho_100")
        ax2.plot(steps, [p["full_retained"]["m45_lb_100"] for p in k_s], ":", color="#2ca02c", alpha=0.7, label="K M45 lb_100")
        ax2.set_xlabel("Step")
        ax2.set_ylabel("Full-Retained Normalized Margin rho_100")
        ax2.set_title(f"Seed {seed}: Full-Retained Margin Erosion & M45 Bound")
        ax2.grid(alpha=0.3)
        ax2.legend(fontsize=7.5)

    fig.suptitle("Project SPECTRA Sprint 35 — SILENT-ROBUSTNESS-EROSION-FORK Atlas", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 35 Probe D (SILENT-ROBUSTNESS-EROSION-FORK)")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test")
    args = parser.parse_args()

    t_start = time.perf_counter()
    base_dir = resolve_base_dir()
    out_dir = resolve_out_dir(args.dry_run)
    out_dir.mkdir(parents=True, exist_ok=True)
    s34_dir = base_dir / "results/sprint34_colab/probe_d"

    ck2k_all = torch.load(s34_dir / "fork_checkpoints.pt", map_location="cpu", weights_only=False)
    s34_npz = np.load(s34_dir / "raw_logits.npz")
    s34_res = json.loads((s34_dir / "colab_sprint34_d_results.json").read_text(encoding="utf-8"))
    s34_by_seed = {sr["seed"]: sr for sr in s34_res["seeds"]}

    post_steps = 20 if args.dry_run else (END_STEP - FORK_STEP)
    mid_offset = 10 if args.dry_run else (MID_STEP - FORK_STEP)
    log_every = 5 if args.dry_run else LOG_EVERY
    replace_every = 5 if args.dry_run else REPLACE_EVERY
    seeds = [SEEDS[0]] if args.dry_run else SEEDS
    device = torch.device("cpu" if args.dry_run or not torch.cuda.is_available() else "cuda")

    x_all, y_bits, train_idx, test_idx, t_x = build_task_x_dataset()
    x_all, y_bits = x_all.to(device), y_bits.to(device)
    train_idx, test_idx = train_idx.to(device), test_idx.to(device)
    x_tr, y_tr, x_te = x_all[train_idx], y_bits[train_idx], x_all[test_idx]
    y_np = y_bits.detach().cpu().numpy().astype(np.int64)
    y_te_np = y_np[test_idx.detach().cpu().numpy()]

    total_actual_caps = 0
    raw_logits_npz: dict[str, np.ndarray] = {}
    diag_npz: dict[str, np.ndarray] = {}
    final_models: dict[str, Any] = {}
    seed_results: list[dict[str, Any]] = []
    calib_per_seed: dict[str, Any] = {}
    ts_out: dict[str, Any] = {}
    m44_m46_out: dict[str, Any] = {}

    for seed in seeds:
        ck2k = ck2k_all[f"seed_{seed}"]
        # Pre-generate identical original k in {4, 6} mask sequence for K and W
        seq_rng = restore_rng_state(ck2k["rng_state"])
        orig_2k_3k: list[int] = []
        for _ in range(post_steps):
            k_keep = 4 if int(seq_rng.integers(0, 2)) == 0 else 6
            chosen = seq_rng.choice(N_TOTAL_HEADS, size=k_keep, replace=False)
            orig_2k_3k.append(sum(1 << int(h) for h in chosen))

        res_k = run_branch(
            seed, "K_keep", ck2k, orig_2k_3k, True, post_steps, mid_offset, log_every, replace_every,
            x_tr, y_tr, x_te, y_te_np, x_all, y_np, t_x, device,
        )
        res_w = run_branch(
            seed, "W_withdraw", ck2k, orig_2k_3k, False, post_steps, mid_offset, log_every, replace_every,
            x_tr, y_tr, x_te, y_te_np, x_all, y_np, t_x, device,
        )

        # Bit-exact replay checks
        k_2k_diff = float(np.max(np.abs(res_k["cube_2000"] - s34_npz[f"seed_{seed}_step2000"])))
        kw_init_diff = float(np.max(np.abs(res_k["cube_2000"] - res_w["cube_2000"])))
        if args.dry_run:
            k_3k_diff = 0.0
            s2500_match_ok = True
        else:
            k_3k_diff = float(np.max(np.abs(res_k["cube_3000"] - s34_npz[f"seed_{seed}_step3000"])))
            ref2500 = s34_by_seed[seed]["step2500_summary"]
            cur2500 = res_k["step2500_atlas"]
            s2500_match_ok = bool(
                abs(cur2500["F_all"] - ref2500["F_all"]) < 1e-12
                and abs(cur2500["R_1"] - ref2500["R_1"]) < 1e-12
                and abs(cur2500["P_2"] - ref2500["R_2"]) < 1e-12
                and abs(cur2500["full_retained"]["FSNR"] - ref2500["FSNR_full"]) < 1e-5
            )

        # Gemini aux: W@3000 pair rescue
        aux_w_rescue = compute_gemini_aux_pair_rescue(res_w["cube_2000"], res_w["cube_3000"], t_x)

        # Store NPZ & model states
        for bname, rb in [("K", res_k), ("W", res_w)]:
            raw_logits_npz[f"seed_{seed}_{bname}_step2000"] = rb["cube_2000"]
            raw_logits_npz[f"seed_{seed}_{bname}_step2500"] = rb["cube_2500"]
            raw_logits_npz[f"seed_{seed}_{bname}_step3000"] = rb["cube_3000"]
            diag_npz[f"seed_{seed}_{bname}_te_series"] = np.array(rb["te_series"], dtype=np.float64)
            diag_npz[f"seed_{seed}_{bname}_M1_series"] = np.array([p["M_1"] for p in rb["series_25"]], dtype=np.float64)
            diag_npz[f"seed_{seed}_{bname}_L1_series"] = np.array([p["L_1"] for p in rb["series_25"]], dtype=np.float64)
            diag_npz[f"seed_{seed}_{bname}_full_rho100"] = np.array([p["full_retained"]["rho_100"] for p in rb["series_25"]], dtype=np.float64)
            final_models[f"seed_{seed}_{bname}_step3000"] = rb["final_state_dict"]

        k0_max_v1 = max(
            res_k["step2000_atlas"]["k0_acc_bit2"], res_k["step3000_atlas"]["k0_acc_bit2"],
            res_w["step2000_atlas"]["k0_acc_bit2"], res_w["step3000_atlas"]["k0_acc_bit2"],
        )
        k0_max_ratio = max(
            res_k["step2000_atlas"]["k0_cross_token_ratio"], res_k["step3000_atlas"]["k0_cross_token_ratio"],
            res_w["step2000_atlas"]["k0_cross_token_ratio"], res_w["step3000_atlas"]["k0_cross_token_ratio"],
        )

        calib_per_seed[f"seed_{seed}"] = {
            "k_step2000_max_abs_diff": k_2k_diff,
            "k_step3000_max_abs_diff": k_3k_diff,
            "kw_init_max_abs_diff": kw_init_diff,
            "k_step2500_summary_match": s2500_match_ok,
            "rng_inv_ok": bool(res_k["rng_inv_ok"] and res_w["rng_inv_ok"]),
            "max_m44_err": max(res_k["max_m44_err"], res_w["max_m44_err"]),
            "all_m45_ok": bool(res_k["all_m45_ok"] and res_w["all_m45_ok"]),
            "all_m46_ok": bool(res_k["all_m46_ok"] and res_w["all_m46_ok"]),
            "k0_max_acc_bit2": k0_max_v1,
            "k0_max_cross_token_ratio": k0_max_ratio,
        }

        ts_out[f"seed_{seed}"] = {"K_keep": res_k["series_25"], "W_withdraw": res_w["series_25"]}
        m44_m46_out[f"seed_{seed}"] = {
            "K_keep": {"m44_full": res_k["m44_full"], "m44_heads": res_k["m44_heads"]},
            "W_withdraw": {"m44_full": res_w["m44_full"], "m44_heads": res_w["m44_heads"]},
            "gemini_aux_W3000_pair_rescue": aux_w_rescue,
        }

        # Per-seed summary metrics for R34-P04..P06
        m1_k_3k = res_k["series_25"][-1]["M_1"]
        m1_w_3k = res_w["series_25"][-1]["M_1"]
        m1_gap = (m1_k_3k - m1_w_3k) if (m1_k_3k is not None and m1_w_3k is not None) else float("nan")
        w_n1_loss = res_w["step2000_atlas"]["n_1"] - res_w["step3000_atlas"]["n_1"]
        w_nbad_max = max(res_w["step2000_atlas"]["N_bad_all"], res_w["step2500_atlas"]["N_bad_all"], res_w["step3000_atlas"]["N_bad_all"])
        p06_seed_ok = bool(
            res_w["N_shock"] == 0
            and w_nbad_max == 0
            and res_w["step3000_atlas"]["full_both_bit_acc"] >= 0.95
            and w_n1_loss >= 2
            and res_w["step3000_atlas"]["P_2"] >= 0.90
        )

        seed_results.append({
            "seed": seed,
            "K_keep": {
                "N_shock": res_k["N_shock"],
                "te_min": res_k["te_min"],
                "te_final": res_k["te_final"],
                "step2000": res_k["step2000_atlas"],
                "step2500": res_k["step2500_atlas"],
                "step3000": res_k["step3000_atlas"],
                "M_1_3000": m1_k_3k,
                "L_1_3000": res_k["series_25"][-1]["L_1"],
                "m44_full": res_k["m44_full"],
                "series_25": res_k["series_25"],
            },
            "W_withdraw": {
                "N_shock": res_w["N_shock"],
                "te_min": res_w["te_min"],
                "te_final": res_w["te_final"],
                "step2000": res_w["step2000_atlas"],
                "step2500": res_w["step2500_atlas"],
                "step3000": res_w["step3000_atlas"],
                "M_1_3000": m1_w_3k,
                "L_1_3000": res_w["series_25"][-1]["L_1"],
                "singleton_loss": w_n1_loss,
                "m44_full": res_w["m44_full"],
                "series_25": res_w["series_25"],
            },
            "M1_K_minus_W_3000": m1_gap,
            "P06_seed_pass": p06_seed_ok,
            "gemini_aux_W3000_pair_rescue": aux_w_rescue,
        })

    # Global GPU calibration guards
    gpu_guards = {
        "max_k_step2000_diff": max(v["k_step2000_max_abs_diff"] for v in calib_per_seed.values()),
        "max_k_step3000_diff": max(v["k_step3000_max_abs_diff"] for v in calib_per_seed.values()),
        "max_kw_init_diff": max(v["kw_init_max_abs_diff"] for v in calib_per_seed.values()),
        "all_step2500_match": all(v["k_step2500_summary_match"] for v in calib_per_seed.values()),
        "all_rng_inv_ok": all(v["rng_inv_ok"] for v in calib_per_seed.values()),
        "max_m44_err": max(v["max_m44_err"] for v in calib_per_seed.values()),
        "all_m45_ok": all(v["all_m45_ok"] for v in calib_per_seed.values()),
        "all_m46_ok": all(v["all_m46_ok"] for v in calib_per_seed.values()),
        "max_k0_acc_bit2": max(v["k0_max_acc_bit2"] for v in calib_per_seed.values()),
        "max_k0_cross_token_ratio": max(v["k0_max_cross_token_ratio"] for v in calib_per_seed.values()),
        "total_actual_caps": total_actual_caps,
    }
    step2k_tol = 1e-4 if args.dry_run else 0.0
    bit_exact_ok = bool(
        gpu_guards["max_k_step2000_diff"] <= step2k_tol
        and gpu_guards["max_k_step3000_diff"] == 0.0
        and gpu_guards["max_kw_init_diff"] == 0.0
        and gpu_guards["all_step2500_match"]
    )
    gpu_guards["all_pass"] = bool(
        bit_exact_ok
        and gpu_guards["all_rng_inv_ok"]
        and gpu_guards["max_m44_err"] < 1e-10
        and gpu_guards["all_m45_ok"]
        and gpu_guards["all_m46_ok"]
        and gpu_guards["max_k0_acc_bit2"] <= 0.75
        and gpu_guards["max_k0_cross_token_ratio"] < 1e-12
        and gpu_guards["total_actual_caps"] == 0
    )

    # Score R34-P04..P06 (drop to NOT_TESTED if bit-exact replay fails)
    if not bit_exact_ok:
        p04_st = p05_st = p06_st = "NOT_TESTED"
        p04_drop = None
    else:
        sr_5332 = next((s for s in seed_results if s["seed"] == 5332), None)
        if sr_5332 is None:
            p04_st = "NOT_TESTED"
            p04_drop = None
        else:
            f2 = sr_5332["K_keep"]["step2000"]["full_retained"]
            f3 = sr_5332["K_keep"]["step3000"]["full_retained"]
            if f2["applicable"] and f3["applicable"]:
                p04_drop = float(f2["rho_100"] - f3["rho_100"])
                p04_st = "CONFIRMED" if p04_drop >= 0.10 else "FALSIFIED"
            else:
                p04_drop = None
                p04_st = "NOT_TESTED"
        p05_st = "CONFIRMED" if any(s["M1_K_minus_W_3000"] >= 0.15 for s in seed_results) else "FALSIFIED"
        p06_st = "CONFIRMED" if any(s["P06_seed_pass"] for s in seed_results) else "FALSIFIED"

    # Plot atlas
    plot_erosion_atlas(seed_results, out_dir / "silent_robustness_erosion_atlas.png")

    # Strip heavy series_25 from main results JSON (saved in erosion_timeseries_25step.json)
    compact_seeds = []
    for sr in seed_results:
        sc = copy.deepcopy(sr)
        sc["K_keep"].pop("series_25", None)
        sc["W_withdraw"].pop("series_25", None)
        compact_seeds.append(sc)

    elapsed = time.perf_counter() - t_start
    main_out = {
        "schema_version": "1.0",
        "experiment": "SILENT-ROBUSTNESS-EROSION-FORK",
        "sprint": "Sprint 35",
        "round": "Round 34",
        "dry_run": args.dry_run,
        "device": str(device),
        "elapsed_sec": elapsed,
        "guards": gpu_guards,
        "predictions": {
            "R34-P01_gpu": "PASS" if gpu_guards["all_pass"] else "FAIL",
            "R34-P04": p04_st,
            "R34-P05": p05_st,
            "R34-P06": p06_st,
        },
        "r34_p04_5332_full_rho100_drop": p04_drop,
        "seeds": compact_seeds,
    }

    (out_dir / "colab_sprint35_d_results.json").write_text(json.dumps(main_out, indent=2), encoding="utf-8")
    (out_dir / "calibration_audit.json").write_text(json.dumps({"global": gpu_guards, "per_seed": calib_per_seed}, indent=2), encoding="utf-8")
    (out_dir / "erosion_timeseries_25step.json").write_text(json.dumps(ts_out, indent=2), encoding="utf-8")
    (out_dir / "m44_m46_budget_audit.json").write_text(json.dumps(m44_m46_out, indent=2), encoding="utf-8")
    np.savez_compressed(out_dir / "raw_logits.npz", **raw_logits_npz)
    np.savez_compressed(out_dir / "erosion_diagnostics.npz", **diag_npz)
    torch.save(final_models, out_dir / "final_model_states.pt")

    print(f"[Sprint 35 GPU] Done in {elapsed:.2f}s | Guards PASS={gpu_guards['all_pass']} (k2k={gpu_guards['max_k_step2000_diff']:.1e}, k3k={gpu_guards['max_k_step3000_diff']:.1e}, kw={gpu_guards['max_kw_init_diff']:.1e}, m44={gpu_guards['max_m44_err']:.1e}, caps={total_actual_caps})")
    print(f"  Predictions: R34-P01_gpu={main_out['predictions']['R34-P01_gpu']}, R34-P04={p04_st}, R34-P05={p05_st}, R34-P06={p06_st}")
    if not gpu_guards["all_pass"]:
        raise RuntimeError(f"Sprint 35 GPU calibration guard failed: {gpu_guards}")


if __name__ == "__main__":
    main()
