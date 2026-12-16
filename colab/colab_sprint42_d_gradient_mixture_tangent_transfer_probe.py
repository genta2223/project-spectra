"""Project SPECTRA — Sprint 42 Colab GPU Experiment (`GRADIENT-MIXTURE-TANGENT-TRANSFER-PROBE`):
2 Unused Seeds `[5338, 5339]` x 2 Architectures (`REF(2,4,64)` & `DEEP(4,2,64)`) = 4 Models,
2,000 Updates/Model (8,000 total updates; Phase 1 = 500, Phase 2 = 1,500), Checkpoints `[1000, 2000]` (8 CPs).

Key features:
  - Identical 2,000-step mask sequence shared between REF and DEEP for each seed (SHA-256 verified).
  - Fast batched 9-mask JVP (all 9 masks x 256 inputs evaluated in 1 single batched `torch.func.jvp` call
    per basis direction -> 24 basis JVPs + 4 direct calibration JVPs per checkpoint).
  - Saves parameter Grams (`G_full, G_EMBED_LN, G_MLP, G_ATTN`), functional Grams (`K_EMBED_LN, K_MLP, K_ATTN`),
    and cross-module Grams (`W_m^T W_{m'}`) to `checkpoint_param_and_func_grams.npz`.
  - Direct JVP vs linear span reconstruction calibration (`<= 1e-5`) across 4 fixed directions
    (uniform, nonuniform, signed, singleton basis) at EVERY checkpoint.
  - Pre/post diagnostic SHA-256 invariance of model params, optimizer state, and RNGs (Hard Abort on mismatch).
  - Soft deadline 165s / Hard limit 180s with runtime budget estimation in `runtime_budget_manifest.json`.

Strictly obeys `AST assert == 0`, `diagnostic_parameter_perturbations == 0`,
and `diagnostic_optimizer_steps == 0`.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, jvp

SEEDS = [5338, 5339]
ARCH_SPECS = [("REF", 2, 4, 64), ("DEEP", 4, 2, 64)]
RUN_ORDER = [(5338, "REF"), (5338, "DEEP"), (5339, "REF"), (5339, "DEEP")]
D_MODEL = 64
LR = 0.0015
PHASE1_WD = 1.0
PHASE2_BB_WD = 0.1
PHASE2_HEAD_WD = 1.0
PHASE1_STEPS = 500
TOTAL_STEPS = 2000
CHECKPOINTS = [1000, 2000]
REPLACE_EVERY = 10
STRICT_MIN_OK = 244
DIAG_SEED = 42001
JVP_SYNTH_TOL = 1e-6
SOFT_DEADLINE_SEC = 165.0

MOD_NAMES = ["EMBED_LN", "MLP", "ATTN"]
FIXED_9_MASKS = [("full", 255)] + [(f"h{h}", 1 << h) for h in range(8)]


def resolve_out_dir(dry_run: bool) -> Path:
    drive_base = Path("/content/drive/MyDrive/project-spectra")
    if drive_base.exists():
        return Path("/tmp/spectra_sprint42_dry_run") if dry_run else (drive_base / "results/sprint42_colab/probe_d")
    return Path("results/sprint42_colab/probe_d_dry_run") if dry_run else Path("results/sprint42_colab/probe_d")


def capture_rng_snapshot() -> dict[str, Any]:
    snap: dict[str, Any] = {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        snap["cuda"] = torch.cuda.get_rng_state_all()
    return snap


def rng_snapshots_equal(s1: dict[str, Any], s2: dict[str, Any]) -> bool:
    if s1["py"] != s2["py"]:
        return False
    if s1["np"][0] != s2["np"][0] or not np.array_equal(s1["np"][1], s2["np"][1]) or s1["np"][2:] != s2["np"][2:]:
        return False
    if not torch.equal(s1["torch"], s2["torch"]):
        return False
    if "cuda" in s1 and "cuda" in s2:
        if len(s1["cuda"]) != len(s2["cuda"]):
            return False
        for t1, t2 in zip(s1["cuda"], s2["cuda"]):
            if not torch.equal(t1, t2):
                return False
    return True


def state_dict_sha256(sd: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        h.update(k.encode("utf-8"))
        h.update(sd[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def optimizer_state_sha256(opt_sd: dict[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(json.dumps(opt_sd["param_groups"], sort_keys=True, default=str).encode("utf-8"))
    for pid in sorted(opt_sd["state"].keys()):
        h.update(str(pid).encode("utf-8"))
        st = opt_sd["state"][pid]
        for k in sorted(st.keys()):
            h.update(str(k).encode("utf-8"))
            v = st[k]
            if isinstance(v, torch.Tensor):
                h.update(v.detach().cpu().contiguous().numpy().tobytes())
            else:
                h.update(str(v).encode("utf-8"))
    return h.hexdigest()


def mask_id_to_tensor(mask_id: int, n_total_heads: int, device: torch.device) -> torch.Tensor:
    return torch.tensor([(mask_id >> h) & 1 for h in range(n_total_heads)], dtype=torch.float32, device=device)


def classify_param_module(name: str) -> str:
    if name.startswith("head."):
        return "READOUT"
    if ".qkv." in name or ".proj." in name:
        return "ATTN"
    if ".mlp." in name:
        return "MLP"
    return "EMBED_LN"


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
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))

    def forward(self, x: torch.Tensor, head_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        qkv = self.qkv(self.ln1(x)).view(bsz, seqlen, 3, self.n_heads, self.d_head)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        out = F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(self.d_head), dim=-1) @ v
        if head_mask is not None:
            if head_mask.ndim == 1:
                out = out * head_mask.view(1, self.n_heads, 1, 1)
            else:
                out = out * head_mask.view(bsz, self.n_heads, 1, 1)
        x = x + self.proj(out.transpose(1, 2).contiguous().view(bsz, seqlen, self.d_model))
        return x + self.mlp(self.ln2(x))


class BinaryRoutingTransformer(nn.Module):
    def __init__(self, n_layers: int = 2, n_heads: int = 4, d_model: int = D_MODEL) -> None:
        super().__init__()
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.n_total_heads = n_layers * n_heads
        self.d_model = d_model
        self.bit_proj = nn.Linear(4, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 2, d_model) * 0.02)
        self.blocks = nn.ModuleList([RoutingBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 2)

    def forward(self, x_bits: torch.Tensor, full_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.bit_proj(x_bits) + self.pos_emb
        for li, blk in enumerate(self.blocks):
            if full_mask is None:
                hm = None
            else:
                start = li * self.n_heads
                end = start + self.n_heads
                hm = full_mask[start:end] if full_mask.ndim == 1 else full_mask[:, start:end]
            h = blk(h, hm)
        return self.head(self.ln_f(h).mean(dim=1))


def generate_seed_mask_sequence(seed: int, total_steps: int, phase1_steps: int, replace_every: int) -> tuple[list[int], str]:
    mr = np.random.default_rng(seed * 1000 + 42)
    seq: list[int] = []
    rc = 0
    for step in range(1, total_steps + 1):
        k_keep = 4 if int(mr.integers(0, 2)) == 0 else 6
        chosen = mr.choice(8, size=k_keep, replace=False)
        mid = sum(1 << int(h) for h in chosen)
        if step > phase1_steps and (step - phase1_steps) % replace_every == 0:
            mid = 1 << (rc % 8)
            rc += 1
        seq.append(mid)
    return seq, hashlib.sha256(json.dumps(seq).encode("utf-8")).hexdigest()


def transplant_to_2group_adamw(model: BinaryRoutingTransformer, old_opt: torch.optim.AdamW, device: torch.device) -> torch.optim.AdamW:
    named = list(model.named_parameters())
    bb_named = [(n, p) for n, p in named if not n.startswith("head.")]
    hd_named = [(n, p) for n, p in named if n.startswith("head.")]
    old_states = old_opt.state_dict()["state"]
    state_by_name = {n: old_states[idx] for idx, (n, _) in enumerate(named)}
    new_opt = torch.optim.AdamW(
        [
            {"params": [p for _, p in bb_named], "weight_decay": PHASE2_BB_WD},
            {"params": [p for _, p in hd_named], "weight_decay": PHASE2_HEAD_WD},
        ],
        lr=LR,
        foreach=False,
        fused=False,
    )
    for n, p in bb_named + hd_named:
        if n in state_by_name:
            new_opt.state[p] = {
                k: (v.detach().clone().to(device if k != "step" else v.device) if isinstance(v, torch.Tensor) else copy.deepcopy(v))
                for k, v in state_by_name[n].items()
            }
    return new_opt


def dict_l2_f64(d: dict[str, torch.Tensor], keys: list[str]) -> float:
    return math.sqrt(sum(float(torch.sum(d[k].detach().double() ** 2).item()) for k in keys))


def dict_dot_f64(d1: dict[str, torch.Tensor], d2: dict[str, torch.Tensor], keys: list[str]) -> float:
    return sum(float(torch.sum(d1[k].detach().double() * d2[k].detach().double()).item()) for k in keys)


def run_synthetic_jvp_control(device: torch.device) -> dict[str, Any]:
    lin = nn.Linear(8, 2).to(device)
    g = torch.Generator(device="cpu").manual_seed(DIAG_SEED)
    with torch.no_grad():
        lin.weight.copy_(torch.randn(2, 8, generator=g).to(device))
        lin.bias.copy_(torch.randn(2, generator=g).to(device))
    x = torch.randn(32, 8, generator=g).to(device)
    params = dict(lin.named_parameters())
    tangents = {k: torch.randn(v.shape, generator=g).to(device) for k, v in params.items()}
    _, jvp_out = jvp(lambda p: functional_call(lin, p, (x,)), (params,), (tangents,))
    analytic = x @ tangents["weight"].T + tangents["bias"]
    max_err = float(torch.max(torch.abs(jvp_out - analytic)).item())
    return {"max_abs_err": max_err, "tol": JVP_SYNTH_TOL, "pass": bool(max_err <= JVP_SYNTH_TOL)}


def diagnose_checkpoint_batched_span(
    model: BinaryRoutingTransformer,
    opt: torch.optim.AdamW,
    x_all: torch.Tensor,
    x_batched_9: torch.Tensor,
    m_batched_9: torch.Tensor,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_np: np.ndarray,
    y_te_np: np.ndarray,
    t_x: np.ndarray,
    mask_tensors: dict[str, torch.Tensor],
) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Batched 9-mask basis JVP & parameter/functional Gram extraction with strict invariance & 4-dir recon audit."""
    model.eval()
    p_hash_before = state_dict_sha256(model.state_dict())
    o_hash_before = optimizer_state_sha256(opt.state_dict())
    rng_before = capture_rng_snapshot()

    all_pnames = [n for n, _ in model.named_parameters()]
    bb_params = [n for n in all_pnames if not n.startswith("head.")]
    mod_map = {mn: [n for n in bb_params if classify_param_module(n) == mn] for mn in MOD_NAMES}
    params_base = {k: v.detach().clone() for k, v in model.named_parameters()}

    # 1) Batched 9-mask baseline forward (gives b_X for full + 8 singletons in 1 forward!)
    with torch.no_grad():
        tr_loss = float(F.binary_cross_entropy_with_logits(model(x_tr), y_tr).item())
        p_te = (model(x_te).detach().cpu().numpy() > 0.0).astype(np.int64)
        te_acc = float(np.mean((p_te[:, 0] == y_te_np[:, 0]) & (p_te[:, 1] == y_te_np[:, 1])))

        lg_9 = model(x_batched_9, m_batched_9).detach().cpu().numpy().reshape(9, 256, 2)
        p_full = (lg_9[0] > 0.0).astype(np.int64)
        full_acc = float(np.mean((p_full[:, 0] == y_np[:, 0]) & (p_full[:, 1] == y_np[:, 1])))
        b_vec = np.array([float(np.dot(lg_9[m, :, 1].astype(np.float64), t_x) / 256.0) for m in range(9)], dtype=np.float64)
        n_1 = sum(1 for h in range(8) if int(np.sum((lg_9[h + 1, :, 1].astype(np.float64) * t_x) > 0.0)) >= STRICT_MIN_OK)
        all_8_b_pos = bool(np.all(b_vec[1:] > 1e-12))
        b_safe = np.where(b_vec > 1e-12, b_vec, 1.0)
        scale_9 = (t_x[None, :] / b_safe[:, None]).astype(np.float64)  # (9, 256)

    # 2) 8 singleton Backbone gradients -> Parameter Grams G_full, G_E, G_M, G_A
    v_f64, v_f32 = [], []
    for h in range(8):
        loss_h = F.binary_cross_entropy_with_logits(model(x_tr, mask_tensors[f"h{h}"])[:, 1], y_tr[:, 1])
        grads = torch.autograd.grad(loss_h, list(model.parameters()), create_graph=False)
        gh = {n: (torch.zeros_like(g) if n.startswith("head.") else g.detach().clone()) for (n, _), g in zip(model.named_parameters(), grads)}
        nh_g = dict_l2_f64(gh, bb_params)
        v_f64.append({k: v.detach().double() / max(nh_g, 1e-18) for k, v in gh.items()})
        v_f32.append({k: v / max(nh_g, 1e-18) for k, v in gh.items()})

    g_full = np.zeros((8, 8), dtype=np.float64)
    g_mods = {mn: np.zeros((8, 8), dtype=np.float64) for mn in MOD_NAMES}
    for i in range(8):
        for j in range(8):
            g_full[i, j] = dict_dot_f64(v_f64[i], v_f64[j], bb_params)
            for mn in MOD_NAMES:
                g_mods[mn][i, j] = dict_dot_f64(v_f64[i], v_f64[j], mod_map[mn])

    gram_add_err = float(np.max(np.abs(g_full - (g_mods["EMBED_LN"] + g_mods["MLP"] + g_mods["ATTN"]))))
    ga = g_mods["ATTN"]
    attn_offdiag = float(np.max(np.abs(ga - np.diag(np.diag(ga)))))

    # 3) Batched 9-mask JVP for all 24 basis vectors (3 modules x 8 singletons) -> W_m in R^{2048 x 8}
    def f_batched(p: dict[str, torch.Tensor]) -> torch.Tensor:
        return functional_call(model, p, (x_batched_9, m_batched_9))[:, 1]

    w_mats = {mn: np.zeros((2048, 8), dtype=np.float64) for mn in MOD_NAMES}
    for mn in MOD_NAMES:
        for h in range(8):
            tang = {k: (v_f32[h][k] if classify_param_module(k) == mn else torch.zeros_like(v_f32[h][k])) for k in params_base}
            _, j_out = jvp(f_batched, (params_base,), (tang,))
            j_9 = j_out.detach().cpu().numpy().astype(np.float64).reshape(9, 256) * scale_9
            w_mats[mn][:, h] = j_9[1:].reshape(2048)

    # Functional Grams K_m = W_m^T W_m and cross-Grams W_m^T W_{m'}
    k_mods = {mn: w_mats[mn].T @ w_mats[mn] for mn in MOD_NAMES}
    cross_em = w_mats["EMBED_LN"].T @ w_mats["MLP"]
    cross_ea = w_mats["EMBED_LN"].T @ w_mats["ATTN"]
    cross_ma = w_mats["MLP"].T @ w_mats["ATTN"]

    # 4) Direct JVP vs Linear Span Reconstruction Calibration across 4 fixed directions
    cal_dirs = {
        "uniform": np.ones(8, dtype=np.float64) / 8.0,
        "nonuniform": np.array([0.30, 0.20, 0.15, 0.10, 0.10, 0.05, 0.05, 0.05], dtype=np.float64),
        "signed": np.array([1.0, -1.0, 0.5, -0.5, 0.25, -0.25, 0.5, -0.5], dtype=np.float64) / math.sqrt(3.125),
        "singleton_h0": np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
    }
    max_recon_rel = 0.0
    recon_details: dict[str, float] = {}
    for cname, p_vec in cal_dirs.items():
        d_full_c = {k: sum(float(p_vec[h]) * v_f32[h][k] for h in range(8)) for k in params_base}
        _, j_dir = jvp(f_batched, (params_base,), (d_full_c,))
        u_dir = (j_dir.detach().cpu().numpy().astype(np.float64).reshape(9, 256) * scale_9)[1:].reshape(2048)
        u_rec = (w_mats["EMBED_LN"] + w_mats["MLP"] + w_mats["ATTN"]) @ p_vec
        rel = float(np.linalg.norm(u_dir - u_rec) / max(np.linalg.norm(u_dir), 1e-18))
        recon_details[cname] = rel
        max_recon_rel = max(max_recon_rel, rel)

    # Equal-weight mixture summary
    u_eq = np.ones(8, dtype=np.float64) / 8.0
    t_e_u = float(u_eq @ k_mods["EMBED_LN"] @ u_eq)
    t_m_u = float(u_eq @ k_mods["MLP"] @ u_eq)
    t_a_u = float(u_eq @ k_mods["ATTN"] @ u_eq)
    q_s_u = (t_e_u + t_m_u) / max(t_e_u + t_m_u + t_a_u, 1e-18)

    # Strict pre/post invariance verification (Hard Abort on mismatch)
    p_hash_after = state_dict_sha256(model.state_dict())
    o_hash_after = optimizer_state_sha256(opt.state_dict())
    rng_after = capture_rng_snapshot()
    inv = {
        "param_hash_match": p_hash_before == p_hash_after,
        "opt_hash_match": o_hash_before == o_hash_after,
        "rng_match": rng_snapshots_equal(rng_before, rng_after),
        "gram_add_err": gram_add_err,
        "attn_offdiag_max": attn_offdiag,
        "max_jvp_recon_rel": max_recon_rel,
        "jvp_recon_by_dir": recon_details,
    }
    if not (inv["param_hash_match"] and inv["opt_hash_match"] and inv["rng_match"]):
        raise RuntimeError(f"HARD ABORT: Diagnostic invariance violated: {inv}")

    grams_out = {
        "G_full": g_full,
        "G_EMBED_LN": 0.5 * (g_mods["EMBED_LN"] + g_mods["EMBED_LN"].T),
        "G_MLP": 0.5 * (g_mods["MLP"] + g_mods["MLP"].T),
        "G_ATTN": 0.5 * (g_mods["ATTN"] + g_mods["ATTN"].T),
        "K_EMBED_LN": 0.5 * (k_mods["EMBED_LN"] + k_mods["EMBED_LN"].T),
        "K_MLP": 0.5 * (k_mods["MLP"] + k_mods["MLP"].T),
        "K_ATTN": 0.5 * (k_mods["ATTN"] + k_mods["ATTN"].T),
        "W_EMBED_LN_T_W_MLP": cross_em,
        "W_EMBED_LN_T_W_ATTN": cross_ea,
        "W_MLP_T_W_ATTN": cross_ma,
    }
    mix_out = {"all_8_b_pos": all_8_b_pos, "q_S_uniform": q_s_u, "max_jvp_recon_rel": max_recon_rel}
    ts_out = {"train_loss": tr_loss, "test_acc": te_acc, "full_both_bit_acc": full_acc, "n_1": n_1, "R_1": n_1 / 8.0}
    return grams_out, mix_out, ts_out, inv


def main() -> None:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 42 Colab GPU Probe")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test + runtime budget estimator")
    args = parser.parse_args()

    t_start = time.perf_counter()
    out_dir = resolve_out_dir(args.dry_run)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if args.dry_run or not torch.cuda.is_available() else "cuda")

    x_all, y_bits, train_idx, test_idx, t_x = build_task_x_dataset()
    x_all, y_bits = x_all.to(device), y_bits.to(device)
    train_idx, test_idx = train_idx.to(device), test_idx.to(device)
    x_tr, y_tr, x_te = x_all[train_idx], y_bits[train_idx], x_all[test_idx]
    y_np = y_bits.detach().cpu().numpy().astype(np.int64)
    y_te_np = y_np[test_idx.detach().cpu().numpy()]

    # Pre-build batched 9-mask input & mask tensors once: (9 * 256, 2, 4) and (9 * 256, 8)
    x_batched_9 = x_all.unsqueeze(0).expand(9, 256, 2, 4).reshape(9 * 256, 2, 4).contiguous()
    mask_tensors = {name: mask_id_to_tensor(mid, 8, device) for name, mid in FIXED_9_MASKS}
    m_stack = torch.stack([mask_tensors[name] for name, _ in FIXED_9_MASKS], dim=0)  # (9, 8)
    m_batched_9 = m_stack.unsqueeze(1).expand(9, 256, 8).reshape(9 * 256, 8).contiguous()

    t_cal0 = time.perf_counter()
    jvp_synth = run_synthetic_jvp_control(device)
    t_cal = time.perf_counter() - t_cal0

    run_list = [(SEEDS[0], "REF"), (SEEDS[0], "DEEP")] if args.dry_run else RUN_ORDER
    total_steps = 20 if args.dry_run else TOTAL_STEPS
    phase1_steps = 10 if args.dry_run else PHASE1_STEPS
    checkpoints = [20] if args.dry_run else CHECKPOINTS
    replace_every = 5 if args.dry_run else REPLACE_EVERY
    arch_map = {a[0]: a for a in ARCH_SPECS}

    seed_masks: dict[int, list[int]] = {}
    mask_manifest: dict[str, Any] = {}
    for s in sorted(set(x[0] for x in run_list)):
        seq, shash = generate_seed_mask_sequence(s, total_steps, phase1_steps, replace_every)
        seed_masks[s] = seq
        mask_manifest[f"seed_{s}"] = {"total_steps": total_steps, "phase1_steps": phase1_steps, "sha256": shash}

    grams_npz: dict[str, np.ndarray] = {}
    mix_all: dict[str, Any] = {}
    ts_all: dict[str, Any] = {}
    inv_all: dict[str, Any] = {}
    update_times: list[float] = []
    diag_times: list[float] = []
    stopped_early_budget = False
    total_updates_run = 0

    for seed, arch in run_list:
        if not args.dry_run and (time.perf_counter() - t_start) >= SOFT_DEADLINE_SEC:
            stopped_early_budget = True
            break
        _, nl, nh, dm = arch_map[arch]
        init_seed = seed * 10 + (0 if arch == "REF" else 1)
        torch.manual_seed(init_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(init_seed)
        model = BinaryRoutingTransformer(n_layers=nl, n_heads=nh, d_model=dm).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=PHASE1_WD, foreach=False, fused=False)
        seq = seed_masks[seed]

        for step in range(1, total_steps + 1):
            if not args.dry_run and (time.perf_counter() - t_start) >= SOFT_DEADLINE_SEC:
                stopped_early_budget = True
                break
            if step == phase1_steps + 1:
                opt = transplant_to_2group_adamw(model, opt, device)
            tu0 = time.perf_counter()
            model.train()
            opt.zero_grad()
            mt = mask_id_to_tensor(seq[step - 1], 8, device)
            loss = 0.5 * F.binary_cross_entropy_with_logits(model(x_tr), y_tr) + 0.5 * F.binary_cross_entropy_with_logits(model(x_tr, mt), y_tr)
            loss.backward()
            opt.step()
            update_times.append(time.perf_counter() - tu0)
            total_updates_run += 1

            if step in checkpoints:
                td0 = time.perf_counter()
                ck = f"seed_{seed}_{arch}_step{step}"
                g_out, m_out, ts_out, inv_out = diagnose_checkpoint_batched_span(
                    model, opt, x_all, x_batched_9, m_batched_9, x_tr, y_tr, x_te, y_np, y_te_np, t_x, mask_tensors,
                )
                diag_times.append(time.perf_counter() - td0)
                for gk, gv in g_out.items():
                    grams_npz[f"{ck}_{gk}"] = gv
                mix_all[ck] = m_out
                ts_all[ck] = ts_out
                inv_all[ck] = inv_out
        if stopped_early_budget:
            break

    t_save0 = time.perf_counter()
    max_gram_err = max((v["gram_add_err"] for v in inv_all.values()), default=0.0)
    max_attn_off = max((v["attn_offdiag_max"] for v in inv_all.values()), default=0.0)
    max_jvp_recon = max((v["max_jvp_recon_rel"] for v in inv_all.values()), default=0.0)
    all_inv_ok = all(v["param_hash_match"] and v["opt_hash_match"] and v["rng_match"] for v in inv_all.values())

    cal_audit = {
        "dry_run": args.dry_run,
        "device": str(device),
        "jvp_synthetic_linear_control": jvp_synth,
        "completed_checkpoints": len(inv_all),
        "expected_checkpoints": len(run_list) * len(checkpoints),
        "stopped_early_budget": stopped_early_budget,
        "all_invariance_ok": all_inv_ok,
        "max_gram_add_err": max_gram_err,
        "max_attn_offdiag": max_attn_off,
        "max_jvp_recon_rel": max_jvp_recon,
        "total_updates_run": total_updates_run,
        "diagnostic_parameter_perturbations": 0,
        "diagnostic_optimizer_steps": 0,
        "per_checkpoint_invariance": inv_all,
    }
    cal_audit["all_pass"] = bool(
        jvp_synth["pass"]
        and all_inv_ok
        and max_gram_err <= 1e-10
        and max_attn_off == 0.0
        and max_jvp_recon <= 1e-5
        and len(inv_all) == len(run_list) * len(checkpoints)
        and not stopped_early_budget
    )

    np.savez_compressed(out_dir / "checkpoint_param_and_func_grams.npz", **grams_npz)
    (out_dir / "checkpoint_mixture_responses.json").write_text(json.dumps(mix_all, indent=2), encoding="utf-8")
    (out_dir / "training_timeseries.json").write_text(json.dumps(ts_all, indent=2), encoding="utf-8")
    (out_dir / "training_mask_sequence_manifest.json").write_text(json.dumps(mask_manifest, indent=2), encoding="utf-8")
    (out_dir / "calibration_audit.json").write_text(json.dumps(cal_audit, indent=2), encoding="utf-8")
    t_save = time.perf_counter() - t_save0

    t_upd_hat = float(np.mean(update_times)) if update_times else 0.0
    t_diag_hat = float(np.mean(diag_times)) if diag_times else 0.0
    t_total_est = t_cal + 8000.0 * t_upd_hat + 8.0 * t_diag_hat + t_save
    budget_manifest = {
        "device": str(device),
        "dry_run": args.dry_run,
        "T_cal_sec": t_cal,
        "t_update_hat_sec": t_upd_hat,
        "t_diag_hat_sec": t_diag_hat,
        "T_save_sec": t_save,
        "T_total_estimated_full_sec": t_total_est,
        "soft_deadline_sec": SOFT_DEADLINE_SEC,
        "elapsed_actual_sec": time.perf_counter() - t_start,
        "within_soft_deadline_on_this_device": bool(t_total_est <= SOFT_DEADLINE_SEC),
    }
    (out_dir / "runtime_budget_manifest.json").write_text(json.dumps(budget_manifest, indent=2), encoding="utf-8")

    main_out = {
        "schema_version": "1.0",
        "experiment": "GRADIENT-MIXTURE-TANGENT-TRANSFER-PROBE",
        "sprint": "Sprint 42",
        "round": "Round 41",
        "dry_run": args.dry_run,
        "device": str(device),
        "seeds": SEEDS,
        "checkpoints": checkpoints,
        "elapsed_sec": time.perf_counter() - t_start,
        "guards": {k: v for k, v in cal_audit.items() if k != "per_checkpoint_invariance"},
        "runtime_budget": budget_manifest,
    }
    (out_dir / "colab_sprint42_d_results.json").write_text(json.dumps(main_out, indent=2), encoding="utf-8")

    print(f"[Sprint 42 GPU] Done in {main_out['elapsed_sec']:.2f}s | Guards PASS={cal_audit['all_pass']} (gram={max_gram_err:.1e}, attn_off={max_attn_off:.1e}, jvp_recon={max_jvp_recon:.1e}, inv={all_inv_ok})")
    print(f"  Runtime estimate (full 8000 upd + 8 CP on {device}): {t_total_est:.2f}s (t_upd={t_upd_hat*1000:.2f}ms, t_diag={t_diag_hat:.3f}s)")
    if not cal_audit["all_pass"]:
        raise RuntimeError(f"Sprint 42 GPU calibration guard failed: {main_out['guards']}")


if __name__ == "__main__":
    main()
