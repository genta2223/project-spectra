"""Project SPECTRA — Sprint 41 Colab GPU Experiment (`FORMATION-TRAJECTORY-DECOUPLING-PROBE`):
3 Unused Seeds `[5335, 5336, 5337]` on `REF (2L x 4H = 8H, d_model=64)` over 2,000 Updates/Model
(6,000 total updates), with Checkpoints at Steps `[500, 1000, 2000]` (9 instances).

Critical protocol invariants:
  - Step 500 is diagnosed IMMEDIATELY after Step 500 update and BEFORE Phase 1 -> Phase 2
    optimizer 2-group transition (identical LR/WD/transplant protocol to Sprint 40).
  - Pre/post diagnostic SHA-256 hashes of model parameters, optimizer state, and Python/NumPy/PyTorch
    RNG states are verified for bit-exact invariance at EVERY checkpoint (Hard Abort on mismatch).
  - Fixed 9-mask set (full + 8 singletons) used identically across all 9 checkpoints for Gram & JVP.
    Step 2000 auxiliary 38-mask evaluation is saved strictly under `auxiliary_38mask`.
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

SEEDS = [5335, 5336, 5337]
N_LAYERS = 2
N_HEADS = 4
D_MODEL = 64
LR = 0.0015
PHASE1_WD = 1.0
PHASE2_BB_WD = 0.1
PHASE2_HEAD_WD = 1.0
PHASE1_STEPS = 500
TOTAL_STEPS = 2000
CHECKPOINTS = [500, 1000, 2000]
REPLACE_EVERY = 10
STRICT_MIN_OK = 244
DIAG_SEED = 41001
JVP_SYNTH_TOL = 1e-6
SOFT_DEADLINE_SEC = 165.0

MOD_NAMES = ["EMBED_LN", "MLP", "ATTN"]
FIXED_9_MASKS = [("full", 255)] + [(f"h{h}", 1 << h) for h in range(8)]
AUX_38_MASKS = (
    [("empty", 0), ("full", 255)]
    + [(f"h{h}", 1 << h) for h in range(8)]
    + [(f"h{i}_h{j}", (1 << i) | (1 << j)) for i in range(8) for j in range(i + 1, 8)]
)
POPCOUNT_8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)


def resolve_out_dir(dry_run: bool) -> Path:
    drive_base = Path("/content/drive/MyDrive/project-spectra")
    if drive_base.exists():
        return Path("/tmp/spectra_sprint41_dry_run") if dry_run else (drive_base / "results/sprint41_colab/probe_d")
    return Path("results/sprint41_colab/probe_d_dry_run") if dry_run else Path("results/sprint41_colab/probe_d")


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
            out = out * head_mask.view(1, self.n_heads, 1, 1)
        x = x + self.proj(out.transpose(1, 2).contiguous().view(bsz, seqlen, self.d_model))
        return x + self.mlp(self.ln2(x))


class BinaryRoutingTransformer(nn.Module):
    def __init__(self, n_layers: int = N_LAYERS, n_heads: int = N_HEADS, d_model: int = D_MODEL) -> None:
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
                hm = full_mask[start:end]
            h = blk(h, hm)
        return self.head(self.ln_f(h).mean(dim=1))


def generate_seed_mask_sequence(seed: int, total_steps: int, phase1_steps: int, replace_every: int) -> tuple[list[int], str]:
    mr = np.random.default_rng(seed * 1000 + 41)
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


def diagnose_checkpoint_9mask(
    model: BinaryRoutingTransformer,
    opt: torch.optim.AdamW,
    x_all: torch.Tensor,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_np: np.ndarray,
    y_te_np: np.ndarray,
    t_x: np.ndarray,
    mask_tensors: dict[str, torch.Tensor],
    do_aux_38mask: bool,
) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Diagnose a checkpoint using fixed 9-mask set with strict pre/post param, opt, and RNG invariance."""
    model.eval()
    p_hash_before = state_dict_sha256(model.state_dict())
    o_hash_before = optimizer_state_sha256(opt.state_dict())
    rng_before = capture_rng_snapshot()

    all_pnames = [n for n, _ in model.named_parameters()]
    bb_params = [n for n in all_pnames if not n.startswith("head.")]
    mod_map = {mn: [n for n in bb_params if classify_param_module(n) == mn] for mn in MOD_NAMES}
    params_base = {k: v.detach().clone() for k, v in model.named_parameters()}
    bb_theta_norm = dict_l2_f64(params_base, bb_params)

    # 1) Basic accuracy & baseline b_X on 9 fixed masks
    base_b_x: dict[str, float] = {}
    single_metrics: dict[str, Any] = {}
    n_1 = 0
    with torch.no_grad():
        tr_loss = float(F.binary_cross_entropy_with_logits(model(x_tr), y_tr).item())
        p_te = (model(x_te).detach().cpu().numpy() > 0.0).astype(np.int64)
        te_acc = float(np.mean((p_te[:, 0] == y_te_np[:, 0]) & (p_te[:, 1] == y_te_np[:, 1])))
        lg_full = model(x_all).detach().cpu().numpy()
        p_full = (lg_full > 0.0).astype(np.int64)
        full_acc = float(np.mean((p_full[:, 0] == y_np[:, 0]) & (p_full[:, 1] == y_np[:, 1])))
        z_f = lg_full[:, 1].astype(np.float64)
        b_f = float(np.dot(z_f, t_x) / 256.0)
        base_b_x["full"] = b_f
        fsnr_f = float((256.0 * (b_f ** 2)) / max(float(np.sum((z_f - b_f * t_x) ** 2)), 1e-18)) if b_f > 0 else 0.0

        for h in range(8):
            mn = f"h{h}"
            lg = model(x_all, mask_tensors[mn]).detach().cpu().numpy()
            z1 = lg[:, 1].astype(np.float64)
            b_h = float(np.dot(z1, t_x) / 256.0)
            base_b_x[mn] = b_h
            n_ok = int(np.sum((z1 * t_x) > 0.0))
            if n_ok >= STRICT_MIN_OK:
                n_1 += 1
            r95 = float(np.sort((t_x * z1) / b_h)[256 - STRICT_MIN_OK]) if b_h > 1e-12 else None
            single_metrics[mn] = {"b_X": b_h, "N_strict": n_ok, "rho_95": r95}

    # 2) 8 singleton Backbone gradients -> Full & Module Grams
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

    # 3) Fixed d_avg JVP on 9 fixed masks
    d_avg = {k: (bb_theta_norm / 8.0) * sum(v_f32[h][k] for h in range(8)) for k in params_base}
    d_mods = {mn: {k: (d_avg[k].clone() if classify_param_module(k) == mn else torch.zeros_like(d_avg[k])) for k in params_base} for mn in MOD_NAMES}
    d_avg_e2 = dict_l2_f64(d_avg, bb_params) ** 2
    p_shares = {mn: (dict_l2_f64(d_mods[mn], bb_params) ** 2) / max(d_avg_e2, 1e-18) for mn in MOD_NAMES}
    d_s_norm = dict_l2_f64({k: d_mods["EMBED_LN"][k] + d_mods["MLP"][k] for k in params_base}, bb_params)
    d_a_norm = dict_l2_f64(d_mods["ATTN"], bb_params)

    dir_map = {"FULL_AVERAGE": d_avg, "EMBED_LN_COMPONENT": d_mods["EMBED_LN"], "MLP_COMPONENT": d_mods["MLP"], "ATTN_COMPONENT": d_mods["ATTN"]}
    u_concat = {mn: [] for mn in MOD_NAMES}
    max_jvp_add_rel = 0.0
    all_8_b_pos = all(base_b_x[f"h{h}"] > 1e-12 for h in range(8))

    for mname, _ in FIXED_9_MASKS:
        mt = mask_tensors[mname]
        b0 = base_b_x[mname] if base_b_x[mname] > 1e-12 else 1.0

        def f_raw(p: dict[str, torch.Tensor]) -> torch.Tensor:
            return functional_call(model, p, (x_all, mt))[:, 1]

        j_here = {}
        for dn, d_vec in dir_map.items():
            _, j_t = jvp(f_raw, (params_base,), (d_vec,))
            jr = j_t.detach().cpu().numpy().astype(np.float64)
            j_here[dn] = (t_x * jr) / b0

        j_sum = j_here["EMBED_LN_COMPONENT"] + j_here["MLP_COMPONENT"] + j_here["ATTN_COMPONENT"]
        max_jvp_add_rel = max(max_jvp_add_rel, float(np.linalg.norm(j_here["FULL_AVERAGE"] - j_sum) / max(np.linalg.norm(j_here["FULL_AVERAGE"]), 1e-18)))
        if mname != "full":
            for mn, dn in zip(MOD_NAMES, ["EMBED_LN_COMPONENT", "MLP_COMPONENT", "ATTN_COMPONENT"]):
                u_concat[mn].append(j_here[dn])

    u_vecs = {mn: np.concatenate(u_concat[mn]) for mn in MOD_NAMES}
    u_s_vec = u_vecs["EMBED_LN"] + u_vecs["MLP"]
    t_diag = {mn: float(np.dot(u_vecs[mn], u_vecs[mn])) for mn in MOD_NAMES}
    t_sum = sum(t_diag.values())
    q_shares = {mn: t_diag[mn] / max(t_sum, 1e-18) for mn in MOD_NAMES}
    q_s = (q_shares["EMBED_LN"] + q_shares["MLP"]) if all_8_b_pos else None
    x_cross = 2.0 * (float(np.dot(u_vecs["EMBED_LN"], u_vecs["MLP"])) + float(np.dot(u_vecs["EMBED_LN"], u_vecs["ATTN"])) + float(np.dot(u_vecs["MLP"], u_vecs["ATTN"])))
    i_tan = (x_cross / max(t_sum, 1e-18)) if all_8_b_pos else None
    u_a_norm = float(np.linalg.norm(u_vecs["ATTN"]))
    if all_8_b_pos and u_a_norm > 1e-18 and d_s_norm > 1e-18 and d_a_norm > 1e-18:
        t_s_over_a: float | None = (float(np.linalg.norm(u_s_vec)) / d_s_norm) / (u_a_norm / d_a_norm)
    else:
        t_s_over_a = None

    # Optional Step 2000 auxiliary 38-mask evaluation (strictly separated)
    aux_38: dict[str, Any] | None = None
    if do_aux_38mask:
        with torch.no_grad():
            ok_38 = {}
            for mname, _ in AUX_38_MASKS:
                lg = model(x_all, mask_tensors[mname])[:, 1].detach().cpu().numpy().astype(np.float64)
                ok_38[mname] = int(np.sum((lg * t_x) > 0.0)) >= STRICT_MIN_OK
            pair_ok = sum(1 for mn, _ in AUX_38_MASKS[10:] if ok_38[mn])
            aux_38 = {"pair_sufficient_of_28": pair_ok, "R_2": pair_ok / 28.0, "full_sufficient": ok_38["full"]}

    # Strict pre/post invariance verification (Hard Abort on mismatch!)
    p_hash_after = state_dict_sha256(model.state_dict())
    o_hash_after = optimizer_state_sha256(opt.state_dict())
    rng_after = capture_rng_snapshot()
    inv = {
        "param_hash_match": p_hash_before == p_hash_after,
        "opt_hash_match": o_hash_before == o_hash_after,
        "rng_match": rng_snapshots_equal(rng_before, rng_after),
        "gram_add_err": gram_add_err,
        "attn_offdiag_max": attn_offdiag,
        "max_jvp_add_rel": max_jvp_add_rel,
    }
    if not (inv["param_hash_match"] and inv["opt_hash_match"] and inv["rng_match"]):
        raise RuntimeError(f"HARD ABORT: Diagnostic invariance violated: {inv}")

    grams_out = {
        "full_gram": g_full,
        "EMBED_LN_gram": 0.5 * (g_mods["EMBED_LN"] + g_mods["EMBED_LN"].T),
        "MLP_gram": 0.5 * (g_mods["MLP"] + g_mods["MLP"].T),
        "ATTN_gram": 0.5 * (g_mods["ATTN"] + g_mods["ATTN"].T),
    }
    tangent_out = {
        "all_8_b_pos": all_8_b_pos,
        "p_shares": p_shares,
        "q_shares": q_shares,
        "q_S": q_s,
        "I_tan": i_tan,
        "T_S_over_A": t_s_over_a,
        "max_jvp_add_rel": max_jvp_add_rel,
        "auxiliary_38mask": aux_38,
    }
    ts_out = {
        "train_loss": tr_loss,
        "test_acc": te_acc,
        "full_both_bit_acc": full_acc,
        "full_b_X": b_f,
        "FSNR_full": fsnr_f,
        "n_1": n_1,
        "R_1": n_1 / 8.0,
        "singletons": single_metrics,
    }
    return grams_out, tangent_out, ts_out, inv


def main() -> None:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 41 Colab GPU Probe")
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

    t_cal0 = time.perf_counter()
    jvp_synth = run_synthetic_jvp_control(device)
    t_cal = time.perf_counter() - t_cal0

    seeds = [SEEDS[0]] if args.dry_run else SEEDS
    total_steps = 30 if args.dry_run else TOTAL_STEPS
    phase1_steps = 10 if args.dry_run else PHASE1_STEPS
    checkpoints = [10, 20, 30] if args.dry_run else CHECKPOINTS
    replace_every = 5 if args.dry_run else REPLACE_EVERY
    mask_tensors = {name: mask_id_to_tensor(mid, 8, device) for name, mid in AUX_38_MASKS}

    mask_manifest: dict[str, Any] = {}
    grams_npz: dict[str, np.ndarray] = {}
    tangent_all: dict[str, Any] = {}
    ts_all: dict[str, Any] = {}
    inv_all: dict[str, Any] = {}

    update_times: list[float] = []
    diag_times: list[float] = []
    stopped_early_budget = False
    total_updates_run = 0

    for seed in seeds:
        if not args.dry_run and (time.perf_counter() - t_start) >= SOFT_DEADLINE_SEC:
            stopped_early_budget = True
            break
        seq, shash = generate_seed_mask_sequence(seed, total_steps, phase1_steps, replace_every)
        mask_manifest[f"seed_{seed}"] = {"total_steps": total_steps, "phase1_steps": phase1_steps, "sha256": shash}

        torch.manual_seed(seed * 10)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed * 10)
        model = BinaryRoutingTransformer(n_layers=N_LAYERS, n_heads=N_HEADS, d_model=D_MODEL).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=PHASE1_WD, foreach=False, fused=False)

        for step in range(1, total_steps + 1):
            if not args.dry_run and (time.perf_counter() - t_start) >= SOFT_DEADLINE_SEC:
                stopped_early_budget = True
                break
            tu0 = time.perf_counter()
            model.train()
            opt.zero_grad()
            mt = mask_id_to_tensor(seq[step - 1], 8, device)
            loss = 0.5 * F.binary_cross_entropy_with_logits(model(x_tr), y_tr) + 0.5 * F.binary_cross_entropy_with_logits(model(x_tr, mt), y_tr)
            loss.backward()
            opt.step()
            update_times.append(time.perf_counter() - tu0)
            total_updates_run += 1

            # Diagnose CP 500 IMMEDIATELY after Step 500 and BEFORE Phase 1 -> Phase 2 optimizer transplant!
            if step in checkpoints:
                td0 = time.perf_counter()
                ck = f"seed_{seed}_REF_step{step}"
                g_out, t_out, ts_out, inv_out = diagnose_checkpoint_9mask(
                    model, opt, x_all, x_tr, y_tr, x_te, y_np, y_te_np, t_x, mask_tensors,
                    do_aux_38mask=(step == checkpoints[-1]),
                )
                diag_times.append(time.perf_counter() - td0)
                for gk, gv in g_out.items():
                    grams_npz[f"{ck}_{gk}"] = gv
                tangent_all[ck] = t_out
                ts_all[ck] = ts_out
                inv_all[ck] = inv_out

            if step == phase1_steps:
                opt = transplant_to_2group_adamw(model, opt, device)

        if stopped_early_budget:
            break

    t_save0 = time.perf_counter()
    max_gram_err = max((v["gram_add_err"] for v in inv_all.values()), default=0.0)
    max_attn_off = max((v["attn_offdiag_max"] for v in inv_all.values()), default=0.0)
    max_jvp_add = max((v["max_jvp_add_rel"] for v in inv_all.values()), default=0.0)
    all_inv_ok = all(v["param_hash_match"] and v["opt_hash_match"] and v["rng_match"] for v in inv_all.values())

    cal_audit = {
        "dry_run": args.dry_run,
        "device": str(device),
        "jvp_synthetic_linear_control": jvp_synth,
        "completed_checkpoints": len(inv_all),
        "expected_checkpoints": len(seeds) * len(checkpoints),
        "stopped_early_budget": stopped_early_budget,
        "all_invariance_ok": all_inv_ok,
        "max_gram_add_err": max_gram_err,
        "max_attn_offdiag": max_attn_off,
        "max_jvp_add_rel": max_jvp_add,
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
        and max_jvp_add <= 1e-5
        and len(inv_all) == len(seeds) * len(checkpoints)
        and not stopped_early_budget
    )

    # Save primary artifacts
    np.savez_compressed(out_dir / "checkpoint_module_grams.npz", **grams_npz)
    (out_dir / "checkpoint_tangent_responses.json").write_text(json.dumps(tangent_all, indent=2), encoding="utf-8")
    (out_dir / "training_timeseries.json").write_text(json.dumps(ts_all, indent=2), encoding="utf-8")
    (out_dir / "training_mask_sequence_manifest.json").write_text(json.dumps(mask_manifest, indent=2), encoding="utf-8")
    (out_dir / "calibration_audit.json").write_text(json.dumps(cal_audit, indent=2), encoding="utf-8")
    t_save = time.perf_counter() - t_save0

    t_upd_hat = float(np.mean(update_times)) if update_times else 0.0
    t_diag_hat = float(np.mean(diag_times)) if diag_times else 0.0
    t_total_est = t_cal + 6000.0 * t_upd_hat + 9.0 * t_diag_hat + t_save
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

    # Preliminary GPU-only R40-P02 check (Step 500)
    if args.dry_run or not cal_audit["all_pass"]:
        p02_gpu = "NOT_TESTED"
    else:
        p02_hits = 0
        p02_valid = True
        for s in seeds:
            tv = tangent_all[f"seed_{s}_REF_step500"]
            if tv["q_S"] is None or tv["T_S_over_A"] is None:
                p02_valid = False
            elif tv["q_S"] >= 0.90 and tv["T_S_over_A"] >= 2.0:
                p02_hits += 1
        p02_gpu = "NOT_TESTED" if not p02_valid else ("CONFIRMED" if p02_hits >= 2 else "FALSIFIED")

    main_out = {
        "schema_version": "1.0",
        "experiment": "FORMATION-TRAJECTORY-DECOUPLING-PROBE",
        "sprint": "Sprint 41",
        "round": "Round 40",
        "dry_run": args.dry_run,
        "device": str(device),
        "seeds": seeds,
        "checkpoints": checkpoints,
        "elapsed_sec": time.perf_counter() - t_start,
        "guards": {k: v for k, v in cal_audit.items() if k != "per_checkpoint_invariance"},
        "runtime_budget": budget_manifest,
        "predictions_gpu_preliminary": {"R40-P01_gpu": "PASS" if cal_audit["all_pass"] else "FAIL", "R40-P02": p02_gpu},
    }
    (out_dir / "colab_sprint41_d_results.json").write_text(json.dumps(main_out, indent=2), encoding="utf-8")

    print(f"[Sprint 41 GPU] Done in {main_out['elapsed_sec']:.2f}s | Guards PASS={cal_audit['all_pass']} (gram={max_gram_err:.1e}, attn_off={max_attn_off:.1e}, jvp_add={max_jvp_add:.1e}, inv={all_inv_ok})")
    print(f"  Runtime estimate (full 6000 upd + 9 CP on {device}): {t_total_est:.2f}s (t_upd={t_upd_hat*1000:.2f}ms, t_diag={t_diag_hat:.3f}s)")
    if not cal_audit["all_pass"]:
        raise RuntimeError(f"Sprint 41 GPU calibration guard failed: {main_out['guards']}")


if __name__ == "__main__":
    main()
