"""Project SPECTRA — Sprint 37 Colab GPU Experiment (`FIXED-FUNCTIONAL-COMPATIBILITY-PROBE`):
Zero-Training Local Functional Compatibility Probe on `5332_W_step3000` (primary) & `5332_K_step3000` (control).

- Optimizer steps == 0 (strictly zero training updates).
- Fixed relative perturbation norm eps = 0.001 (+/-1) ONLY across 3 fixed Backbone directions:
  1) `FULL_GRADIENT` (reproduces Sprint 36 `BACKBONE_GRADIENT` manifest, `h6` recovery, & `h3_h4` failure)
  2) `H6_GRADIENT` (train192, h6 mask, bit-2 BCE loss)
  3) `FIXED_MEAN_GRADIENT` (fixed 1:1 normalized average of FULL_GRADIENT and H6_GRADIENT)
- Gemini Aux: all-8 singleton gradient cosine similarity table cos(g_h, g_F).
- Exact `torch.func.jvp` + +/-0.001 forward across all 37 masks (full + 8 singletons + 28 pairs),
  M52 residual sandwich, M57 even-odd decomposition, M58 rank-switch decomposition,
  and strict scoring of `R36-P05` and `R36-P06` (+ jackpot aux check).

Strictly obeys `AST assert == 0` and Colab T4 budget <= 180s (165s soft diag cap + 15s save).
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, jvp

D_MODEL = 64
N_LAYERS = 2
N_HEADS = 4
N_TOTAL_HEADS = 8
STRICT_MIN_OK = 244
DIAG_SEED = 37001
REL_EPS = 0.001
JVP_SYNTH_TOL = 1e-6
SOFT_DIAG_DEADLINE_SEC = 165.0

MODEL_KEYS = ["seed_5332_W_step3000", "seed_5332_K_step3000"]
DIR_NAMES = ["FULL_GRADIENT", "H6_GRADIENT", "FIXED_MEAN_GRADIENT"]
ALL_37_MASKS = (
    [("full", 255)]
    + [(f"h{h}", 1 << h) for h in range(8)]
    + [(f"h{i}_h{j}", (1 << i) | (1 << j)) for i in range(8) for j in range(i + 1, 8)]
)


def resolve_base_dir() -> Path:
    drive_base = Path("/content/drive/MyDrive/project-spectra")
    return drive_base if drive_base.exists() else Path(".")


def resolve_out_dir(dry_run: bool) -> Path:
    drive_base = Path("/content/drive/MyDrive/project-spectra")
    if drive_base.exists():
        return Path("/tmp/spectra_sprint37_dry_run") if dry_run else (drive_base / "results/sprint37_colab/probe_d")
    return Path("results/sprint37_colab/probe_d_dry_run") if dry_run else Path("results/sprint37_colab/probe_d")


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


def run_synthetic_jvp_control(device: torch.device) -> dict[str, Any]:
    lin = nn.Linear(8, 2).to(device)
    g = torch.Generator(device="cpu").manual_seed(DIAG_SEED)
    with torch.no_grad():
        lin.weight.copy_(torch.randn(2, 8, generator=g).to(device))
        lin.bias.copy_(torch.randn(2, generator=g).to(device))
    x = torch.randn(32, 8, generator=g).to(device)
    params = dict(lin.named_parameters())
    tangents = {k: torch.randn(v.shape, generator=g).to(device) for k, v in params.items()}

    def f_lin(p: dict[str, torch.Tensor]) -> torch.Tensor:
        return functional_call(lin, p, (x,))

    _, jvp_out = jvp(f_lin, (params,), (tangents,))
    analytic = x @ tangents["weight"].T + tangents["bias"]
    max_err = float(torch.max(torch.abs(jvp_out - analytic)).item())
    return {"max_abs_err": max_err, "tol": JVP_SYNTH_TOL, "pass": bool(max_err <= JVP_SYNTH_TOL)}


def group_l2_norm(tensors: dict[str, torch.Tensor], is_head: bool) -> float:
    acc = 0.0
    for k, v in tensors.items():
        if k.startswith("head.") == is_head:
            acc += float(torch.sum(v.detach().double() ** 2).item())
    return math.sqrt(acc)


def bb_cosine(g1: dict[str, torch.Tensor], g2: dict[str, torch.Tensor]) -> float:
    dot = 0.0
    for k in g1:
        if not k.startswith("head."):
            dot += float(torch.sum(g1[k].detach().double() * g2[k].detach().double()).item())
    n1 = group_l2_norm(g1, False)
    n2 = group_l2_norm(g2, False)
    return dot / max(n1 * n2, 1e-18)


def backbone_grad_for_loss(model: BinaryRoutingTransformer, loss: torch.Tensor) -> dict[str, torch.Tensor]:
    grads = torch.autograd.grad(loss, list(model.parameters()), create_graph=False)
    out: dict[str, torch.Tensor] = {}
    for (name, _), g_t in zip(model.named_parameters(), grads):
        out[name] = torch.zeros_like(g_t) if name.startswith("head.") else g_t.detach().clone()
    return out


def build_functional_directions(
    model: BinaryRoutingTransformer,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    device: torch.device,
) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, Any]]:
    params = {k: v.detach().clone() for k, v in model.named_parameters()}
    bb_theta_norm = group_l2_norm(params, is_head=False)
    model.eval()
    model.zero_grad(set_to_none=True)

    # 1) FULL_GRADIENT: train192 full-retained BCE loss
    g_full = backbone_grad_for_loss(model, F.binary_cross_entropy_with_logits(model(x_tr), y_tr))
    n_full = group_l2_norm(g_full, False)
    u_full = {k: v / max(n_full, 1e-18) for k, v in g_full.items()}

    # 2) All 8 singleton bit-2 BCE gradients on train192 (Gemini aux + H6_GRADIENT)
    g_singles: dict[int, dict[str, torch.Tensor]] = {}
    single_cos_table: dict[str, Any] = {}
    for h in range(8):
        mt = mask_id_to_tensor(1 << h, device)
        loss_h = F.binary_cross_entropy_with_logits(model(x_tr, mt)[:, 1], y_tr[:, 1])
        gh = backbone_grad_for_loss(model, loss_h)
        g_singles[h] = gh
        single_cos_table[f"h{h}"] = {
            "raw_grad_l2_norm": group_l2_norm(gh, False),
            "cos_with_FULL_GRADIENT": bb_cosine(gh, g_full),
        }

    g_h6 = g_singles[6]
    n_h6 = group_l2_norm(g_h6, False)
    u_h6 = {k: v / max(n_h6, 1e-18) for k, v in g_h6.items()}
    for h in range(8):
        single_cos_table[f"h{h}"]["cos_with_H6_GRADIENT"] = bb_cosine(g_singles[h], g_h6)

    # 3) FIXED_MEAN_GRADIENT: fixed 1:1 normalized average of u_full and u_h6
    raw_mean = {k: u_full[k] + u_h6[k] for k in u_full}
    n_mean = group_l2_norm(raw_mean, False)
    u_mean = {k: v / max(n_mean, 1e-18) for k, v in raw_mean.items()}

    # Verify exact 1:1 equal angle cos(u_mean, u_full) == cos(u_mean, u_h6)
    cos_mf = bb_cosine(u_mean, u_full)
    cos_ms = bb_cosine(u_mean, u_h6)

    dirs = {
        "FULL_GRADIENT": {k: v * bb_theta_norm for k, v in u_full.items()},
        "H6_GRADIENT": {k: v * bb_theta_norm for k, v in u_h6.items()},
        "FIXED_MEAN_GRADIENT": {k: v * bb_theta_norm for k, v in u_mean.items()},
    }
    model.zero_grad(set_to_none=True)

    manifest = {
        "backbone_param_l2_norm": bb_theta_norm,
        "raw_full_grad_l2_norm": n_full,
        "raw_h6_grad_l2_norm": n_h6,
        "cos_FULL_vs_H6": bb_cosine(g_full, g_h6),
        "cos_MEAN_vs_FULL": cos_mf,
        "cos_MEAN_vs_H6": cos_ms,
        "mean_1to1_symmetry_err": abs(cos_mf - cos_ms),
        "rel_eps_checks": {dn: (REL_EPS * group_l2_norm(d, False)) / max(bb_theta_norm, 1e-18) for dn, d in dirs.items()},
        "cross_group_leak_norms": {dn: group_l2_norm(d, True) for dn, d in dirs.items()},
        "gemini_aux_8singleton_grad_cosines": single_cos_table,
    }
    return dirs, manifest


def margin_stats_from_f(f_vec: np.ndarray) -> dict[str, Any]:
    s = np.sort(f_vec)
    return {"N_strict": int(np.sum(f_vec > 0.0)), "rho_100": float(s[0]), "rho_95": float(s[256 - STRICT_MIN_OK])}


def eval_m52_m57_m58(f0: np.ndarray, j: np.ndarray, fp: np.ndarray, fm: np.ndarray) -> dict[str, Any]:
    # M52 sandwich for plus & minus
    def sw(f_act: np.ndarray, f_lin: np.ndarray) -> dict[str, Any]:
        delta = float(np.max(np.abs(f_act - f_lin)))
        sa = margin_stats_from_f(f_act)
        sl = margin_stats_from_f(f_lin)
        n_lo = int(np.sum((f_lin - delta - 1e-12) > 0.0))
        n_hi = int(np.sum((f_lin + delta + 1e-12) > 0.0))
        ok = bool(n_lo <= sa["N_strict"] <= n_hi and abs(sa["rho_100"] - sl["rho_100"]) <= delta + 1e-9 and abs(sa["rho_95"] - sl["rho_95"]) <= delta + 1e-9)
        return {"delta_lin_inf": delta, "actual": sa, "lin": sl, "N_lin_lower": n_lo, "N_lin_upper": n_hi, "sandwich_pass": ok}

    sw_p = sw(fp, f0 + REL_EPS * j)
    sw_m = sw(fm, f0 - REL_EPS * j)

    # M57 even-odd
    e_even = 0.5 * (fp + fm) - f0
    r_odd = 0.5 * (fp - fm) - REL_EPS * j
    m57_err = max(
        float(np.max(np.abs((fp - (f0 + REL_EPS * j)) - (e_even + r_odd)))),
        float(np.max(np.abs((fm - (f0 - REL_EPS * j)) - (e_even - r_odd)))),
    )

    # M58 rank-switch for rho_95
    ord0 = np.argsort(f0, kind="mergesort")
    xk = int(ord0[256 - STRICT_MIN_OK])
    r0_95 = float(f0[xk])
    rm_95 = sw_m["actual"]["rho_95"]
    lin_m = -REL_EPS * float(j[xk])
    rmod_m = (float(fm[xk]) - r0_95) - lin_m
    rsw_m = rm_95 - float(fm[xk])
    m58_err = abs((rm_95 - r0_95) - (lin_m + rmod_m + rsw_m))

    return {
        "plus": sw_p,
        "minus": sw_m,
        "m57_even_inf": float(np.max(np.abs(e_even))),
        "m57_odd_inf": float(np.max(np.abs(r_odd))),
        "m57_err": m57_err,
        "m58_rho95_minus": {"critical_id": xk, "delta": rm_95 - r0_95, "linear": lin_m, "R_model": rmod_m, "R_switch": rsw_m, "err": m58_err},
    }


def plot_compatibility_atlas(res: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.4))
    w_mod = res["models"]["seed_5332_W_step3000"]

    # (0,0) 5332_W -0.001 compatibility: h6 rho_95, min 28-pair rho_95, full rho_100
    ax = axes[0, 0]
    xd = np.arange(3)
    w = 0.25
    h6_v = [w_mod["directions"][dn]["summary_minus"]["h6_rho_95"] for dn in DIR_NAMES]
    p_v = [w_mod["directions"][dn]["summary_minus"]["min_28pair_rho_95"] for dn in DIR_NAMES]
    f_v = [w_mod["directions"][dn]["summary_minus"]["full_rho_100"] for dn in DIR_NAMES]
    ax.bar(xd - w, h6_v, w, color="#1f77b4", label="h6 rho_95")
    ax.bar(xd, p_v, w, color="#2ca02c", label="min 28-pair rho_95")
    ax.bar(xd + w, f_v, w, color="#ff7f0e", label="full rho_100")
    ax.axhline(0.0, color="black", ls=":", lw=1.1)
    ax.axhline(0.75, color="#d62728", ls="--", lw=1.0, label="full 0.75 thresh")
    ax.set_xticks(xd)
    ax.set_xticklabels(["FULL_GRAD", "H6_GRAD", "FIXED_MEAN"])
    ax.set_ylabel("Normalized Margin (-0.001)")
    ax.set_title("R36-P05/P06: 5332_W Functional Compatibility (-0.001)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.5)

    # (0,1) Gemini Aux: 8-singleton gradient cosines with FULL_GRADIENT (5332_W vs 5332_K)
    ax2 = axes[0, 1]
    xh = np.arange(8)
    cw = [res["direction_manifests"]["seed_5332_W_step3000"]["gemini_aux_8singleton_grad_cosines"][f"h{h}"]["cos_with_FULL_GRADIENT"] for h in range(8)]
    ck = [res["direction_manifests"]["seed_5332_K_step3000"]["gemini_aux_8singleton_grad_cosines"][f"h{h}"]["cos_with_FULL_GRADIENT"] for h in range(8)]
    ax2.bar(xh - 0.18, cw, 0.35, color="#d62728", label="5332_W")
    ax2.bar(xh + 0.18, ck, 0.35, color="#1f77b4", label="5332_K")
    ax2.axhline(0.0, color="black", ls=":", lw=1.0)
    ax2.set_xticks(xh)
    ax2.set_xticklabels([f"h{h}" for h in range(8)])
    ax2.set_ylabel("cos(g_h, g_FULL)")
    ax2.set_title("Gemini Aux: Singleton vs Full-Retained Gradient Alignment")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=8)

    # (1,0) 5332_W h6 M58 decomposition (-0.001) across 3 directions
    ax3 = axes[1, 0]
    lin_v = [w_mod["directions"][dn]["masks"]["h6"]["m58_rho95_minus"]["linear"] for dn in DIR_NAMES]
    mod_v = [w_mod["directions"][dn]["masks"]["h6"]["m58_rho95_minus"]["R_model"] for dn in DIR_NAMES]
    sw_v = [w_mod["directions"][dn]["masks"]["h6"]["m58_rho95_minus"]["R_switch"] for dn in DIR_NAMES]
    ax3.bar(xd - w, lin_v, w, color="#1f77b4", label="Linear (-eps*j)")
    ax3.bar(xd, mod_v, w, color="#ff7f0e", label="R_model")
    ax3.bar(xd + w, sw_v, w, color="#9467bd", label="R_switch")
    ax3.axhline(0.0, color="black", ls=":", lw=1.0)
    ax3.set_xticks(xd)
    ax3.set_xticklabels(["FULL_GRAD", "H6_GRAD", "FIXED_MEAN"])
    ax3.set_ylabel("Contribution to delta rho_95 (h6)")
    ax3.set_title("M58: Linear vs Model-Nonlinearity vs Rank-Switch (5332_W h6)")
    ax3.grid(axis="y", alpha=0.3)
    ax3.legend(fontsize=7.5)

    # (1,1) 5332_W all 8 singletons rho_95 at -0.001 across 3 directions
    ax4 = axes[1, 1]
    for dn, col, mk in zip(DIR_NAMES, ["#7f7f7f", "#2ca02c", "#1f77b4"], ["o", "s", "^"]):
        vals = [w_mod["directions"][dn]["masks"][f"h{h}"]["minus"]["actual"]["rho_95"] for h in range(8)]
        ax4.plot(xh, vals, marker=mk, color=col, label=dn)
    base_v = [w_mod["baseline_masks"][f"h{h}"]["rho_95"] for h in range(8)]
    ax4.plot(xh, base_v, "k--", alpha=0.6, label="Baseline")
    ax4.axhline(0.0, color="#d62728", ls=":", lw=1.1)
    ax4.set_xticks(xh)
    ax4.set_xticklabels([f"h{h}" for h in range(8)])
    ax4.set_ylabel("Singleton rho_95 (-0.001)")
    ax4.set_title("5332_W: All 8 Singletons under -0.001 Functional Directions")
    ax4.grid(alpha=0.3)
    ax4.legend(fontsize=7.5)

    fig.suptitle("Project SPECTRA Sprint 37 — FIXED-FUNCTIONAL-COMPATIBILITY-PROBE Atlas", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 37 Probe D (FIXED-FUNCTIONAL-COMPATIBILITY-PROBE)")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test")
    args = parser.parse_args()

    t_start = time.perf_counter()
    base_dir = resolve_base_dir()
    out_dir = resolve_out_dir(args.dry_run)
    out_dir.mkdir(parents=True, exist_ok=True)
    s35_dir = base_dir / "results/sprint35_colab/probe_d"
    s36_dir = base_dir / "results/sprint36_colab/probe_d"

    device = torch.device("cpu" if args.dry_run or not torch.cuda.is_available() else "cuda")
    x_all, y_bits, train_idx, _, t_x = build_task_x_dataset()
    x_all, y_bits, train_idx = x_all.to(device), y_bits.to(device), train_idx.to(device)
    x_tr, y_tr = x_all[train_idx], y_bits[train_idx]
    y_np = y_bits.detach().cpu().numpy().astype(np.int64)
    t_x_t = torch.from_numpy(t_x.astype(np.float32)).to(device)

    ck_all = torch.load(s35_dir / "final_model_states.pt", map_location="cpu", weights_only=False)
    s35_npz = np.load(s35_dir / "raw_logits.npz")
    s36_manifest = json.loads((s36_dir / "parameter_direction_manifest.json").read_text(encoding="utf-8"))

    jvp_synth = run_synthetic_jvp_control(device)
    proto = BinaryRoutingTransformer().to(device)
    rng_before = capture_rng_snapshot()

    mask_tensors = {name: mask_id_to_tensor(mid, device) for name, mid in ALL_37_MASKS}
    models_out: dict[str, Any] = {}
    dir_manifests: dict[str, Any] = {}
    jvp_npz: dict[str, np.ndarray] = {}
    pert_npz: dict[str, np.ndarray] = {}

    max_ref_logit_diff = 0.0
    max_zero_dir_diff = 0.0
    max_rel_eps_err = 0.0
    max_cross_leak = 0.0
    max_mean_sym_err = 0.0
    max_m57_err = 0.0
    max_m58_err = 0.0
    all_m52_pass = True
    all_hash_unchanged = True
    full_grad_manifest_repro_ok = True

    for mk in MODEL_KEYS:
        model = proto
        model.load_state_dict(copy.deepcopy(ck_all[mk]))
        model.eval()
        hash_before = state_dict_sha256(model.state_dict())

        ref_cube = s35_npz[mk]
        base_b_x: dict[str, float] = {}
        base_f0: dict[str, np.ndarray] = {}
        base_stats: dict[str, Any] = {}
        base_full_lg = None
        with torch.no_grad():
            for mname, mid in ALL_37_MASKS:
                lg = model(x_all, mask_tensors[mname]).detach().cpu().numpy()
                max_ref_logit_diff = max(max_ref_logit_diff, float(np.max(np.abs(lg - ref_cube[mid]))))
                if mname == "full":
                    base_full_lg = lg
                z1 = lg[:, 1].astype(np.float64)
                b_x = float(np.dot(z1, t_x) / 256.0)
                f0 = (t_x * z1) / b_x
                base_b_x[mname] = b_x
                base_f0[mname] = f0
                base_stats[mname] = margin_stats_from_f(f0)

        params_base = {k: v.detach().clone() for k, v in model.named_parameters()}
        with torch.no_grad():
            lg_z = functional_call(model, params_base, (x_all, mask_tensors["full"])).detach().cpu().numpy()
            max_zero_dir_diff = max(max_zero_dir_diff, float(np.max(np.abs(lg_z - base_full_lg))))

        dirs, dman = build_functional_directions(model, x_tr, y_tr, device)
        dir_manifests[mk] = dman
        ref_gn = s36_manifest["models"][mk]["raw_grad_l2_norm"]
        if abs(dman["raw_full_grad_l2_norm"] - ref_gn) > 1e-4:
            full_grad_manifest_repro_ok = False
        for v in dman["rel_eps_checks"].values():
            max_rel_eps_err = max(max_rel_eps_err, abs(v - REL_EPS))
        for v in dman["cross_group_leak_norms"].values():
            max_cross_leak = max(max_cross_leak, v)
        max_mean_sym_err = max(max_mean_sym_err, dman["mean_1to1_symmetry_err"])

        init_suff_singles = [f"h{h}" for h in range(8) if base_stats[f"h{h}"]["N_strict"] >= STRICT_MIN_OK]
        dirs_out: dict[str, Any] = {}
        for dn in DIR_NAMES:
            d_vec = dirs[dn]
            p_plus = {k: params_base[k] + REL_EPS * d_vec[k] for k in params_base}
            p_minus = {k: params_base[k] - REL_EPS * d_vec[k] for k in params_base}

            mask_res: dict[str, Any] = {}
            j_stack = np.zeros((len(ALL_37_MASKS), 256), dtype=np.float32)
            fp_stack = np.zeros((len(ALL_37_MASKS), 256), dtype=np.float32)
            fm_stack = np.zeros((len(ALL_37_MASKS), 256), dtype=np.float32)
            full_both_acc_minus = None

            for mi, (mname, _) in enumerate(ALL_37_MASKS):
                mt = mask_tensors[mname]
                b0 = base_b_x[mname]
                f0 = base_f0[mname]

                def f_sc(p: dict[str, torch.Tensor]) -> torch.Tensor:
                    return (functional_call(model, p, (x_all, mt))[:, 1] * t_x_t) / b0

                _, j_t = jvp(f_sc, (params_base,), (d_vec,))
                j_np = j_t.detach().cpu().numpy().astype(np.float64)
                j_stack[mi] = j_np.astype(np.float32)

                with torch.no_grad():
                    lg_p = functional_call(model, p_plus, (x_all, mt)).detach().cpu().numpy()
                    lg_m = functional_call(model, p_minus, (x_all, mt)).detach().cpu().numpy()
                if mname == "full":
                    pm = (lg_m > 0.0).astype(np.int64)
                    full_both_acc_minus = float(np.mean((pm[:, 0] == y_np[:, 0]) & (pm[:, 1] == y_np[:, 1])))

                fp = lg_p[:, 1].astype(np.float64) * t_x / b0
                fm = lg_m[:, 1].astype(np.float64) * t_x / b0
                fp_stack[mi] = fp.astype(np.float32)
                fm_stack[mi] = fm.astype(np.float32)

                ev = eval_m52_m57_m58(f0, j_np, fp, fm)
                all_m52_pass = all_m52_pass and ev["plus"]["sandwich_pass"] and ev["minus"]["sandwich_pass"]
                max_m57_err = max(max_m57_err, ev["m57_err"])
                max_m58_err = max(max_m58_err, ev["m58_rho95_minus"]["err"])
                mask_res[mname] = ev

            jvp_npz[f"{mk}_{dn}_37masks"] = j_stack
            pert_npz[f"{mk}_{dn}_plus_37masks"] = fp_stack
            pert_npz[f"{mk}_{dn}_minus_37masks"] = fm_stack

            pair_names = [mn for mn, _ in ALL_37_MASKS[9:]]
            pair_r95_m = {pn: mask_res[pn]["minus"]["actual"]["rho_95"] for pn in pair_names}
            weakest_pair = min(pair_r95_m, key=pair_r95_m.get)
            new_single_fails = [hk for hk in init_suff_singles if mask_res[hk]["minus"]["actual"]["N_strict"] < STRICT_MIN_OK]

            h6_m = mask_res["h6"]["minus"]["actual"]
            full_m = mask_res["full"]["minus"]["actual"]
            compat_3 = bool(h6_m["N_strict"] >= STRICT_MIN_OK and pair_r95_m[weakest_pair] > 0.0 and full_m["rho_100"] >= 0.75)
            dirs_out[dn] = {
                "summary_minus": {
                    "h6_N_strict": h6_m["N_strict"],
                    "h6_rho_95": h6_m["rho_95"],
                    "h6_rho_95_gain": h6_m["rho_95"] - base_stats["h6"]["rho_95"],
                    "min_28pair_rho_95": pair_r95_m[weakest_pair],
                    "weakest_pair": weakest_pair,
                    "broken_pairs": [pn for pn, v in pair_r95_m.items() if v <= 0.0],
                    "full_rho_100": full_m["rho_100"],
                    "full_both_bit_acc": full_both_acc_minus,
                    "new_singleton_failures": new_single_fails,
                    "meets_3_compat_conditions": compat_3,
                    "meets_jackpot_zero_new_single_fail": bool(compat_3 and len(new_single_fails) == 0),
                },
                "masks": mask_res,
            }

        hash_after = state_dict_sha256(model.state_dict())
        all_hash_unchanged = all_hash_unchanged and (hash_before == hash_after)
        models_out[mk] = {
            "param_sha256": hash_before,
            "hash_unchanged": hash_before == hash_after,
            "init_sufficient_singletons": init_suff_singles,
            "baseline_masks": base_stats,
            "directions": dirs_out,
        }

    rng_after = capture_rng_snapshot()
    rng_inv_ok = rng_snapshots_equal(rng_before, rng_after)

    # Verify FULL_GRADIENT reproduction on 5332_W_step3000 (-0.001): h6 recovery (~+0.0092, N=244) & weakest pair (~-0.0422)
    fg_sum = models_out["seed_5332_W_step3000"]["directions"]["FULL_GRADIENT"]["summary_minus"]
    fg_repro_ok = bool(
        full_grad_manifest_repro_ok
        and fg_sum["h6_N_strict"] == 244
        and abs(fg_sum["h6_rho_95"] - 0.00918865) < 1e-3
        and abs(fg_sum["min_28pair_rho_95"] - (-0.04218862)) < 1e-3
    )

    ref_tol = 1e-4 if args.dry_run else 0.0
    gpu_guards = {
        "max_ref_logit_diff": max_ref_logit_diff,
        "ref_logit_tol": ref_tol,
        "ref_logit_match_ok": bool(max_ref_logit_diff <= ref_tol),
        "full_grad_s36_repro_ok": fg_repro_ok,
        "max_zero_dir_diff": max_zero_dir_diff,
        "zero_dir_exact_ok": bool(max_zero_dir_diff == 0.0),
        "max_rel_eps_err": max_rel_eps_err,
        "rel_eps_ok": bool(max_rel_eps_err <= 1e-6),
        "max_cross_group_leak": max_cross_leak,
        "cross_group_leak_ok": bool(max_cross_leak == 0.0),
        "max_mean_1to1_sym_err": max_mean_sym_err,
        "mean_1to1_sym_ok": bool(max_mean_sym_err <= 1e-6),
        "jvp_synthetic_linear_control": jvp_synth,
        "all_m52_sandwich_pass": all_m52_pass,
        "max_m57_err": max_m57_err,
        "max_m58_err": max_m58_err,
        "all_model_hashes_unchanged": all_hash_unchanged,
        "rng_invariance_ok": rng_inv_ok,
        "optimizer_steps": 0,
    }
    gpu_guards["all_pass"] = bool(
        gpu_guards["ref_logit_match_ok"]
        and fg_repro_ok
        and gpu_guards["zero_dir_exact_ok"]
        and gpu_guards["rel_eps_ok"]
        and gpu_guards["cross_group_leak_ok"]
        and gpu_guards["mean_1to1_sym_ok"]
        and jvp_synth["pass"]
        and all_m52_pass
        and max_m57_err < 1e-10
        and max_m58_err < 1e-10
        and all_hash_unchanged
        and rng_inv_ok
    )

    # Score R36-P05 & R36-P06 on 5332_W_step3000
    w_dirs = models_out["seed_5332_W_step3000"]["directions"]
    h6_gain = w_dirs["H6_GRADIENT"]["summary_minus"]["h6_rho_95_gain"]
    p06_h6 = w_dirs["H6_GRADIENT"]["summary_minus"]["meets_3_compat_conditions"]
    p06_mean = w_dirs["FIXED_MEAN_GRADIENT"]["summary_minus"]["meets_3_compat_conditions"]
    p06_jackpot = bool(
        w_dirs["H6_GRADIENT"]["summary_minus"]["meets_jackpot_zero_new_single_fail"]
        or w_dirs["FIXED_MEAN_GRADIENT"]["summary_minus"]["meets_jackpot_zero_new_single_fail"]
    )

    if not gpu_guards["all_pass"]:
        p05_st = p06_st = "NOT_TESTED"
    else:
        p05_st = "CONFIRMED" if h6_gain >= 0.10 else "FALSIFIED"
        p06_st = "CONFIRMED" if (p06_h6 or p06_mean) else "FALSIFIED"

    elapsed = time.perf_counter() - t_start
    main_out = {
        "schema_version": "1.0",
        "experiment": "FIXED-FUNCTIONAL-COMPATIBILITY-PROBE",
        "sprint": "Sprint 37",
        "round": "Round 36",
        "dry_run": args.dry_run,
        "device": str(device),
        "elapsed_sec": elapsed,
        "guards": gpu_guards,
        "predictions": {
            "R36-P01_gpu": "PASS" if gpu_guards["all_pass"] else "FAIL",
            "R36-P05": p05_st,
            "R36-P06": p06_st,
        },
        "r36_p05_summary": {"H6_GRADIENT_rho95_gain": h6_gain, "threshold": 0.10},
        "r36_p06_summary": {
            "H6_GRADIENT_compat3": p06_h6,
            "FIXED_MEAN_GRADIENT_compat3": p06_mean,
            "aux_jackpot_zero_new_single_fail": p06_jackpot,
            "FULL_GRADIENT_minus": w_dirs["FULL_GRADIENT"]["summary_minus"],
            "H6_GRADIENT_minus": w_dirs["H6_GRADIENT"]["summary_minus"],
            "FIXED_MEAN_GRADIENT_minus": w_dirs["FIXED_MEAN_GRADIENT"]["summary_minus"],
        },
        "direction_manifests": dir_manifests,
        "models": models_out,
    }

    plot_compatibility_atlas(main_out, out_dir / "functional_compatibility_atlas.png")
    (out_dir / "colab_sprint37_d_results.json").write_text(json.dumps(main_out, indent=2), encoding="utf-8")
    (out_dir / "calibration_audit.json").write_text(json.dumps(gpu_guards, indent=2), encoding="utf-8")
    (out_dir / "parameter_direction_manifest.json").write_text(json.dumps({"diag_seed": DIAG_SEED, "rel_eps": REL_EPS, "models": dir_manifests}, indent=2), encoding="utf-8")
    np.savez_compressed(out_dir / "directional_jvp_logits.npz", **jvp_npz)
    np.savez_compressed(out_dir / "perturbed_logits.npz", **pert_npz)

    print(f"[Sprint 37 GPU] Done in {elapsed:.2f}s | Guards PASS={gpu_guards['all_pass']} (ref={max_ref_logit_diff:.1e}, fg_repro={fg_repro_ok}, jvp_synth={jvp_synth['max_abs_err']:.1e}, m52={all_m52_pass}, m57={max_m57_err:.1e}, m58={max_m58_err:.1e})")
    print(f"  Predictions: R36-P01_gpu={main_out['predictions']['R36-P01_gpu']}, R36-P05={p05_st} (gain={h6_gain:+.4f}), R36-P06={p06_st} (H6={p06_h6}, MEAN={p06_mean}, jackpot={p06_jackpot})")
    if not gpu_guards["all_pass"]:
        raise RuntimeError(f"Sprint 37 GPU calibration guard failed: {gpu_guards}")


if __name__ == "__main__":
    main()
