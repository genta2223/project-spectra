"""Project SPECTRA — Sprint 36 Colab GPU Experiment (`DIRECTIONAL-PARAMETER-RESERVE-PROBE`):
Zero-Training Directional Parameter Reserve & First-Order JVP Residual Sandwich Probe
on Sprint 35 Final Models (`5331_K_step3000`, `5331_W_step3000`, `5332_K_step3000`, `5332_W_step3000`).

- Optimizer steps == 0 (strictly zero training updates).
- Fixed relative perturbation norm eps = 0.001 (+/-1) ONLY across 3 fixed directions:
  `BACKBONE_ISOTROPIC`, `READOUT_ISOTROPIC`, `BACKBONE_GRADIENT`.
- Exact `torch.func.jvp` local linear diagnosis (M51) with synthetic linear model calibration.
- First-order residual sandwich verification (M52) across all 24 perturbed states x (9 primary + 28 aux pair masks).
- Strict scoring of `R35-P05` and `R35-P06`.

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
DIAG_SEED = 36001
REL_EPS = 0.001
JVP_SYNTH_TOL = 1e-6
SOFT_DIAG_DEADLINE_SEC = 165.0

MODEL_KEYS = [
    "seed_5331_K_step3000",
    "seed_5331_W_step3000",
    "seed_5332_K_step3000",
    "seed_5332_W_step3000",
]
DIR_NAMES = ["BACKBONE_ISOTROPIC", "READOUT_ISOTROPIC", "BACKBONE_GRADIENT"]
PRIMARY_MASKS = [("full", 255)] + [(f"h{h}", 1 << h) for h in range(8)]
PAIR_MASKS = [(f"h{i}_h{j}", (1 << i) | (1 << j)) for i in range(8) for j in range(i + 1, 8)]


def resolve_base_dir() -> Path:
    drive_base = Path("/content/drive/MyDrive/project-spectra")
    return drive_base if drive_base.exists() else Path(".")


def resolve_out_dir(dry_run: bool) -> Path:
    drive_base = Path("/content/drive/MyDrive/project-spectra")
    if drive_base.exists():
        return Path("/tmp/spectra_sprint36_dry_run") if dry_run else (drive_base / "results/sprint36_colab/probe_d")
    return Path("results/sprint36_colab/probe_d_dry_run") if dry_run else Path("results/sprint36_colab/probe_d")


def capture_rng_snapshot() -> dict[str, Any]:
    snap: dict[str, Any] = {
        "py": random.getstate(),
        "np": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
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
    """Verify torch.func.jvp against analytic linear model derivative within JVP_SYNTH_TOL."""
    lin = nn.Linear(8, 2).to(device)
    g = torch.Generator(device="cpu").manual_seed(DIAG_SEED + 99)
    with torch.no_grad():
        lin.weight.copy_(torch.randn(2, 8, generator=g).to(device))
        lin.bias.copy_(torch.randn(2, generator=g).to(device))
    x = torch.randn(32, 8, generator=g).to(device)
    params = dict(lin.named_parameters())
    tangents = {k: torch.randn(v.shape, generator=g).to(device) for k, v in params.items()}

    def f_lin(p: dict[str, torch.Tensor]) -> torch.Tensor:
        return functional_call(lin, p, (x,))

    out_p, jvp_out = jvp(f_lin, (params,), (tangents,))
    analytic = x @ tangents["weight"].T + tangents["bias"]
    max_err = float(torch.max(torch.abs(jvp_out - analytic)).item())
    return {"max_abs_err": max_err, "tol": JVP_SYNTH_TOL, "pass": bool(max_err <= JVP_SYNTH_TOL)}


def group_l2_norm(tensors: dict[str, torch.Tensor], is_head: bool) -> float:
    acc = 0.0
    for k, v in tensors.items():
        if k.startswith("head.") == is_head:
            acc += float(torch.sum(v.detach().double() ** 2).item())
    return math.sqrt(acc)


def build_shared_random_unnormalized(named_shapes: list[tuple[str, torch.Size]], device: torch.device) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(DIAG_SEED)
    out: dict[str, torch.Tensor] = {}
    for name, shape in named_shapes:
        out[name] = torch.randn(shape, generator=gen, dtype=torch.float32).to(device)
    return out


def build_3_normalized_directions(
    model: BinaryRoutingTransformer,
    shared_rand: dict[str, torch.Tensor],
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    device: torch.device,
) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, Any]]:
    params = {k: v.detach().clone() for k, v in model.named_parameters()}
    bb_theta_norm = group_l2_norm(params, is_head=False)
    hd_theta_norm = group_l2_norm(params, is_head=True)

    # 1) BACKBONE_ISOTROPIC
    raw_bb = {k: (torch.zeros_like(v) if k.startswith("head.") else shared_rand[k].clone()) for k, v in params.items()}
    raw_bb_norm = group_l2_norm(raw_bb, is_head=False)
    d_bb_iso = {k: v * (bb_theta_norm / max(raw_bb_norm, 1e-18)) for k, v in raw_bb.items()}

    # 2) READOUT_ISOTROPIC
    raw_hd = {k: (shared_rand[k].clone() if k.startswith("head.") else torch.zeros_like(v)) for k, v in params.items()}
    raw_hd_norm = group_l2_norm(raw_hd, is_head=True)
    d_hd_iso = {k: v * (hd_theta_norm / max(raw_hd_norm, 1e-18)) for k, v in raw_hd.items()}

    # 3) BACKBONE_GRADIENT from fixed train192 full-retained loss ONLY (zero optimizer step!)
    model.eval()
    model.zero_grad(set_to_none=True)
    loss = F.binary_cross_entropy_with_logits(model(x_tr), y_tr)
    grads = torch.autograd.grad(loss, list(model.parameters()), create_graph=False)
    raw_grad: dict[str, torch.Tensor] = {}
    for (name, _), g_t in zip(model.named_parameters(), grads):
        raw_grad[name] = torch.zeros_like(g_t) if name.startswith("head.") else g_t.detach().clone()
    raw_grad_norm = group_l2_norm(raw_grad, is_head=False)
    d_bb_grad = {k: v * (bb_theta_norm / max(raw_grad_norm, 1e-18)) for k, v in raw_grad.items()}
    model.zero_grad(set_to_none=True)

    dirs = {
        "BACKBONE_ISOTROPIC": d_bb_iso,
        "READOUT_ISOTROPIC": d_hd_iso,
        "BACKBONE_GRADIENT": d_bb_grad,
    }
    manifest = {
        "backbone_param_l2_norm": bb_theta_norm,
        "head_param_l2_norm": hd_theta_norm,
        "raw_grad_l2_norm": raw_grad_norm,
        "rel_eps_checks": {
            "BACKBONE_ISOTROPIC": (REL_EPS * group_l2_norm(d_bb_iso, False)) / max(bb_theta_norm, 1e-18),
            "READOUT_ISOTROPIC": (REL_EPS * group_l2_norm(d_hd_iso, True)) / max(hd_theta_norm, 1e-18),
            "BACKBONE_GRADIENT": (REL_EPS * group_l2_norm(d_bb_grad, False)) / max(bb_theta_norm, 1e-18),
        },
        "cross_group_leak_norms": {
            "BACKBONE_ISOTROPIC_head": group_l2_norm(d_bb_iso, True),
            "READOUT_ISOTROPIC_bb": group_l2_norm(d_hd_iso, False),
            "BACKBONE_GRADIENT_head": group_l2_norm(d_bb_grad, True),
        },
    }
    return dirs, manifest


def margin_stats_from_f(f_vec: np.ndarray) -> dict[str, Any]:
    s = np.sort(f_vec)
    n_ok = int(np.sum(f_vec > 0.0))
    return {
        "N_strict": n_ok,
        "rho_100": float(s[0]),
        "rho_95": float(s[256 - STRICT_MIN_OK]),
    }


def m52_sandwich_check(f_actual: np.ndarray, f_lin: np.ndarray) -> dict[str, Any]:
    delta = float(np.max(np.abs(f_actual - f_lin)))
    st_act = margin_stats_from_f(f_actual)
    st_lin = margin_stats_from_f(f_lin)
    n_lo = int(np.sum((f_lin - delta - 1e-12) > 0.0))
    n_hi = int(np.sum((f_lin + delta + 1e-12) > 0.0))
    n_ok = bool(n_lo <= st_act["N_strict"] <= n_hi)
    r100_ok = bool(abs(st_act["rho_100"] - st_lin["rho_100"]) <= delta + 1e-9)
    r95_ok = bool(abs(st_act["rho_95"] - st_lin["rho_95"]) <= delta + 1e-9)
    return {
        "delta_lin_inf": delta,
        "actual": st_act,
        "lin": st_lin,
        "N_lin_lower": n_lo,
        "N_lin_upper": n_hi,
        "sandwich_pass": bool(n_ok and r100_ok and r95_ok),
    }


def plot_directional_atlas(results: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.4))

    # (0,0) R35-P05: 5332 K & W full-retained rho_100^actual across 12 conditions
    ax = axes[0, 0]
    lbls, vals, cols = [], [], []
    for mk, col in [("seed_5332_K_step3000", "#1f77b4"), ("seed_5332_W_step3000", "#d62728")]:
        tag = "5332K" if "_K_" in mk else "5332W"
        for dn, dshort in zip(DIR_NAMES, ["BB_I", "HD_I", "BB_G"]):
            for sgn in ("plus", "minus"):
                lbls.append(f"{tag}\n{dshort}{'+' if sgn == 'plus' else '-'}")
                vals.append(results["models"][mk]["directions"][dn]["masks"]["full"][sgn]["actual"]["rho_100"])
                cols.append(col)
    x12 = np.arange(len(lbls))
    ax.bar(x12, vals, color=cols, alpha=0.85)
    ax.axhline(0.75, color="black", ls="--", lw=1.2, label="R35-P05 Threshold (0.75)")
    ax.set_xticks(x12)
    ax.set_xticklabels(lbls, fontsize=6.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Full-Retained rho_100^actual")
    ax.set_title("R35-P05: 5332 K/W Full-Retained Margin under +/-0.001 Perturbations")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # (0,1) R35-P06: Worst-singleton adverse loss D_K(d) vs D_W(d) for 5331 & 5332
    ax2 = axes[0, 1]
    xd = np.arange(6)
    d_lbls = [f"{s}\n{ds}" for s in (5331, 5332) for ds in ("BB_ISO", "HD_ISO", "BB_GRAD")]
    dk_vals = [results["r35_p06_comparison"][f"seed_{s}"][dn]["D_K"] for s in (5331, 5332) for dn in DIR_NAMES]
    dw_vals = [results["r35_p06_comparison"][f"seed_{s}"][dn]["D_W"] for s in (5331, 5332) for dn in DIR_NAMES]
    ax2.bar(xd - 0.18, dk_vals, 0.35, color="#1f77b4", label="D_K (K_keep)")
    ax2.bar(xd + 0.18, dw_vals, 0.35, color="#d62728", label="D_W (W_withdraw)")
    ax2.set_xticks(xd)
    ax2.set_xticklabels(d_lbls, fontsize=8)
    ax2.set_ylabel("Adverse Loss D_B(d) on L_1")
    ax2.set_title("R35-P06: Worst-Singleton Adverse-Direction Loss (K vs W)")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=8)

    # (1,0) M52 First-Order Residual delta_lin_inf (log scale) across models & directions (full mask)
    ax3 = axes[1, 0]
    xm = np.arange(len(MODEL_KEYS))
    w = 0.25
    for di, (dn, col) in enumerate(zip(DIR_NAMES, ["#1f77b4", "#ff7f0e", "#2ca02c"])):
        ds = [
            max(
                results["models"][mk]["directions"][dn]["masks"]["full"]["plus"]["delta_lin_inf"],
                results["models"][mk]["directions"][dn]["masks"]["full"]["minus"]["delta_lin_inf"],
            )
            for mk in MODEL_KEYS
        ]
        ax3.bar(xm + (di - 1) * w, ds, w, color=col, label=dn)
    ax3.set_yscale("log")
    ax3.set_xticks(xm)
    ax3.set_xticklabels(["5331K", "5331W", "5332K", "5332W"])
    ax3.set_ylabel("Max M52 Residual delta_lin_inf (full)")
    ax3.set_title("M52: First-Order JVP Linearity Residual at eps = 0.001")
    ax3.grid(axis="y", alpha=0.3)
    ax3.legend(fontsize=7.5)

    # (1,1) Baseline L_1 vs Worst Perturbed L_1 across 4 models
    ax4 = axes[1, 1]
    l0s = [results["models"][mk]["baseline_L1"] for mk in MODEL_KEYS]
    lw_min = [
        min(
            min(results["models"][mk]["directions"][dn]["L1_plus"], results["models"][mk]["directions"][dn]["L1_minus"])
            for dn in DIR_NAMES
        )
        for mk in MODEL_KEYS
    ]
    ax4.bar(xm - 0.18, l0s, 0.35, color="#2ca02c", label="Baseline L_1^0")
    ax4.bar(xm + 0.18, lw_min, 0.35, color="#9467bd", label="Min Perturbed L_1 (+/-0.001)")
    ax4.axhline(0.0, color="black", ls=":", lw=1.1)
    ax4.set_xticks(xm)
    ax4.set_xticklabels(["5331K", "5331W", "5332K", "5332W"])
    ax4.set_ylabel("Worst Singleton Reserve L_1")
    ax4.set_title("Baseline vs Worst Perturbed Singleton Reserve L_1")
    ax4.grid(axis="y", alpha=0.3)
    ax4.legend(fontsize=8)

    fig.suptitle("Project SPECTRA Sprint 36 — DIRECTIONAL-PARAMETER-RESERVE-PROBE Atlas", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 36 Probe D (DIRECTIONAL-PARAMETER-RESERVE-PROBE)")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test")
    args = parser.parse_args()

    t_start = time.perf_counter()
    base_dir = resolve_base_dir()
    out_dir = resolve_out_dir(args.dry_run)
    out_dir.mkdir(parents=True, exist_ok=True)
    s35_dir = base_dir / "results/sprint35_colab/probe_d"

    device = torch.device("cpu" if args.dry_run or not torch.cuda.is_available() else "cuda")
    x_all, y_bits, train_idx, _, t_x = build_task_x_dataset()
    x_all, y_bits, train_idx = x_all.to(device), y_bits.to(device), train_idx.to(device)
    x_tr, y_tr = x_all[train_idx], y_bits[train_idx]
    t_x_t = torch.from_numpy(t_x.astype(np.float32)).to(device)

    ck_all = torch.load(s35_dir / "final_model_states.pt", map_location="cpu", weights_only=False)
    s35_npz = np.load(s35_dir / "raw_logits.npz")

    # Synthetic JVP linear model calibration BEFORE touching global RNG
    jvp_synth = run_synthetic_jvp_control(device)

    # Capture RNG snapshot after setup to verify complete invariance across all probe calls
    rng_before = capture_rng_snapshot()

    # Build shared unnormalized random tensor once using isolated CPU Generator(36001)
    proto = BinaryRoutingTransformer().to(device)
    named_shapes = [(n, p.shape) for n, p in proto.named_parameters()]
    shared_rand = build_shared_random_unnormalized(named_shapes, device)

    # Reset RNG snapshot after proto init (proto uses torch.randn in __init__)
    rng_before = capture_rng_snapshot()

    mask_tensors_primary = {name: mask_id_to_tensor(mid, device) for name, mid in PRIMARY_MASKS}
    mask_tensors_pair = {name: mask_id_to_tensor(mid, device) for name, mid in PAIR_MASKS}
    eval_pairs = not args.dry_run

    models_out: dict[str, Any] = {}
    dir_manifests: dict[str, Any] = {}
    jvp_npz: dict[str, np.ndarray] = {}
    pert_npz: dict[str, np.ndarray] = {}

    max_ref_logit_diff = 0.0
    max_zero_dir_diff = 0.0
    max_rel_eps_err = 0.0
    max_cross_leak = 0.0
    all_m52_pass = True
    all_hash_unchanged = True

    for mk in MODEL_KEYS:
        model = proto
        model.load_state_dict(copy.deepcopy(ck_all[mk]))
        model.eval()
        hash_before = state_dict_sha256(model.state_dict())

        # Stage 1: Verify FP32 eval forward vs Sprint 35 raw_logits.npz
        ref_cube = s35_npz[mk]
        base_logits: dict[str, np.ndarray] = {}
        base_b_x: dict[str, float] = {}
        base_f0: dict[str, np.ndarray] = {}
        base_stats: dict[str, Any] = {}
        with torch.no_grad():
            for mname, mid in PRIMARY_MASKS:
                lg = model(x_all, mask_tensors_primary[mname]).detach().cpu().numpy()
                diff = float(np.max(np.abs(lg - ref_cube[mid])))
                max_ref_logit_diff = max(max_ref_logit_diff, diff)
                z1 = lg[:, 1].astype(np.float64)
                b_x = float(np.dot(z1, t_x) / 256.0)
                f0 = (t_x * z1) / b_x
                base_logits[mname] = lg
                base_b_x[mname] = b_x
                base_f0[mname] = f0
                base_stats[mname] = margin_stats_from_f(f0)

            if eval_pairs:
                for pname, pmid in PAIR_MASKS:
                    lg = model(x_all, mask_tensors_pair[pname]).detach().cpu().numpy()
                    z1 = lg[:, 1].astype(np.float64)
                    b_x = float(np.dot(z1, t_x) / 256.0)
                    f0 = (t_x * z1) / b_x
                    base_b_x[pname] = b_x
                    base_f0[pname] = f0
                    base_stats[pname] = margin_stats_from_f(f0)

        # Zero-direction exact match check
        params_base = {k: v.detach().clone() for k, v in model.named_parameters()}
        with torch.no_grad():
            lg_z = functional_call(model, params_base, (x_all, mask_tensors_primary["full"])).detach().cpu().numpy()
            max_zero_dir_diff = max(max_zero_dir_diff, float(np.max(np.abs(lg_z - base_logits["full"]))))

        # Stage 2: Build 3 normalized directions
        dirs, dman = build_3_normalized_directions(model, shared_rand, x_tr, y_tr, device)
        dir_manifests[mk] = dman
        for v in dman["rel_eps_checks"].values():
            max_rel_eps_err = max(max_rel_eps_err, abs(v - REL_EPS))
        for v in dman["cross_group_leak_norms"].values():
            max_cross_leak = max(max_cross_leak, v)

        s_rho95_base = [base_stats[f"h{h}"]["rho_95"] for h in range(8)]
        l1_base = float(min(s_rho95_base))
        argmin_base = int(np.argmin(s_rho95_base))

        # Stage 3-6: JVP + +/-0.001 forward + M52 sandwich
        dirs_out: dict[str, Any] = {}
        for dn in DIR_NAMES:
            d_vec = dirs[dn]
            p_plus = {k: params_base[k] + REL_EPS * d_vec[k] for k in params_base}
            p_minus = {k: params_base[k] - REL_EPS * d_vec[k] for k in params_base}

            mask_results: dict[str, Any] = {}
            jvp_stack = np.zeros((len(PRIMARY_MASKS), 256), dtype=np.float32)
            pert_plus_stack = np.zeros((len(PRIMARY_MASKS), 256), dtype=np.float32)
            pert_minus_stack = np.zeros((len(PRIMARY_MASKS), 256), dtype=np.float32)

            for mi, (mname, _) in enumerate(PRIMARY_MASKS):
                mt = mask_tensors_primary[mname]
                b0 = base_b_x[mname]
                f0 = base_f0[mname]

                def f_scalar(p: dict[str, torch.Tensor]) -> torch.Tensor:
                    out = functional_call(model, p, (x_all, mt))[:, 1]
                    return (out * t_x_t) / b0

                _, j_t = jvp(f_scalar, (params_base,), (d_vec,))
                j_np = j_t.detach().cpu().numpy().astype(np.float64)
                jvp_stack[mi] = j_np.astype(np.float32)

                with torch.no_grad():
                    fp = functional_call(model, p_plus, (x_all, mt))[:, 1].detach().cpu().numpy().astype(np.float64) * t_x / b0
                    fm = functional_call(model, p_minus, (x_all, mt))[:, 1].detach().cpu().numpy().astype(np.float64) * t_x / b0
                pert_plus_stack[mi] = fp.astype(np.float32)
                pert_minus_stack[mi] = fm.astype(np.float32)

                sw_p = m52_sandwich_check(fp, f0 + REL_EPS * j_np)
                sw_m = m52_sandwich_check(fm, f0 - REL_EPS * j_np)
                all_m52_pass = all_m52_pass and sw_p["sandwich_pass"] and sw_m["sandwich_pass"]

                r95_0, r100_0 = base_stats[mname]["rho_95"], base_stats[mname]["rho_100"]
                r95_p, r95_m = sw_p["actual"]["rho_95"], sw_m["actual"]["rho_95"]
                r100_p, r100_m = sw_p["actual"]["rho_100"], sw_m["actual"]["rho_100"]
                mask_results[mname] = {
                    "base": base_stats[mname],
                    "plus": sw_p,
                    "minus": sw_m,
                    "S_95": max(abs(r95_p - r95_0), abs(r95_m - r95_0)),
                    "D_95": max(0.0, r95_0 - r95_p, r95_0 - r95_m),
                    "S_100": max(abs(r100_p - r100_0), abs(r100_m - r100_0)),
                    "D_100": max(0.0, r100_0 - r100_p, r100_0 - r100_m),
                }

            jvp_npz[f"{mk}_{dn}_primary"] = jvp_stack
            pert_npz[f"{mk}_{dn}_plus_primary"] = pert_plus_stack
            pert_npz[f"{mk}_{dn}_minus_primary"] = pert_minus_stack

            # Aux 28 pairs (if within soft diagnostic budget and not dry-run)
            pair_summary = {"evaluated": False}
            if eval_pairs and (time.perf_counter() - t_start) < SOFT_DIAG_DEADLINE_SEC:
                p_min_plus, p_min_minus, p_max_delta = 1e9, 1e9, 0.0
                p_sw_all = True
                for pname, _ in PAIR_MASKS:
                    mt = mask_tensors_pair[pname]
                    b0 = base_b_x[pname]
                    f0 = base_f0[pname]

                    def f_pair(p: dict[str, torch.Tensor]) -> torch.Tensor:
                        out = functional_call(model, p, (x_all, mt))[:, 1]
                        return (out * t_x_t) / b0

                    _, j_t = jvp(f_pair, (params_base,), (d_vec,))
                    j_np = j_t.detach().cpu().numpy().astype(np.float64)
                    with torch.no_grad():
                        fp = functional_call(model, p_plus, (x_all, mt))[:, 1].detach().cpu().numpy().astype(np.float64) * t_x / b0
                        fm = functional_call(model, p_minus, (x_all, mt))[:, 1].detach().cpu().numpy().astype(np.float64) * t_x / b0
                    sw_p = m52_sandwich_check(fp, f0 + REL_EPS * j_np)
                    sw_m = m52_sandwich_check(fm, f0 - REL_EPS * j_np)
                    p_sw_all = p_sw_all and sw_p["sandwich_pass"] and sw_m["sandwich_pass"]
                    p_min_plus = min(p_min_plus, sw_p["actual"]["rho_95"])
                    p_min_minus = min(p_min_minus, sw_m["actual"]["rho_95"])
                    p_max_delta = max(p_max_delta, sw_p["delta_lin_inf"], sw_m["delta_lin_inf"])
                all_m52_pass = all_m52_pass and p_sw_all
                pair_summary = {"evaluated": True, "min_pair_rho95_plus": p_min_plus, "min_pair_rho95_minus": p_min_minus, "max_pair_delta_lin_inf": p_max_delta, "all_pair_sandwich_pass": p_sw_all}

            s_plus = [mask_results[f"h{h}"]["plus"]["actual"]["rho_95"] for h in range(8)]
            s_minus = [mask_results[f"h{h}"]["minus"]["actual"]["rho_95"] for h in range(8)]
            l1_plus, l1_minus = float(min(s_plus)), float(min(s_minus))
            d_l1 = max(0.0, l1_base - l1_plus, l1_base - l1_minus)
            s_l1 = max(abs(l1_plus - l1_base), abs(l1_minus - l1_base))
            dirs_out[dn] = {
                "L1_base": l1_base,
                "L1_plus": l1_plus,
                "L1_minus": l1_minus,
                "S_L1": s_l1,
                "D_L1": d_l1,
                "argmin_head_base": f"h{argmin_base}",
                "argmin_head_plus": f"h{int(np.argmin(s_plus))}",
                "argmin_head_minus": f"h{int(np.argmin(s_minus))}",
                "argmin_switched": bool(int(np.argmin(s_plus)) != argmin_base or int(np.argmin(s_minus)) != argmin_base),
                "masks": mask_results,
                "aux_28_pairs": pair_summary,
            }

        hash_after = state_dict_sha256(model.state_dict())
        all_hash_unchanged = all_hash_unchanged and (hash_before == hash_after)
        models_out[mk] = {
            "param_sha256": hash_before,
            "hash_unchanged": hash_before == hash_after,
            "baseline_L1": l1_base,
            "baseline_argmin_head": f"h{argmin_base}",
            "directions": dirs_out,
        }

    rng_after = capture_rng_snapshot()
    rng_inv_ok = rng_snapshots_equal(rng_before, rng_after)

    # Calibration guard check
    ref_tol = 1e-4 if args.dry_run else 0.0
    gpu_guards = {
        "max_ref_logit_diff": max_ref_logit_diff,
        "ref_logit_tol": ref_tol,
        "ref_logit_match_ok": bool(max_ref_logit_diff <= ref_tol),
        "max_zero_dir_diff": max_zero_dir_diff,
        "zero_dir_exact_ok": bool(max_zero_dir_diff == 0.0),
        "max_rel_eps_err": max_rel_eps_err,
        "rel_eps_ok": bool(max_rel_eps_err <= 1e-6),
        "max_cross_group_leak": max_cross_leak,
        "cross_group_leak_ok": bool(max_cross_leak == 0.0),
        "jvp_synthetic_linear_control": jvp_synth,
        "all_m52_sandwich_pass": all_m52_pass,
        "all_model_hashes_unchanged": all_hash_unchanged,
        "rng_invariance_ok": rng_inv_ok,
        "optimizer_steps": 0,
    }
    gpu_guards["all_pass"] = bool(
        gpu_guards["ref_logit_match_ok"]
        and gpu_guards["zero_dir_exact_ok"]
        and gpu_guards["rel_eps_ok"]
        and gpu_guards["cross_group_leak_ok"]
        and jvp_synth["pass"]
        and all_m52_pass
        and all_hash_unchanged
        and rng_inv_ok
    )

    # Score R35-P05: ALL 12/12 on 5332 K & W full-retained have rho_100^actual >= 0.75
    p05_vals = []
    for mk in ("seed_5332_K_step3000", "seed_5332_W_step3000"):
        for dn in DIR_NAMES:
            for sgn in ("plus", "minus"):
                p05_vals.append(models_out[mk]["directions"][dn]["masks"]["full"][sgn]["actual"]["rho_100"])
    p05_pass_cnt = sum(1 for v in p05_vals if v >= 0.75)
    p05_st = "CONFIRMED" if (gpu_guards["all_pass"] and p05_pass_cnt == 12) else ("NOT_TESTED" if not gpu_guards["all_pass"] else "FALSIFIED")

    # Score R35-P06: BOTH 5331 & 5332 have >= 2/3 directions with D_K(d) < D_W(d)
    p06_comp: dict[str, Any] = {}
    p06_seeds_ok = 0
    for s in (5331, 5332):
        mk_k, mk_w = f"seed_{s}_K_step3000", f"seed_{s}_W_step3000"
        s_comp: dict[str, Any] = {}
        wins = 0
        for dn in DIR_NAMES:
            dk = models_out[mk_k]["directions"][dn]["D_L1"]
            dw = models_out[mk_w]["directions"][dn]["D_L1"]
            ok = bool(dk < dw)
            wins += int(ok)
            s_comp[dn] = {"D_K": dk, "D_W": dw, "D_K_lt_D_W": ok}
        p06_comp[f"seed_{s}"] = s_comp
        if wins >= 2:
            p06_seeds_ok += 1
    p06_st = "CONFIRMED" if (gpu_guards["all_pass"] and p06_seeds_ok == 2) else ("NOT_TESTED" if not gpu_guards["all_pass"] else "FALSIFIED")

    elapsed = time.perf_counter() - t_start
    main_out = {
        "schema_version": "1.0",
        "experiment": "DIRECTIONAL-PARAMETER-RESERVE-PROBE",
        "sprint": "Sprint 36",
        "round": "Round 35",
        "dry_run": args.dry_run,
        "device": str(device),
        "elapsed_sec": elapsed,
        "guards": gpu_guards,
        "predictions": {
            "R35-P01_gpu": "PASS" if gpu_guards["all_pass"] else "FAIL",
            "R35-P05": p05_st,
            "R35-P06": p06_st,
        },
        "r35_p05_summary": {"pass_count": p05_pass_cnt, "total": 12, "min_rho100_actual": min(p05_vals)},
        "r35_p06_comparison": p06_comp,
        "models": models_out,
    }

    plot_directional_atlas(main_out, out_dir / "directional_parameter_reserve_atlas.png")
    (out_dir / "colab_sprint36_d_results.json").write_text(json.dumps(main_out, indent=2), encoding="utf-8")
    (out_dir / "calibration_audit.json").write_text(json.dumps(gpu_guards, indent=2), encoding="utf-8")
    (out_dir / "parameter_direction_manifest.json").write_text(json.dumps({"diag_seed": DIAG_SEED, "rel_eps": REL_EPS, "models": dir_manifests}, indent=2), encoding="utf-8")
    np.savez_compressed(out_dir / "directional_jvp_logits.npz", **jvp_npz)
    np.savez_compressed(out_dir / "perturbed_logits.npz", **pert_npz)

    print(f"[Sprint 36 GPU] Done in {elapsed:.2f}s | Guards PASS={gpu_guards['all_pass']} (ref={max_ref_logit_diff:.1e}, z={max_zero_dir_diff:.1e}, jvp_synth={jvp_synth['max_abs_err']:.1e}, m52={all_m52_pass}, hash_inv={all_hash_unchanged}, rng_inv={rng_inv_ok})")
    print(f"  Predictions: R35-P01_gpu={main_out['predictions']['R35-P01_gpu']}, R35-P05={p05_st} ({p05_pass_cnt}/12, min={min(p05_vals):.4f}), R35-P06={p06_st} ({p06_seeds_ok}/2)")
    if not gpu_guards["all_pass"]:
        raise RuntimeError(f"Sprint 36 GPU calibration guard failed: {gpu_guards}")


if __name__ == "__main__":
    main()
