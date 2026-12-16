"""Project SPECTRA — Sprint 40 Colab GPU Experiment (`ARCHITECTURAL-TRANSFER-TANGENT-PROBE`):
Variable-Architecture Calibration (`REF(2,4,64)` vs `DEEP(4,2,64)`),
Fixed Fresh Training (4 models x 1,000 updates = 4,000 updates across unused seeds `[5333, 5334]`,
with decoupled RNGs so `REF` and `DEEP` share bit-identical 1,000-step mask sequences per seed),
and Zero-Perturbation / Zero-Optimizer-Step Step-1000 Module-Resolved Gram & JVP Diagnostics
(`M71..M80`, `R39-P01..P04, P06`).

Strictly obeys `AST assert == 0`, `diagnostic_parameter_perturbations == 0`,
`diagnostic_optimizer_steps == 0`, and Colab T4 budget <= 180s (165s soft cap + 15s save).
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
LR = 0.0015
PHASE1_WD = 1.0
PHASE2_BB_WD = 0.1
PHASE2_HEAD_WD = 1.0
PHASE1_STEPS = 500
TOTAL_STEPS = 1000
REPLACE_EVERY = 10
STRICT_MIN_OK = 244
DIAG_SEED = 40001
JVP_SYNTH_TOL = 1e-6
SOFT_DEADLINE_SEC = 165.0

SEEDS = [5333, 5334]
ARCH_SPECS = [
    ("REF", 2, 4, D_MODEL),
    ("DEEP", 4, 2, D_MODEL),
]
RUN_ORDER = [(5333, "REF"), (5333, "DEEP"), (5334, "REF"), (5334, "DEEP")]
MOD_NAMES = ["EMBED_LN", "MLP", "ATTN"]
ALL_38_MASKS = (
    [("empty", 0), ("full", 255)]
    + [(f"h{h}", 1 << h) for h in range(8)]
    + [(f"h{i}_h{j}", (1 << i) | (1 << j)) for i in range(8) for j in range(i + 1, 8)]
)
DRY_RUN_9_MASKS = [("full", 255)] + [(f"h{h}", 1 << h) for h in range(8)]
POPCOUNT_8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)


def resolve_base_dir() -> Path:
    drive_base = Path("/content/drive/MyDrive/project-spectra")
    return drive_base if drive_base.exists() else Path(".")


def resolve_out_dir(dry_run: bool) -> Path:
    drive_base = Path("/content/drive/MyDrive/project-spectra")
    if drive_base.exists():
        return Path("/tmp/spectra_sprint40_dry_run") if dry_run else (drive_base / "results/sprint40_colab/probe_d")
    return Path("results/sprint40_colab/probe_d_dry_run") if dry_run else Path("results/sprint40_colab/probe_d")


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
    """Variable-architecture BinaryRoutingTransformer with strictly dynamic self.n_layers / self.n_heads mask slicing."""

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
                hm = full_mask[start:end]
            h = blk(h, hm)
        return self.head(self.ln_f(h).mean(dim=1))


def generate_seed_mask_sequence(seed: int, total_steps: int, phase1_steps: int, replace_every: int) -> tuple[list[int], str]:
    """Generate deterministic mask sequence decoupled from model initialization RNG."""
    mr = np.random.default_rng(seed * 1000 + 40)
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
    seq_hash = hashlib.sha256(json.dumps(seq).encode("utf-8")).hexdigest()
    return seq, seq_hash


def transplant_to_2group_adamw(model: BinaryRoutingTransformer, old_opt: torch.optim.AdamW, device: torch.device) -> torch.optim.AdamW:
    named = list(model.named_parameters())
    bb_named = [(n, p) for n, p in named if not n.startswith("head.")]
    hd_named = [(n, p) for n, p in named if n.startswith("head.")]
    old_snap = old_opt.state_dict()
    old_states = old_snap["state"]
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


def compute_layer_block_alignment(gram: np.ndarray, n_layers: int, n_heads: int) -> dict[str, Any]:
    """M78: B_layer = C_within - C_between for fixed architecture layer blocks (no reordering)."""
    within_vals, between_vals = [], []
    n_tot = n_layers * n_heads
    for i in range(n_tot):
        for j in range(i + 1, n_tot):
            if (i // n_heads) == (j // n_heads):
                within_vals.append(float(gram[i, j]))
            else:
                between_vals.append(float(gram[i, j]))
    c_w = float(np.mean(within_vals))
    c_b = float(np.mean(between_vals))
    return {
        "n_within_pairs": len(within_vals),
        "n_between_pairs": len(between_vals),
        "C_within": c_w,
        "C_between": c_b,
        "B_layer": c_w - c_b,
    }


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


def run_stage0_arch_calibration(base_dir: Path, x_all: torch.Tensor, x_tr: torch.Tensor, y_tr: torch.Tensor, device: torch.device) -> dict[str, Any]:
    """Verify REF bit-exact match with Sprint 35 model, empty-mask isolation, and exact 0.0 inactive ATTN head gradients."""
    s35_ck = torch.load(base_dir / "results/sprint35_colab/probe_d/final_model_states.pt", map_location="cpu", weights_only=False)
    s35_npz = np.load(base_dir / "results/sprint35_colab/probe_d/raw_logits.npz")
    ref_m = BinaryRoutingTransformer(n_layers=2, n_heads=4, d_model=D_MODEL).to(device)
    ref_m.load_state_dict(s35_ck["seed_5331_K_step3000"])
    ref_m.eval()
    ref_max_diff = 0.0
    with torch.no_grad():
        for mid in [0, 255] + [1 << h for h in range(8)]:
            lg = ref_m(x_all, mask_id_to_tensor(mid, 8, device)).detach().cpu().numpy()
            ref_max_diff = max(ref_max_diff, float(np.max(np.abs(lg - s35_npz["seed_5331_K_step3000"][mid]))))

    arch_checks: dict[str, Any] = {}
    for aname, nl, nh, dm in ARCH_SPECS:
        torch.manual_seed(DIAG_SEED + nl)
        m = BinaryRoutingTransformer(n_layers=nl, n_heads=nh, d_model=dm).to(device)
        m.eval()
        # Check empty mask cross-token isolation
        with torch.no_grad():
            z0 = m(x_all, mask_id_to_tensor(0, nl * nh, device))[:, 1].detach().cpu().numpy().astype(np.float64)
            zg = z0.reshape(16, 16)
            cm = float(zg.mean())
            add = (cm + (zg.mean(axis=1) - cm)[:, None] + (zg.mean(axis=0) - cm)[None, :]).reshape(256)
            k0_ratio = float(np.sum((z0 - add) ** 2) / max(float(np.sum(z0 ** 2)), 1e-18))

        # Check ATTN gradient support disjointness across all 8 singletons
        attn_params = [n for n, _ in m.named_parameters() if classify_param_module(n) == "ATTN"]
        g_attn_list = []
        for h in range(nl * nh):
            m.zero_grad(set_to_none=True)
            loss_h = F.binary_cross_entropy_with_logits(m(x_tr, mask_id_to_tensor(1 << h, nl * nh, device))[:, 1], y_tr[:, 1])
            grads = torch.autograd.grad(loss_h, list(m.parameters()), create_graph=False)
            g_attn = {n: g.detach().double() for (n, _), g in zip(m.named_parameters(), grads) if n in attn_params}
            g_attn_list.append(g_attn)
        max_offdiag = 0.0
        for i in range(nl * nh):
            for j in range(i + 1, nl * nh):
                ov = sum(float(torch.sum(torch.abs(g_attn_list[i][k]) * torch.abs(g_attn_list[j][k])).item()) for k in attn_params)
                max_offdiag = max(max_offdiag, ov)
        arch_checks[aname] = {"n_layers": nl, "n_heads": nh, "k0_cross_ratio": k0_ratio, "attn_support_overlap_max": max_offdiag, "bias_free_attn": all("bias" not in n for n in attn_params)}

    return {
        "ref_vs_s35_max_diff": ref_max_diff,
        "arch_checks": arch_checks,
        "all_pass": bool(
            all(v["k0_cross_ratio"] < 1e-12 and v["attn_support_overlap_max"] == 0.0 and v["bias_free_attn"] for v in arch_checks.values())
        ),
    }


@torch.no_grad()
def eval_checkpoint_summary(model: BinaryRoutingTransformer, x_all: torch.Tensor, x_tr: torch.Tensor, y_tr: torch.Tensor, x_te: torch.Tensor, y_np: np.ndarray, y_te_np: np.ndarray, t_x: np.ndarray, device: torch.device, fast_dry: bool) -> dict[str, Any]:
    model.eval()
    tr_loss = float(F.binary_cross_entropy_with_logits(model(x_tr), y_tr).item())
    p_te = (model(x_te).detach().cpu().numpy() > 0.0).astype(np.int64)
    te_acc = float(np.mean((p_te[:, 0] == y_te_np[:, 0]) & (p_te[:, 1] == y_te_np[:, 1])))

    lg_full = model(x_all).detach().cpu().numpy()
    p_full = (lg_full > 0.0).astype(np.int64)
    full_acc = float(np.mean((p_full[:, 0] == y_np[:, 0]) & (p_full[:, 1] == y_np[:, 1])))
    z_f = lg_full[:, 1].astype(np.float64)
    b_f = float(np.dot(z_f, t_x) / 256.0)
    r_f = z_f - b_f * t_x
    fsnr_f = float((256.0 * (b_f ** 2)) / max(float(np.sum(r_f ** 2)), 1e-18)) if b_f > 0 else 0.0

    singles = {}
    n_1 = 0
    for h in range(8):
        lg = model(x_all, mask_id_to_tensor(1 << h, 8, device)).detach().cpu().numpy()
        z1 = lg[:, 1].astype(np.float64)
        b_h = float(np.dot(z1, t_x) / 256.0)
        n_ok = int(np.sum((z1 * t_x) > 0.0))
        if n_ok >= STRICT_MIN_OK:
            n_1 += 1
        if b_h > 1e-12:
            f_h = (t_x * z1) / b_h
            s_h = np.sort(f_h)
            r95, r100 = float(s_h[256 - STRICT_MIN_OK]), float(s_h[0])
        else:
            r95 = r100 = None
        singles[f"h{h}"] = {"b_X": b_h, "N_strict": n_ok, "rho_95": r95, "rho_100": r100}

    if fast_dry:
        r_2 = f_all = None
    else:
        ok_all = np.zeros(256, dtype=bool)
        for m in range(1, 256):
            lg = model(x_all, mask_id_to_tensor(m, 8, device)).detach().cpu().numpy()
            ok_all[m] = int(np.sum((lg[:, 1].astype(np.float64) * t_x) > 0.0)) >= STRICT_MIN_OK
        r_2 = float(np.mean(ok_all[POPCOUNT_8 == 2]))
        f_all = float(np.mean(ok_all[1:]))

    return {
        "train_loss": tr_loss,
        "test_acc": te_acc,
        "full_both_bit_acc": full_acc,
        "full_b_X": b_f,
        "FSNR_full": fsnr_f,
        "R_1": n_1 / 8.0,
        "n_1": n_1,
        "R_2": r_2,
        "F_all": f_all,
        "singletons": singles,
    }


def plot_sprint40_atlas(res: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2))
    mkeys = list(res["models"].keys())
    xm = np.arange(len(mkeys))
    lbls = [k.replace("seed_", "").replace("_step1000", "") for k in mkeys]

    # (0,0) R39-P02: q_S = q_E + q_M vs q_A
    ax = axes[0, 0]
    qs = [res["models"][k]["tangent_budget"]["q_S"] for k in mkeys]
    qa = [res["models"][k]["tangent_budget"]["q_shares"]["ATTN"] for k in mkeys]
    ax.bar(xm - 0.18, qs, 0.35, color="#1f77b4", label="q_S = q_E + q_M")
    ax.bar(xm + 0.18, qa, 0.35, color="#d62728", label="q_A (ATTN)")
    ax.axhline(0.95, color="black", ls="--", lw=1.1, label="R39-P02 Threshold (0.95)")
    ax.set_xticks(xm)
    ax.set_xticklabels(lbls)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Tangent Energy Share")
    ax.set_title("R39-P02: Shared-Layer Dominance q_S = 1 - q_A")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.5)

    # (0,1) R39-P03: Layer-Block Alignment B_layer
    ax2 = axes[0, 1]
    bl = [res["models"][k]["gram_summary"]["layer_block_alignment"]["B_layer"] for k in mkeys]
    ax2.bar(xm, bl, 0.5, color="#2ca02c")
    ax2.axhline(0.10, color="#d62728", ls="--", lw=1.1, label="R39-P03 Threshold (0.10)")
    ax2.axhline(0.0, color="black", ls=":", lw=1.0)
    ax2.set_xticks(xm)
    ax2.set_xticklabels(lbls)
    ax2.set_ylabel("B_layer = C_within - C_between")
    ax2.set_title("R39-P03 (M78): Layer-Block Alignment")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=7.5)

    # (1,0) R39-P04: Cross-Module Tangent Interaction I_tan
    ax3 = axes[1, 0]
    it = [res["models"][k]["tangent_budget"]["I_tan"] for k in mkeys]
    ax3.bar(xm, it, 0.5, color="#9467bd")
    ax3.axhline(0.20, color="#d62728", ls="--", lw=1.1, label="R39-P04 Threshold (0.20)")
    ax3.axhline(0.0, color="black", ls=":", lw=1.0)
    ax3.set_xticks(xm)
    ax3.set_xticklabels(lbls)
    ax3.set_ylabel("I_tan")
    ax3.set_title("R39-P04: Cross-Module Tangent Constructive Interference")
    ax3.grid(axis="y", alpha=0.3)
    ax3.legend(fontsize=7.5)

    # (1,1) R39-P06: Shared-to-Private Directional Sensitivity Ratio T_{S/A}
    ax4 = axes[1, 1]
    tsa = [res["models"][k]["tangent_budget"]["T_S_over_A"] for k in mkeys]
    ax4.bar(xm, tsa, 0.5, color="#ff7f0e")
    ax4.axhline(3.0, color="#d62728", ls="--", lw=1.1, label="R39-P06 Threshold (3.0)")
    ax4.set_xticks(xm)
    ax4.set_xticklabels(lbls)
    ax4.set_ylabel("T_{S/A}")
    ax4.set_title("R39-P06 (M80): Shared-to-Private Sensitivity Ratio")
    ax4.grid(axis="y", alpha=0.3)
    ax4.legend(fontsize=7.5)

    fig.suptitle("Project SPECTRA Sprint 40 — ARCHITECTURAL-TRANSFER-TANGENT-PROBE Atlas", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 40 Probe D (ARCHITECTURAL-TRANSFER-TANGENT-PROBE)")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test")
    args = parser.parse_args()

    t_start = time.perf_counter()
    base_dir = resolve_base_dir()
    out_dir = resolve_out_dir(args.dry_run)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu" if args.dry_run or not torch.cuda.is_available() else "cuda")
    x_all, y_bits, train_idx, test_idx, t_x = build_task_x_dataset()
    x_all, y_bits = x_all.to(device), y_bits.to(device)
    train_idx, test_idx = train_idx.to(device), test_idx.to(device)
    x_tr, y_tr, x_te = x_all[train_idx], y_bits[train_idx], x_all[test_idx]
    y_np = y_bits.detach().cpu().numpy().astype(np.int64)
    y_te_np = y_np[test_idx.detach().cpu().numpy()]
    t_x_t = torch.from_numpy(t_x.astype(np.float32)).to(device)

    total_steps = 20 if args.dry_run else TOTAL_STEPS
    phase1_steps = 10 if args.dry_run else PHASE1_STEPS
    replace_every = 5 if args.dry_run else REPLACE_EVERY
    run_list = [(5333, "REF"), (5333, "DEEP")] if args.dry_run else RUN_ORDER
    eval_masks = DRY_RUN_9_MASKS if args.dry_run else ALL_38_MASKS
    mask_tensors = {name: mask_id_to_tensor(mid, 8, device) for name, mid in ALL_38_MASKS}

    # Stage 0: Architecture & JVP Calibration
    jvp_synth = run_synthetic_jvp_control(device)
    arch_cal = run_stage0_arch_calibration(base_dir, x_all, x_tr, y_tr, device)

    # Pre-generate decoupled per-seed mask sequences (identical for REF and DEEP!)
    seed_masks: dict[int, list[int]] = {}
    mask_manifest: dict[str, Any] = {}
    for s in sorted(set(x[0] for x in run_list)):
        seq, shash = generate_seed_mask_sequence(s, total_steps, phase1_steps, replace_every)
        seed_masks[s] = seq
        mask_manifest[f"seed_{s}"] = {"total_steps": total_steps, "phase1_steps": phase1_steps, "sha256": shash}

    mod_gram_npz: dict[str, np.ndarray] = {}
    jvp_norm_npz: dict[str, np.ndarray] = {}
    jvp_raw_npz: dict[str, np.ndarray] = {}
    model_states: dict[str, Any] = {}
    training_ts: dict[str, Any] = {}
    models_out: dict[str, Any] = {}
    arch_specs_map = {a[0]: a for a in ARCH_SPECS}

    max_m71_err = 0.0
    max_attn_offdiag = 0.0
    max_attn_atilde_err = 0.0
    min_mod_eig = 1e9
    max_m73_add_rel = 0.0
    max_cross_bal_rel = 0.0
    all_diag_hash_inv = True
    all_diag_rng_inv = True
    total_train_updates = 0

    for seed, arch in run_list:
        if not args.dry_run and (time.perf_counter() - t_start) >= SOFT_DEADLINE_SEC:
            break
        _, nl, nh, dm = arch_specs_map[arch]
        mk = f"seed_{seed}_{arch}_step{total_steps}"

        # Deterministic model init RNG (decoupled from mask sequence RNG)
        init_seed = seed * 10 + (0 if arch == "REF" else 1)
        torch.manual_seed(init_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(init_seed)
        model = BinaryRoutingTransformer(n_layers=nl, n_heads=nh, d_model=dm).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=PHASE1_WD, foreach=False, fused=False)
        seq = seed_masks[seed]
        ts_rec = {"step_0": eval_checkpoint_summary(model, x_all, x_tr, y_tr, x_te, y_np, y_te_np, t_x, device, args.dry_run)}

        for step in range(1, total_steps + 1):
            if step == phase1_steps + 1:
                opt = transplant_to_2group_adamw(model, opt, device)
            model.train()
            opt.zero_grad()
            mt = mask_id_to_tensor(seq[step - 1], 8, device)
            loss = 0.5 * F.binary_cross_entropy_with_logits(model(x_tr), y_tr) + 0.5 * F.binary_cross_entropy_with_logits(model(x_tr, mt), y_tr)
            loss.backward()
            opt.step()
            total_train_updates += 1
            if step == phase1_steps:
                ts_rec[f"step_{step}"] = eval_checkpoint_summary(model, x_all, x_tr, y_tr, x_te, y_np, y_te_np, t_x, device, args.dry_run)

        ts_rec[f"step_{total_steps}"] = eval_checkpoint_summary(model, x_all, x_tr, y_tr, x_te, y_np, y_te_np, t_x, device, args.dry_run)
        training_ts[mk] = ts_rec
        model_states[mk] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # === DIAGNOSTIC PHASE (diagnostic_parameter_perturbations == 0, diagnostic_optimizer_steps == 0) ===
        model.eval()
        hash_before = state_dict_sha256(model.state_dict())
        rng_before = capture_rng_snapshot()

        all_pnames = [n for n, _ in model.named_parameters()]
        bb_params = [n for n in all_pnames if not n.startswith("head.")]
        mod_map = {mn: [n for n in bb_params if classify_param_module(n) == mn] for mn in MOD_NAMES}
        params_base = {k: v.detach().clone() for k, v in model.named_parameters()}
        bb_theta_norm = dict_l2_f64(params_base, bb_params)

        # Baseline b_X per mask
        base_b_x: dict[str, float] = {}
        with torch.no_grad():
            for mname, _ in eval_masks:
                if mname != "empty":
                    z1 = model(x_all, mask_tensors[mname])[:, 1].detach().cpu().numpy().astype(np.float64)
                    base_b_x[mname] = float(np.dot(z1, t_x) / 256.0)
        all_8_b_pos = all(base_b_x[f"h{h}"] > 1e-12 for h in range(8))

        # 8 singleton Backbone gradients -> full & module Grams (M71, M74..M78)
        v_f64, v_f32 = [], []
        model.zero_grad(set_to_none=True)
        for h in range(8):
            loss_h = F.binary_cross_entropy_with_logits(model(x_tr, mask_tensors[f"h{h}"])[:, 1], y_tr[:, 1])
            grads = torch.autograd.grad(loss_h, list(model.parameters()), create_graph=False)
            gh = {n: (torch.zeros_like(g) if n.startswith("head.") else g.detach().clone()) for (n, _), g in zip(model.named_parameters(), grads)}
            nh_g = dict_l2_f64(gh, bb_params)
            v_f64.append({k: v.detach().double() / max(nh_g, 1e-18) for k, v in gh.items()})
            v_f32.append({k: v / max(nh_g, 1e-18) for k, v in gh.items()})
        model.zero_grad(set_to_none=True)

        g_full = np.zeros((8, 8), dtype=np.float64)
        g_mods = {mn: np.zeros((8, 8), dtype=np.float64) for mn in MOD_NAMES}
        for i in range(8):
            for j in range(8):
                g_full[i, j] = dict_dot_f64(v_f64[i], v_f64[j], bb_params)
                for mn in MOD_NAMES:
                    g_mods[mn][i, j] = dict_dot_f64(v_f64[i], v_f64[j], mod_map[mn])

        m71_err = float(np.max(np.abs(g_full - (g_mods["EMBED_LN"] + g_mods["MLP"] + g_mods["ATTN"]))))
        max_m71_err = max(max_m71_err, m71_err)

        # ATTN exact diagonality check (M74/M75/M77)
        ga = g_mods["ATTN"]
        attn_offdiag = float(np.max(np.abs(ga - np.diag(np.diag(ga)))))
        max_attn_offdiag = max(max_attn_offdiag, attn_offdiag)
        a_diag = np.diag(ga)
        ga_renorm = ga / np.outer(np.sqrt(np.maximum(a_diag, 1e-18)), np.sqrt(np.maximum(a_diag, 1e-18)))
        a_tilde_attn = float(np.sum(ga_renorm) / 64.0)
        max_attn_atilde_err = max(max_attn_atilde_err, abs(a_tilde_attn - 0.125))
        gamma_a_closed = float(1.0 / math.sqrt(float(np.sum(1.0 / a_diag)))) if np.all(a_diag > 1e-18) else 0.0

        mod_gram_npz[f"{mk}_full_gram"] = g_full
        for mn in MOD_NAMES:
            gm = 0.5 * (g_mods[mn] + g_mods[mn].T)
            mod_gram_npz[f"{mk}_{mn}_gram"] = gm
            min_mod_eig = min(min_mod_eig, float(np.min(np.linalg.eigvalsh(gm))))

        layer_align = compute_layer_block_alignment(g_full, nl, nh)

        # Fixed d_avg JVP across 4 directions x eval_masks (M73, M80)
        d_avg = {k: (bb_theta_norm / 8.0) * sum(v_f32[h][k] for h in range(8)) for k in params_base}
        d_mods = {mn: {k: (d_avg[k].clone() if classify_param_module(k) == mn else torch.zeros_like(d_avg[k])) for k in params_base} for mn in MOD_NAMES}
        d_avg_e2 = dict_l2_f64(d_avg, bb_params) ** 2
        p_shares = {mn: (dict_l2_f64(d_mods[mn], bb_params) ** 2) / max(d_avg_e2, 1e-18) for mn in MOD_NAMES}
        d_s_norm = dict_l2_f64({k: d_mods["EMBED_LN"][k] + d_mods["MLP"][k] for k in params_base}, bb_params)
        d_a_norm = dict_l2_f64(d_mods["ATTN"], bb_params)

        dir_map = {"FULL_AVERAGE": d_avg, "EMBED_LN_COMPONENT": d_mods["EMBED_LN"], "MLP_COMPONENT": d_mods["MLP"], "ATTN_COMPONENT": d_mods["ATTN"]}
        jn_stacks = {dn: np.zeros((len(eval_masks), 256), dtype=np.float32) for dn in dir_map}
        jr_stacks = {dn: np.zeros((len(eval_masks), 256), dtype=np.float32) for dn in dir_map}
        u_concat = {mn: [] for mn in MOD_NAMES}

        for mi, (mname, _) in enumerate(eval_masks):
            mt = mask_tensors[mname]
            b0 = 1.0 if (mname == "empty" or base_b_x[mname] <= 1e-12) else base_b_x[mname]

            def f_raw(p: dict[str, torch.Tensor]) -> torch.Tensor:
                return functional_call(model, p, (x_all, mt))[:, 1]

            j_here = {}
            for dn, d_vec in dir_map.items():
                _, j_t = jvp(f_raw, (params_base,), (d_vec,))
                jr = j_t.detach().cpu().numpy().astype(np.float64)
                jr_stacks[dn][mi] = jr.astype(np.float32)
                jn = jr if mname == "empty" else (t_x * jr) / b0
                jn_stacks[dn][mi] = jn.astype(np.float32)
                j_here[dn] = jn

            j_sum = j_here["EMBED_LN_COMPONENT"] + j_here["MLP_COMPONENT"] + j_here["ATTN_COMPONENT"]
            max_m73_add_rel = max(max_m73_add_rel, float(np.linalg.norm(j_here["FULL_AVERAGE"] - j_sum) / max(np.linalg.norm(j_here["FULL_AVERAGE"]), 1e-18)))
            if mname.startswith("h") and "_" not in mname:
                for mn, dn in zip(MOD_NAMES, ["EMBED_LN_COMPONENT", "MLP_COMPONENT", "ATTN_COMPONENT"]):
                    u_concat[mn].append(j_here[dn])

        for dn in dir_map:
            jvp_norm_npz[f"{mk}_{dn}"] = jn_stacks[dn]
            jvp_raw_npz[f"{mk}_{dn}"] = jr_stacks[dn]

        u_vecs = {mn: np.concatenate(u_concat[mn]) for mn in MOD_NAMES}
        u_s_vec = u_vecs["EMBED_LN"] + u_vecs["MLP"]
        u_sum_v = u_s_vec + u_vecs["ATTN"]
        t_diag = {mn: float(np.dot(u_vecs[mn], u_vecs[mn])) for mn in MOD_NAMES}
        t_sum = sum(t_diag.values())
        q_shares = {mn: t_diag[mn] / max(t_sum, 1e-18) for mn in MOD_NAMES}
        q_s = q_shares["EMBED_LN"] + q_shares["MLP"]
        x_cross = 2.0 * (float(np.dot(u_vecs["EMBED_LN"], u_vecs["MLP"])) + float(np.dot(u_vecs["EMBED_LN"], u_vecs["ATTN"])) + float(np.dot(u_vecs["MLP"], u_vecs["ATTN"])))
        tot_u_e2 = float(np.dot(u_sum_v, u_sum_v))
        cross_rel = abs(tot_u_e2 - (t_sum + x_cross)) / max(tot_u_e2, 1e-18)
        max_cross_bal_rel = max(max_cross_bal_rel, cross_rel)
        i_tan = x_cross / max(t_sum, 1e-18)
        t_s_over_a = (float(np.linalg.norm(u_s_vec)) / max(d_s_norm, 1e-18)) / max(float(np.linalg.norm(u_vecs["ATTN"])) / max(d_a_norm, 1e-18), 1e-18)

        hash_after = state_dict_sha256(model.state_dict())
        rng_after = capture_rng_snapshot()
        all_diag_hash_inv = all_diag_hash_inv and (hash_before == hash_after)
        all_diag_rng_inv = all_diag_rng_inv and rng_snapshots_equal(rng_before, rng_after)

        models_out[mk] = {
            "seed": seed,
            "arch": arch,
            "n_layers": nl,
            "n_heads": nh,
            "all_8_singletons_pos_b_X": all_8_b_pos,
            "step1000_summary": ts_rec[f"step_{total_steps}"],
            "gram_summary": {
                "m71_err": m71_err,
                "attn_offdiag_max": attn_offdiag,
                "attn_A_tilde": a_tilde_attn,
                "M77_Gamma_A_closed": gamma_a_closed,
                "A_full": float(np.sum(g_full) / 64.0),
                "layer_block_alignment": layer_align,
            },
            "tangent_budget": {
                "p_shares": p_shares,
                "q_shares": q_shares,
                "q_S": q_s,
                "amplification_L": {mn: q_shares[mn] / max(p_shares[mn], 1e-18) for mn in MOD_NAMES},
                "I_tan": i_tan,
                "T_S_over_A": t_s_over_a,
                "cross_balance_rel_err": cross_rel,
            },
        }
        # Incremental save after each model
        torch.save(model_states, out_dir / "model_states.pt")
        np.savez_compressed(out_dir / "module_gradient_gram_matrices.npz", **mod_gram_npz)

    ref_tol = 1e-4 if args.dry_run else 0.0
    gpu_guards = {
        "ref_vs_s35_max_diff": arch_cal["ref_vs_s35_max_diff"],
        "ref_vs_s35_ok": bool(arch_cal["ref_vs_s35_max_diff"] <= ref_tol),
        "stage0_arch_cal_pass": arch_cal["all_pass"],
        "jvp_synthetic_linear_control": jvp_synth,
        "max_m71_err": max_m71_err,
        "max_attn_offdiag": max_attn_offdiag,
        "max_attn_atilde_err": max_attn_atilde_err,
        "min_mod_eig": min_mod_eig,
        "max_m73_add_rel_err": max_m73_add_rel,
        "max_cross_bal_rel_err": max_cross_bal_rel,
        "all_diag_hash_inv": all_diag_hash_inv,
        "all_diag_rng_inv": all_diag_rng_inv,
        "completed_models": len(models_out),
        "total_train_updates": total_train_updates,
        "diagnostic_parameter_perturbations": 0,
        "diagnostic_optimizer_steps": 0,
    }
    gpu_guards["all_pass"] = bool(
        gpu_guards["ref_vs_s35_ok"]
        and arch_cal["all_pass"]
        and jvp_synth["pass"]
        and max_m71_err <= 1e-10
        and max_attn_offdiag == 0.0
        and max_attn_atilde_err <= 1e-12
        and min_mod_eig >= -1e-10
        and max_m73_add_rel <= 1e-5
        and max_cross_bal_rel <= 1e-10
        and all_diag_hash_inv
        and all_diag_rng_inv
        and len(models_out) == len(run_list)
    )

    # Score R39-P02, P03, P04, P06
    if not gpu_guards["all_pass"] or args.dry_run:
        p02_st = p03_st = p04_st = p06_st = "NOT_TESTED"
    else:
        p02_hits = [k for k, v in models_out.items() if v["tangent_budget"]["q_S"] >= 0.95]
        p02_archs = {models_out[k]["arch"] for k in p02_hits}
        p02_st = "CONFIRMED" if (len(p02_hits) >= 3 and p02_archs == {"REF", "DEEP"}) else "FALSIFIED"

        deep_keys = [k for k, v in models_out.items() if v["arch"] == "DEEP"]
        p03_st = "CONFIRMED" if all(models_out[k]["gram_summary"]["layer_block_alignment"]["B_layer"] >= 0.10 for k in deep_keys) else "FALSIFIED"

        p04_hits = [k for k, v in models_out.items() if v["tangent_budget"]["I_tan"] >= 0.20]
        p04_archs = {models_out[k]["arch"] for k in p04_hits}
        p04_st = "CONFIRMED" if (len(p04_hits) >= 3 and p04_archs == {"REF", "DEEP"}) else "FALSIFIED"

        p06_st = "CONFIRMED" if all(models_out[k]["tangent_budget"]["T_S_over_A"] >= 3.0 for k in deep_keys) else "FALSIFIED"

    elapsed = time.perf_counter() - t_start
    main_out = {
        "schema_version": "1.0",
        "experiment": "ARCHITECTURAL-TRANSFER-TANGENT-PROBE",
        "sprint": "Sprint 40",
        "round": "Round 39",
        "dry_run": args.dry_run,
        "device": str(device),
        "elapsed_sec": elapsed,
        "guards": gpu_guards,
        "predictions": {
            "R39-P01_gpu": "PASS" if gpu_guards["all_pass"] else "FAIL",
            "R39-P02": p02_st,
            "R39-P03": p03_st,
            "R39-P04": p04_st,
            "R39-P06": p06_st,
        },
        "models": models_out,
    }

    plot_sprint40_atlas(main_out, out_dir / "architectural_transfer_atlas.png")
    (out_dir / "colab_sprint40_d_results.json").write_text(json.dumps(main_out, indent=2), encoding="utf-8")
    (out_dir / "calibration_audit.json").write_text(json.dumps(gpu_guards, indent=2), encoding="utf-8")
    (out_dir / "training_mask_sequence_manifest.json").write_text(json.dumps(mask_manifest, indent=2), encoding="utf-8")
    (out_dir / "training_timeseries.json").write_text(json.dumps(training_ts, indent=2), encoding="utf-8")
    np.savez_compressed(out_dir / "module_tangent_jvp_logits.npz", **jvp_norm_npz)
    np.savez_compressed(out_dir / "module_tangent_jvp_raw_logits.npz", **jvp_raw_npz)

    print(f"[Sprint 40 GPU] Done in {elapsed:.2f}s | Guards PASS={gpu_guards['all_pass']} (attn_offdiag={max_attn_offdiag:.1e}, m71={max_m71_err:.1e}, m73_add={max_m73_add_rel:.1e}, cross={max_cross_bal_rel:.1e}, diag_pert=0, diag_opt=0)")
    print(f"  Predictions: R39-P01_gpu={main_out['predictions']['R39-P01_gpu']}, R39-P02={p02_st}, R39-P03={p03_st}, R39-P04={p04_st}, R39-P06={p06_st}")
    if not gpu_guards["all_pass"]:
        raise RuntimeError(f"Sprint 40 GPU calibration guard failed: {gpu_guards}")


if __name__ == "__main__":
    main()
