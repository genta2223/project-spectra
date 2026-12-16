"""Project SPECTRA — Sprint 38 Colab GPU Experiment (`LEAVE-ONE-HEAD-OUT-SHARED-RECOVERY-PROBE`):
Zero-Training 8x8 Singleton Gradient Gram Geometry (M60..M62), Module Localization Aux,
Target-Excluding `LOO_SHARED_GRADIENT` vs `TARGET_GRADIENT` (+/-0.001, 38 masks incl. empty),
Exact Zero-Interpolation M67 4-Condition Non-Additive Attribution (`R37-P03`),
M52/M65 JVP Verification, and Strict Scoring of `R37-P03..P06`.

Strictly obeys `AST assert == 0`, `optimizer_steps == 0`, and Colab T4 budget <= 180s.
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
DIAG_SEED = 38001
REL_EPS = 0.001
JVP_SYNTH_TOL = 1e-6

MODEL_SPECS = [
    ("seed_5331_K_step3000", 5331, "K", 3),
    ("seed_5331_W_step3000", 5331, "W", 3),
    ("seed_5332_K_step3000", 5332, "K", 6),
    ("seed_5332_W_step3000", 5332, "W", 6),
]
ALL_38_MASKS = (
    [("empty", 0), ("full", 255)]
    + [(f"h{h}", 1 << h) for h in range(8)]
    + [(f"h{i}_h{j}", (1 << i) | (1 << j)) for i in range(8) for j in range(i + 1, 8)]
)
MASK_TO_IDX = {name: i for i, (name, _) in enumerate(ALL_38_MASKS)}
JVP_10_MASKS = ["full"] + [f"h{h}" for h in range(8)] + ["h3_h4"]


def resolve_base_dir() -> Path:
    drive_base = Path("/content/drive/MyDrive/project-spectra")
    return drive_base if drive_base.exists() else Path(".")


def resolve_out_dir(dry_run: bool) -> Path:
    drive_base = Path("/content/drive/MyDrive/project-spectra")
    if drive_base.exists():
        return Path("/tmp/spectra_sprint38_dry_run") if dry_run else (drive_base / "results/sprint38_colab/probe_d")
    return Path("results/sprint38_colab/probe_d_dry_run") if dry_run else Path("results/sprint38_colab/probe_d")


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


def bb_dot_f64(g1: dict[str, torch.Tensor], g2: dict[str, torch.Tensor]) -> float:
    acc = 0.0
    for k in g1:
        if not k.startswith("head."):
            acc += float(torch.sum(g1[k].detach().double() * g2[k].detach().double()).item())
    return acc


def module_localization_shares(d_vec: dict[str, torch.Tensor]) -> dict[str, float]:
    """Gemini Aux: L2^2 share across ATTN (.qkv/.proj), MLP (.mlp.), and EMBED_LN within Backbone."""
    e_attn = e_mlp = e_emb = 0.0
    for k, v in d_vec.items():
        if k.startswith("head."):
            continue
        sq = float(torch.sum(v.detach().double() ** 2).item())
        if ".qkv." in k or ".proj." in k:
            e_attn += sq
        elif ".mlp." in k:
            e_mlp += sq
        else:
            e_emb += sq
    tot = max(e_attn + e_mlp + e_emb, 1e-18)
    return {
        "ATTN_share": e_attn / tot,
        "MLP_share": e_mlp / tot,
        "EMBED_LN_share": e_emb / tot,
        "sum_check": (e_attn + e_mlp + e_emb) / tot,
    }


def backbone_grad_for_loss(model: BinaryRoutingTransformer, loss: torch.Tensor) -> dict[str, torch.Tensor]:
    grads = torch.autograd.grad(loss, list(model.parameters()), create_graph=False)
    return {name: (torch.zeros_like(g) if name.startswith("head.") else g.detach().clone()) for (name, _), g in zip(model.named_parameters(), grads)}


def margin_stats_from_f(f_vec: np.ndarray) -> dict[str, Any]:
    s = np.sort(f_vec)
    return {"N_strict": int(np.sum(f_vec > 0.0)), "rho_100": float(s[0]), "rho_95": float(s[256 - STRICT_MIN_OK])}


def m67_four_condition_shapley(f_add0: np.ndarray, j0: np.ndarray, f_add1: np.ndarray, j1: np.ndarray) -> dict[str, float]:
    k_idx = 256 - STRICT_MIN_OK

    def rho95(v: np.ndarray) -> float:
        return float(np.sort(v)[k_idx])

    v00 = rho95(f_add0 + j0)
    v10 = rho95(f_add1 + j0)
    v01 = rho95(f_add0 + j1)
    v11 = rho95(f_add1 + j1)
    phi_a = 0.5 * ((v10 - v00) + (v11 - v01))
    phi_j = 0.5 * ((v01 - v00) + (v11 - v10))
    return {
        "rho_95_00": v00,
        "rho_95_10": v10,
        "rho_95_01": v01,
        "rho_95_11": v11,
        "delta_rho_95": v11 - v00,
        "phi_A": phi_a,
        "phi_J": phi_j,
        "recon_err": abs((phi_a + phi_j) - (v11 - v00)),
    }


def eval_m52_m65(f0: np.ndarray, j: np.ndarray, fm: np.ndarray) -> dict[str, Any]:
    f_lin = f0 - REL_EPS * j
    delta = float(np.max(np.abs(fm - f_lin)))
    sa = margin_stats_from_f(fm)
    sl = margin_stats_from_f(f_lin)
    n_lo = int(np.sum((f_lin - delta - 1e-12) > 0.0))
    n_hi = int(np.sum((f_lin + delta + 1e-12) > 0.0))
    sw_ok = bool(n_lo <= sa["N_strict"] <= n_hi and abs(sa["rho_100"] - sl["rho_100"]) <= delta + 1e-9 and abs(sa["rho_95"] - sl["rho_95"]) <= delta + 1e-9)

    k_idx = 256 - STRICT_MIN_OK
    xk = int(np.argsort(f0, kind="mergesort")[k_idx])
    r0 = float(f0[xk])
    a_term = -REL_EPS * float(j[xk])
    s_lin = sl["rho_95"] - (r0 + a_term)
    c_nl = sa["rho_95"] - sl["rho_95"]
    m65_err = abs((sa["rho_95"] - r0) - (a_term + s_lin + c_nl))
    return {
        "delta_lin_inf": delta,
        "sandwich_pass": sw_ok,
        "A_critical_linear": a_term,
        "S_lin_quantile_switch": s_lin,
        "C_nl_nonlinear": c_nl,
        "m65_err": m65_err,
    }


def plot_shared_recovery_atlas(res: dict[str, Any], gram_dict: dict[str, np.ndarray], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.4))

    # (0,0) R37-P04: Collective alignment A_K vs A_W for 5331 and 5332
    ax = axes[0, 0]
    xs = np.arange(2)
    ak = [res["gram_summary"]["seed_5331_K_step3000"]["A_collective_alignment"], res["gram_summary"]["seed_5332_K_step3000"]["A_collective_alignment"]]
    aw = [res["gram_summary"]["seed_5331_W_step3000"]["A_collective_alignment"], res["gram_summary"]["seed_5332_W_step3000"]["A_collective_alignment"]]
    ax.bar(xs - 0.18, ak, 0.35, color="#1f77b4", label="A_K (K_keep)")
    ax.bar(xs + 0.18, aw, 0.35, color="#d62728", label="A_W (W_withdraw)")
    for i in range(2):
        ax.text(i, max(ak[i], aw[i]) + 0.03, f"diff={aw[i]-ak[i]:+.3f}", ha="center", fontweight="bold", fontsize=8.5)
    ax.set_xticks(xs)
    ax.set_xticklabels(["Seed 5331", "Seed 5332"])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Collective Alignment A = ||mean(v_h)||^2")
    ax.set_title("R37-P04 (M62): Singleton Gradient Collective Alignment")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # (0,1) 8x8 Singleton Gradient Gram Matrix Heatmap (5332_W)
    ax2 = axes[0, 1]
    im = ax2.imshow(gram_dict["seed_5332_W_step3000_gram"], cmap="RdBu", vmin=-1.0, vmax=1.0)
    ax2.set_xticks(range(8))
    ax2.set_yticks(range(8))
    ax2.set_xticklabels([f"h{h}" for h in range(8)])
    ax2.set_yticklabels([f"h{h}" for h in range(8)])
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    ax2.set_title("M60: 5332_W 8x8 Normalized Singleton Gradient Gram Matrix")

    # (1,0) R37-P05/P06: LOO_SHARED_GRADIENT -0.001 vs TARGET_GRADIENT -0.001 on 5331_W h3 & 5332_W h6
    ax3 = axes[1, 0]
    xt = np.arange(2)
    w = 0.25
    b_v = [res["models"]["seed_5331_W_step3000"]["baseline_target_rho95"], res["models"]["seed_5332_W_step3000"]["baseline_target_rho95"]]
    loo_v = [res["models"]["seed_5331_W_step3000"]["directions"]["LOO_SHARED_GRADIENT"]["summary_minus"]["target_rho_95"], res["models"]["seed_5332_W_step3000"]["directions"]["LOO_SHARED_GRADIENT"]["summary_minus"]["target_rho_95"]]
    tgt_v = [res["models"]["seed_5331_W_step3000"]["directions"]["TARGET_GRADIENT"]["summary_minus"]["target_rho_95"], res["models"]["seed_5332_W_step3000"]["directions"]["TARGET_GRADIENT"]["summary_minus"]["target_rho_95"]]
    ax3.bar(xt - w, b_v, w, color="#7f7f7f", label="Baseline")
    ax3.bar(xt, loo_v, w, color="#2ca02c", label="LOO_SHARED (-0.001)")
    ax3.bar(xt + w, tgt_v, w, color="#1f77b4", label="TARGET_GRAD (-0.001)")
    ax3.axhline(0.0, color="black", ls=":", lw=1.1)
    ax3.set_xticks(xt)
    ax3.set_xticklabels(["5331_W (h3)", "5332_W (h6)"])
    ax3.set_ylabel("Target Singleton rho_95")
    ax3.set_title("R37-P05/P06: Target-Excluding LOO Shared Recovery")
    ax3.grid(axis="y", alpha=0.3)
    ax3.legend(fontsize=8)

    # (1,1) R37-P03: M67 Non-Additive Attribution phi_A vs phi_J on 5332_W h3_h4
    ax4 = axes[1, 1]
    m67 = res["r37_p03_m67_5332W_h3_h4"]
    x2 = np.arange(2)
    pa = [m67["FULL_GRADIENT_minus"]["phi_A"], m67["H6_GRADIENT_minus"]["phi_A"]]
    pj = [m67["FULL_GRADIENT_minus"]["phi_J"], m67["H6_GRADIENT_minus"]["phi_J"]]
    ax4.bar(x2 - 0.18, pa, 0.35, color="#ff7f0e", label="phi_A (Additive)")
    ax4.bar(x2 + 0.18, pj, 0.35, color="#9467bd", label="phi_J (Non-Additive)")
    ax4.axhline(0.0, color="black", ls=":", lw=1.0)
    ax4.set_xticks(x2)
    ax4.set_xticklabels(["FULL_GRAD -0.001", "H6_GRAD -0.001"])
    ax4.set_ylabel("Shapley Attribution to delta rho_95 (h3_h4)")
    ax4.set_title("R37-P03 (M67): Zero-Interpolation h3_h4 Non-Additive Attribution")
    ax4.grid(axis="y", alpha=0.3)
    ax4.legend(fontsize=8)

    fig.suptitle("Project SPECTRA Sprint 38 — LEAVE-ONE-HEAD-OUT-SHARED-RECOVERY-PROBE Atlas", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 38 Probe D (LEAVE-ONE-HEAD-OUT-SHARED-RECOVERY-PROBE)")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test")
    args = parser.parse_args()

    t_start = time.perf_counter()
    base_dir = resolve_base_dir()
    out_dir = resolve_out_dir(args.dry_run)
    out_dir.mkdir(parents=True, exist_ok=True)
    s35_dir = base_dir / "results/sprint35_colab/probe_d"
    s37_dir = base_dir / "results/sprint37_colab/probe_d"

    device = torch.device("cpu" if args.dry_run or not torch.cuda.is_available() else "cuda")
    x_all, y_bits, train_idx, _, t_x = build_task_x_dataset()
    x_all, y_bits, train_idx = x_all.to(device), y_bits.to(device), train_idx.to(device)
    x_tr, y_tr = x_all[train_idx], y_bits[train_idx]
    y_np = y_bits.detach().cpu().numpy().astype(np.int64)
    t_x_t = torch.from_numpy(t_x.astype(np.float32)).to(device)

    ck_all = torch.load(s35_dir / "final_model_states.pt", map_location="cpu", weights_only=False)
    s35_npz = np.load(s35_dir / "raw_logits.npz")
    s37_manifest = json.loads((s37_dir / "parameter_direction_manifest.json").read_text(encoding="utf-8"))

    jvp_synth = run_synthetic_jvp_control(device)
    proto = BinaryRoutingTransformer().to(device)
    rng_before = capture_rng_snapshot()

    mask_tensors = {name: mask_id_to_tensor(mid, device) for name, mid in ALL_38_MASKS}
    gram_npz: dict[str, np.ndarray] = {}
    jvp_npz: dict[str, np.ndarray] = {}
    pert_npz: dict[str, np.ndarray] = {}
    gram_summary: dict[str, Any] = {}
    loo_manifests: dict[str, Any] = {}
    models_out: dict[str, Any] = {}

    max_ref_logit_diff = 0.0
    max_zero_dir_diff = 0.0
    max_rel_eps_err = 0.0
    max_cross_leak = 0.0
    max_gram_sym_err = 0.0
    max_gram_diag_err = 0.0
    min_gram_eig = 1e9
    max_m62_err = 0.0
    max_m65_err = 0.0
    all_m52_pass = True
    all_loo_excl_ok = True
    all_hash_unchanged = True
    s37_h6_repro_ok = True
    m67_5332w_h3_h4: dict[str, Any] = {}

    for mk, seed, branch, target_h in MODEL_SPECS:
        model = proto
        model.load_state_dict(copy.deepcopy(ck_all[mk]))
        model.eval()
        hash_before = state_dict_sha256(model.state_dict())

        # Stage 1: Baseline 38 masks + exact ref check
        ref_cube = s35_npz[mk]
        base_z1: dict[str, np.ndarray] = {}
        base_b_x: dict[str, float] = {}
        base_f0: dict[str, np.ndarray] = {}
        base_stats: dict[str, Any] = {}
        base_full_lg = None
        with torch.no_grad():
            for mname, mid in ALL_38_MASKS:
                lg = model(x_all, mask_tensors[mname]).detach().cpu().numpy()
                max_ref_logit_diff = max(max_ref_logit_diff, float(np.max(np.abs(lg - ref_cube[mid]))))
                if mname == "full":
                    base_full_lg = lg
                z1 = lg[:, 1].astype(np.float64)
                base_z1[mname] = z1
                if mname != "empty":
                    b_x = float(np.dot(z1, t_x) / 256.0)
                    f0 = (t_x * z1) / b_x
                    base_b_x[mname] = b_x
                    base_f0[mname] = f0
                    base_stats[mname] = margin_stats_from_f(f0)

        params_base = {k: v.detach().clone() for k, v in model.named_parameters()}
        with torch.no_grad():
            lg_z = functional_call(model, params_base, (x_all, mask_tensors["full"])).detach().cpu().numpy()
            max_zero_dir_diff = max(max_zero_dir_diff, float(np.max(np.abs(lg_z - base_full_lg))))

        bb_theta_norm = group_l2_norm(params_base, False)

        # Stage 2: 8 singleton gradients + FULL_GRADIENT + 8x8 Gram matrix
        model.zero_grad(set_to_none=True)
        g_full = backbone_grad_for_loss(model, F.binary_cross_entropy_with_logits(model(x_tr), y_tr))
        n_full = group_l2_norm(g_full, False)
        u_full = {k: v / max(n_full, 1e-18) for k, v in g_full.items()}

        g_singles = []
        v_singles = []
        v_singles_f64 = []
        raw_norms = []
        for h in range(8):
            loss_h = F.binary_cross_entropy_with_logits(model(x_tr, mask_tensors[f"h{h}"])[:, 1], y_tr[:, 1])
            gh = backbone_grad_for_loss(model, loss_h)
            nh = group_l2_norm(gh, False)
            raw_norms.append(nh)
            g_singles.append(gh)
            v_singles.append({k: v / max(nh, 1e-18) for k, v in gh.items()})
            v_singles_f64.append({k: v.detach().double() / max(nh, 1e-18) for k, v in gh.items()})
        model.zero_grad(set_to_none=True)

        # Verify Sprint 37 h6 gradient norm & cosine on 5332_W/K
        if mk in s37_manifest["models"]:
            ref_m = s37_manifest["models"][mk]
            cos_fh6 = bb_dot_f64(u_full, v_singles_f64[6])
            if abs(raw_norms[6] - ref_m["raw_h6_grad_l2_norm"]) > 0.002 or abs(cos_fh6 - ref_m["cos_FULL_vs_H6"]) > 0.002:
                s37_h6_repro_ok = False

        gram = np.zeros((8, 8), dtype=np.float64)
        for i in range(8):
            for j in range(8):
                gram[i, j] = bb_dot_f64(v_singles_f64[i], v_singles_f64[j])
        gram_sym_err = float(np.max(np.abs(gram - gram.T)))
        gram_diag_err = float(np.max(np.abs(np.diag(gram) - 1.0)))
        eigs = np.linalg.eigvalsh(0.5 * (gram + gram.T))
        eigs_desc = eigs[::-1]
        max_gram_sym_err = max(max_gram_sym_err, gram_sym_err)
        max_gram_diag_err = max(max_gram_diag_err, gram_diag_err)
        min_gram_eig = min(min_gram_eig, float(eigs[0]))

        p_eig = np.maximum(eigs_desc, 0.0) / max(float(np.sum(np.maximum(eigs_desc, 0.0))), 1e-18)
        p_nz = p_eig[p_eig > 1e-15]
        eff_rank = float(math.exp(-float(np.sum(p_nz * np.log(p_nz)))))
        c_bar = float((np.sum(gram) - np.trace(gram)) / 56.0)
        mean_v = {k: sum(v_singles_f64[h][k] for h in range(8)) / 8.0 for k in params_base}
        a_direct = sum(float(torch.sum(mean_v[k] ** 2).item()) for k in mean_v if not k.startswith("head."))
        a_m62 = (1.0 / 8.0) + (7.0 / 8.0) * c_bar
        m62_err = abs(a_direct - a_m62)
        max_m62_err = max(max_m62_err, m62_err)

        gram_npz[f"{mk}_gram"] = gram
        gram_npz[f"{mk}_eigs"] = eigs_desc
        gram_summary[mk] = {
            "A_collective_alignment": a_direct,
            "A_m62_formula": a_m62,
            "m62_err": m62_err,
            "off_diag_mean_c_bar": c_bar,
            "gamma1_top_eig_share": float(eigs_desc[0] / 8.0),
            "eff_rank": eff_rank,
            "min_eig": float(eigs[0]),
            "common_descent_cone_nonempty": bool(np.min(gram @ np.ones(8)) > 0.0),
        }

        # Stage 3: Build LOO_SHARED_GRADIENT (strictly excluding target_h) & TARGET_GRADIENT
        included_heads = [h for h in range(8) if h != target_h]
        if target_h in included_heads or len(included_heads) != 7:
            all_loo_excl_ok = False
        loo_sum = {k: sum(v_singles[h][k] for h in included_heads) for k in params_base}
        loo_norm = group_l2_norm(loo_sum, False)
        u_loo = {k: v / max(loo_norm, 1e-18) for k, v in loo_sum.items()}
        u_tgt = v_singles[target_h]

        dirs = {
            "LOO_SHARED_GRADIENT": {k: v * bb_theta_norm for k, v in u_loo.items()},
            "TARGET_GRADIENT": {k: v * bb_theta_norm for k, v in u_tgt.items()},
        }
        for dn, d_vec in dirs.items():
            max_rel_eps_err = max(max_rel_eps_err, abs((REL_EPS * group_l2_norm(d_vec, False)) / max(bb_theta_norm, 1e-18) - REL_EPS))
            max_cross_leak = max(max_cross_leak, group_l2_norm(d_vec, True))

        loo_manifests[mk] = {
            "target_head": f"h{target_h}",
            "loo_included_heads": [f"h{h}" for h in included_heads],
            "target_strictly_excluded": target_h not in included_heads,
            "cos_LOO_vs_TARGET": bb_dot_f64(u_loo, u_tgt),
            "cos_LOO_vs_FULL": bb_dot_f64(u_loo, u_full),
            "cos_TARGET_vs_FULL": bb_dot_f64(u_tgt, u_full),
            "module_localization_TARGET": module_localization_shares(dirs["TARGET_GRADIENT"]),
            "module_localization_LOO": module_localization_shares(dirs["LOO_SHARED_GRADIENT"]),
        }

        # Stage 4-6: +/-0.001 forward on all 38 masks + JVP on 10 masks + M52/M65
        init_suff_singles = [f"h{h}" for h in range(8) if base_stats[f"h{h}"]["N_strict"] >= STRICT_MIN_OK]
        target_name = f"h{target_h}"
        dirs_out: dict[str, Any] = {}
        z1_minus_store: dict[str, dict[str, np.ndarray]] = {}

        for dn in ("LOO_SHARED_GRADIENT", "TARGET_GRADIENT"):
            d_vec = dirs[dn]
            p_plus = {k: params_base[k] + REL_EPS * d_vec[k] for k in params_base}
            p_minus = {k: params_base[k] - REL_EPS * d_vec[k] for k in params_base}

            fp_38 = np.zeros((len(ALL_38_MASKS), 256), dtype=np.float32)
            fm_38 = np.zeros((len(ALL_38_MASKS), 256), dtype=np.float32)
            m_stats_minus: dict[str, Any] = {}
            z1_m_map: dict[str, np.ndarray] = {}
            full_acc_m = None
            with torch.no_grad():
                for mi, (mname, _) in enumerate(ALL_38_MASKS):
                    mt = mask_tensors[mname]
                    lg_p = functional_call(model, p_plus, (x_all, mt)).detach().cpu().numpy()
                    lg_m = functional_call(model, p_minus, (x_all, mt)).detach().cpu().numpy()
                    z1_p = lg_p[:, 1].astype(np.float64)
                    z1_m = lg_m[:, 1].astype(np.float64)
                    z1_m_map[mname] = z1_m
                    if mname == "empty":
                        fp_38[mi] = z1_p.astype(np.float32)
                        fm_38[mi] = z1_m.astype(np.float32)
                    else:
                        b0 = base_b_x[mname]
                        fp = (t_x * z1_p) / b0
                        fm = (t_x * z1_m) / b0
                        fp_38[mi] = fp.astype(np.float32)
                        fm_38[mi] = fm.astype(np.float32)
                        m_stats_minus[mname] = margin_stats_from_f(fm)
                        if mname == "full":
                            pm = (lg_m > 0.0).astype(np.int64)
                            full_acc_m = float(np.mean((pm[:, 0] == y_np[:, 0]) & (pm[:, 1] == y_np[:, 1])))

                # Train192 target singleton loss at base vs -0.001
                tr_loss_0 = float(F.binary_cross_entropy_with_logits(functional_call(model, params_base, (x_tr, mask_tensors[target_name]))[:, 1], y_tr[:, 1]).item())
                tr_loss_m = float(F.binary_cross_entropy_with_logits(functional_call(model, p_minus, (x_tr, mask_tensors[target_name]))[:, 1], y_tr[:, 1]).item())

            z1_minus_store[dn] = z1_m_map
            pert_npz[f"{mk}_{dn}_plus_38masks"] = fp_38
            pert_npz[f"{mk}_{dn}_minus_38masks"] = fm_38

            # JVP + M52/M65 on 10 primary masks
            j_10 = np.zeros((len(JVP_10_MASKS), 256), dtype=np.float32)
            jvp_diag: dict[str, Any] = {}
            for ji, mname in enumerate(JVP_10_MASKS):
                mt = mask_tensors[mname]
                b0 = base_b_x[mname]

                def f_sc(p: dict[str, torch.Tensor]) -> torch.Tensor:
                    return (functional_call(model, p, (x_all, mt))[:, 1] * t_x_t) / b0

                _, j_t = jvp(f_sc, (params_base,), (d_vec,))
                j_np = j_t.detach().cpu().numpy().astype(np.float64)
                j_10[ji] = j_np.astype(np.float32)
                ev = eval_m52_m65(base_f0[mname], j_np, fm_38[MASK_TO_IDX[mname]].astype(np.float64))
                all_m52_pass = all_m52_pass and ev["sandwich_pass"]
                max_m65_err = max(max_m65_err, ev["m65_err"])
                jvp_diag[mname] = ev
            jvp_npz[f"{mk}_{dn}_10masks"] = j_10

            pair_names = [mn for mn, _ in ALL_38_MASKS[10:]]
            pair_r95 = {pn: m_stats_minus[pn]["rho_95"] for pn in pair_names}
            weakest_pair = min(pair_r95, key=pair_r95.get)
            new_single_fails = [hk for hk in init_suff_singles if hk != target_name and m_stats_minus[hk]["N_strict"] < STRICT_MIN_OK]
            all8_improved = all(m_stats_minus[f"h{h}"]["rho_95"] > base_stats[f"h{h}"]["rho_95"] for h in range(8))

            t_m = m_stats_minus[target_name]
            t_0 = base_stats[target_name]
            compat6 = bool(
                t_0["N_strict"] < STRICT_MIN_OK
                and t_m["N_strict"] >= STRICT_MIN_OK
                and pair_r95[weakest_pair] > 0.0
                and len(new_single_fails) == 0
                and m_stats_minus["full"]["rho_100"] >= 0.75
                and (full_acc_m is not None and full_acc_m >= 0.95)
            )
            dirs_out[dn] = {
                "summary_minus": {
                    "target_N_strict_base": t_0["N_strict"],
                    "target_N_strict": t_m["N_strict"],
                    "target_rho_95_base": t_0["rho_95"],
                    "target_rho_95": t_m["rho_95"],
                    "target_rho_95_gain": t_m["rho_95"] - t_0["rho_95"],
                    "target_train192_loss_base": tr_loss_0,
                    "target_train192_loss_minus": tr_loss_m,
                    "min_28pair_rho_95": pair_r95[weakest_pair],
                    "weakest_pair": weakest_pair,
                    "new_singleton_failures": new_single_fails,
                    "full_rho_100": m_stats_minus["full"]["rho_100"],
                    "full_both_bit_acc": full_acc_m,
                    "all_8_singletons_improved": all8_improved,
                    "meets_6_compat_conditions": compat6,
                },
                "singletons_minus": {f"h{h}": m_stats_minus[f"h{h}"] for h in range(8)},
                "jvp_m52_m65": jvp_diag,
            }

        # Zero-interpolation M67 on 5332_W h3_h4 (FULL_GRADIENT -0.001 vs H6_GRADIENT -0.001 = TARGET_GRADIENT)
        if mk == "seed_5332_W_step3000":
            b0_p = base_b_x["h3_h4"]
            f_add0 = (base_z1["h3"] + base_z1["h4"] - base_z1["empty"]) * t_x / b0_p
            j0 = base_f0["h3_h4"] - f_add0

            # H6_GRADIENT -0.001 (= TARGET_GRADIENT on 5332_W)
            zh = z1_minus_store["TARGET_GRADIENT"]
            f_add_h6 = (zh["h3"] + zh["h4"] - zh["empty"]) * t_x / b0_p
            f_orig_h6 = zh["h3_h4"] * t_x / b0_p
            m67_h6 = m67_four_condition_shapley(f_add0, j0, f_add_h6, f_orig_h6 - f_add_h6)

            # FULL_GRADIENT -0.001 (4 masks only: empty, h3, h4, h3_h4)
            p_full_m = {k: params_base[k] - REL_EPS * (u_full[k] * bb_theta_norm) for k in params_base}
            zf: dict[str, np.ndarray] = {}
            with torch.no_grad():
                for mn in ("empty", "h3", "h4", "h3_h4"):
                    zf[mn] = functional_call(model, p_full_m, (x_all, mask_tensors[mn]))[:, 1].detach().cpu().numpy().astype(np.float64)
            f_add_f = (zf["h3"] + zf["h4"] - zf["empty"]) * t_x / b0_p
            f_orig_f = zf["h3_h4"] * t_x / b0_p
            m67_f = m67_four_condition_shapley(f_add0, j0, f_add_f, f_orig_f - f_add_f)

            m67_5332w_h3_h4 = {"FULL_GRADIENT_minus": m67_f, "H6_GRADIENT_minus": m67_h6}

        hash_after = state_dict_sha256(model.state_dict())
        all_hash_unchanged = all_hash_unchanged and (hash_before == hash_after)
        models_out[mk] = {
            "param_sha256": hash_before,
            "hash_unchanged": hash_before == hash_after,
            "target_head": target_name,
            "baseline_target_rho95": base_stats[target_name]["rho_95"],
            "init_sufficient_singletons": init_suff_singles,
            "directions": dirs_out,
        }

    rng_after = capture_rng_snapshot()
    rng_inv_ok = rng_snapshots_equal(rng_before, rng_after)

    ref_tol = 1e-4 if args.dry_run else 0.0
    gpu_guards = {
        "max_ref_logit_diff": max_ref_logit_diff,
        "ref_logit_tol": ref_tol,
        "ref_logit_match_ok": bool(max_ref_logit_diff <= ref_tol),
        "s37_h6_grad_repro_ok": s37_h6_repro_ok,
        "max_gram_sym_err": max_gram_sym_err,
        "max_gram_diag_err": max_gram_diag_err,
        "min_gram_eig": min_gram_eig,
        "max_m62_err": max_m62_err,
        "all_loo_target_excluded": all_loo_excl_ok,
        "max_zero_dir_diff": max_zero_dir_diff,
        "max_rel_eps_err": max_rel_eps_err,
        "max_cross_group_leak": max_cross_leak,
        "jvp_synthetic_linear_control": jvp_synth,
        "all_m52_sandwich_pass": all_m52_pass,
        "max_m65_err": max_m65_err,
        "all_model_hashes_unchanged": all_hash_unchanged,
        "rng_invariance_ok": rng_inv_ok,
        "optimizer_steps": 0,
    }
    gpu_guards["all_pass"] = bool(
        gpu_guards["ref_logit_match_ok"]
        and s37_h6_repro_ok
        and max_gram_sym_err <= 1e-12
        and max_gram_diag_err <= 1e-10
        and min_gram_eig >= -1e-10
        and max_m62_err <= 1e-10
        and all_loo_excl_ok
        and max_zero_dir_diff == 0.0
        and max_rel_eps_err <= 1e-8
        and max_cross_leak == 0.0
        and jvp_synth["pass"]
        and all_m52_pass
        and max_m65_err <= 1e-10
        and all_hash_unchanged
        and rng_inv_ok
    )

    # Score R37-P03, P04, P05, P06
    if not gpu_guards["all_pass"]:
        p03_st = p04_st = p05_st = p06_st = "NOT_TESTED"
        p06_jackpot = False
    else:
        phi_jf = m67_5332w_h3_h4["FULL_GRADIENT_minus"]["phi_J"]
        phi_jh6 = m67_5332w_h3_h4["H6_GRADIENT_minus"]["phi_J"]
        p03_st = "CONFIRMED" if (phi_jf <= -0.02 and phi_jh6 >= 0.02) else "FALSIFIED"

        gap_5331 = gram_summary["seed_5331_W_step3000"]["A_collective_alignment"] - gram_summary["seed_5331_K_step3000"]["A_collective_alignment"]
        gap_5332 = gram_summary["seed_5332_W_step3000"]["A_collective_alignment"] - gram_summary["seed_5332_K_step3000"]["A_collective_alignment"]
        p04_st = "CONFIRMED" if (gap_5331 >= 0.10 and gap_5332 >= 0.10) else "FALSIFIED"

        loo_gain_5332 = models_out["seed_5332_W_step3000"]["directions"]["LOO_SHARED_GRADIENT"]["summary_minus"]["target_rho_95_gain"]
        p05_st = "CONFIRMED" if loo_gain_5332 >= 0.15 else "FALSIFIED"

        c_5331 = models_out["seed_5331_W_step3000"]["directions"]["LOO_SHARED_GRADIENT"]["summary_minus"]
        c_5332 = models_out["seed_5332_W_step3000"]["directions"]["LOO_SHARED_GRADIENT"]["summary_minus"]
        p06_st = "CONFIRMED" if (c_5331["meets_6_compat_conditions"] or c_5332["meets_6_compat_conditions"]) else "FALSIFIED"
        p06_jackpot = bool(
            c_5331["meets_6_compat_conditions"] and c_5332["meets_6_compat_conditions"]
            and c_5331["all_8_singletons_improved"] and c_5332["all_8_singletons_improved"]
        )

    elapsed = time.perf_counter() - t_start
    main_out = {
        "schema_version": "1.0",
        "experiment": "LEAVE-ONE-HEAD-OUT-SHARED-RECOVERY-PROBE",
        "sprint": "Sprint 38",
        "round": "Round 37",
        "dry_run": args.dry_run,
        "device": str(device),
        "elapsed_sec": elapsed,
        "guards": gpu_guards,
        "predictions": {
            "R37-P01_gpu": "PASS" if gpu_guards["all_pass"] else "FAIL",
            "R37-P03": p03_st,
            "R37-P04": p04_st,
            "R37-P05": p05_st,
            "R37-P06": p06_st,
        },
        "r37_p03_m67_5332W_h3_h4": m67_5332w_h3_h4,
        "r37_p04_alignment_gaps": {
            "seed_5331_A_W_minus_A_K": gram_summary["seed_5331_W_step3000"]["A_collective_alignment"] - gram_summary["seed_5331_K_step3000"]["A_collective_alignment"],
            "seed_5332_A_W_minus_A_K": gram_summary["seed_5332_W_step3000"]["A_collective_alignment"] - gram_summary["seed_5332_K_step3000"]["A_collective_alignment"],
        },
        "r37_p05_5332W_loo_h6_gain": models_out["seed_5332_W_step3000"]["directions"]["LOO_SHARED_GRADIENT"]["summary_minus"]["target_rho_95_gain"],
        "r37_p06_summary": {
            "seed_5331_W_h3_compat6": models_out["seed_5331_W_step3000"]["directions"]["LOO_SHARED_GRADIENT"]["summary_minus"]["meets_6_compat_conditions"],
            "seed_5332_W_h6_compat6": models_out["seed_5332_W_step3000"]["directions"]["LOO_SHARED_GRADIENT"]["summary_minus"]["meets_6_compat_conditions"],
            "aux_jackpot_both_and_all8": p06_jackpot,
        },
        "gram_summary": gram_summary,
        "loo_manifests": loo_manifests,
        "models": models_out,
    }

    plot_shared_recovery_atlas(main_out, gram_npz, out_dir / "shared_recovery_geometry_atlas.png")
    (out_dir / "colab_sprint38_d_results.json").write_text(json.dumps(main_out, indent=2), encoding="utf-8")
    (out_dir / "calibration_audit.json").write_text(json.dumps(gpu_guards, indent=2), encoding="utf-8")
    (out_dir / "loo_direction_manifest.json").write_text(json.dumps(loo_manifests, indent=2), encoding="utf-8")
    np.savez_compressed(out_dir / "singleton_gradient_gram_matrices.npz", **gram_npz)
    np.savez_compressed(out_dir / "directional_jvp_logits.npz", **jvp_npz)
    np.savez_compressed(out_dir / "perturbed_logits.npz", **pert_npz)

    print(f"[Sprint 38 GPU] Done in {elapsed:.2f}s | Guards PASS={gpu_guards['all_pass']} (ref={max_ref_logit_diff:.1e}, gram_sym={max_gram_sym_err:.1e}, m62={max_m62_err:.1e}, m52={all_m52_pass}, m65={max_m65_err:.1e})")
    print(f"  Predictions: R37-P01_gpu={main_out['predictions']['R37-P01_gpu']}, R37-P03={p03_st}, R37-P04={p04_st}, R37-P05={p05_st}, R37-P06={p06_st} (jackpot={p06_jackpot})")
    if not gpu_guards["all_pass"]:
        raise RuntimeError(f"Sprint 38 GPU calibration guard failed: {gpu_guards}")


if __name__ == "__main__":
    main()
