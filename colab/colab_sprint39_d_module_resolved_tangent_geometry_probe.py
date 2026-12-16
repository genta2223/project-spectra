"""Project SPECTRA — Sprint 39 Colab GPU Experiment (`MODULE-RESOLVED-TANGENT-GEOMETRY-PROBE`):
Zero-Perturbation, Zero-Training Module-Resolved Gram Decomposition (M71) and
Unrenormalized Module-Projected JVP Tangent Geometry (M73) on Sprint 35 Final Models
(`5331_K/W_step3000`, `5332_K/W_step3000`).

- actual_parameter_perturbations == 0 (5332_W h6 recovery search formally CLOSED).
- training_updates == 0, optimizer_steps == 0.
- Exact additive Gram decomposition G = G^(E) + G^(M) + G^(A) (M71) + Gemini Aux within-module alignment.
- Exact torch.func.jvp tangent decomposition J d_avg = J d_E + J d_M + J d_A (M73) across 38 masks
  (empty + full + 8 singletons + 28 pairs) and cross-module energy budget (R38-P04..P06).

Strictly obeys `AST assert == 0` and Colab T4 budget <= 180s.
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
DIAG_SEED = 39001
JVP_SYNTH_TOL = 1e-6

MODEL_KEYS = [
    "seed_5331_K_step3000",
    "seed_5331_W_step3000",
    "seed_5332_K_step3000",
    "seed_5332_W_step3000",
]
MOD_NAMES = ["EMBED_LN", "MLP", "ATTN"]
ALL_38_MASKS = (
    [("empty", 0), ("full", 255)]
    + [(f"h{h}", 1 << h) for h in range(8)]
    + [(f"h{i}_h{j}", (1 << i) | (1 << j)) for i in range(8) for j in range(i + 1, 8)]
)
DRY_RUN_9_MASKS = [("full", 255)] + [(f"h{h}", 1 << h) for h in range(8)]


def resolve_base_dir() -> Path:
    drive_base = Path("/content/drive/MyDrive/project-spectra")
    return drive_base if drive_base.exists() else Path(".")


def resolve_out_dir(dry_run: bool) -> Path:
    drive_base = Path("/content/drive/MyDrive/project-spectra")
    if drive_base.exists():
        return Path("/tmp/spectra_sprint39_dry_run") if dry_run else (drive_base / "results/sprint39_colab/probe_d")
    return Path("results/sprint39_colab/probe_d_dry_run") if dry_run else Path("results/sprint39_colab/probe_d")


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


def dict_l2_f64(d: dict[str, torch.Tensor], keys: list[str] | None = None) -> float:
    ks = list(d.keys()) if keys is None else keys
    return math.sqrt(sum(float(torch.sum(d[k].detach().double() ** 2).item()) for k in ks))


def dict_dot_f64(d1: dict[str, torch.Tensor], d2: dict[str, torch.Tensor], keys: list[str]) -> float:
    return sum(float(torch.sum(d1[k].detach().double() * d2[k].detach().double()).item()) for k in keys)


def plot_module_atlas(res: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2))
    xm = np.arange(4)
    lbls = ["5331_K", "5331_W", "5332_K", "5332_W"]
    bud = res["modular_tangent_budget"]

    # (0,0) Parameter energy share p_m vs Tangent energy share q_m (R38-P04)
    ax = axes[0, 0]
    w = 0.25
    qe = [bud[mk]["q_shares"]["EMBED_LN"] for mk in MODEL_KEYS]
    qm = [bud[mk]["q_shares"]["MLP"] for mk in MODEL_KEYS]
    qa = [bud[mk]["q_shares"]["ATTN"] for mk in MODEL_KEYS]
    ax.bar(xm - w, qe, w, color="#1f77b4", label="q_E (EMBED_LN)")
    ax.bar(xm, qm, w, color="#ff7f0e", label="q_M (MLP)")
    ax.bar(xm + w, qa, w, color="#2ca02c", label="q_A (ATTN)")
    ax.axhline(0.50, color="#d62728", ls="--", lw=1.1, label="R38-P04 Threshold (0.50)")
    ax.set_xticks(xm)
    ax.set_xticklabels(lbls)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Tangent Response Energy Share q_m")
    ax.set_title("R38-P04 (M73): Module Tangent Energy Shares (8 Singletons)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.5)

    # (0,1) Amplification ratio L_m = q_m / p_m (R38-P05)
    ax2 = axes[0, 1]
    le = [bud[mk]["amplification_L"]["EMBED_LN"] for mk in MODEL_KEYS]
    lm = [bud[mk]["amplification_L"]["MLP"] for mk in MODEL_KEYS]
    la = [bud[mk]["amplification_L"]["ATTN"] for mk in MODEL_KEYS]
    ax2.bar(xm - w, le, w, color="#1f77b4", label="L_E (EMBED_LN)")
    ax2.bar(xm, lm, w, color="#ff7f0e", label="L_M (MLP)")
    ax2.bar(xm + w, la, w, color="#2ca02c", label="L_A (ATTN)")
    ax2.axhline(2.0, color="#d62728", ls="--", lw=1.1, label="R38-P05 Threshold (2.0)")
    ax2.axhline(1.0, color="gray", ls=":", lw=1.0)
    ax2.set_xticks(xm)
    ax2.set_xticklabels(lbls)
    ax2.set_ylabel("Amplification Ratio L_m = q_m / p_m")
    ax2.set_title("R38-P05: Functional Response Amplification by Module")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=7.5)

    # (1,0) Cross-module normalized tangent interaction I_tan (R38-P06)
    ax3 = axes[1, 0]
    itan = [bud[mk]["I_tan"] for mk in MODEL_KEYS]
    ax3.bar(xm, itan, 0.5, color="#9467bd")
    ax3.axhline(0.20, color="#d62728", ls="--", lw=1.2, label="R38-P06 Threshold (0.20)")
    ax3.axhline(0.0, color="black", ls=":", lw=1.0)
    for i, v in enumerate(itan):
        ax3.text(i, v + 0.02, f"{v:+.3f}", ha="center", fontweight="bold", fontsize=8.5)
    ax3.set_xticks(xm)
    ax3.set_xticklabels(lbls)
    ax3.set_ylabel("I_tan = X / (T_E + T_M + T_A)")
    ax3.set_title("R38-P06: Cross-Module Tangent Constructive Interference")
    ax3.grid(axis="y", alpha=0.3)
    ax3.legend(fontsize=8)

    # (1,1) M71 Additive Collective Alignment A = A_E + A_M + A_A
    ax4 = axes[1, 1]
    ae = [res["m71_gram_summary"][mk]["A_modules"]["EMBED_LN"] for mk in MODEL_KEYS]
    am = [res["m71_gram_summary"][mk]["A_modules"]["MLP"] for mk in MODEL_KEYS]
    aa = [res["m71_gram_summary"][mk]["A_modules"]["ATTN"] for mk in MODEL_KEYS]
    ax4.bar(xm, ae, 0.5, color="#1f77b4", label="A_E (EMBED_LN)")
    ax4.bar(xm, am, 0.5, bottom=ae, color="#ff7f0e", label="A_M (MLP)")
    ax4.bar(xm, aa, 0.5, bottom=np.array(ae) + np.array(am), color="#2ca02c", label="A_A (ATTN)")
    ax4.set_xticks(xm)
    ax4.set_xticklabels(lbls)
    ax4.set_ylim(0, 1.0)
    ax4.set_ylabel("Collective Alignment Contribution")
    ax4.set_title("M71: Additive Module Decomposition of Collective Alignment A")
    ax4.grid(axis="y", alpha=0.3)
    ax4.legend(fontsize=8)

    fig.suptitle("Project SPECTRA Sprint 39 — MODULE-RESOLVED-TANGENT-GEOMETRY-PROBE Atlas", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 39 Probe D (MODULE-RESOLVED-TANGENT-GEOMETRY-PROBE)")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test")
    args = parser.parse_args()

    t_start = time.perf_counter()
    base_dir = resolve_base_dir()
    out_dir = resolve_out_dir(args.dry_run)
    out_dir.mkdir(parents=True, exist_ok=True)
    s35_dir = base_dir / "results/sprint35_colab/probe_d"
    s38_dir = base_dir / "results/sprint38_colab/probe_d"

    device = torch.device("cpu" if args.dry_run or not torch.cuda.is_available() else "cuda")
    x_all, y_bits, train_idx, _, t_x = build_task_x_dataset()
    x_all, y_bits, train_idx = x_all.to(device), y_bits.to(device), train_idx.to(device)
    x_tr, y_tr = x_all[train_idx], y_bits[train_idx]
    t_x_t = torch.from_numpy(t_x.astype(np.float32)).to(device)

    ck_all = torch.load(s35_dir / "final_model_states.pt", map_location="cpu", weights_only=False)
    s35_npz = np.load(s35_dir / "raw_logits.npz")
    s38_gram_npz = np.load(s38_dir / "singleton_gradient_gram_matrices.npz")
    s38_loo_man = json.loads((s38_dir / "loo_direction_manifest.json").read_text(encoding="utf-8"))

    jvp_synth = run_synthetic_jvp_control(device)
    proto = BinaryRoutingTransformer().to(device)
    rng_before = capture_rng_snapshot()

    # Verify disjoint Backbone parameter partition (zero overlap, zero missing)
    all_param_names = [n for n, _ in proto.named_parameters()]
    mod_param_map: dict[str, list[str]] = {m: [] for m in MOD_NAMES}
    readout_params: list[str] = []
    for n in all_param_names:
        c = classify_param_module(n)
        if c == "READOUT":
            readout_params.append(n)
        else:
            mod_param_map[c].append(n)
    bb_params = [n for n in all_param_names if not n.startswith("head.")]
    union_mods = mod_param_map["EMBED_LN"] + mod_param_map["MLP"] + mod_param_map["ATTN"]
    partition_ok = bool(len(union_mods) == len(set(union_mods)) == len(bb_params) and set(union_mods) == set(bb_params))

    eval_masks = DRY_RUN_9_MASKS if args.dry_run else ALL_38_MASKS
    mask_tensors = {name: mask_id_to_tensor(mid, device) for name, mid in ALL_38_MASKS}

    mod_gram_npz: dict[str, np.ndarray] = {}
    jvp_npz: dict[str, np.ndarray] = {}
    m71_summary: dict[str, Any] = {}
    aux_within_mod: dict[str, Any] = {}
    tangent_budget: dict[str, Any] = {}

    max_ref_logit_diff = 0.0
    max_s38_gram_diff = 0.0
    max_s38_mod_share_diff = 0.0
    max_m71_err = 0.0
    min_mod_gram_eig = 1e9
    max_dir_decomp_rel = 0.0
    max_zero_jvp_err = 0.0
    max_m73_jvp_add_rel = 0.0
    max_cross_bal_rel = 0.0
    all_hash_unchanged = True

    for mk in MODEL_KEYS:
        model = proto
        model.load_state_dict(copy.deepcopy(ck_all[mk]))
        model.eval()
        hash_before = state_dict_sha256(model.state_dict())
        params_base = {k: v.detach().clone() for k, v in model.named_parameters()}
        bb_theta_norm = dict_l2_f64(params_base, bb_params)

        # Stage 1: Baseline logits & Sprint 35 ref match
        ref_cube = s35_npz[mk]
        base_b_x: dict[str, float] = {}
        base_f0: dict[str, np.ndarray] = {}
        with torch.no_grad():
            for mname, mid in eval_masks:
                lg = model(x_all, mask_tensors[mname]).detach().cpu().numpy()
                max_ref_logit_diff = max(max_ref_logit_diff, float(np.max(np.abs(lg - ref_cube[mid]))))
                if mname != "empty":
                    z1 = lg[:, 1].astype(np.float64)
                    b_x = float(np.dot(z1, t_x) / 256.0)
                    base_b_x[mname] = b_x
                    base_f0[mname] = (t_x * z1) / b_x

        # Stage 2: 8 singleton Backbone gradients -> full Gram + M71 module Grams
        v_singles_f64: list[dict[str, torch.Tensor]] = []
        v_singles_f32: list[dict[str, torch.Tensor]] = []
        model.zero_grad(set_to_none=True)
        for h in range(8):
            loss_h = F.binary_cross_entropy_with_logits(model(x_tr, mask_tensors[f"h{h}"])[:, 1], y_tr[:, 1])
            grads = torch.autograd.grad(loss_h, list(model.parameters()), create_graph=False)
            gh = {n: (torch.zeros_like(g) if n.startswith("head.") else g.detach().clone()) for (n, _), g in zip(model.named_parameters(), grads)}
            nh = dict_l2_f64(gh, bb_params)
            v_singles_f64.append({k: v.detach().double() / max(nh, 1e-18) for k, v in gh.items()})
            v_singles_f32.append({k: v / max(nh, 1e-18) for k, v in gh.items()})
        model.zero_grad(set_to_none=True)

        g_full = np.zeros((8, 8), dtype=np.float64)
        g_mods = {mn: np.zeros((8, 8), dtype=np.float64) for mn in MOD_NAMES}
        for i in range(8):
            for j in range(8):
                g_full[i, j] = dict_dot_f64(v_singles_f64[i], v_singles_f64[j], bb_params)
                for mn in MOD_NAMES:
                    g_mods[mn][i, j] = dict_dot_f64(v_singles_f64[i], v_singles_f64[j], mod_param_map[mn])

        max_s38_gram_diff = max(max_s38_gram_diff, float(np.max(np.abs(g_full - s38_gram_npz[f"{mk}_gram"]))))
        m71_err = float(np.max(np.abs(g_full - (g_mods["EMBED_LN"] + g_mods["MLP"] + g_mods["ATTN"]))))
        max_m71_err = max(max_m71_err, m71_err)

        # Check Sprint 38 TARGET module energy share repro
        tgt_h = int(s38_loo_man[mk]["target_head"][1:])
        for mn in MOD_NAMES:
            sh = float(g_mods[mn][tgt_h, tgt_h])
            ref_sh = s38_loo_man[mk]["module_localization_TARGET"][f"{mn}_share"]
            max_s38_mod_share_diff = max(max_s38_mod_share_diff, abs(sh - ref_sh))

        mod_gram_npz[f"{mk}_full_gram"] = g_full
        a_mods: dict[str, float] = {}
        min_eigs: dict[str, float] = {}
        within_mod_info: dict[str, Any] = {}
        for mn in MOD_NAMES:
            gm = 0.5 * (g_mods[mn] + g_mods[mn].T)
            mod_gram_npz[f"{mk}_{mn}_gram"] = gm
            meig = float(np.min(np.linalg.eigvalsh(gm)))
            min_mod_gram_eig = min(min_mod_gram_eig, meig)
            min_eigs[mn] = meig
            a_mods[mn] = float(np.sum(gm) / 64.0)

            # Gemini Aux: within-module independently renormalized alignment
            d_diag = np.sqrt(np.maximum(np.diag(gm), 1e-18))
            g_renorm = gm / np.outer(d_diag, d_diag)
            c_bar_m = float((np.sum(g_renorm) - np.trace(g_renorm)) / 56.0)
            within_mod_info[mn] = {"A_tilde_within_module": (1.0 / 8.0) + (7.0 / 8.0) * c_bar_m, "mean_off_diag_cos": c_bar_m}

        a_full = float(np.sum(g_full) / 64.0)
        m71_summary[mk] = {
            "m71_gram_err": m71_err,
            "A_full": a_full,
            "A_modules": a_mods,
            "A_sum_err": abs(a_full - sum(a_mods.values())),
            "min_eigs": min_eigs,
        }
        aux_within_mod[mk] = within_mod_info

        # Stage 3-6: Fixed d_avg = (||theta_BB|| / 8) * sum_h v_h and unrenormalized module projections
        d_avg = {k: (bb_theta_norm / 8.0) * sum(v_singles_f32[h][k] for h in range(8)) for k in params_base}
        d_mods = {
            mn: {k: (d_avg[k].clone() if classify_param_module(k) == mn else torch.zeros_like(d_avg[k])) for k in params_base}
            for mn in MOD_NAMES
        }
        d_sum = {k: d_mods["EMBED_LN"][k] + d_mods["MLP"][k] + d_mods["ATTN"][k] for k in params_base}
        d_diff = {k: d_sum[k] - d_avg[k] for k in params_base}
        dir_rel = dict_l2_f64(d_diff, bb_params) / max(dict_l2_f64(d_avg, bb_params), 1e-18)
        max_dir_decomp_rel = max(max_dir_decomp_rel, dir_rel)

        d_avg_e2 = dict_l2_f64(d_avg, bb_params) ** 2
        p_shares = {mn: (dict_l2_f64(d_mods[mn], bb_params) ** 2) / max(d_avg_e2, 1e-18) for mn in MOD_NAMES}

        # Zero-tangent JVP control on full mask
        z_tang = {k: torch.zeros_like(v) for k, v in params_base.items()}
        mt_full = mask_tensors["full"]
        _, j_zero = jvp(lambda p: functional_call(model, p, (x_all, mt_full))[:, 1], (params_base,), (z_tang,))
        max_zero_jvp_err = max(max_zero_jvp_err, float(torch.max(torch.abs(j_zero)).item()))

        # Compute JVP across all 4 directions x eval_masks (NO actual parameter perturbation!)
        dir_map = {
            "FULL_AVERAGE": d_avg,
            "EMBED_LN_COMPONENT": d_mods["EMBED_LN"],
            "MLP_COMPONENT": d_mods["MLP"],
            "ATTN_COMPONENT": d_mods["ATTN"],
        }
        j_stacks = {dn: np.zeros((len(eval_masks), 256), dtype=np.float32) for dn in dir_map}
        u_concat = {mn: [] for mn in MOD_NAMES}
        u_avg_concat = []
        crit_input_resp: dict[str, Any] = {}

        for mi, (mname, _) in enumerate(eval_masks):
            mt = mask_tensors[mname]
            b0 = 1.0 if mname == "empty" else base_b_x[mname]

            def f_sc(p: dict[str, torch.Tensor]) -> torch.Tensor:
                out = functional_call(model, p, (x_all, mt))[:, 1]
                return out if mname == "empty" else (out * t_x_t) / b0

            j_here: dict[str, np.ndarray] = {}
            for dn, d_vec in dir_map.items():
                _, j_t = jvp(f_sc, (params_base,), (d_vec,))
                j_np = j_t.detach().cpu().numpy().astype(np.float64)
                j_stacks[dn][mi] = j_np.astype(np.float32)
                j_here[dn] = j_np

            j_sum = j_here["EMBED_LN_COMPONENT"] + j_here["MLP_COMPONENT"] + j_here["ATTN_COMPONENT"]
            add_rel = float(np.linalg.norm(j_here["FULL_AVERAGE"] - j_sum) / max(np.linalg.norm(j_here["FULL_AVERAGE"]), 1e-18))
            max_m73_jvp_add_rel = max(max_m73_jvp_add_rel, add_rel)

            if mname.startswith("h") and "_" not in mname:
                u_avg_concat.append(j_here["FULL_AVERAGE"])
                for mn, dn in zip(MOD_NAMES, ["EMBED_LN_COMPONENT", "MLP_COMPONENT", "ATTN_COMPONENT"]):
                    u_concat[mn].append(j_here[dn])
                # Record bottom-13 & 13th-rank critical input module tangent response
                ord0 = np.argsort(base_f0[mname], kind="mergesort")
                xk = int(ord0[256 - STRICT_MIN_OK])
                t13 = ord0[:13]
                crit_input_resp[mname] = {
                    "critical_id_13th": xk,
                    "j_13th": {dn: float(j_here[dn][xk]) for dn in dir_map},
                    "j_bottom13_mean": {dn: float(np.mean(j_here[dn][t13])) for dn in dir_map},
                }

        for dn, st in j_stacks.items():
            jvp_npz[f"{mk}_{dn}"] = st

        # M73 8-singleton tangent energy budget & cross-module interaction
        u_vecs = {mn: np.concatenate(u_concat[mn]) for mn in MOD_NAMES}
        u_sum_v = u_vecs["EMBED_LN"] + u_vecs["MLP"] + u_vecs["ATTN"]
        t_diag = {mn: float(np.dot(u_vecs[mn], u_vecs[mn])) for mn in MOD_NAMES}
        t_sum = sum(t_diag.values())
        q_shares = {mn: t_diag[mn] / max(t_sum, 1e-18) for mn in MOD_NAMES}
        amp_l = {mn: q_shares[mn] / max(p_shares[mn], 1e-18) for mn in MOD_NAMES}

        pair_dots = {}
        pair_cos = {}
        x_cross = 0.0
        for i in range(3):
            for j in range(i + 1, 3):
                m1, m2 = MOD_NAMES[i], MOD_NAMES[j]
                dt = float(np.dot(u_vecs[m1], u_vecs[m2]))
                x_cross += 2.0 * dt
                pair_dots[f"{m1}_vs_{m2}"] = dt
                pair_cos[f"{m1}_vs_{m2}"] = dt / max(math.sqrt(t_diag[m1] * t_diag[m2]), 1e-18)

        tot_u_e2 = float(np.dot(u_sum_v, u_sum_v))
        cross_bal_rel = abs(tot_u_e2 - (t_sum + x_cross)) / max(tot_u_e2, 1e-18)
        max_cross_bal_rel = max(max_cross_bal_rel, cross_bal_rel)
        i_tan = x_cross / max(t_sum, 1e-18)

        tangent_budget[mk] = {
            "p_shares": p_shares,
            "T_diag": t_diag,
            "T_sum": t_sum,
            "q_shares": q_shares,
            "amplification_L": amp_l,
            "X_cross_energy": x_cross,
            "total_U_energy": tot_u_e2,
            "cross_balance_rel_err": cross_bal_rel,
            "I_tan": i_tan,
            "pair_cosines": pair_cos,
            "critical_input_responses": crit_input_resp,
        }

        hash_after = state_dict_sha256(model.state_dict())
        all_hash_unchanged = all_hash_unchanged and (hash_before == hash_after)

    rng_after = capture_rng_snapshot()
    rng_inv_ok = rng_snapshots_equal(rng_before, rng_after)

    ref_tol = 1e-4 if args.dry_run else 0.0
    gpu_guards = {
        "max_ref_logit_diff": max_ref_logit_diff,
        "ref_logit_tol": ref_tol,
        "ref_logit_match_ok": bool(max_ref_logit_diff <= ref_tol),
        "max_s38_gram_diff": max_s38_gram_diff,
        "max_s38_mod_share_diff": max_s38_mod_share_diff,
        "param_partition_disjoint_complete": partition_ok,
        "max_m71_err": max_m71_err,
        "min_mod_gram_eig": min_mod_gram_eig,
        "max_dir_decomp_rel_err": max_dir_decomp_rel,
        "jvp_synthetic_linear_control": jvp_synth,
        "max_zero_jvp_err": max_zero_jvp_err,
        "max_m73_jvp_add_rel_err": max_m73_jvp_add_rel,
        "max_cross_bal_rel_err": max_cross_bal_rel,
        "all_model_hashes_unchanged": all_hash_unchanged,
        "rng_invariance_ok": rng_inv_ok,
        "actual_parameter_perturbations": 0,
        "training_updates": 0,
        "optimizer_steps": 0,
    }
    gpu_guards["all_pass"] = bool(
        gpu_guards["ref_logit_match_ok"]
        and max_s38_gram_diff <= 1e-5
        and max_s38_mod_share_diff <= 1e-4
        and partition_ok
        and max_m71_err <= 1e-10
        and min_mod_gram_eig >= -1e-10
        and max_dir_decomp_rel <= 1e-7
        and jvp_synth["pass"]
        and max_zero_jvp_err == 0.0
        and max_m73_jvp_add_rel <= 1e-5
        and max_cross_bal_rel <= 1e-10
        and all_hash_unchanged
        and rng_inv_ok
    )

    # Score R38-P04, P05, P06
    if not gpu_guards["all_pass"]:
        p04_st = p05_st = p06_st = "NOT_TESTED"
        p05_hits = p06_hits = []
    else:
        p04_ok = bool(
            tangent_budget["seed_5331_W_step3000"]["q_shares"]["EMBED_LN"] >= 0.50
            and tangent_budget["seed_5332_W_step3000"]["q_shares"]["EMBED_LN"] >= 0.50
        )
        p04_st = "CONFIRMED" if p04_ok else "FALSIFIED"

        p05_hits = [mk for mk in MODEL_KEYS if tangent_budget[mk]["amplification_L"]["ATTN"] >= 2.0]
        p05_st = "CONFIRMED" if len(p05_hits) >= 1 else "FALSIFIED"

        p06_hits = [mk for mk in MODEL_KEYS if tangent_budget[mk]["I_tan"] >= 0.20]
        p06_st = "CONFIRMED" if len(p06_hits) >= 2 else "FALSIFIED"

    elapsed = time.perf_counter() - t_start
    main_out = {
        "schema_version": "1.0",
        "experiment": "MODULE-RESOLVED-TANGENT-GEOMETRY-PROBE",
        "sprint": "Sprint 39",
        "round": "Round 38",
        "dry_run": args.dry_run,
        "device": str(device),
        "elapsed_sec": elapsed,
        "guards": gpu_guards,
        "predictions": {
            "R38-P01_gpu": "PASS" if gpu_guards["all_pass"] else "FAIL",
            "R38-P04": p04_st,
            "R38-P05": p05_st,
            "R38-P06": p06_st,
        },
        "r38_p04_w_qE": {
            "5331_W": tangent_budget["seed_5331_W_step3000"]["q_shares"]["EMBED_LN"],
            "5332_W": tangent_budget["seed_5332_W_step3000"]["q_shares"]["EMBED_LN"],
        },
        "r38_p05_L_A": {mk: tangent_budget[mk]["amplification_L"]["ATTN"] for mk in MODEL_KEYS},
        "r38_p06_I_tan": {mk: tangent_budget[mk]["I_tan"] for mk in MODEL_KEYS},
        "m71_gram_summary": m71_summary,
        "modular_tangent_budget": {
            mk: {k: v for k, v in tangent_budget[mk].items() if k != "critical_input_responses"}
            for mk in MODEL_KEYS
        },
    }

    plot_module_atlas(main_out, out_dir / "module_functional_geometry_atlas.png")
    (out_dir / "colab_sprint39_d_results.json").write_text(json.dumps(main_out, indent=2), encoding="utf-8")
    (out_dir / "calibration_audit.json").write_text(json.dumps(gpu_guards, indent=2), encoding="utf-8")
    (out_dir / "parameter_group_manifest.json").write_text(json.dumps({
        "backbone_modules": mod_param_map,
        "readout_excluded": readout_params,
        "partition_disjoint_complete": partition_ok,
        "gemini_aux_within_module_renormalized": aux_within_mod,
    }, indent=2), encoding="utf-8")
    (out_dir / "modular_tangent_energy_budget.json").write_text(json.dumps(tangent_budget, indent=2), encoding="utf-8")
    np.savez_compressed(out_dir / "module_gradient_gram_matrices.npz", **mod_gram_npz)
    np.savez_compressed(out_dir / "module_tangent_jvp_logits.npz", **jvp_npz)

    print(f"[Sprint 39 GPU] Done in {elapsed:.2f}s | Guards PASS={gpu_guards['all_pass']} (ref={max_ref_logit_diff:.1e}, m71={max_m71_err:.1e}, m73_add={max_m73_jvp_add_rel:.1e}, cross={max_cross_bal_rel:.1e}, pert=0, opt=0)")
    print(f"  Predictions: R38-P01_gpu={main_out['predictions']['R38-P01_gpu']}, R38-P04={p04_st}, R38-P05={p05_st}, R38-P06={p06_st}")
    if not gpu_guards["all_pass"]:
        raise RuntimeError(f"Sprint 39 GPU calibration guard failed: {gpu_guards}")


if __name__ == "__main__":
    main()
