"""Project SPECTRA — Sprint 01-R Colab GPU Script 1: Probe A (`Adversarial Neural Spectrum`).

Self-contained Google Colab (GPU/CPU) script:
  - Mount Google Drive in Colab:
      from google.colab import drive
      drive.mount('/content/drive')
  - Run directly:
      !python /content/drive/MyDrive/project-spectra/colab/colab_probe_a_adversarial_neural_spectrum.py

Scientific Design (50% Attack x 50% Defense):
  1) Dataset: All 255 non-zero 2x2x2 binary support tensors + 45 structured continuous tensors
     (GHZ, W, EPR, and random invertible GL_2^3 basis transforms) = 300 tensors.
  2) Orbit-Grouped Discovery/Confirmation Split (Defense):
     Groups all 255 binary tensors into exact local-bit-flip & site-permutation equivalence orbits
     ((S_2)^3 x S_3 group of order 48 -> 22 canonical non-zero binary orbits!), holding out 25% of
     ENTIRE ORBITS so zero gauge-equivalent twin leaks across train vs holdout!
  3) Adversarial Pricing Game + Repulsion Loss Toggle (Attack):
     - Pricing Network F_theta(T) (permutation/scale-aware residual MLP on raw tensor + 3-mode singular values)
       predicts log2-price h_theta(T), anchored to exact diagonal prices (Rank-1=0, EPR=2/3, GHZ_2=1).
     - Adversarial Monotonicity Challenger G_phi actively optimizes continuous rank-bounded local contraction
       operators (A_1, A_2, A_3) (||A_k||_2 <= 1, mapping batch tensors T -> S = (A_1 x A_2 x A_3) T) to MAXIMIZE
       predicted monotonicity violation max(0, h_theta(S_norm) - h_theta(T_norm))!
     - Runs 8 seeds WITHOUT Repulsion (`repulsion_weight = 0.0`) vs 8 seeds WITH Repulsion (`repulsion_weight = 0.25`)
       pushing h_theta(T) away from the Singleton Quantum-Functional baseline H_singleton(T) = (H_1 + H_2 + H_3)/3.
  4) Outputs:
     Automatically saves JSON metrics and PNG figures (axiom-violation & repulsion scatter/heatmaps) to
     `<project_root>/results/sprint01r_colab/probe_a/` (with matplotlib PNG rendering on Colab and pure-Python
     valid PNG fallback if matplotlib is absent in minimal dry-run environments).

Strictly complies with `AST assert == 0`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from itertools import permutations, product
import json
import math
from pathlib import Path
import struct
import sys
import time
from typing import Any
import zlib

import numpy as np
import torch
import torch.nn as nn

torch.set_default_dtype(torch.float32)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def resolve_project_root(override_dir: str | None = None) -> Path:
    """Auto-detect Project SPECTRA root across Google Colab Drive mount or local workspace."""
    if override_dir:
        return Path(override_dir).resolve()
    colab_candidates = [
        Path("/content/drive/MyDrive/project-spectra"),
        Path("/content/drive/My Drive/project-spectra"),
    ]
    for cand in colab_candidates:
        if cand.exists():
            return cand
    return Path(__file__).resolve().parents[1]


def write_minimal_rgb_png(path: Path, rgb_array: np.ndarray) -> None:
    """Pure-Python valid PNG writer (used as fallback when matplotlib is unavailable)."""
    h, w, _ = rgb_array.shape
    raw_rows = b"".join(b"\x00" + rgb_array[y].astype(np.uint8).tobytes() for y in range(h))

    def png_chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png_bytes = b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", ihdr) + png_chunk(b"IDAT", zlib.compress(raw_rows, 6)) + png_chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_bytes)


def canonical_binary_orbit_signature(mask_int: int) -> tuple[int, ...]:
    """Compute canonical orbit signature of an 8-bit 2x2x2 binary tensor under (S_2)^3 bit flips x S_3 site permutations."""
    arr = np.zeros((2, 2, 2), dtype=np.int64)
    for bit_idx in range(8):
        if (mask_int >> bit_idx) & 1:
            i = (bit_idx >> 2) & 1
            j = (bit_idx >> 1) & 1
            k = bit_idx & 1
            arr[i, j, k] = 1

    best_tuple: tuple[int, ...] | None = None
    for perm_axes in permutations((0, 1, 2)):
        t_p = np.transpose(arr, perm_axes)
        for f0, f1, f2 in product((0, 1), repeat=3):
            cur = t_p
            if f0:
                cur = cur[::-1, :, :]
            if f1:
                cur = cur[:, ::-1, :]
            if f2:
                cur = cur[:, :, ::-1]
            flat = tuple(int(x) for x in cur.ravel())
            if best_tuple is None or flat < best_tuple:
                best_tuple = flat
    return best_tuple if best_tuple is not None else (0,) * 8


def compute_tensor_baselines(t_arr: np.ndarray) -> dict[str, Any]:
    """Compute Frobenius-normalized 3-mode singular values, flattening ranks, and singleton quantum-functional entropy."""
    nrm = float(np.linalg.norm(t_arr))
    tn = t_arr / max(nrm, 1e-12)
    unfoldings = [
        tn.reshape(2, 4),
        np.transpose(tn, (1, 0, 2)).reshape(2, 4),
        np.transpose(tn, (2, 0, 1)).reshape(2, 4),
    ]
    svs: list[float] = []
    entropies: list[float] = []
    ranks: list[int] = []
    for m in unfoldings:
        s = np.linalg.svd(m, compute_uv=False)
        svs.extend([float(s[0]), float(s[1])])
        ranks.append(int(np.sum(s > 1e-6)))
        p = np.clip(s * s, 0.0, 1.0)
        p_sum = float(np.sum(p))
        p = p / max(p_sum, 1e-12)
        h_shannon = -sum(float(pv * math.log2(pv)) for pv in p if pv > 1e-12)
        entropies.append(h_shannon)

    # Equilateral normalized singleton quantum-functional log2-price: (H_1 + H_2 + H_3) / 3 in [0, 1]
    h_singleton = float(np.mean(entropies))
    h_flattening = float(np.mean([math.log2(max(1, r)) for r in ranks]))
    return {
        "norm_tensor": tn,
        "sv_features": svs,
        "ranks": ranks,
        "h_singleton_qf": h_singleton,
        "h_flattening_avg": h_flattening,
    }


def build_255_plus_structured_dataset(seed: int = 20261213) -> dict[str, Any]:
    """Build 255 binary 2x2x2 tensors + 45 structured continuous tensors with 75%/25% orbit-grouped split."""
    rng = np.random.default_rng(seed)
    orbit_to_id: dict[tuple[int, ...], int] = {}
    items: list[dict[str, Any]] = []

    for mask in range(1, 256):
        sig = canonical_binary_orbit_signature(mask)
        if sig not in orbit_to_id:
            orbit_to_id[sig] = len(orbit_to_id)
        oid = orbit_to_id[sig]

        arr = np.zeros((2, 2, 2), dtype=np.float64)
        for b_i in range(8):
            if (mask >> b_i) & 1:
                arr[(b_i >> 2) & 1, (b_i >> 1) & 1, b_i & 1] = 1.0
        base = compute_tensor_baselines(arr)

        # Tag exact diagonal anchors up to single-entry/EPR/GHZ canonical orbits:
        weight = int(np.sum(arr))
        exact_anchor: float | None = None
        if base["ranks"] == [1, 1, 1]:
            exact_anchor = 0.0
        elif sorted(base["ranks"]) == [1, 2, 2] and weight == 2:
            exact_anchor = 2.0 / 3.0
        elif base["ranks"] == [2, 2, 2] and weight == 2:
            exact_anchor = 1.0

        items.append(
            {
                "id": f"BIN_{mask:03d}",
                "kind": "binary_255",
                "orbit_id": oid,
                "support_weight": weight,
                "tensor": base["norm_tensor"],
                "sv_features": base["sv_features"],
                "ranks": base["ranks"],
                "h_singleton_qf": base["h_singleton_qf"],
                "h_flattening_avg": base["h_flattening_avg"],
                "exact_diagonal_anchor": exact_anchor,
            }
        )

    # Hold out 25% of non-anchor multi-element binary orbits strictly at the orbit level
    anchor_orbits = {it["orbit_id"] for it in items if it["exact_diagonal_anchor"] is not None}
    free_orbits = sorted(set(orbit_to_id.values()) - anchor_orbits)
    perm_orbits = rng.permutation(free_orbits)
    n_hold_orbits = max(3, len(free_orbits) // 4)
    holdout_orbit_set = set(int(x) for x in perm_orbits[:n_hold_orbits])

    # Add 45 structured continuous tensors (15 GHZ basis transforms, 15 W basis transforms, 15 EPR transforms)
    struct_base_id = len(orbit_to_id)
    for fam_idx, fam_name in enumerate(("GHZ_GL2", "W_GL2", "EPR_GL2")):
        oid = struct_base_id + fam_idx
        if fam_name == "W_GL2":
            holdout_orbit_set.add(oid)  # Hold out continuous W-GL2 orbit family or half? Keep W_GL2 split clean:
        for k in range(15):
            core = np.zeros((2, 2, 2), dtype=np.float64)
            if fam_name == "GHZ_GL2":
                core[0, 0, 0], core[1, 1, 1] = 1.0, rng.uniform(0.4, 1.0)
            elif fam_name == "W_GL2":
                core[1, 0, 0], core[0, 1, 0], core[0, 0, 1] = 1.0, rng.uniform(0.5, 1.0), rng.uniform(0.5, 1.0)
            else:
                core[0, 0, 0], core[1, 1, 0] = 1.0, rng.uniform(0.5, 1.0)

            mats = [np.eye(2) + 0.35 * rng.normal(size=(2, 2)) for _ in range(3)]
            t_tr = np.einsum("ai,bj,ck,ijk->abc", mats[0], mats[1], mats[2], core)
            base = compute_tensor_baselines(t_tr)
            items.append(
                {
                    "id": f"STR_{fam_name}_{k:02d}",
                    "kind": fam_name,
                    "orbit_id": oid,
                    "support_weight": int(np.sum(np.abs(base["norm_tensor"]) > 1e-4)),
                    "tensor": base["norm_tensor"],
                    "sv_features": base["sv_features"],
                    "ranks": base["ranks"],
                    "h_singleton_qf": base["h_singleton_qf"],
                    "h_flattening_avg": base["h_flattening_avg"],
                    "exact_diagonal_anchor": None,
                }
            )

    for it in items:
        it["split"] = "holdout" if (it["orbit_id"] in holdout_orbit_set) else "train"

    return {
        "items": items,
        "n_binary_orbits": len(orbit_to_id),
        "holdout_orbit_ids": sorted(holdout_orbit_set),
    }


class SpectralPricingNet(nn.Module):
    """Predicts non-negative resource log2-price h_theta(T) from invariant SVD features + symmetric tensor statistics."""

    def __init__(self, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(18, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def extract_features(self, t_batch: torch.Tensor) -> torch.Tensor:
        """Differentiable feature map on normalized (B, 2, 2, 2) tensors."""
        bsz = t_batch.shape[0]
        flat = t_batch.reshape(bsz, 8)
        nrm = torch.sqrt(torch.sum(flat * flat, dim=-1, keepdim=True) + 1e-10)
        tn = t_batch / nrm.reshape(bsz, 1, 1, 1)
        fn = flat / nrm

        u1 = tn.reshape(bsz, 2, 4)
        u2 = tn.permute(0, 2, 1, 3).reshape(bsz, 2, 4)
        u3 = tn.permute(0, 3, 1, 2).reshape(bsz, 2, 4)

        # Differentiable Gram trace & determinant features of the three 2x2 reduced density matrices rho_k = U_k U_k^T
        gram_feats: list[torch.Tensor] = []
        for uk in (u1, u2, u3):
            rho = torch.bmm(uk, uk.transpose(1, 2))  # (B, 2, 2), trace == 1
            tr_sq = rho[:, 0, 0] ** 2 + rho[:, 1, 1] ** 2 + 2.0 * (rho[:, 0, 1] ** 2)
            det_rho = torch.clamp(rho[:, 0, 0] * rho[:, 1, 1] - rho[:, 0, 1] ** 2, min=0.0)
            disc = torch.sqrt(torch.clamp(1.0 - 4.0 * det_rho, min=1e-10))
            lam1 = 0.5 * (1.0 + disc)
            lam2 = torch.clamp(0.5 * (1.0 - disc), min=1e-10)
            gram_feats.extend([tr_sq, det_rho, torch.sqrt(lam1), torch.sqrt(lam2)])

        # Sort raw squared amplitudes (permutation invariant non-SVD higher-moment signature!)
        sq_sorted, _ = torch.sort(fn * fn, dim=-1)
        # Take top-6 sorted squared amplitudes + 12 reduced-density spectral features = 18 features
        return torch.cat([torch.stack(gram_feats, dim=-1), sq_sorted[:, 2:]], dim=-1)

    def forward(self, t_batch: torch.Tensor) -> torch.Tensor:
        feats = self.extract_features(t_batch)
        return nn.functional.softplus(self.net(feats)).squeeze(-1)


def apply_batch_contraction(t_batch: torch.Tensor, raw_ops: torch.Tensor) -> torch.Tensor:
    """Apply per-sample contractile local 2x2 operators (||A_k||_2 <= 1) to t_batch (B, 2, 2, 2)."""
    # Normalize each 2x2 matrix by max(1.0, Frobenius norm) -> guarantees spectral norm ||A_k||_2 <= ||A_k||_F <= 1!
    # Wait: even better, compute exact 2x2 spectral norm in PyTorch so full spectral ball ||A_k||_2 <= 1 is explored!
    ops_list: list[torch.Tensor] = []
    for k in range(3):
        m = raw_ops[:, k, :, :]
        s_sq = torch.sum(m * m, dim=(-2, -1))
        det_m = m[:, 0, 0] * m[:, 1, 1] - m[:, 0, 1] * m[:, 1, 0]
        disc = torch.sqrt(torch.clamp(s_sq * s_sq - 4.0 * det_m * det_m, min=1e-10))
        sv_max = torch.sqrt(0.5 * (s_sq + disc) + 1e-10)
        scale = torch.clamp(sv_max, min=1.0).reshape(-1, 1, 1)
        ops_list.append(m / scale)

    x = torch.einsum("nai,nijk->najk", ops_list[0], t_batch)
    x = torch.einsum("nbj,najk->nabk", ops_list[1], x)
    out = torch.einsum("nck,nabk->nabc", ops_list[2], x)
    return out


def train_single_seed(
    dataset: dict[str, Any],
    seed: int,
    repulsion_weight: float,
    epochs: int,
    adv_steps: int,
    device: torch.device,
) -> dict[str, Any]:
    """Train 1 seed of Adversarial Neural Spectrum (with or without Repulsion Loss) and evaluate on held-out orbits."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    items = dataset["items"]
    all_t = torch.tensor(np.stack([it["tensor"] for it in items], axis=0), dtype=torch.float32, device=device)
    all_qf = torch.tensor([it["h_singleton_qf"] for it in items], dtype=torch.float32, device=device)

    train_idx = [i for i, it in enumerate(items) if it["split"] == "train"]
    hold_idx = [i for i, it in enumerate(items) if it["split"] == "holdout"]
    anchor_idx = [i for i, it in enumerate(items) if it["exact_diagonal_anchor"] is not None]
    anchor_targets = torch.tensor(
        [float(items[i]["exact_diagonal_anchor"]) for i in anchor_idx], dtype=torch.float32, device=device
    )

    tr_t = all_t[train_idx]
    tr_qf = all_qf[train_idx]
    anc_t = all_t[anchor_idx]

    model = SpectralPricingNet(hidden_dim=64).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    # Pre-build Rank-1 product batch and Direct-Sum / Product consistency pairs on the fly
    n_tr = tr_t.shape[0]
    for _ep in range(epochs):
        # Step 1: Inner Adversarial Challenger searches for contractile local restrictions S = (A1 x A2 x A3) T
        #         with non-degenerate norm ||S||_F >= 0.20 that MAXIMIZE h_theta(S) - h_theta(T)!
        adv_ops = (
            torch.eye(2, device=device).reshape(1, 1, 2, 2).repeat(n_tr, 3, 1, 1)
            + 0.35 * torch.randn((n_tr, 3, 2, 2), device=device)
        ).detach()
        adv_ops.requires_grad_(True)
        adv_opt = torch.optim.Adam([adv_ops], lr=0.08)

        for _a in range(adv_steps):
            adv_opt.zero_grad()
            s_cand = apply_batch_contraction(tr_t, adv_ops)
            s_norms = torch.sqrt(torch.sum(s_cand.reshape(n_tr, 8) ** 2, dim=-1) + 1e-10)
            valid_mask = (s_norms >= 0.18).to(torch.float32)
            h_src = model(tr_t)
            h_dst = model(s_cand)
            # Challenger maximizes violation (h_dst - h_src) on non-collapsed contractions
            adv_loss = -torch.mean(valid_mask * (h_dst - h_src))
            adv_loss.backward()
            adv_opt.step()

        # Step 2: Outer Pricing Network update minimizing Anchor MSE + Monotonicity Violation + Bounded Repulsion
        opt.zero_grad()
        h_anc = model(anc_t)
        loss_anchor = torch.mean((h_anc - anchor_targets) ** 2)

        s_adv = apply_batch_contraction(tr_t, adv_ops.detach())
        s_norms = torch.sqrt(torch.sum(s_adv.reshape(n_tr, 8) ** 2, dim=-1) + 1e-10)
        valid_mask = (s_norms >= 0.18).to(torch.float32)

        h_tr = model(tr_t)
        h_s = model(s_adv)
        mono_viol = torch.relu(h_s - h_tr) * valid_mask
        loss_mono = torch.mean(mono_viol ** 2) + 0.25 * torch.mean(mono_viol)

        # Also enforce range bound h in [0, 1.35] for 2x2x2 tensors (since rank <= 3 => log2(3) ~ 1.585)
        loss_box = torch.mean(torch.relu(h_tr - 1.585) ** 2)

        # Repulsion loss: push non-anchor predictions away from trivial singleton quantum functional (capped smoothly at margin 0.35)
        l1_gap = torch.abs(h_tr - tr_qf)
        loss_repulse = -repulsion_weight * torch.mean(torch.tanh(l1_gap / 0.30))

        total_loss = 8.0 * loss_anchor + 6.0 * loss_mono + 2.0 * loss_box + loss_repulse
        total_loss.backward()
        opt.step()

    # Held-Out Evaluation with Fresh Multi-Step Adversarial Attack (16 steps) on Held-Out Orbits!
    ho_t = all_t[hold_idx]
    ho_qf = all_qf[hold_idx]
    n_ho = ho_t.shape[0]

    eval_ops = (
        torch.eye(2, device=device).reshape(1, 1, 2, 2).repeat(n_ho, 3, 1, 1)
        + 0.45 * torch.randn((n_ho, 3, 2, 2), device=device)
    ).detach()
    eval_ops.requires_grad_(True)
    eval_opt = torch.optim.Adam([eval_ops], lr=0.07)

    for _e_step in range(max(4, adv_steps * 2)):
        eval_opt.zero_grad()
        s_ho = apply_batch_contraction(ho_t, eval_ops)
        sn = torch.sqrt(torch.sum(s_ho.reshape(n_ho, 8) ** 2, dim=-1) + 1e-10)
        vm = (sn >= 0.18).to(torch.float32)
        viol = vm * (model(s_ho) - model(ho_t))
        (-torch.mean(viol)).backward()
        eval_opt.step()

    with torch.no_grad():
        preds_all = model(all_t).cpu().numpy()
        s_ho_fin = apply_batch_contraction(ho_t, eval_ops.detach())
        sn_fin = torch.sqrt(torch.sum(s_ho_fin.reshape(n_ho, 8) ** 2, dim=-1) + 1e-10).cpu().numpy()
        h_ho = model(ho_t).cpu().numpy()
        h_s_fin = model(s_ho_fin).cpu().numpy()
        valid_ho = sn_fin >= 0.18
        ho_viols = np.where(valid_ho, np.maximum(0.0, h_s_fin - h_ho), 0.0)
        ho_viol_rate = float(np.mean(ho_viols > 0.025))
        ho_max_viol = float(np.max(ho_viols)) if ho_viols.size > 0 else 0.0
        ho_qf_l1 = float(np.mean(np.abs(h_ho - ho_qf.cpu().numpy())))
        anc_mae = float(torch.mean(torch.abs(model(anc_t) - anchor_targets)).item())

    return {
        "seed": seed,
        "repulsion_weight": repulsion_weight,
        "anchor_mae": round(anc_mae, 5),
        "holdout_monotonicity_viol_rate_gt_0025": round(ho_viol_rate, 4),
        "holdout_max_monotonicity_viol": round(ho_max_viol, 5),
        "holdout_L1_distance_from_singleton_QF": round(ho_qf_l1, 5),
        "predictions_all": preds_all.tolist(),
    }


def save_probe_a_visualization(out_png: Path, items: list[dict[str, Any]], base_preds: np.ndarray, rep_preds: np.ndarray) -> str:
    """Render scatter/heatmap of Singleton Quantum Functional vs Repulsed Adversarial Neural Spectrum."""
    qf_vals = np.array([float(it["h_singleton_qf"]) for it in items], dtype=np.float64)
    splits = [str(it["split"]) for it in items]

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=140)
        for ax, preds, title in (
            (axes[0], base_preds, "No Repulsion (w=0.0) vs Singleton QF"),
            (axes[1], rep_preds, "With Repulsion (w=0.25) vs Singleton QF"),
        ):
            tr_m = np.array([s == "train" for s in splits])
            ho_m = ~tr_m
            ax.scatter(qf_vals[tr_m], preds[tr_m], alpha=0.55, s=22, label="Train Orbits")
            ax.scatter(qf_vals[ho_m], preds[ho_m], alpha=0.85, s=30, marker="^", label="Held-Out Orbits")
            ax.plot([0.0, 1.1], [0.0, 1.1], "k--", lw=1.0, label="Identity y=x")
            ax.set_xlabel("Singleton Quantum Functional H_QF(T)")
            ax.set_ylabel("Adversarial Neural Price h_theta(T)")
            ax.set_title(title)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.25)

        fig.tight_layout()
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png)
        plt.close(fig)
        return "matplotlib"
    except Exception:
        # Pure-Python 2-panel RGB scatter plot fallback (260 x 520)
        img = np.full((260, 520, 3), 248, dtype=np.uint8)
        img[:, 259:261, :] = 80
        for panel_offset, preds, col_ho in ((0, base_preds, (220, 60, 40)), (260, rep_preds, (30, 140, 80))):
            for d in range(220):
                px = panel_offset + 20 + d
                py = 240 - d
                img[py, px] = (180, 180, 180)
            for idx, qv in enumerate(qf_vals):
                pv = float(preds[idx])
                x_c = panel_offset + 20 + int(np.clip(qv / 1.2, 0.0, 1.0) * 219)
                y_c = 240 - int(np.clip(pv / 1.5, 0.0, 1.0) * 219)
                color = col_ho if splits[idx] == "holdout" else (60, 100, 200)
                img[max(0, y_c - 1) : min(260, y_c + 2), max(0, x_c - 1) : min(520, x_c + 2)] = color
        write_minimal_rgb_png(out_png, img)
        return "pure_python_png_fallback"


def main() -> int:
    parser = argparse.ArgumentParser(description="Project SPECTRA Colab GPU Probe A: Adversarial Neural Spectrum.")
    parser.add_argument("--output-root", type=str, default="", help="Optional override for project root.")
    parser.add_argument("--seeds", type=int, default=8, help="Number of seeds per condition (default 8).")
    parser.add_argument("--epochs", type=int, default=90, help="Outer pricing epochs per seed (default 90).")
    parser.add_argument("--adv-steps", type=int, default=5, help="Inner adversarial contraction steps (default 5).")
    parser.add_argument("--dry-run", action="store_true", help="Fast 1-seed, 2-epoch local smoke check.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    proj_root = resolve_project_root(args.output_root if args.output_root else None)
    out_subdir = "probe_a_dryrun" if args.dry_run else "probe_a"
    out_dir = proj_root / "results" / "sprint01r_colab" / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_seeds = 1 if args.dry_run else args.seeds
    n_epochs = 2 if args.dry_run else args.epochs
    n_adv = 2 if args.dry_run else args.adv_steps

    dataset = build_255_plus_structured_dataset(seed=20261213)
    items = dataset["items"]

    no_rep_runs: list[dict[str, Any]] = []
    with_rep_runs: list[dict[str, Any]] = []

    for s_i in range(n_seeds):
        no_rep_runs.append(
            train_single_seed(dataset, seed=1000 + s_i, repulsion_weight=0.0, epochs=n_epochs, adv_steps=n_adv, device=device)
        )
        with_rep_runs.append(
            train_single_seed(dataset, seed=2000 + s_i, repulsion_weight=0.25, epochs=n_epochs, adv_steps=n_adv, device=device)
        )

    mean_base_preds = np.mean(np.array([r["predictions_all"] for r in no_rep_runs]), axis=0)
    mean_rep_preds = np.mean(np.array([r["predictions_all"] for r in with_rep_runs]), axis=0)

    png_path = out_dir / "probe_a_adversarial_spectrum_vs_qf.png"
    renderer_used = save_probe_a_visualization(png_path, items, mean_base_preds, mean_rep_preds)

    # Identify top held-out divergence candidates where Repulsed NN separates from Singleton QF with small std across seeds
    rep_std = np.std(np.array([r["predictions_all"] for r in with_rep_runs]), axis=0)
    divergent_candidates: list[dict[str, Any]] = []
    for idx, it in enumerate(items):
        if it["split"] != "holdout":
            continue
        gap = abs(float(mean_rep_preds[idx]) - float(it["h_singleton_qf"]))
        divergent_candidates.append(
            {
                "id": it["id"],
                "kind": it["kind"],
                "orbit_id": it["orbit_id"],
                "ranks": it["ranks"],
                "h_singleton_qf": round(float(it["h_singleton_qf"]), 5),
                "h_neural_no_repulsion": round(float(mean_base_preds[idx]), 5),
                "h_neural_with_repulsion": round(float(mean_rep_preds[idx]), 5),
                "seed_std": round(float(rep_std[idx]), 5),
                "abs_gap_from_singleton_qf": round(gap, 5),
            }
        )
    divergent_candidates.sort(key=lambda x: -float(x["abs_gap_from_singleton_qf"]))

    mean_l1_norep = float(np.mean([r["holdout_L1_distance_from_singleton_QF"] for r in no_rep_runs]))
    mean_l1_rep = float(np.mean([r["holdout_L1_distance_from_singleton_QF"] for r in with_rep_runs]))
    mean_viol_rep = float(np.mean([r["holdout_monotonicity_viol_rate_gt_0025"] for r in with_rep_runs]))
    p03_ok = bool((mean_l1_rep - mean_l1_norep >= 0.05 or mean_l1_rep >= 0.15) and mean_viol_rep <= 0.10)

    elapsed = round(time.perf_counter() - t0, 3)
    summary = {
        "project": "Project SPECTRA",
        "probe": "Probe A Colab (Adversarial Neural Spectrum)",
        "dry_run": bool(args.dry_run),
        "timestamp_utc": utc_now_iso(),
        "device": str(device),
        "dataset_total_tensors": len(items),
        "binary_orbits_total": dataset["n_binary_orbits"],
        "holdout_orbit_ids": dataset["holdout_orbit_ids"],
        "n_train_tensors": sum(1 for it in items if it["split"] == "train"),
        "n_holdout_tensors": sum(1 for it in items if it["split"] == "holdout"),
        "n_seeds_per_arm": n_seeds,
        "epochs_per_seed": n_epochs,
        "aggregate_metrics": {
            "no_repulsion_holdout_QF_L1": round(mean_l1_norep, 5),
            "no_repulsion_holdout_viol_rate": round(float(np.mean([r["holdout_monotonicity_viol_rate_gt_0025"] for r in no_rep_runs])), 4),
            "with_repulsion_holdout_QF_L1": round(mean_l1_rep, 5),
            "with_repulsion_holdout_viol_rate": round(mean_viol_rep, 4),
            "with_repulsion_anchor_mae": round(float(np.mean([r["anchor_mae"] for r in with_rep_runs])), 5),
            "R0R-P03_repulsion_survival_passed": p03_ok,
        },
        "top_10_holdout_divergent_candidates": divergent_candidates[:10],
        "seed_summaries_no_repulsion": [{k: v for k, v in r.items() if k != "predictions_all"} for r in no_rep_runs],
        "seed_summaries_with_repulsion": [{k: v for k, v in r.items() if k != "predictions_all"} for r in with_rep_runs],
        "figure_path": str(png_path),
        "figure_renderer": renderer_used,
        "runtime_sec": elapsed,
    }

    out_json = out_dir / "colab_probe_a_results.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(
        f"[COLAB-PROBE-A] Saved -> {out_json} & {png_path} ({elapsed:.2f}s, device={device}, dry_run={args.dry_run}) | "
        f"Holdout QF-L1: {mean_l1_norep:.4f} -> {mean_l1_rep:.4f} | ViolRate={mean_viol_rep:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
