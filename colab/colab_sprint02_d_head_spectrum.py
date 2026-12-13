"""Project SPECTRA — Sprint 02 Colab GPU Script 2 (`HEAD-SPECTRUM`): 2^8 = 256 Boolean Head-Mask Cube & Fast Walsh-Fourier Interaction Spectrum.

Self-contained Google Colab (GPU/CPU) script:
  - Mount Google Drive in Colab:
      from google.colab import drive
      drive.mount('/content/drive')
  - Run directly:
      !python "/content/drive/MyDrive/project-spectra/colab/colab_sprint02_d_head_spectrum.py"

Scientific Design (Sprint 02 Geometry Playground — 50% Attack x 50% Defense):
  1) Exact 2^8 = 256 Boolean Head-Mask Cube Evaluation:
     For the 8-head (2-layer, 4-head/layer, d_model=64) modular-addition Transformer on `(a + b) mod 53`
     (unshuffled Grokking `Seeds 5300, 5301, 5302` + shuffled-label control `Seed 5399`, `AdamW lr=1.5e-3, wd=1.0`),
     evaluates ALL `256` binary head-retention masks `z in {0, 1}^8` at 12 target checkpoints spanning
     `before_grokking`, `during_grokking`, `after_grokking`, and `Slingshot` instability windows:
       `DEFAULT_EVAL_STEPS = [0, 500, 1000, 1500, 2000, 2500, 4000, 5500, 7000, 7500, 8500, 10000]`
     (Plus automatic dynamic trigger if an intermediate 250-step check catches an extra Slingshot accuracy drop >= 0.15!).
     If saved `.pt` checkpoints exist in `--checkpoint-dir`, loads them directly; otherwise trains from scratch on GPU
     with identical seeds and evaluates the 256-mask cube on-the-fly in vectorized mask batches (`probe_inputs = 128`).
  2) Scale-Free Fast Walsh-Fourier Interaction Spectrum on Class-Centered Logits:
     Let `f(z) in R^{B_probe x 53}` be the class-centered logit tensor (`logits - mean_class(logits)`) under mask `z in {0,1}^8`.
     Applying the exact 8D Fast Walsh-Hadamard Transform (FWHT, normalized by 1/256):
       `f_hat(S) = (1 / 256) sum_{z in {0,1}^8} (-1)^{<S, z>} f(z)`  for `S subseteq {0..7}`.
     By Parseval's identity, total non-constant functional variance across the 256-mask Boolean cube decomposes
     orthogonally by interaction degree `k = |S| in {1, ..., 8}` (removing `k = 0` mean offset):
       `E_k = sum_{|S| == k} ||f_hat(S)||_F^2`,   `P_k = E_k / sum_{m=1}^8 E_m`,
     giving exact scale-invariant degree fractions `P_1` (additive main effect), `P_2` (pairwise), `P_3` (3-way),
     `P_{4..8}` (higher-order cooperative), and **`P_{>=2} = sum_{k=2}^8 P_k = 1 - P_1`**!
  3) Automatic Scoring of Pre-Registered Predictions `R1R-P04`, `R1R-P05`, `R1R-P06` & Stacked Spectrum Figure:
     Saves `colab_sprint02_d_results.json` and `functional_interaction_spectrum.png` to
     `<project_root>/results/sprint02_colab/probe_d/`.

Strictly obeys `AST assert == 0`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import struct
import time
from typing import Any
import zlib

import numpy as np
import torch
import torch.nn as nn

torch.set_default_dtype(torch.float32)

DEFAULT_EVAL_STEPS = [0, 500, 1000, 1500, 2000, 2500, 4000, 5500, 7000, 7500, 8500, 10000]


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def resolve_project_root(override_dir: str | None = None) -> Path:
    """Auto-detect Project SPECTRA root across Google Colab Drive mount or local workspace."""
    if override_dir:
        return Path(override_dir).resolve()
    for cand in (
        Path("/content/drive/MyDrive/project-spectra"),
        Path("/content/drive/My Drive/project-spectra"),
    ):
        if cand.exists():
            return cand
    return Path(__file__).resolve().parents[1]


def write_minimal_rgb_png(path: Path, rgb_array: np.ndarray) -> None:
    """Pure-Python valid PNG writer (fallback when matplotlib is absent)."""
    h, w, _ = rgb_array.shape
    raw_rows = b"".join(b"\x00" + rgb_array[y].astype(np.uint8).tobytes() for y in range(h))

    def png_chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png_bytes = b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", ihdr) + png_chunk(b"IDAT", zlib.compress(raw_rows, 6)) + png_chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_bytes)


def build_mod_addition_dataset(prime_p: int = 53, train_frac: float = 0.40, seed: int = 5300, shuffle_labels: bool = False) -> dict[str, torch.Tensor]:
    """Identical deterministic dataset builder to Sprint 01-R Probe D so Seeds 5300..5302 & 5399 reproduce identically."""
    rng = np.random.default_rng(seed)
    eq_tok = prime_p
    xs: list[list[int]] = []
    ys: list[int] = []
    for a in range(prime_p):
        for b in range(prime_p):
            xs.append([a, b, eq_tok])
            ys.append((a + b) % prime_p)

    x_arr = np.array(xs, dtype=np.int64)
    y_arr = np.array(ys, dtype=np.int64)
    if shuffle_labels:
        y_arr = rng.permutation(y_arr)

    perm = rng.permutation(len(x_arr))
    n_tr = int(round(train_frac * len(x_arr)))
    tr_idx = perm[:n_tr]
    te_idx = perm[n_tr:]

    return {
        "x_train": torch.tensor(x_arr[tr_idx], dtype=torch.long),
        "y_train": torch.tensor(y_arr[tr_idx], dtype=torch.long),
        "x_test": torch.tensor(x_arr[te_idx], dtype=torch.long),
        "y_test": torch.tensor(y_arr[te_idx], dtype=torch.long),
    }


class BatchedMaskHeadAttentionLayer(nn.Module):
    """Exact architectural & parameter match to ExplicitHeadAttentionLayer, with vectorized mask-batch forward support."""

    def __init__(self, d_model: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.ln1 = nn.LayerNorm(d_model)
        self.w_q = nn.Parameter(torch.randn(n_heads, d_model, self.d_head) / math.sqrt(d_model))
        self.w_k = nn.Parameter(torch.randn(n_heads, d_model, self.d_head) / math.sqrt(d_model))
        self.w_v = nn.Parameter(torch.randn(n_heads, d_model, self.d_head) / math.sqrt(d_model))
        self.w_o = nn.Parameter(torch.randn(n_heads, self.d_head, d_model) / math.sqrt(d_model))

        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor, mask_gates: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B, L, D) or (M, B, L, D); mask_gates: None or (M, H)."""
        if x.dim() == 3:
            h_norm = self.ln1(x)
            q = torch.einsum("bld,hdk->bhlk", h_norm, self.w_q)
            k = torch.einsum("bld,hdk->bhlk", h_norm, self.w_k)
            v = torch.einsum("bld,hdk->bhlk", h_norm, self.w_v)
            scores = torch.einsum("bhlk,bhmk->bhlm", q, k) / math.sqrt(float(self.d_head))
            attn = torch.softmax(scores, dim=-1)
            head_v = torch.einsum("bhlm,bhmk->bhlk", attn, v)
            if mask_gates is not None:
                head_v = head_v * mask_gates.reshape(1, self.n_heads, 1, 1)
            attn_out = torch.einsum("bhlk,hkd->bld", head_v, self.w_o)
            x_mid = x + attn_out
            return x_mid + self.ffn(self.ln2(x_mid))

        # Vectorized 4D tensor (M, B, L, D) for fast simultaneous evaluation of M head masks on GPU!
        h_norm = self.ln1(x)
        q = torch.einsum("mbld,hdk->mbhlk", h_norm, self.w_q)
        k = torch.einsum("mbld,hdk->mbhlk", h_norm, self.w_k)
        v = torch.einsum("mbld,hdk->mbhlk", h_norm, self.w_v)
        scores = torch.einsum("mbhlk,mbhsk->mbhls", q, k) / math.sqrt(float(self.d_head))
        attn = torch.softmax(scores, dim=-1)
        head_v = torch.einsum("mbhls,mbhsk->mbhlk", attn, v)
        if mask_gates is not None:
            head_v = head_v * mask_gates.unsqueeze(1).unsqueeze(3).unsqueeze(4)
        attn_out = torch.einsum("mbhlk,hkd->mbld", head_v, self.w_o)
        x_mid = x + attn_out
        return x_mid + self.ffn(self.ln2(x_mid))


class HeadSpectrumTransformer(nn.Module):
    """2-Layer, 4-Head/Layer (8 heads total) Transformer with batched 256-mask Boolean cube evaluation."""

    def __init__(self, prime_p: int = 53, d_model: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        self.prime_p = prime_p
        self.d_model = d_model
        self.n_heads = n_heads
        self.tok_emb = nn.Embedding(prime_p + 1, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 3, d_model) * 0.02)
        self.layer0 = BatchedMaskHeadAttentionLayer(d_model, n_heads)
        self.layer1 = BatchedMaskHeadAttentionLayer(d_model, n_heads)
        self.ln_f = nn.LayerNorm(d_model)
        self.unembed = nn.Linear(d_model, prime_p, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx) + self.pos_emb[:, : idx.shape[1], :]
        x = self.layer0(x)
        x = self.layer1(x)
        return self.unembed(self.ln_f(x[:, -1, :]))

    def forward_mask_batch(self, idx: torch.Tensor, masks_m_by_8: torch.Tensor) -> torch.Tensor:
        """Evaluate M masks simultaneously on probe batch idx (B_probe, 3) -> returns (M, B_probe, prime_p)."""
        m_cnt = masks_m_by_8.shape[0]
        x0 = self.tok_emb(idx) + self.pos_emb[:, : idx.shape[1], :]  # (B, L, D)
        # Note: Layer 0 only depends on bits 0..3! Even simpler & super fast at M=64..256, B=128, L=3, D=64:
        x = x0.unsqueeze(0).expand(m_cnt, -1, -1, -1).contiguous()
        x = self.layer0(x, mask_gates=masks_m_by_8[:, :4])
        x = self.layer1(x, mask_gates=masks_m_by_8[:, 4:])
        return self.unembed(self.ln_f(x[:, :, -1, :]))


def build_boolean_hypercube_masks(n_bits: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Return binary mask table `masks` of shape (2^n, n) in {0.0, 1.0} ordered by integer index 0..(2^n - 1),
    and Hamming weights `degrees` of shape (2^n,) giving subset cardinalities |S| in 0..n.
    """
    n_tot = 1 << n_bits
    masks = np.zeros((n_tot, n_bits), dtype=np.float32)
    degrees = np.zeros(n_tot, dtype=np.int64)
    for idx in range(n_tot):
        deg = 0
        for b in range(n_bits):
            bit_val = (idx >> b) & 1
            masks[idx, b] = float(bit_val)
            deg += bit_val
        degrees[idx] = deg
    return masks, degrees


def compute_walsh_fourier_interaction_spectrum(
    centered_cube_256_by_dim: np.ndarray,
    subset_degrees: np.ndarray,
) -> dict[str, Any]:
    """Compute exact 8D Fast Walsh-Hadamard Transform (FWHT) and degree-wise energy fractions P_1..P_8, P_{>=2}.

    Input `centered_cube_256_by_dim`: shape (2^n, F) where F = B_probe * C and row z corresponds to binary mask z in {0,1}^n,
    with class-mean already subtracted per sample/class (`sum_c f_c(z) == 0`).
    """
    n_tot, n_feat = centered_cube_256_by_dim.shape
    n_bits = int(round(math.log2(n_tot)))
    coefs = centered_cube_256_by_dim.astype(np.float64).copy()

    # In-place Fast Walsh-Hadamard Transform across axis 0 (2^n)
    h_step = 1
    while h_step < n_tot:
        for i in range(0, n_tot, h_step * 2):
            u = coefs[i : i + h_step, :].copy()
            v = coefs[i + h_step : i + 2 * h_step, :].copy()
            coefs[i : i + h_step, :] = u + v
            coefs[i + h_step : i + 2 * h_step, :] = u - v
        h_step *= 2

    coefs /= float(n_tot)

    # Energy per subset S: ||f_hat(S)||_2^2
    subset_energies = np.sum(coefs * coefs, axis=1)  # (2^n,)
    e_by_k = {k: float(np.sum(subset_energies[subset_degrees == k])) for k in range(0, n_bits + 1)}
    total_nonconst_energy = sum(e_by_k[k] for k in range(1, n_bits + 1))
    denom = max(total_nonconst_energy, 1e-15)

    p_by_k = {k: e_by_k[k] / denom for k in range(1, n_bits + 1)}
    p1 = p_by_k.get(1, 0.0)
    p2 = p_by_k.get(2, 0.0)
    p3 = p_by_k.get(3, 0.0)
    p4_plus = sum(p_by_k.get(k, 0.0) for k in range(4, n_bits + 1))
    p_ge2 = sum(p_by_k.get(k, 0.0) for k in range(2, n_bits + 1))

    # Parseval sanity check: variance across cube == sum_{k>=1} E_k to machine precision
    cube_mean = np.mean(centered_cube_256_by_dim.astype(np.float64), axis=0, keepdims=True)
    cube_var = float(np.mean(np.sum((centered_cube_256_by_dim.astype(np.float64) - cube_mean) ** 2, axis=1)))
    parseval_rel_err = abs(cube_var - total_nonconst_energy) / max(cube_var, 1e-15)

    # Top-3 dominant pairwise (|S|==2) and 3-way (|S|==3) head coalitions
    top_pair_coalitions: list[dict[str, Any]] = []
    for idx in range(n_tot):
        if subset_degrees[idx] == 2:
            heads = [b for b in range(n_bits) if (idx >> b) & 1]
            top_pair_coalitions.append({"heads": heads, "frac_of_nonconst": round(float(subset_energies[idx]) / denom, 5)})
    top_pair_coalitions.sort(key=lambda x: -float(x["frac_of_nonconst"]))

    return {
        "P_1": round(p1, 5),
        "P_2": round(p2, 5),
        "P_3": round(p3, 5),
        "P_4_to_8": round(p4_plus, 5),
        "P_ge_2": round(p_ge2, 5),
        "P_all_degrees": {f"P_{k}": round(p_by_k.get(k, 0.0), 6) for k in range(1, n_bits + 1)},
        "total_nonconst_variance": round(total_nonconst_energy, 6),
        "parseval_rel_error": float(f"{parseval_rel_err:.3e}"),
        "top_3_pair_coalitions": top_pair_coalitions[:3],
    }


def evaluate_256_cube_checkpoint(
    model: HeadSpectrumTransformer,
    x_probe: torch.Tensor,
    masks_t: torch.Tensor,
    subset_degrees: np.ndarray,
    mask_batch_size: int = 64,
) -> dict[str, Any]:
    """Run all 2^8 = 256 (or dry-run subset) head masks in vectorized GPU batches and compute Walsh-Fourier spectrum."""
    model.eval()
    n_masks = masks_t.shape[0]
    chunks: list[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, n_masks, mask_batch_size):
            m_sub = masks_t[start : start + mask_batch_size]
            logits_mbc = model.forward_mask_batch(x_probe, m_sub)  # (M_sub, B_probe, 53)
            # Class-center logits along class axis (-1) so uniform logit shift gauge vanishes identically!
            centered_mbc = logits_mbc - torch.mean(logits_mbc, dim=-1, keepdim=True)
            chunks.append(centered_mbc.reshape(m_sub.shape[0], -1).cpu().numpy())

    cube_mat = np.concatenate(chunks, axis=0)  # (2^n, B_probe * 53)
    return compute_walsh_fourier_interaction_spectrum(cube_mat, subset_degrees)


def run_seed_head_spectrum(
    seed: int,
    shuffle_labels: bool,
    max_steps: int,
    eval_steps: list[int],
    probe_inputs: int,
    n_bits_cube: int,
    ckpt_dir: Path | None,
    device: torch.device,
) -> dict[str, Any]:
    """Train (or load saved .pt checkpoints if available) 1 seed and evaluate 2^n head-mask Walsh spectrum."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    prime_p = 53
    data = build_mod_addition_dataset(prime_p=prime_p, train_frac=0.40, seed=seed, shuffle_labels=shuffle_labels)
    x_tr, y_tr = data["x_train"].to(device), data["y_train"].to(device)
    x_te, y_te = data["x_test"].to(device), data["y_test"].to(device)
    x_probe = x_te[:probe_inputs]

    masks_np, degrees_np = build_boolean_hypercube_masks(n_bits=n_bits_cube)
    if n_bits_cube < 8:
        # Pad remaining columns with 1.0 in dry-run mode
        pad = np.ones((masks_np.shape[0], 8 - n_bits_cube), dtype=np.float32)
        masks_full_np = np.concatenate([masks_np, pad], axis=1)
    else:
        masks_full_np = masks_np
    masks_t = torch.tensor(masks_full_np, dtype=torch.float32, device=device)

    model = HeadSpectrumTransformer(prime_p=prime_p, d_model=64, n_heads=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1.0)
    ce_fn = nn.CrossEntropyLoss()

    eval_set = set(eval_steps)
    checkpoints_out: list[dict[str, Any]] = []
    prev_monitored_tr = 0.0
    prev_monitored_te = 0.0
    slingshot_events: list[dict[str, Any]] = []

    for step in range(0, max_steps + 1):
        # Optional saved checkpoint loader if user pre-saved step .pt weights
        loaded_from_pt = False
        if ckpt_dir is not None and step in eval_set:
            cand_pt = ckpt_dir / f"seed_{seed}_step_{step}.pt"
            if cand_pt.exists():
                state = torch.load(cand_pt, map_location=device)
                model.load_state_dict(state)
                loaded_from_pt = True

        if step > 0 and not loaded_from_pt:
            model.train()
            opt.zero_grad()
            logits_tr = model(x_tr)
            loss = ce_fn(logits_tr, y_tr)
            loss.backward()
            opt.step()

        # Monitor every 250 steps for unexpected Slingshot collapse (>=0.15 drop in train or test acc) so we don't miss it!
        is_monitor_step = (step % 250 == 0) or (step in eval_set) or (step == max_steps)
        if not is_monitor_step:
            continue

        model.eval()
        with torch.no_grad():
            l_tr = model(x_tr)
            l_te = model(x_te)
            tr_acc = float((torch.argmax(l_tr, dim=-1) == y_tr).to(torch.float32).mean().item())
            te_acc = float((torch.argmax(l_te, dim=-1) == y_te).to(torch.float32).mean().item())
            tr_loss = float(ce_fn(l_tr, y_tr).item())
            te_loss = float(ce_fn(l_te, y_te).item())

        slingshot_dip_now = (step >= 500) and (
            (prev_monitored_tr - tr_acc >= 0.15) or (prev_monitored_te - te_acc >= 0.15)
        )
        should_eval_cube = (step in eval_set) or (step == max_steps) or (slingshot_dip_now and len(checkpoints_out) < 15)

        prev_monitored_tr = tr_acc
        prev_monitored_te = te_acc

        if should_eval_cube:
            spec = evaluate_256_cube_checkpoint(model, x_probe, masks_t, degrees_np, mask_batch_size=64)
            phase_tag = "init"
            if step > 0:
                if slingshot_dip_now:
                    phase_tag = "slingshot_dip"
                elif te_acc >= 0.95:
                    phase_tag = "after_grokking"
                elif te_acc >= 0.55:
                    phase_tag = "during_grokking"
                elif tr_acc >= 0.90:
                    phase_tag = "before_grokking"
                else:
                    phase_tag = "early_learning"

            ck_rec = {
                "step": step,
                "phase_tag": phase_tag,
                "loaded_from_pt": loaded_from_pt,
                "train_acc": round(tr_acc, 4),
                "test_acc": round(te_acc, 4),
                "train_loss": round(tr_loss, 5),
                "test_loss": round(te_loss, 5),
                **spec,
            }
            checkpoints_out.append(ck_rec)

    # Detect Slingshot events across evaluated checkpoints (accuracy drop >= 0.15 followed by recovery)
    for idx in range(1, len(checkpoints_out) - 1):
        c_prev = checkpoints_out[idx - 1]
        c_cur = checkpoints_out[idx]
        # Find best recovery within next 2 evaluated checkpoints
        c_post = max(checkpoints_out[idx + 1 : min(len(checkpoints_out), idx + 3)], key=lambda c: c["train_acc"] + c["test_acc"])
        tr_drop = float(c_prev["train_acc"]) - float(c_cur["train_acc"])
        te_drop = float(c_prev["test_acc"]) - float(c_cur["test_acc"])
        recovered = (float(c_post["train_acc"]) - float(c_cur["train_acc"]) >= 0.10) or (
            float(c_post["test_acc"]) - float(c_cur["test_acc"]) >= 0.10
        )
        if (tr_drop >= 0.15 or te_drop >= 0.15) and recovered:
            d_pre = float(c_cur["P_ge_2"]) - float(c_prev["P_ge_2"])
            d_post = float(c_post["P_ge_2"]) - float(c_cur["P_ge_2"])
            slingshot_events.append(
                {
                    "pre_step": c_prev["step"],
                    "dip_step": c_cur["step"],
                    "recovery_step": c_post["step"],
                    "train_acc_drop": round(tr_drop, 4),
                    "test_acc_drop": round(te_drop, 4),
                    "P_ge_2_pre_dip_rec": [c_prev["P_ge_2"], c_cur["P_ge_2"], c_post["P_ge_2"]],
                    "max_abs_delta_P_ge_2": round(max(abs(d_pre), abs(d_post)), 5),
                }
            )

    return {
        "seed": seed,
        "shuffle_labels": shuffle_labels,
        "n_masks_evaluated_per_ckpt": int(masks_t.shape[0]),
        "probe_inputs": int(x_probe.shape[0]),
        "final_train_acc": checkpoints_out[-1]["train_acc"],
        "final_test_acc": checkpoints_out[-1]["test_acc"],
        "slingshot_events": slingshot_events,
        "checkpoints": checkpoints_out,
    }


def score_head_spectrum_predictions(unshuffled_runs: list[dict[str, Any]], shuffled_run: dict[str, Any]) -> dict[str, Any]:
    """Score pre-registered predictions R1R-P04, R1R-P05, and R1R-P06 quantitatively."""
    sh_cks = shuffled_run["checkpoints"]

    def window_mean_p_ge2(cks: list[dict[str, Any]], lo_step: int, hi_step: int, require_grok: bool = False) -> float:
        sub = [
            float(c["P_ge_2"])
            for c in cks
            if lo_step <= int(c["step"]) <= hi_step and ((not require_grok) or float(c["test_acc"]) >= 0.95)
        ]
        if not sub:
            sub = [float(c["P_ge_2"]) for c in cks if lo_step <= int(c["step"]) <= hi_step]
        return float(np.mean(sub)) if sub else float(cks[-1]["P_ge_2"])

    # Matched step windows for fair comparison with Shuffled Seed 5399:
    #   Pre-grokking memorization window: steps in [500, 1500] (where tr >= 0.90 & te < 0.55 on unshuffled)
    #   Post-grokking consolidation window: steps in [4000, 10000]
    sh_pre = window_mean_p_ge2(sh_cks, 500, 1500, require_grok=False)
    sh_post = window_mean_p_ge2(sh_cks, 4000, 10000, require_grok=False)
    sh_abs_delta = abs(sh_post - sh_pre)

    per_seed_shifts: list[dict[str, Any]] = []
    pos_ge_010 = 0
    neg_le_m010 = 0
    beats_shuffled_2x = 0
    all_slingshots: list[dict[str, Any]] = []

    for run in unshuffled_runs:
        cks = run["checkpoints"]
        pre_cands = [
            float(c["P_ge_2"])
            for c in cks
            if 500 <= int(c["step"]) <= 1500 and float(c["train_acc"]) >= 0.90 and float(c["test_acc"]) < 0.55
        ]
        p_pre = float(np.mean(pre_cands)) if pre_cands else window_mean_p_ge2(cks, 500, 1500, require_grok=False)
        p_post = window_mean_p_ge2(cks, 4000, 10000, require_grok=True)
        delta_p = p_post - p_pre
        if delta_p >= 0.10:
            pos_ge_010 += 1
        elif delta_p <= -0.10:
            neg_le_m010 += 1

        ratio_vs_shuf = abs(delta_p) / max(sh_abs_delta, 1e-6)
        if abs(delta_p) >= 2.0 * sh_abs_delta and abs(delta_p) > 1e-4:
            beats_shuffled_2x += 1

        for ev in run["slingshot_events"]:
            all_slingshots.append({"seed": run["seed"], **ev})

        per_seed_shifts.append(
            {
                "seed": run["seed"],
                "P_ge_2_before_grokking": round(p_pre, 5),
                "P_ge_2_after_grokking": round(p_post, 5),
                "Delta_P_ge_2": round(delta_p, 5),
                "ratio_over_shuffled_abs_delta": round(ratio_vs_shuf, 3),
            }
        )

    p04_passed = (pos_ge_010 >= 2) or (neg_le_m010 >= 2)
    p05_passed = beats_shuffled_2x >= 2

    if not all_slingshots:
        p06_status = "NOT_TESTED"
        p06_max_shift = 0.0
    else:
        p06_max_shift = max(float(ev["max_abs_delta_P_ge_2"]) for ev in all_slingshots)
        p06_status = "CONFIRMED" if p06_max_shift >= 0.10 else "FALSIFIED"

    return {
        "shuffled_control_window_P_ge_2": {
            "pre_500_1500": round(sh_pre, 5),
            "post_4000_10000": round(sh_post, 5),
            "abs_Delta_P_ge_2": round(sh_abs_delta, 5),
        },
        "unshuffled_per_seed_shifts": per_seed_shifts,
        "R1R-P04": {
            "outcome": "CONFIRMED" if p04_passed else "FALSIFIED",
            "same_direction_ge_0p10_seed_count": max(pos_ge_010, neg_le_m010),
        },
        "R1R-P05": {
            "outcome": "CONFIRMED" if p05_passed else "FALSIFIED",
            "seeds_exceeding_2x_shuffled_count": beats_shuffled_2x,
        },
        "R1R-P06": {
            "outcome": p06_status,
            "observed_slingshot_events_count": len(all_slingshots),
            "max_slingshot_abs_Delta_P_ge_2": round(p06_max_shift, 5),
            "events": all_slingshots,
        },
    }


def save_head_spectrum_figure(out_png: Path, unshuffled_runs: list[dict[str, Any]], shuffled_run: dict[str, Any]) -> str:
    """Render stacked interaction spectrum (P_1 / P_2 / P_3 / P_{4..8}) + Grokking/Slingshot vertical markers + Shuffled panel."""
    panels = unshuffled_runs + [shuffled_run]
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n_p = len(panels)
        fig, axes = plt.subplots(1, n_p, figsize=(4.4 * n_p, 4.6), dpi=145, sharey=True)
        if n_p == 1:
            axes = [axes]

        for ax, run in zip(axes, panels):
            cks = run["checkpoints"]
            steps = [int(c["step"]) for c in cks]
            p1 = np.array([float(c["P_1"]) for c in cks])
            p2 = np.array([float(c["P_2"]) for c in cks])
            p3 = np.array([float(c["P_3"]) for c in cks])
            p4 = np.array([float(c["P_4_to_8"]) for c in cks])
            te = np.array([float(c["test_acc"]) for c in cks])

            ax.stackplot(
                steps,
                p1,
                p2,
                p3,
                p4,
                labels=["P_1 (Additive)", "P_2 (Pairwise)", "P_3 (3-Way)", "P_{4..8} (Higher)"],
                colors=["#4c78a8", "#f58518", "#e45756", "#72b7b2"],
                alpha=0.86,
            )
            ax.plot(steps, te, "k--", lw=1.8, label="Test Acc")

            # Mark first Grokking step (test_acc >= 0.95)
            grok_st = [int(c["step"]) for c in cks if float(c["test_acc"]) >= 0.95]
            if grok_st:
                ax.axvline(grok_st[0], color="#111111", ls=":", lw=1.6, label=f"Grok ({grok_st[0]})")
            for ev in run["slingshot_events"]:
                ax.axvline(int(ev["dip_step"]), color="#b00020", ls="-.", lw=1.5, label=f"Slingshot ({ev['dip_step']})")

            title_tag = f"Shuffled Ctrl ({run['seed']})" if run["shuffle_labels"] else f"Seed {run['seed']} (Unshuffled)"
            ax.set_title(title_tag, fontsize=10)
            ax.set_xlabel("Training Step")
            ax.set_ylim(0.0, 1.03)
            ax.grid(True, alpha=0.2)
            if ax is axes[0]:
                ax.set_ylabel("Walsh-Fourier Energy Fraction / Test Acc")
            ax.legend(loc="lower right", fontsize=7)

        fig.suptitle("Project SPECTRA Sprint 02 HEAD-SPECTRUM: 2^8 Boolean Walsh-Fourier Interaction Energy", fontsize=12)
        fig.tight_layout()
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png)
        plt.close(fig)
        return "matplotlib"
    except Exception:
        # Pure-Python stacked bar/area fallback PNG
        n_p = len(panels)
        w_pan = 220
        h, w = 260, w_pan * n_p
        img = np.full((h, w, 3), 248, dtype=np.uint8)
        cols = [(76, 120, 168), (245, 133, 24), (228, 87, 86), (114, 183, 178)]
        for p_i, run in enumerate(panels):
            ox = p_i * w_pan
            img[:, ox : ox + 2] = (90, 90, 90)
            cks = run["checkpoints"]
            n_c = len(cks)
            bw = max(4, (w_pan - 30) // max(1, n_c))
            for c_i, ck in enumerate(cks):
                x0 = ox + 15 + c_i * bw
                x1 = min(ox + w_pan - 5, x0 + bw - 1)
                fracs = [float(ck["P_1"]), float(ck["P_2"]), float(ck["P_3"]), float(ck["P_4_to_8"])]
                cur_y = 235
                for f_val, col in zip(fracs, cols):
                    dy = int(round(f_val * 200))
                    y_top = max(25, cur_y - dy)
                    img[y_top:cur_y, x0:x1] = col
                    cur_y = y_top
        write_minimal_rgb_png(out_png, img)
        return "pure_python_png_fallback"


def main() -> int:
    parser = argparse.ArgumentParser(description="Project SPECTRA Sprint 02 Colab GPU Probe D: HEAD-SPECTRUM (2^8 Walsh-Fourier).")
    parser.add_argument("--output-root", type=str, default="", help="Optional override for project root.")
    parser.add_argument("--checkpoint-dir", type=str, default="", help="Optional directory with saved seed_*_step_*.pt checkpoints.")
    parser.add_argument("--max-steps", type=int, default=10000, help="Max training steps per seed (default 10000).")
    parser.add_argument("--probe-inputs", type=int, default=128, help="Probe batch size for 256-mask Walsh transform (default 128).")
    parser.add_argument("--dry-run", action="store_true", help="Fast local CPU smoke check (4 steps, 2^4=16 mask cube check + 2^8 FWHT test).")
    args = parser.parse_args()

    t0 = time.perf_counter()
    proj_root = resolve_project_root(args.output_root if args.output_root else None)
    out_subdir = "probe_d_dryrun" if args.dry_run else "probe_d"
    out_dir = proj_root / "results" / "sprint02_colab" / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(args.checkpoint_dir).resolve() if args.checkpoint_dir else None

    if args.dry_run:
        seeds_unshuf = [5300, 5301]
        max_st = 4
        eval_steps = [0, 2, 4]
        p_inputs = 16
        # Run full 8-bit 2^8 = 256 cube even in dry-run on 16 inputs to verify exact 256-mask FWHT & Parseval identity!
        n_bits = 8
    else:
        seeds_unshuf = [5300, 5301, 5302]
        max_st = args.max_steps
        eval_steps = [s for s in DEFAULT_EVAL_STEPS if s <= max_st]
        p_inputs = args.probe_inputs
        n_bits = 8

    unshuffled_runs: list[dict[str, Any]] = []
    for sd in seeds_unshuf:
        unshuffled_runs.append(
            run_seed_head_spectrum(
                seed=sd,
                shuffle_labels=False,
                max_steps=max_st,
                eval_steps=eval_steps,
                probe_inputs=p_inputs,
                n_bits_cube=n_bits,
                ckpt_dir=ckpt_dir,
                device=device,
            )
        )

    shuffled_run = run_seed_head_spectrum(
        seed=5399,
        shuffle_labels=True,
        max_steps=max_st,
        eval_steps=eval_steps,
        probe_inputs=p_inputs,
        n_bits_cube=n_bits,
        ckpt_dir=ckpt_dir,
        device=device,
    )

    scored = score_head_spectrum_predictions(unshuffled_runs, shuffled_run)
    png_path = out_dir / "functional_interaction_spectrum.png"
    renderer = save_head_spectrum_figure(png_path, unshuffled_runs, shuffled_run)

    max_parseval_err = max(
        float(c["parseval_rel_error"])
        for run in (unshuffled_runs + [shuffled_run])
        for c in run["checkpoints"]
    )

    elapsed = round(time.perf_counter() - t0, 3)
    payload = {
        "project": "Project SPECTRA",
        "round": "Round 1-R",
        "sprint": "Sprint 02",
        "probe": "Probe D Colab GPU (HEAD-SPECTRUM: 2^8 Walsh-Fourier Interaction Spectrum)",
        "dry_run": bool(args.dry_run),
        "timestamp_utc": utc_now_iso(),
        "device": str(device),
        "masks_per_checkpoint": 1 << n_bits,
        "probe_inputs": p_inputs,
        "evaluated_target_steps": eval_steps,
        "max_parseval_identity_rel_error": float(f"{max_parseval_err:.3e}"),
        "prediction_scores": scored,
        "unshuffled_runs": unshuffled_runs,
        "shuffled_control_run": shuffled_run,
        "figure_path": str(png_path),
        "figure_renderer": renderer,
        "runtime_sec": elapsed,
    }

    out_json = out_dir / "colab_sprint02_d_results.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(
        f"[COLAB-S02-HEAD-SPECTRUM] Saved -> {out_json} & {png_path} ({elapsed:.2f}s, device={device}, dry_run={args.dry_run}) | "
        f"ParsevalErr={max_parseval_err:.2e} | P04={scored['R1R-P04']['outcome']} | "
        f"P05={scored['R1R-P05']['outcome']} | P06={scored['R1R-P06']['outcome']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
