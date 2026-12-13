"""Project SPECTRA — Sprint 06 Colab GPU Script 2 (`COMMUTATOR-SPECTRUM`): S4 Exchange-Symmetry Spectroscopy.

    from google.colab import drive
    drive.mount('/content/drive')
    !python "/content/drive/MyDrive/project-spectra/colab/colab_sprint06_d_commutator_spectrum.py"

Same architecture as Sprint 05 (2L-4H, d=64, AdamW lr=1.5e-3, wd=1.0, all 256 head masks).
  - Group: S4 (order 24), train_frac=0.75, new seeds [5303, 5304], max_steps=20000.
  - Accuracy every 500 steps; 256-mask Walsh cube + fiber geometry every 1000 steps + generalization points.
  - Two-stage generalization: `reached` (2 consecutive te >= 0.95) and `persistent` (5 consecutive te >= 0.95).
    After `reached`, observes at least 2000 more steps (with a 600s total safety timeout).
  - Input-exchange symmetric/antisymmetric decomposition on the exchange-closed test subset
    (pairs (a,b) in test where (b,a) is also in test):
      z_sym(a,b;m)  = (z(a,b;m) + z(b,a;m)) / 2
      z_anti(a,b;m) = (z(a,b;m) - z(b,a;m)) / 2
    Computes P_>=2, E_1, E_>=2, H2 for full, sym, and anti, plus orthogonal check E_k(z) = E_k(z_sym) + E_k(z_anti)
    and auxiliary commuting (ab == ba) vs non-commuting (ab != ba) diagnostics.
Outputs -> <root>/results/sprint06_colab/probe_d/: colab_sprint06_d_results.json (R5-P04..P06),
symmetry_resolved_functional_spectrum.png.

Strictly obeys `AST assert == 0`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from itertools import combinations, permutations
import json
import math
from pathlib import Path
import struct
import time
import traceback
from typing import Any
import zlib

import numpy as np
import torch
import torch.nn as nn

torch.set_default_dtype(torch.float32)

N_EL = 24
SEEDS = [5303, 5304]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def resolve_project_root(override_dir: str | None = None) -> Path:
    if override_dir:
        return Path(override_dir).resolve()
    for cand in (Path("/content/drive/MyDrive/project-spectra"), Path("/content/drive/My Drive/project-spectra")):
        if cand.exists():
            return cand
    return Path(__file__).resolve().parents[1]


def write_minimal_rgb_png(path: Path, rgb: np.ndarray) -> None:
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].astype(np.uint8).tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def s4_table() -> np.ndarray:
    elems = sorted(permutations(range(4)))
    idx = {p: i for i, p in enumerate(elems)}
    return np.array([[idx[tuple(p[q[i]] for i in range(4))] for q in elems] for p in elems], dtype=np.int64)


def build_dataset(seed: int, train_frac: float = 0.75) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    tab = s4_table()
    x = np.array([[a, b, N_EL] for a in range(N_EL) for b in range(N_EL)], dtype=np.int64)
    y = np.array([tab[a, b] for a in range(N_EL) for b in range(N_EL)], dtype=np.int64)
    perm = rng.permutation(len(x))
    n_tr = int(round(train_frac * len(x)))
    x_te = x[perm[n_tr:]]
    y_te = y[perm[n_tr:]]

    # Exchange-closed subset: (a,b) in test such that (b,a) is also in test
    te_map = {(int(r[0]), int(r[1])): i for i, r in enumerate(x_te)}
    ex_idx = []
    ex_swap = []
    comm_mask = []
    for i, r in enumerate(x_te):
        a, b = int(r[0]), int(r[1])
        if (b, a) in te_map:
            ex_idx.append(i)
            ex_swap.append(te_map[(b, a)])
            comm_mask.append(bool(tab[a, b] == tab[b, a]))
    # Map each ex_idx position to its swapped position within ex_idx
    pos_in_ex = {orig_i: k for k, orig_i in enumerate(ex_idx)}
    swap_in_ex = [pos_in_ex[sw] for sw in ex_swap]

    return {
        "x_train": torch.tensor(x[perm[:n_tr]]),
        "y_train": torch.tensor(y[perm[:n_tr]]),
        "x_test": torch.tensor(x_te),
        "y_test": torch.tensor(y_te),
        "ex_idx": np.array(ex_idx, dtype=np.int64),
        "swap_in_ex": np.array(swap_in_ex, dtype=np.int64),
        "comm_mask_ex": np.array(comm_mask, dtype=bool),
    }


class MaskHeadLayer(nn.Module):
    def __init__(self, d_model: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        self.d_head = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.w_q = nn.Parameter(torch.randn(n_heads, d_model, self.d_head) / math.sqrt(d_model))
        self.w_k = nn.Parameter(torch.randn(n_heads, d_model, self.d_head) / math.sqrt(d_model))
        self.w_v = nn.Parameter(torch.randn(n_heads, d_model, self.d_head) / math.sqrt(d_model))
        self.w_o = nn.Parameter(torch.randn(n_heads, self.d_head, d_model) / math.sqrt(d_model))
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))

    def forward(self, x: torch.Tensor, gates: torch.Tensor | None = None) -> torch.Tensor:
        squeeze = x.dim() == 3
        if squeeze:
            x = x.unsqueeze(0)
        h = self.ln1(x)
        q = torch.einsum("mbld,hdk->mbhlk", h, self.w_q)
        k = torch.einsum("mbld,hdk->mbhlk", h, self.w_k)
        v = torch.einsum("mbld,hdk->mbhlk", h, self.w_v)
        att = torch.softmax(torch.einsum("mbhlk,mbhsk->mbhls", q, k) / math.sqrt(float(self.d_head)), dim=-1)
        hv = torch.einsum("mbhls,mbhsk->mbhlk", att, v)
        if gates is not None:
            hv = hv * gates[:, None, :, None, None]
        xm = x + torch.einsum("mbhlk,hkd->mbld", hv, self.w_o)
        out = xm + self.ffn(self.ln2(xm))
        return out.squeeze(0) if squeeze else out


class HeadTransformer(nn.Module):
    def __init__(self, d_model: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(N_EL + 1, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 3, d_model) * 0.02)
        self.layer0 = MaskHeadLayer(d_model, n_heads)
        self.layer1 = MaskHeadLayer(d_model, n_heads)
        self.ln_f = nn.LayerNorm(d_model)
        self.unembed = nn.Linear(d_model, N_EL, bias=False)

    def hidden_l1(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx) + self.pos_emb[:, : idx.shape[1], :]
        return self.layer1(self.layer0(x))[:, -1, :]

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx) + self.pos_emb[:, : idx.shape[1], :]
        return self.unembed(self.ln_f(self.layer1(self.layer0(x))[:, -1, :]))

    def forward_masks(self, idx: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        x0 = self.tok_emb(idx) + self.pos_emb[:, : idx.shape[1], :]
        x = x0.unsqueeze(0).expand(masks.shape[0], -1, -1, -1).contiguous()
        x = self.layer1(self.layer0(x, masks[:, :4]), masks[:, 4:])
        return self.unembed(self.ln_f(x[:, :, -1, :]))


def hypercube(n_bits: int = 8) -> tuple[np.ndarray, np.ndarray]:
    masks = np.array([[(i >> b) & 1 for b in range(n_bits)] for i in range(1 << n_bits)], dtype=np.float32)
    return masks, masks.sum(axis=1).astype(np.int64)


def walsh_spectrum(cube: np.ndarray, degrees: np.ndarray) -> dict[str, Any]:
    n_tot = cube.shape[0]
    n_bits = int(round(math.log2(n_tot)))
    c = cube.astype(np.float64).copy()
    h = 1
    while h < n_tot:
        for i in range(0, n_tot, 2 * h):
            u = c[i : i + h].copy()
            v = c[i + h : i + 2 * h].copy()
            c[i : i + h] = u + v
            c[i + h : i + 2 * h] = u - v
        h *= 2
    c /= float(n_tot)
    se = np.sum(c * c, axis=1)
    e_k = {k: float(np.sum(se[degrees == k])) for k in range(n_bits + 1)}
    e_tot = sum(e_k[k] for k in range(1, n_bits + 1))
    den = max(e_tot, 1e-30)
    e2_cross = e2_within = 0.0
    for idx in range(n_tot):
        if degrees[idx] == 2:
            hs = [b for b in range(n_bits) if (idx >> b) & 1]
            if (hs[0] < 4) != (hs[1] < 4):
                e2_cross += se[idx]
            else:
                e2_within += se[idx]
    mean = np.mean(cube.astype(np.float64), axis=0, keepdims=True)
    var = float(np.mean(np.sum((cube.astype(np.float64) - mean) ** 2, axis=1)))
    p = {k: e_k[k] / den for k in range(1, n_bits + 1)}
    p_ge2 = sum(p[k] for k in range(2, n_bits + 1))
    return {
        "P_1": round(p[1], 5),
        "P_2": round(p[2], 5),
        "P_ge_2": round(p_ge2, 5),
        "E_1": float(f"{p[1] * e_tot:.6e}"),
        "E_ge_2": float(f"{p_ge2 * e_tot:.6e}"),
        "E_k": {str(k): e_k[k] for k in range(1, n_bits + 1)},
        "H2": None if (e2_within + e2_cross) < 1e-8 else round((e2_within / 12.0) / (e2_within / 12.0 + e2_cross / 16.0), 5),
        "parseval_rel_error": float(f"{abs(var - e_tot) / max(var, 1e-15):.3e}"),
    }


def exchange_decompose_spectra(centered_ex: np.ndarray, swap_in_ex: np.ndarray, comm_mask: np.ndarray, degrees: np.ndarray) -> dict[str, Any]:
    """Compute spectra on full, sym, anti over exchange-closed subset, plus orthogonal conservation check."""
    # centered_ex shape: (256, n_ex, N_EL)
    z_swap = centered_ex[:, swap_in_ex, :]
    z_sym = 0.5 * (centered_ex + z_swap)
    z_anti = 0.5 * (centered_ex - z_swap)

    s_full = walsh_spectrum(centered_ex.reshape(256, -1), degrees)
    s_sym = walsh_spectrum(z_sym.reshape(256, -1), degrees)
    s_anti = walsh_spectrum(z_anti.reshape(256, -1), degrees)

    max_orth_err = 0.0
    e_tot_full = sum(s_full["E_k"][str(k)] for k in range(1, 9))
    for k in range(1, 9):
        ks = str(k)
        ef = s_full["E_k"][ks]
        es = s_sym["E_k"][ks] + s_anti["E_k"][ks]
        err = abs(ef - es) / max(e_tot_full, 1e-15)
        if err > max_orth_err:
            max_orth_err = err

    # Auxiliary commuting vs non-commuting split on exchange-closed subset
    aux_comm = walsh_spectrum(centered_ex[:, comm_mask, :].reshape(256, -1), degrees) if np.any(comm_mask) else None
    aux_noncomm = walsh_spectrum(centered_ex[:, ~comm_mask, :].reshape(256, -1), degrees) if np.any(~comm_mask) else None

    for d in (s_full, s_sym, s_anti):
        d.pop("E_k", None)
    if aux_comm:
        aux_comm.pop("E_k", None)
    if aux_noncomm:
        aux_noncomm.pop("E_k", None)

    return {
        "full_ex": s_full,
        "z_sym": s_sym,
        "z_anti": s_anti,
        "orthogonal_conservation_max_rel_err": float(f"{max_orth_err:.3e}"),
        "aux_commuting_pairs": aux_comm,
        "aux_noncommuting_pairs": aux_noncomm,
    }


def fiber_q_l1(feats: np.ndarray, labels: np.ndarray) -> float:
    feats = feats.astype(np.float64)
    tot = float(np.sum((feats - feats.mean(axis=0)) ** 2))
    w = 0.0
    for c in np.unique(labels):
        f = feats[labels == c]
        w += float(np.sum((f - f.mean(axis=0)) ** 2))
    return round(w / max(tot, 1e-30), 5)


def run_seed(seed: int, max_steps: int, acc_every: int, cube_every: int, post_reach_steps: int,
             device: torch.device, t_start: float, timeout_sec: float) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    data = build_dataset(seed, train_frac=0.75)
    x_tr, y_tr = data["x_train"].to(device), data["y_train"].to(device)
    x_te, y_te = data["x_test"].to(device), data["y_test"].to(device)
    ex_idx = data["ex_idx"]
    x_ex = x_te[torch.tensor(ex_idx, dtype=torch.long, device=device)]
    masks_np, deg = hypercube(8)
    masks = torch.tensor(masks_np, device=device)

    model = HeadTransformer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1.0)
    ce = nn.CrossEntropyLoss()

    acc_log: list[dict[str, Any]] = []
    cks: list[dict[str, Any]] = []
    reached_step: int | None = None
    persistent_step: int | None = None
    consec_95 = 0
    stop_at = max_steps

    for step in range(max_steps + 1):
        if step > stop_at or (time.perf_counter() - t_start) > timeout_sec:
            break
        if step > 0:
            model.train()
            opt.zero_grad()
            ce(model(x_tr), y_tr).backward()
            opt.step()
        if step % acc_every != 0 and step != stop_at:
            continue

        model.eval()
        with torch.no_grad():
            tr_acc = float((model(x_tr).argmax(-1) == y_tr).float().mean())
            te_acc = float((model(x_te).argmax(-1) == y_te).float().mean())
        acc_log.append({"step": step, "train_acc": round(tr_acc, 4), "test_acc": round(te_acc, 4)})

        if te_acc >= 0.95:
            consec_95 += 1
        else:
            consec_95 = 0

        tags = []
        if step % cube_every == 0 or step == stop_at:
            tags.append("grid")
        if reached_step is None and consec_95 >= 2:
            reached_step = step
            stop_at = min(max_steps, step + post_reach_steps)
            tags.append("reached_2consec")
        if persistent_step is None and consec_95 >= 5:
            persistent_step = step
            tags.append("persistent_5consec")

        if not tags:
            continue

        with torch.no_grad():
            chunks = []
            for s in range(0, 256, 32):
                lg = model.forward_masks(x_ex, masks[s : s + 32])
                chunks.append((lg - lg.mean(dim=-1, keepdim=True)).cpu().numpy())
            h1 = model.hidden_l1(x_te).cpu().numpy()
        centered_ex = np.concatenate(chunks, axis=0)  # (256, n_ex, 24)
        ex_spec = exchange_decompose_spectra(centered_ex, data["swap_in_ex"], data["comm_mask_ex"], deg)
        q1 = fiber_q_l1(h1, y_te.cpu().numpy())
        cks.append({
            "step": step, "tags": tags, "train_acc": round(tr_acc, 4), "test_acc": round(te_acc, 4),
            "Q_fiber_L1": q1,
            **ex_spec,
        })

    return {
        "group": "S4", "seed": seed, "n_test": int(x_te.shape[0]), "n_exchange_closed": int(len(ex_idx)),
        "reached_step": reached_step, "persistent_step": persistent_step,
        "final_train_acc": acc_log[-1]["train_acc"], "final_test_acc": acc_log[-1]["test_acc"],
        "accuracy_log": acc_log, "checkpoints": cks,
    }


def score(runs: list[dict[str, Any]]) -> dict[str, Any]:
    p04 = "CONFIRMED" if any(r["reached_step"] is not None and r["persistent_step"] is not None for r in runs) else "FALSIFIED"
    per_seed = []
    p05_hits = []
    p06_hits = []
    for r in runs:
        reg = [c for c in r["checkpoints"] if c["test_acc"] >= 0.95 and c["Q_fiber_L1"] <= 0.20]
        if reg:
            p_sym = float(np.mean([c["z_sym"]["P_ge_2"] for c in reg]))
            p_anti = float(np.mean([c["z_anti"]["P_ge_2"] for c in reg]))
            h_sym_l = [c["z_sym"]["H2"] for c in reg if c["z_sym"]["H2"] is not None]
            h_anti_l = [c["z_anti"]["H2"] for c in reg if c["z_anti"]["H2"] is not None]
            h_sym = float(np.mean(h_sym_l)) if h_sym_l else None
            h_anti = float(np.mean(h_anti_l)) if h_anti_l else None
            p05_hits.append((p_anti - p_sym) >= 0.08)
            if h_sym is not None and h_anti is not None:
                p06_hits.append((h_sym - h_anti) >= 0.15)
            per_seed.append({"seed": r["seed"], "n_region_points": len(reg),
                             "P_ge_2_sym": round(p_sym, 5), "P_ge_2_anti": round(p_anti, 5), "diff_P_ge_2": round(p_anti - p_sym, 5),
                             "H2_sym": None if h_sym is None else round(h_sym, 5),
                             "H2_anti": None if h_anti is None else round(h_anti, 5),
                             "diff_H2": None if (h_sym is None or h_anti is None) else round(h_sym - h_anti, 5)})
        else:
            per_seed.append({"seed": r["seed"], "n_region_points": 0})
    p05 = "NOT_TESTED" if not p05_hits else ("CONFIRMED" if any(p05_hits) else "FALSIFIED")
    p06 = "NOT_TESTED" if not p06_hits else ("CONFIRMED" if any(p06_hits) else "FALSIFIED")
    return {
        "per_seed_region": per_seed,
        "R5-P04": {"outcome": p04, "rule": "At least 1 S4 seed reaches both 2-consec (reached) and 5-consec (persistent) te >= 0.95"},
        "R5-P05": {"outcome": p05, "rule": "In te >= 0.95 & Q_L1 <= 0.20, >= 1 seed has mean P_ge2(z_anti) - P_ge2(z_sym) >= 0.08"},
        "R5-P06": {"outcome": p06, "rule": "In same region, >= 1 seed has mean H2(z_sym) - H2(z_anti) >= 0.15"},
    }


def save_figure(out_png: Path, runs: list[dict[str, Any]]) -> tuple[str, str | None]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, len(runs), figsize=(6.5 * len(runs), 5.0), dpi=130, squeeze=False)
        for idx, r in enumerate(runs):
            ax = axes[0, idx]
            cs = r["checkpoints"]
            st = [c["step"] for c in cs]
            ax.plot(st, [c["z_sym"]["P_ge_2"] for c in cs], "-o", ms=4, label="z_sym P_>=2")
            ax.plot(st, [c["z_anti"]["P_ge_2"] for c in cs], "-^", ms=4, label="z_anti P_>=2")
            ax2 = ax.twinx()
            ax2.plot(st, [c["test_acc"] for c in cs], "--", color="gray", alpha=0.6, label="test_acc")
            ax2.set_ylim(-0.05, 1.05)
            ax.set_xlabel("step")
            ax.set_ylabel("P_>=2")
            ax.set_title(f"S4 seed {r['seed']} (reached={r['reached_step']}, persist={r['persistent_step']})")
            ax.legend(loc="upper left", fontsize=8)
        fig.tight_layout()
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png)
        plt.close(fig)
        return "matplotlib", None
    except Exception:
        err = traceback.format_exc(limit=2)
        h, w = 360, 560
        img = np.full((h, w, 3), 250, dtype=np.uint8)
        write_minimal_rgb_png(out_png, img)
        return "pure_python_png_fallback", err


def synthetic_check() -> float:
    """Verify orthogonal conservation E_k(z) = E_k(z_sym) + E_k(z_anti) and scoring on synthetic data."""
    rng = np.random.default_rng(123)
    _, deg = hypercube(8)
    n_ex = 20
    swap = np.array([i ^ 1 for i in range(n_ex)], dtype=np.int64)
    comm = np.array([i % 3 == 0 for i in range(n_ex)], dtype=bool)
    cube = rng.normal(size=(256, n_ex, 24))
    cube -= cube.mean(axis=-1, keepdims=True)
    res = exchange_decompose_spectra(cube, swap, comm, deg)
    return float(res["orthogonal_conservation_max_rel_err"])


def main() -> int:
    ap = argparse.ArgumentParser(description="Project SPECTRA Sprint 06 Colab GPU Probe D: COMMUTATOR-SPECTRUM")
    ap.add_argument("--output-root", type=str, default="")
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    t0 = time.perf_counter()
    root = resolve_project_root(args.output_root or None)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    synth_orth_err = synthetic_check()
    if synth_orth_err > 1e-12:
        raise RuntimeError(f"Synthetic orthogonal check failed: {synth_orth_err}")

    if args.dry_run:
        max_steps, acc_every, cube_every, post = 60, 10, 20, 20
        out_dir = root / "results" / "sprint06_colab" / "probe_d_dryrun"
    else:
        max_steps, acc_every, cube_every, post = args.max_steps, 500, 1000, 2000
        out_dir = root / "results" / "sprint06_colab" / "probe_d"

    runs = []
    for sd in SEEDS:
        r = run_seed(sd, max_steps, acc_every, cube_every, post, device, t0, 600.0)
        runs.append(r)
        print(f"[COMMUTATOR] S4 seed {sd}: reached={r['reached_step']} persist={r['persistent_step']} "
              f"final tr={r['final_train_acc']:.4f} te={r['final_test_acc']:.4f} n_ex={r['n_exchange_closed']} ({time.perf_counter()-t0:.1f}s)")

    max_orth = max(c["orthogonal_conservation_max_rel_err"] for r in runs for c in r["checkpoints"])
    if max_orth > 1e-8:
        raise RuntimeError(f"Orthogonal conservation violated: {max_orth}")

    sc = score(runs)
    png = out_dir / "symmetry_resolved_functional_spectrum.png"
    renderer, fig_err = save_figure(png, runs)
    payload = {
        "project": "Project SPECTRA", "round": "Round 5", "sprint": "Sprint 06",
        "probe": "Probe D Colab GPU (COMMUTATOR-SPECTRUM: S4 exchange decomposition)", "dry_run": bool(args.dry_run),
        "timestamp_utc": utc_now_iso(), "device": str(device),
        "max_orthogonal_conservation_rel_error": max_orth,
        "synthetic_orthogonal_rel_error": synth_orth_err,
        "prediction_scores": sc,
        "runs": runs,
        "figure_path": str(png), "figure_renderer": renderer, "figure_error": fig_err,
        "runtime_sec": round(time.perf_counter() - t0, 2),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "colab_sprint06_d_results.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"[COLAB-S06-COMMUTATOR] Saved -> {out_json} & {png} ({payload['runtime_sec']}s, device={device}, dry_run={args.dry_run}, renderer={renderer}) "
          f"| OrthErr={max_orth:.2e} | P04={sc['R5-P04']['outcome']} | P05={sc['R5-P05']['outcome']} | P06={sc['R5-P06']['outcome']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
