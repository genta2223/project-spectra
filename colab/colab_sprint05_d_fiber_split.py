"""Project SPECTRA — Sprint 05 Colab GPU Script 2 (`FIBER-SPLIT`): C24 vs S4 under identical conditions (train_frac 0.75).

    from google.colab import drive
    drive.mount('/content/drive')
    !python "/content/drive/MyDrive/project-spectra/colab/colab_sprint05_d_fiber_split.py"

Same architecture as Sprint 04 (2L-4H, d=64, AdamW lr=1.5e-3, wd=1.0, all 256 head masks). Groups C24 and S4,
train_frac 0.75 (144 held-out pairs), seeds 5301, 5302, max_steps 20000.
  - Accuracy every 500 steps; 256-mask Walsh cube + fiber geometry every 1000 steps, plus the first te >= 0.90 point
    and the generalization-establishment point (2 consecutive accuracy points te >= 0.95). Early stop 1000 steps later.
  - FIX 1: Walsh spectrum and fiber geometry both use the same full held-out test set of each model.
  - FIX 2: stable-generalization aggregation uses only te >= 0.95 points (collapse points excluded).
  - Bounded within-layer index H2 = (E2w/12) / (E2w/12 + E2c/16); missing if E_2 < 1e-8.
Outputs -> <root>/results/sprint05_colab/probe_d/: colab_sprint05_d_results.json (R4-P04..P06),
representational_functional_decoupling.png.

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
SEEDS = [5301, 5302]
GROUPS = ["C24", "S4"]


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


def group_table(name: str) -> np.ndarray:
    if name == "C24":
        return np.array([[(a + b) % N_EL for b in range(N_EL)] for a in range(N_EL)], dtype=np.int64)
    elems = sorted(permutations(range(4)))
    idx = {p: i for i, p in enumerate(elems)}
    return np.array([[idx[tuple(p[q[i]] for i in range(4))] for q in elems] for p in elems], dtype=np.int64)


def build_dataset(name: str, seed: int, train_frac: float = 0.40) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    tab = group_table(name)
    x = np.array([[a, b, N_EL] for a in range(N_EL) for b in range(N_EL)], dtype=np.int64)
    y = np.array([tab[a, b] for a in range(N_EL) for b in range(N_EL)], dtype=np.int64)
    perm = rng.permutation(len(x))
    n_tr = int(round(train_frac * len(x)))
    return {"x_train": torch.tensor(x[perm[:n_tr]]), "y_train": torch.tensor(y[perm[:n_tr]]),
            "x_test": torch.tensor(x[perm[n_tr:]]), "y_test": torch.tensor(y[perm[n_tr:]])}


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

    def hidden(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.tok_emb(idx) + self.pos_emb[:, : idx.shape[1], :]
        h0 = self.layer0(x)
        h1 = self.layer1(h0)
        return h0[:, -1, :], h1[:, -1, :]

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
    den = max(e_tot, 1e-15)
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
        "P_1": round(p[1], 5), "P_2": round(p[2], 5), "P_3": round(p[3], 5),
        "P_4_to_8": round(sum(p[k] for k in range(4, n_bits + 1)), 5), "P_ge_2": round(p_ge2, 5),
        "E_total": float(f"{e_tot:.6e}"), "E_1": float(f"{p[1] * e_tot:.6e}"), "E_ge_2": float(f"{p_ge2 * e_tot:.6e}"),
        "E_2_cross": float(f"{e2_cross:.6e}"), "E_2_within": float(f"{e2_within:.6e}"),
        "H2": None if (e2_within + e2_cross) < 1e-8 else round((e2_within / 12.0) / (e2_within / 12.0 + e2_cross / 16.0), 5),
        "parseval_rel_error": float(f"{abs(var - e_tot) / max(var, 1e-15):.3e}"),
    }


def fiber_geometry(feats: np.ndarray, labels: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    feats = feats.astype(np.float64)
    tot = float(np.sum((feats - feats.mean(axis=0)) ** 2))

    def q_of(lab: np.ndarray) -> float:
        w = 0.0
        for c in np.unique(lab):
            f = feats[lab == c]
            w += float(np.sum((f - f.mean(axis=0)) ** 2))
        return w / max(tot, 1e-30)

    classes = np.unique(labels)
    mu = np.stack([feats[labels == c].mean(axis=0) for c in classes])
    dmat = np.sqrt(np.maximum(np.sum((mu[:, None, :] - mu[None, :, :]) ** 2, axis=-1), 0.0))
    diam = float(dmat.max())
    delta = 0.0
    for i, j, k, l in combinations(range(len(classes)), 4):
        s = sorted([dmat[i, j] + dmat[k, l], dmat[i, k] + dmat[j, l], dmat[i, l] + dmat[j, k]])
        delta = max(delta, 0.5 * (s[2] - s[1]))
    return {"Q_fiber": round(q_of(labels), 5), "Q_fiber_shuf": round(q_of(rng.permutation(labels)), 5),
            "H_fiber": round(delta / max(diam, 1e-30), 5), "n_classes_present": int(len(classes))}


def run_seed(group: str, seed: int, max_steps: int, acc_every: int, cube_every: int, post_gen_steps: int,
             device: torch.device, train_frac: float) -> dict[str, Any]:
    """Accuracy every `acc_every`; 256-mask cube + fiber geometry every `cube_every` plus first te >= 0.90 and the
    generalization-establishment point (2nd consecutive accuracy point with te >= 0.95). Early stop `post_gen_steps`
    after establishment. Walsh spectrum and fiber geometry use the SAME full held-out test set."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 99)
    data = build_dataset(group, seed, train_frac)
    x_tr, y_tr = data["x_train"].to(device), data["y_train"].to(device)
    x_te, y_te = data["x_test"].to(device), data["y_test"].to(device)
    masks_np, deg = hypercube(8)
    masks = torch.tensor(masks_np, device=device)
    model = HeadTransformer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1.0)
    ce = nn.CrossEntropyLoss()
    acc_log: list[dict[str, Any]] = []
    cks: list[dict[str, Any]] = []
    first_090_done = False
    gen_step: int | None = None
    prev_te = -1.0
    stop_at = max_steps
    for step in range(max_steps + 1):
        if step > stop_at:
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
        tags = []
        if step % cube_every == 0 or step == stop_at:
            tags.append("grid")
        if not first_090_done and te_acc >= 0.90:
            first_090_done = True
            tags.append("first_te_ge_0p90")
        if gen_step is None and te_acc >= 0.95 and prev_te >= 0.95:
            gen_step = step
            stop_at = min(max_steps, step + post_gen_steps)
            tags.append("generalization_established")
        prev_te = te_acc
        if not tags:
            continue
        with torch.no_grad():
            chunks = []
            for s in range(0, 256, 32):
                lg = model.forward_masks(x_te, masks[s : s + 32])
                chunks.append((lg - lg.mean(dim=-1, keepdim=True)).reshape(lg.shape[0], -1).cpu().numpy())
            h0, h1 = model.hidden(x_te)
        lab = y_te.cpu().numpy()
        cks.append({
            "step": step, "tags": tags, "train_acc": round(tr_acc, 4), "test_acc": round(te_acc, 4),
            "after_generalization": gen_step is not None,
            **walsh_spectrum(np.concatenate(chunks, axis=0), deg),
            "fiber_L0": fiber_geometry(h0.cpu().numpy(), lab, rng),
            "fiber_L1": fiber_geometry(h1.cpu().numpy(), lab, rng),
        })
    return {"group": group, "seed": seed, "n_test": int(x_te.shape[0]), "generalization_established_step": gen_step,
            "early_stopped_at": acc_log[-1]["step"], "final_train_acc": acc_log[-1]["train_acc"],
            "final_test_acc": acc_log[-1]["test_acc"], "accuracy_log": acc_log, "checkpoints": cks}


def stable_region(run: dict[str, Any]) -> list[dict[str, Any]]:
    """Stable generalization points: after establishment, te >= 0.95 only (collapse points excluded), Layer-1 Q <= 0.20."""
    return [c for c in run["checkpoints"] if c["after_generalization"] and c["test_acc"] >= 0.95 and c["fiber_L1"]["Q_fiber"] <= 0.20]


def score(runs: list[dict[str, Any]]) -> dict[str, Any]:
    per_seed = []
    for r in runs:
        reg = stable_region(r)
        h2 = [c["H2"] for c in reg if c["H2"] is not None]
        per_seed.append({
            "group": r["group"], "seed": r["seed"], "generalization_established_step": r["generalization_established_step"],
            "n_region_points": len(reg), "region_steps": [c["step"] for c in reg],
            "P_ge_2_region_mean": round(float(np.mean([c["P_ge_2"] for c in reg])), 5) if reg else None,
            "H2_region_mean": round(float(np.mean(h2)), 5) if h2 else None,
            "Q_fiber_L1_region_mean": round(float(np.mean([c["fiber_L1"]["Q_fiber"] for c in reg])), 5) if reg else None,
        })
    s4_gen = [p for p in per_seed if p["group"] == "S4" and p["generalization_established_step"] is not None]
    p04 = "CONFIRMED" if s4_gen else "FALSIFIED"

    def gmean(g: str, key: str) -> float | None:
        vals = [p[key] for p in per_seed if p["group"] == g and p[key] is not None]
        return float(np.mean(vals)) if vals else None

    pc, ps = gmean("C24", "P_ge_2_region_mean"), gmean("S4", "P_ge_2_region_mean")
    hc, hs = gmean("C24", "H2_region_mean"), gmean("S4", "H2_region_mean")
    if pc is None or ps is None:
        p05 = "NOT_TESTED"
    else:
        p05 = "CONFIRMED" if ps - pc >= 0.08 else "FALSIFIED"
    if hc is None or hs is None:
        p06 = "NOT_TESTED"
    else:
        p06 = "CONFIRMED" if (hc - hs >= 0.15 and hs < 0.5) else "FALSIFIED"
    return {
        "per_seed_region": per_seed,
        "R4-P04": {"outcome": p04, "rule": "S4 (train_frac 0.75) reaches te >= 0.95 at 2 consecutive accuracy points in >= 1 seed"},
        "R4-P05": {"outcome": p05, "rule": "Stable region (te >= 0.95 & Q_fiber_L1 <= 0.20): mean P_ge2(S4) - mean P_ge2(C24) >= 0.08",
                   "P_ge_2_C24": pc, "P_ge_2_S4": ps, "difference": None if pc is None or ps is None else round(ps - pc, 5)},
        "R4-P06": {"outcome": p06, "rule": "Same region: mean H2(C24) - mean H2(S4) >= 0.15 and H2(S4) < 0.5 (cross-layer dominance)",
                   "H2_C24": hc, "H2_S4": hs, "difference": None if hc is None or hs is None else round(hc - hs, 5)},
    }


def save_figure(out_png: Path, runs: list[dict[str, Any]]) -> tuple[str, str | None]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9, 6), dpi=130)
        ax.axvspan(0.0, 0.20, color="gold", alpha=0.15, label="Q_fiber <= 0.20")
        sc = None
        for r in runs:
            cs = r["checkpoints"]
            q = [c["fiber_L1"]["Q_fiber"] for c in cs]
            pg = [c["P_ge_2"] for c in cs]
            size = [15.0 + 120.0 * (c["H2"] if c["H2"] is not None else 0.0) for c in cs]
            ax.plot(q, pg, "-", lw=0.7, alpha=0.4, color="gray")
            sc = ax.scatter(q, pg, c=[c["test_acc"] for c in cs], s=size, marker="o" if r["group"] == "C24" else "^",
                            cmap="viridis", vmin=0.0, vmax=1.0, edgecolors="k", linewidths=0.3, label=f"{r['group']} {r['seed']}")
        ax.set_xlabel("Layer-1 Q_fiber")
        ax.set_ylabel("P_>=2")
        ax.set_title("FIBER-SPLIT: representational vs functional decoupling (color=test acc, size=H2)")
        ax.legend(fontsize=8)
        if sc is not None:
            fig.colorbar(sc, ax=ax, label="test acc")
        fig.tight_layout()
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png)
        plt.close(fig)
        return "matplotlib", None
    except Exception:
        err = traceback.format_exc(limit=2)
        h, w = 400, 600
        img = np.full((h, w, 3), 250, dtype=np.uint8)
        for r in runs:
            for c in r["checkpoints"]:
                x = int(40 + min(max(c["fiber_L1"]["Q_fiber"], 0.0), 1.0) * (w - 80))
                y = int(h - 40 - min(max(c["P_ge_2"], 0.0), 0.5) / 0.5 * (h - 80))
                img[max(0, y - 3) : y + 4, max(0, x - 3) : x + 4] = (int(255 * (1 - c["test_acc"])), int(200 * c["test_acc"]), 80 if r["group"] == "C24" else 220)
        write_minimal_rgb_png(out_png, img)
        return "pure_python_png_scatter", err


def main() -> int:
    ap = argparse.ArgumentParser(description="Project SPECTRA Sprint 05 Colab GPU Probe D: FIBER-SPLIT")
    ap.add_argument("--output-root", type=str, default="")
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--train-frac", type=float, default=0.75)
    ap.add_argument("--groups", type=str, default="C24,S4")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    if not groups or any(g not in GROUPS for g in groups):
        raise ValueError(f"--groups must be a subset of {GROUPS}")
    t0 = time.perf_counter()
    root = resolve_project_root(args.output_root or None)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.dry_run:
        max_steps, acc_every, cube_every, post = 60, 10, 20, 20
        out_dir = root / "results" / "sprint05_colab" / "probe_d_dryrun"
    else:
        max_steps, acc_every, cube_every, post = args.max_steps, 500, 1000, 1000
        out_dir = root / "results" / "sprint05_colab" / "probe_d"

    runs = []
    for g in groups:
        for sd in SEEDS:
            r = run_seed(g, sd, max_steps, acc_every, cube_every, post, device, args.train_frac)
            runs.append(r)
            print(f"[FIBER-SPLIT] {g} seed {sd}: gen_step={r['generalization_established_step']} stop={r['early_stopped_at']} "
                  f"final tr={r['final_train_acc']:.4f} te={r['final_test_acc']:.4f} n_test={r['n_test']} ({time.perf_counter() - t0:.1f}s)")
    max_parseval = max(c["parseval_rel_error"] for r in runs for c in r["checkpoints"])
    if max_parseval > 1e-8:
        raise RuntimeError(f"Parseval identity violated: {max_parseval}")
    sc = score(runs)
    png = out_dir / "representational_functional_decoupling.png"
    renderer, fig_err = save_figure(png, runs)
    payload = {
        "project": "Project SPECTRA", "round": "Round 4", "sprint": "Sprint 05",
        "probe": "Probe D Colab GPU (FIBER-SPLIT: C24 vs S4 at train_frac 0.75)", "dry_run": bool(args.dry_run),
        "timestamp_utc": utc_now_iso(), "device": str(device),
        "hyperparameters": {"arch": "2L-4H d64", "lr": 1.5e-3, "weight_decay": 1.0, "train_frac": args.train_frac,
                            "max_steps": max_steps, "acc_every": acc_every, "cube_every": cube_every,
                            "early_stop_after_generalization_steps": post, "probe_inputs": "full held-out test set (shared by Walsh & fiber)",
                            "masks": 256, "groups": groups, "seeds": SEEDS},
        "fixes_vs_sprint04": ["Walsh spectrum and fiber geometry computed on the same full held-out test set",
                              "stable-generalization aggregation uses te >= 0.95 points only",
                              "bounded H2 replaces unbounded R_horizontal (missing if E_2 < 1e-8)"],
        "max_parseval_identity_rel_error": max_parseval,
        "prediction_scores": sc,
        "runs": runs,
        "figure_path": str(png), "figure_renderer": renderer, "figure_error": fig_err,
        "runtime_sec": round(time.perf_counter() - t0, 2),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "colab_sprint05_d_results.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"[COLAB-S05-FIBER-SPLIT] Saved -> {out_json} & {png} ({payload['runtime_sec']}s, device={device}, dry_run={args.dry_run}, renderer={renderer}) "
          f"| ParsevalErr={max_parseval:.2e} | P04={sc['R4-P04']['outcome']} | P05={sc['R4-P05']['outcome']} | P06={sc['R4-P06']['outcome']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
