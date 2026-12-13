"""Project SPECTRA — Sprint 04 Colab GPU Script 2 (`FIBER-PRISM`): C24 vs S4 Head Spectrum & Algebraic Fiber Geometry.

    from google.colab import drive
    drive.mount('/content/drive')
    !python "/content/drive/MyDrive/project-spectra/colab/colab_sprint04_d_fiber_prism.py"

Same architecture / hyper-parameters as Sprint 03 (2L-4H, d=64, AdamW lr=1.5e-3, wd=1.0, train_frac=0.40,
max_steps=10000, eval_every=500, all 256 head masks, probe_inputs=128). Two order-24 groups:
  - C24: (a + b) mod 24
  - S4 : permutation composition (p o q)(i) = p[q[i]], 24 elements in lexicographic order 0..23
Seeds 5300, 5301 each.

Per checkpoint:
  - Walsh spectrum: P_1, P_2, P_3, P_4..8, P_>=2; absolute E_1, E_>=2, E_2,cross (16 L0xL1 pairs), E_2,within (12 pairs);
    R_horizontal = (E_2,within / 12) / (E_2,cross / 16).
  - Fiber geometry of final-token residual stream after Layer 0 and Layer 1 on held-out examples grouped by product c:
    Q_fiber = within-class variance / total variance (+ shuffled-label baseline Q_fiber_shuf on the same features),
    H_fiber = delta_4 / diam over the 24 class centroids (Euclidean 4-point Gromov hyperbolicity).

Outputs -> <root>/results/sprint04_colab/probe_d/ (probe_d_dryrun/ with --dry-run):
  colab_sprint04_d_results.json (R3-P04..P06 auto-scored), algebra_neural_geometry_orbit.png.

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
SEEDS = [5300, 5301]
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
        "R_horizontal": round((e2_within / 12.0) / max(e2_cross / 16.0, 1e-30), 5),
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


def run_seed(group: str, seed: int, max_steps: int, eval_every: int, probe: int, device: torch.device, train_frac: float = 0.40) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 99)
    data = build_dataset(group, seed, train_frac)
    x_tr, y_tr = data["x_train"].to(device), data["y_train"].to(device)
    x_te, y_te = data["x_test"].to(device), data["y_test"].to(device)
    x_probe = x_te[:probe]
    masks_np, deg = hypercube(8)
    masks = torch.tensor(masks_np, device=device)
    model = HeadTransformer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1.0)
    ce = nn.CrossEntropyLoss()
    cks = []
    for step in range(max_steps + 1):
        if step > 0:
            model.train()
            opt.zero_grad()
            ce(model(x_tr), y_tr).backward()
            opt.step()
        if step % eval_every != 0 and step != max_steps:
            continue
        model.eval()
        with torch.no_grad():
            l_tr, l_te = model(x_tr), model(x_te)
            tr_acc = float((l_tr.argmax(-1) == y_tr).float().mean())
            te_acc = float((l_te.argmax(-1) == y_te).float().mean())
            chunks = []
            for s in range(0, 256, 64):
                lg = model.forward_masks(x_probe, masks[s : s + 64])
                chunks.append((lg - lg.mean(dim=-1, keepdim=True)).reshape(lg.shape[0], -1).cpu().numpy())
            h0, h1 = model.hidden(x_te)
        lab = y_te.cpu().numpy()
        cks.append({
            "step": step, "train_acc": round(tr_acc, 4), "test_acc": round(te_acc, 4),
            **walsh_spectrum(np.concatenate(chunks, axis=0), deg),
            "fiber_L0": fiber_geometry(h0.cpu().numpy(), lab, rng),
            "fiber_L1": fiber_geometry(h1.cpu().numpy(), lab, rng),
        })
    return {"group": group, "seed": seed, "final_train_acc": cks[-1]["train_acc"], "final_test_acc": cks[-1]["test_acc"], "checkpoints": cks}


def windows(cks: list[dict[str, Any]]) -> dict[str, Any]:
    mem = [c for c in cks if c["train_acc"] >= 0.90 and c["test_acc"] < 0.55]
    g0 = next((i for i in range(len(cks) - 1) if cks[i]["test_acc"] >= 0.95 and cks[i + 1]["test_acc"] >= 0.95), None)
    gen = cks[g0:] if g0 is not None else []
    out: dict[str, Any] = {"memorization_steps": [c["step"] for c in mem], "generalized_from_step": gen[0]["step"] if gen else None}
    if gen:
        out["R_horizontal_gen_mean"] = round(float(np.mean([c["R_horizontal"] for c in gen])), 5)
    if mem and gen:
        out["P_ge_2_mem"] = round(float(np.mean([c["P_ge_2"] for c in mem])), 5)
        out["P_ge_2_gen"] = round(float(np.mean([c["P_ge_2"] for c in gen])), 5)
        out["Delta_P_ge_2"] = round(out["P_ge_2_gen"] - out["P_ge_2_mem"], 5)
        out["Q_fiber_L1_mem"] = round(float(np.mean([c["fiber_L1"]["Q_fiber"] for c in mem])), 5)
        out["Q_fiber_L1_gen"] = round(float(np.mean([c["fiber_L1"]["Q_fiber"] for c in gen])), 5)
        out["Q_fiber_L1_rel_change"] = round(out["Q_fiber_L1_gen"] / max(out["Q_fiber_L1_mem"], 1e-30) - 1.0, 5)
    return out


def score(runs: list[dict[str, Any]]) -> dict[str, Any]:
    w = [{"group": r["group"], "seed": r["seed"], **windows(r["checkpoints"])} for r in runs]

    def oc(passes: list[bool]) -> str:
        if not passes:
            return "NOT_TESTED"
        return "CONFIRMED" if all(passes) else ("PARTIALLY_CONFIRMED" if any(passes) else "FALSIFIED")

    p04 = oc([x["Delta_P_ge_2"] <= -0.10 for x in w if x["group"] == "S4" and "Delta_P_ge_2" in x])
    hit = {g: [x["Q_fiber_L1_rel_change"] <= -0.30 for x in w if x["group"] == g and "Q_fiber_L1_rel_change" in x] for g in GROUPS}
    if not hit["C24"] or not hit["S4"]:
        p05 = "NOT_TESTED"
    elif any(hit["C24"]) and any(hit["S4"]):
        p05 = "CONFIRMED"
    elif any(hit["C24"]) or any(hit["S4"]):
        p05 = "PARTIALLY_CONFIRMED"
    else:
        p05 = "FALSIFIED"
    rh = {g: [x["R_horizontal_gen_mean"] for x in w if x["group"] == g and "R_horizontal_gen_mean" in x] for g in GROUPS}
    if rh["C24"] and rh["S4"]:
        a, b = float(np.mean(rh["C24"])), float(np.mean(rh["S4"]))
        ratio = max(a, b) / max(min(a, b), 1e-30)
        p06 = "CONFIRMED" if ratio >= 1.5 else "FALSIFIED"
    else:
        a = b = ratio = None
        p06 = "NOT_TESTED"
    return {
        "phase_windows": w,
        "R3-P04": {"outcome": p04, "rule": "S4 generalized seeds: Delta P_ge2 (gen - mem) <= -0.10"},
        "R3-P05": {"outcome": p05, "rule": "Layer-1 Q_fiber gen/mem - 1 <= -0.30 in >= 1 seed of BOTH C24 and S4", "per_group_hits": hit},
        "R3-P06": {"outcome": p06, "rule": "mean generalized R_horizontal differs >= 1.5x between C24 and S4",
                   "R_h_C24": a, "R_h_S4": b, "ratio": None if ratio is None else round(ratio, 4)},
    }


def save_figure(out_png: Path, runs: list[dict[str, Any]]) -> tuple[str, str | None]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=130)
        sc = None
        for r in runs:
            q = [c["fiber_L1"]["Q_fiber"] for c in r["checkpoints"]]
            pg = [c["P_ge_2"] for c in r["checkpoints"]]
            acc = [c["test_acc"] for c in r["checkpoints"]]
            size = [20.0 + 40.0 * min(c["R_horizontal"], 5.0) for c in r["checkpoints"]]
            mk = "o" if r["group"] == "C24" else "^"
            ax1.plot(q, pg, "-", lw=0.8, alpha=0.5, color="gray")
            sc = ax1.scatter(q, pg, c=acc, s=size, marker=mk, cmap="viridis", vmin=0.0, vmax=1.0, label=f"{r['group']} {r['seed']}")
            ax2.plot([c["step"] for c in r["checkpoints"]], [c["fiber_L1"]["H_fiber"] for c in r["checkpoints"]],
                     "-o" if r["group"] == "C24" else "-^", ms=3, label=f"{r['group']} {r['seed']}")
        ax1.set_xlabel("Layer-1 Q_fiber")
        ax1.set_ylabel("P_>=2")
        ax1.set_title("Algebra-neural geometry orbit (color=test acc, size=R_horizontal)")
        ax1.legend(fontsize=7)
        if sc is not None:
            fig.colorbar(sc, ax=ax1, label="test acc")
        ax2.set_xlabel("step")
        ax2.set_ylabel("Layer-1 H_fiber = delta_4 / diam")
        ax2.set_title("Fiber centroid hyperbolicity")
        ax2.legend(fontsize=7)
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
    ap = argparse.ArgumentParser(description="Project SPECTRA Sprint 04 Colab GPU Probe D: FIBER-PRISM")
    ap.add_argument("--output-root", type=str, default="")
    ap.add_argument("--max-steps", type=int, default=10000)
    ap.add_argument("--probe-inputs", type=int, default=128)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--train-frac", type=float, default=0.40, help="Training fraction of the 576 pairs (default 0.40).")
    ap.add_argument("--out-suffix", type=str, default="", help="If set, save to results/sprint04_colab/probe_d_<suffix>/ (never overwrites the default run).")
    ap.add_argument("--groups", type=str, default="C24,S4", help="Comma-separated subset of groups to run (default C24,S4).")
    args = ap.parse_args()
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    if not groups or any(g not in GROUPS for g in groups):
        raise ValueError(f"--groups must be a subset of {GROUPS}")
    if not 0.0 < args.train_frac < 1.0:
        raise ValueError("--train-frac must be in (0, 1)")
    t0 = time.perf_counter()
    root = resolve_project_root(args.output_root or None)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = "probe_d" + (f"_{args.out_suffix}" if args.out_suffix else "")
    if args.dry_run:
        max_steps, eval_every, probe = 40, 20, 16
        out_dir = root / "results" / "sprint04_colab" / f"{base}_dryrun"
    else:
        max_steps, eval_every, probe = args.max_steps, 500, args.probe_inputs
        out_dir = root / "results" / "sprint04_colab" / base

    runs = []
    for g in groups:
        for sd in SEEDS:
            r = run_seed(g, sd, max_steps, eval_every, probe, device, args.train_frac)
            runs.append(r)
            print(f"[FIBER-PRISM] {g} seed {sd}: final tr={r['final_train_acc']:.4f} te={r['final_test_acc']:.4f} ({time.perf_counter() - t0:.1f}s)")
    max_parseval = max(c["parseval_rel_error"] for r in runs for c in r["checkpoints"])
    if max_parseval > 1e-8:
        raise RuntimeError(f"Parseval identity violated: {max_parseval}")
    sc = score(runs)
    png = out_dir / "algebra_neural_geometry_orbit.png"
    renderer, fig_err = save_figure(png, runs)
    payload = {
        "project": "Project SPECTRA", "round": "Round 3", "sprint": "Sprint 04",
        "probe": "Probe D Colab GPU (FIBER-PRISM: C24 vs S4)", "dry_run": bool(args.dry_run),
        "timestamp_utc": utc_now_iso(), "device": str(device),
        "hyperparameters": {"arch": "2L-4H d64", "lr": 1.5e-3, "weight_decay": 1.0, "train_frac": args.train_frac, "max_steps": max_steps,
                            "eval_every": eval_every, "probe_inputs": probe, "masks": 256, "groups": groups, "seeds": SEEDS,
                            "out_suffix": args.out_suffix},
        "max_parseval_identity_rel_error": max_parseval,
        "prediction_scores": sc,
        "runs": runs,
        "figure_path": str(png), "figure_renderer": renderer, "figure_error": fig_err,
        "runtime_sec": round(time.perf_counter() - t0, 2),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "colab_sprint04_d_results.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"[COLAB-S04-FIBER-PRISM] Saved -> {out_json} & {png} ({payload['runtime_sec']}s, device={device}, dry_run={args.dry_run}, renderer={renderer}) "
          f"| ParsevalErr={max_parseval:.2e} | P04={sc['R3-P04']['outcome']} | P05={sc['R3-P05']['outcome']} | P06={sc['R3-P06']['outcome']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
