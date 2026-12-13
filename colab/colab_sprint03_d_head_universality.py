"""Project SPECTRA — Sprint 03 Colab GPU Script 2 (`HEAD-UNIVERSALITY`): Is the Grokking Spectral Collapse Task-Universal?

Self-contained Google Colab (GPU/CPU) script:
    from google.colab import drive
    drive.mount('/content/drive')
    !python "/content/drive/MyDrive/project-spectra/colab/colab_sprint03_d_head_universality.py"

Design (identical architecture & hyper-parameters to Sprint 02 `HEAD-SPECTRUM`):
  - 2-layer, 4-head/layer (8 heads), d_model=64, AdamW lr=1.5e-3, wd=1.0, train_frac=0.40, max_steps=10000,
    eval grid every 500 steps (used for R2-P04/P05 windows), probe_inputs=128, all 2^8 = 256 head masks.
  - NEW TASK: modular multiplication (a * b) mod 53, seeds 5300, 5301.
  - Slingshot monitor: the 256-mask cube is ALSO evaluated at every 250-step monitor point (off-grid points are tagged
    `on_500_grid = False` and used only for Slingshot / V_1 continuity analysis, R2-P06).
  - Addition seeds 5300-5302 and shuffled control 5399 are loaded from
    `results/sprint02_colab/probe_d/colab_sprint02_d_results.json` for comparison (no retraining).

New measurements per checkpoint:
  - Absolute energies E_1 = P_1 * E_total, E_>=2 = P_>=2 * E_total (E_total = total non-constant Walsh variance).
  - First-order Walsh coefficient vector V_1(t) (8 x B_probe x 53) and cosine similarities M_1(t, t') between consecutive
    checkpoints and across post-generalization Slingshots.
  - Split of P_2 into cross-layer (L0 x L1) vs within-layer (L0 x L0, L1 x L1) fractions.

Outputs -> <project_root>/results/sprint03_colab/probe_d/ (or probe_d_dryrun/ with --dry-run):
  - colab_sprint03_d_results.json (R2-P04..P06 auto-scored)
  - learning_complexity_orbit.png (log E_1 vs log E_>=2 trajectories, colored by test acc + multiplication P_k stack)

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

PRIME_P = 53
MUL_SEEDS = [5300, 5301]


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

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def build_mod_dataset(op: str, seed: int, train_frac: float = 0.40) -> dict[str, torch.Tensor]:
    """Same deterministic builder as Sprint 02 (addition) with the operation switched to multiplication."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for a in range(PRIME_P):
        for b in range(PRIME_P):
            xs.append([a, b, PRIME_P])
            ys.append((a * b) % PRIME_P if op == "mul" else (a + b) % PRIME_P)
    x_arr = np.array(xs, dtype=np.int64)
    y_arr = np.array(ys, dtype=np.int64)
    perm = rng.permutation(len(x_arr))
    n_tr = int(round(train_frac * len(x_arr)))
    return {
        "x_train": torch.tensor(x_arr[perm[:n_tr]]),
        "y_train": torch.tensor(y_arr[perm[:n_tr]]),
        "x_test": torch.tensor(x_arr[perm[n_tr:]]),
        "y_test": torch.tensor(y_arr[perm[n_tr:]]),
    }


class MaskHeadLayer(nn.Module):
    """Identical parameterization to Sprint 02 BatchedMaskHeadAttentionLayer."""

    def __init__(self, d_model: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.w_q = nn.Parameter(torch.randn(n_heads, d_model, self.d_head) / math.sqrt(d_model))
        self.w_k = nn.Parameter(torch.randn(n_heads, d_model, self.d_head) / math.sqrt(d_model))
        self.w_v = nn.Parameter(torch.randn(n_heads, d_model, self.d_head) / math.sqrt(d_model))
        self.w_o = nn.Parameter(torch.randn(n_heads, self.d_head, d_model) / math.sqrt(d_model))
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))

    def forward(self, x: torch.Tensor, gates: torch.Tensor | None = None) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(0)
            squeeze = True
        else:
            squeeze = False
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
        self.tok_emb = nn.Embedding(PRIME_P + 1, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 3, d_model) * 0.02)
        self.layer0 = MaskHeadLayer(d_model, n_heads)
        self.layer1 = MaskHeadLayer(d_model, n_heads)
        self.ln_f = nn.LayerNorm(d_model)
        self.unembed = nn.Linear(d_model, PRIME_P, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx) + self.pos_emb[:, : idx.shape[1], :]
        x = self.layer1(self.layer0(x))
        return self.unembed(self.ln_f(x[:, -1, :]))

    def forward_masks(self, idx: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        x0 = self.tok_emb(idx) + self.pos_emb[:, : idx.shape[1], :]
        x = x0.unsqueeze(0).expand(masks.shape[0], -1, -1, -1).contiguous()
        x = self.layer1(self.layer0(x, masks[:, :4]), masks[:, 4:])
        return self.unembed(self.ln_f(x[:, :, -1, :]))


def hypercube(n_bits: int = 8) -> tuple[np.ndarray, np.ndarray]:
    n = 1 << n_bits
    masks = np.array([[(i >> b) & 1 for b in range(n_bits)] for i in range(n)], dtype=np.float32)
    return masks, masks.sum(axis=1).astype(np.int64)


def walsh_spectrum(cube: np.ndarray, degrees: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
    """Exact FWHT over the 2^8 mask axis. Returns spectrum metrics and the first-order coefficient vector V_1."""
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
    p = {k: e_k[k] / den for k in range(1, n_bits + 1)}

    # P_2 cross-layer vs within-layer split (bits 0-3 = layer 0 heads, bits 4-7 = layer 1 heads)
    e2_cross = e2_l0 = e2_l1 = 0.0
    for idx in range(n_tot):
        if degrees[idx] != 2:
            continue
        hs = [b for b in range(n_bits) if (idx >> b) & 1]
        if all(x < 4 for x in hs):
            e2_l0 += se[idx]
        elif all(x >= 4 for x in hs):
            e2_l1 += se[idx]
        else:
            e2_cross += se[idx]
    e2 = max(e_k.get(2, 0.0), 1e-15)

    mean = np.mean(cube.astype(np.float64), axis=0, keepdims=True)
    var = float(np.mean(np.sum((cube.astype(np.float64) - mean) ** 2, axis=1)))
    v1 = np.concatenate([c[1 << b] for b in range(n_bits)])
    p_ge2 = sum(p.get(k, 0.0) for k in range(2, n_bits + 1))
    return {
        "P_1": round(p.get(1, 0.0), 5),
        "P_2": round(p.get(2, 0.0), 5),
        "P_3": round(p.get(3, 0.0), 5),
        "P_4_to_8": round(sum(p.get(k, 0.0) for k in range(4, n_bits + 1)), 5),
        "P_ge_2": round(p_ge2, 5),
        "E_total": float(f"{e_tot:.6e}"),
        "E_1": float(f"{p.get(1, 0.0) * e_tot:.6e}"),
        "E_ge_2": float(f"{p_ge2 * e_tot:.6e}"),
        "P2_split": {
            "cross_L0xL1": round(e2_cross / e2, 5),
            "within_L0xL0": round(e2_l0 / e2, 5),
            "within_L1xL1": round(e2_l1 / e2, 5),
        },
        "parseval_rel_error": float(f"{abs(var - e_tot) / max(var, 1e-15):.3e}"),
    }, v1


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-30))


def run_mul_seed(seed: int, max_steps: int, grid_every: int, monitor_every: int, probe_inputs: int, device: torch.device) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    data = build_mod_dataset("mul", seed)
    x_tr, y_tr = data["x_train"].to(device), data["y_train"].to(device)
    x_te, y_te = data["x_test"].to(device), data["y_test"].to(device)
    x_probe = x_te[:probe_inputs]
    masks_np, deg_np = hypercube(8)
    masks_t = torch.tensor(masks_np, device=device)

    model = HeadTransformer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1.0)
    ce = nn.CrossEntropyLoss()
    cks: list[dict[str, Any]] = []
    v1_by_step: dict[int, np.ndarray] = {}
    prev_v1: np.ndarray | None = None

    for step in range(0, max_steps + 1):
        if step > 0:
            model.train()
            opt.zero_grad()
            loss = ce(model(x_tr), y_tr)
            loss.backward()
            opt.step()
        if step % monitor_every != 0 and step != max_steps:
            continue
        model.eval()
        with torch.no_grad():
            l_tr, l_te = model(x_tr), model(x_te)
            tr_acc = float((l_tr.argmax(-1) == y_tr).float().mean())
            te_acc = float((l_te.argmax(-1) == y_te).float().mean())
            chunks = []
            for s in range(0, masks_t.shape[0], 64):
                lg = model.forward_masks(x_probe, masks_t[s : s + 64])
                chunks.append((lg - lg.mean(dim=-1, keepdim=True)).reshape(lg.shape[0], -1).cpu().numpy())
        spec, v1 = walsh_spectrum(np.concatenate(chunks, axis=0), deg_np)
        v1_by_step[step] = v1
        cks.append({
            "step": step,
            "on_500_grid": step % grid_every == 0,
            "train_acc": round(tr_acc, 4),
            "test_acc": round(te_acc, 4),
            "train_loss": round(float(ce(l_tr, y_tr)), 5),
            "test_loss": round(float(ce(l_te, y_te)), 5),
            **spec,
            "M1_cos_vs_prev_monitor": None if prev_v1 is None else round(cosine(prev_v1, v1), 5),
        })
        prev_v1 = v1

    # Post-generalization Slingshots: test acc drop >= 0.20 between consecutive monitor points after first te >= 0.95
    events: list[dict[str, Any]] = []
    gen_idx = next((i for i, c in enumerate(cks) if c["test_acc"] >= 0.95), None)
    if gen_idx is not None:
        for i in range(max(gen_idx + 1, 1), len(cks)):
            pre, dip = cks[i - 1], cks[i]
            if pre["test_acc"] - dip["test_acc"] < 0.20:
                continue
            rec = next((c for c in cks[i + 1 :] if c["test_acc"] >= pre["test_acc"] - 0.05), None)
            if rec is None:
                continue
            events.append({
                "pre_step": pre["step"],
                "dip_step": dip["step"],
                "recovery_step": rec["step"],
                "test_acc_pre_dip_rec": [pre["test_acc"], dip["test_acc"], rec["test_acc"]],
                "M1_cos_pre_vs_dip": round(cosine(v1_by_step[pre["step"]], v1_by_step[dip["step"]]), 5),
                "M1_cos_pre_vs_recovery": round(cosine(v1_by_step[pre["step"]], v1_by_step[rec["step"]]), 5),
                "P_ge_2_pre_dip_rec": [pre["P_ge_2"], dip["P_ge_2"], rec["P_ge_2"]],
            })
    return {
        "task": "mul",
        "seed": seed,
        "final_train_acc": cks[-1]["train_acc"],
        "final_test_acc": cks[-1]["test_acc"],
        "post_generalization_slingshots": events,
        "checkpoints": cks,
    }


def phase_windows(cks: list[dict[str, Any]]) -> dict[str, Any]:
    """Memorization: train_acc >= 0.90 & test_acc < 0.55. Generalized: from the first of 2 consecutive grid points with te >= 0.95."""
    grid = [c for c in cks if c.get("on_500_grid", int(c["step"]) % 500 == 0)]
    mem = [c for c in grid if c["train_acc"] >= 0.90 and c["test_acc"] < 0.55]
    g_start = next((i for i in range(len(grid) - 1) if grid[i]["test_acc"] >= 0.95 and grid[i + 1]["test_acc"] >= 0.95), None)
    gen = grid[g_start:] if g_start is not None else []

    def e1(c: dict[str, Any]) -> float:
        return float(c["E_1"]) if "E_1" in c else float(c["P_1"]) * float(c["total_nonconst_variance"])

    out: dict[str, Any] = {"memorization_steps": [c["step"] for c in mem], "generalized_from_step": gen[0]["step"] if gen else None}
    if mem and gen:
        out["P_ge_2_mem"] = round(float(np.mean([c["P_ge_2"] for c in mem])), 5)
        out["P_ge_2_gen"] = round(float(np.mean([c["P_ge_2"] for c in gen])), 5)
        out["Delta_P_ge_2"] = round(out["P_ge_2_gen"] - out["P_ge_2_mem"], 5)
        out["E_1_mem"] = float(f"{np.mean([e1(c) for c in mem]):.6e}")
        out["E_1_gen"] = float(f"{np.mean([e1(c) for c in gen]):.6e}")
        out["E_1_ratio_gen_over_mem"] = round(out["E_1_gen"] / max(out["E_1_mem"], 1e-30), 4)
    return out


def score(mul_runs: list[dict[str, Any]]) -> dict[str, Any]:
    wins = [{"seed": r["seed"], **phase_windows(r["checkpoints"])} for r in mul_runs]
    gen = [w for w in wins if w.get("generalized_from_step") is not None]
    testable = [w for w in gen if "Delta_P_ge_2" in w]

    def outcome(passes: list[bool]) -> str:
        if not passes:
            return "NOT_TESTED"
        if all(passes):
            return "CONFIRMED"
        return "PARTIALLY_CONFIRMED" if any(passes) else "FALSIFIED"

    p04 = outcome([w["Delta_P_ge_2"] <= -0.10 for w in testable])
    p05 = outcome([w["E_1_ratio_gen_over_mem"] >= 2.0 for w in testable])
    evs = [dict(seed=r["seed"], **e) for r in mul_runs for e in r["post_generalization_slingshots"]]
    if not evs:
        p06 = "NOT_TESTED"
    else:
        p06 = "CONFIRMED" if any(e["M1_cos_pre_vs_recovery"] >= 0.90 for e in evs) else "FALSIFIED"
    return {
        "mul_phase_windows": wins,
        "generalized_seed_count": len(gen),
        "R2-P04": {"outcome": p04, "rule": "Delta P_ge2 (gen - mem) <= -0.10 in generalized multiplication seeds"},
        "R2-P05": {"outcome": p05, "rule": "E_1(gen) / E_1(mem) >= 2.0"},
        "R2-P06": {"outcome": p06, "rule": "cos(V_1 pre-Slingshot, V_1 recovery) >= 0.90 for >= 1 post-generalization Slingshot",
                   "events": evs},
    }


def load_addition_reference(root: Path) -> dict[str, Any]:
    path = root / "results" / "sprint02_colab" / "probe_d" / "colab_sprint02_d_results.json"
    if not path.exists():
        return {"available": False, "path": str(path)}
    d = json.loads(path.read_text(encoding="utf-8"))
    runs = []
    for r in d["unshuffled_runs"] + [d["shuffled_control_run"]]:
        traj = [{"step": c["step"], "test_acc": c["test_acc"], "P_1": c["P_1"], "P_ge_2": c["P_ge_2"],
                 "E_1": float(c["P_1"]) * float(c["total_nonconst_variance"]),
                 "E_ge_2": float(c["P_ge_2"]) * float(c["total_nonconst_variance"])} for c in r["checkpoints"]]
        runs.append({"task": "add_shuffled" if r["shuffle_labels"] else "add", "seed": r["seed"],
                     "phase_windows": phase_windows(r["checkpoints"]), "trajectory": traj})
    return {"available": True, "path": "results/sprint02_colab/probe_d/colab_sprint02_d_results.json", "runs": runs}


def save_figure(out_png: Path, mul_runs: list[dict[str, Any]], add_ref: dict[str, Any]) -> str:
    series = []
    for r in add_ref.get("runs", []):
        series.append((f"{r['task']} {r['seed']}", [(c["E_1"], c["E_ge_2"], c["test_acc"]) for c in r["trajectory"]]))
    for r in mul_runs:
        series.append((f"mul {r['seed']}", [(c["E_1"], c["E_ge_2"], c["test_acc"]) for c in r["checkpoints"]]))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=140)
        ax = axes[0]
        markers = {"add": "o", "add_shuffled": "x", "mul": "s"}
        sc = None
        for name, pts in series:
            xs = [math.log10(max(p[0], 1e-12)) for p in pts]
            ys = [math.log10(max(p[1], 1e-12)) for p in pts]
            ax.plot(xs, ys, "-", lw=0.8, alpha=0.5)
            sc = ax.scatter(xs, ys, c=[p[2] for p in pts], cmap="viridis", vmin=0, vmax=1, marker=markers.get(name.split()[0], "o"), s=22, label=name)
        ax.set_xlabel("log10 E_1")
        ax.set_ylabel("log10 E_>=2")
        ax.set_title("Learning complexity orbit (color = test acc)")
        ax.legend(fontsize=7)
        if sc is not None:
            fig.colorbar(sc, ax=ax)
        ax2 = axes[1]
        for r in mul_runs:
            st = [c["step"] for c in r["checkpoints"]]
            stack = np.array([[c["P_1"], c["P_2"], c["P_3"], c["P_4_to_8"]] for c in r["checkpoints"]]).T
            ax2.stackplot(st, stack, labels=[f"{r['seed']} P1", "P2", "P3", "P4..8"] if r is mul_runs[0] else None, alpha=0.45)
            ax2.plot(st, [c["test_acc"] for c in r["checkpoints"]], "--", lw=1.2, label=f"test acc {r['seed']}")
        ax2.set_xlabel("step")
        ax2.set_ylabel("P_k (multiplication)")
        ax2.set_title("(a*b) mod 53 Walsh degree fractions")
        ax2.legend(fontsize=7)
        fig.tight_layout()
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png)
        plt.close(fig)
        return "matplotlib"
    except Exception:
        h, w = 420, 640
        img = np.full((h, w, 3), 250, dtype=np.uint8)
        allp = [p for _, pts in series for p in pts]
        xs = [math.log10(max(p[0], 1e-12)) for p in allp]
        ys = [math.log10(max(p[1], 1e-12)) for p in allp]
        x0, x1 = min(xs), max(xs) + 1e-9
        y0, y1 = min(ys), max(ys) + 1e-9
        for p in allp:
            px = int(40 + (math.log10(max(p[0], 1e-12)) - x0) / (x1 - x0) * (w - 80))
            py = int(h - 40 - (math.log10(max(p[1], 1e-12)) - y0) / (y1 - y0) * (h - 80))
            col = (int(255 * (1 - p[2])), int(200 * p[2]), 90)
            img[max(0, py - 3) : py + 4, max(0, px - 3) : px + 4] = col
        write_minimal_rgb_png(out_png, img)
        return "pure_python_png_scatter"


def main() -> int:
    ap = argparse.ArgumentParser(description="Project SPECTRA Sprint 03 Colab GPU Probe D: HEAD-UNIVERSALITY")
    ap.add_argument("--output-root", type=str, default="")
    ap.add_argument("--max-steps", type=int, default=10000)
    ap.add_argument("--probe-inputs", type=int, default=128)
    ap.add_argument("--dry-run", action="store_true", help="Fast local CPU smoke check (40 steps, 16 probe inputs).")
    args = ap.parse_args()

    t0 = time.perf_counter()
    root = resolve_project_root(args.output_root or None)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.dry_run:
        max_steps, grid_every, monitor_every, probe = 40, 20, 10, 16
        out_dir = root / "results" / "sprint03_colab" / "probe_d_dryrun"
    else:
        max_steps, grid_every, monitor_every, probe = args.max_steps, 500, 250, args.probe_inputs
        out_dir = root / "results" / "sprint03_colab" / "probe_d"

    mul_runs = []
    for sd in MUL_SEEDS:
        r = run_mul_seed(sd, max_steps, grid_every, monitor_every, probe, device)
        mul_runs.append(r)
        print(f"[HEAD-UNIVERSALITY] mul seed {sd}: final tr={r['final_train_acc']:.4f} te={r['final_test_acc']:.4f} "
              f"| post-gen slingshots={len(r['post_generalization_slingshots'])} ({time.perf_counter() - t0:.1f}s)")

    add_ref = load_addition_reference(root)
    scores = score(mul_runs)
    max_parseval = max(c["parseval_rel_error"] for r in mul_runs for c in r["checkpoints"])
    if max_parseval > 1e-8:
        raise RuntimeError(f"Parseval identity violated: {max_parseval}")

    png = out_dir / "learning_complexity_orbit.png"
    renderer = save_figure(png, mul_runs, add_ref)
    payload = {
        "project": "Project SPECTRA",
        "round": "Round 2",
        "sprint": "Sprint 03",
        "probe": "Probe D Colab GPU (HEAD-UNIVERSALITY: modular multiplication Walsh spectrum)",
        "dry_run": bool(args.dry_run),
        "timestamp_utc": utc_now_iso(),
        "device": str(device),
        "hyperparameters": {"arch": "2L-4H d64", "optimizer": "AdamW", "lr": 1.5e-3, "weight_decay": 1.0, "train_frac": 0.40,
                            "max_steps": max_steps, "grid_every": grid_every, "monitor_every": monitor_every,
                            "probe_inputs": probe, "masks": 256, "task": "(a*b) mod 53", "seeds": MUL_SEEDS},
        "max_parseval_identity_rel_error": max_parseval,
        "prediction_scores": scores,
        "multiplication_runs": mul_runs,
        "addition_reference_sprint02": add_ref,
        "figure_path": str(png),
        "figure_renderer": renderer,
        "runtime_sec": round(time.perf_counter() - t0, 2),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "colab_sprint03_d_results.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"[COLAB-S03-HEAD-UNIVERSALITY] Saved -> {out_json} & {png} ({payload['runtime_sec']:.2f}s, device={device}, dry_run={args.dry_run}) "
          f"| ParsevalErr={max_parseval:.2e} | P04={scores['R2-P04']['outcome']} | P05={scores['R2-P05']['outcome']} | P06={scores['R2-P06']['outcome']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
