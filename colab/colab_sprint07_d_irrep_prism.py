"""Project SPECTRA — Sprint 07 Colab GPU Script 2 (`IRREP-PRISM`): C6 vs S3 Group Fourier x Walsh Dual Spectroscopy.

    from google.colab import drive
    drive.mount('/content/drive')
    !python "/content/drive/MyDrive/project-spectra/colab/colab_sprint07_d_irrep_prism.py"

Same architecture as Sprint 06 (2L-4H, d=64, AdamW lr=1.5e-3, wd=1.0, all 256 head masks).
  - Groups: C6 (order 6 cyclic) vs S3 (order 6 symmetric).
  - Balanced split: 36 pairs -> 4 train + 2 test per output class (24 train / 12 test).
  - Seeds: [5305, 5306], max_steps=10000, acc every 250 steps, 256-mask cube every 500 steps.
  - Generalization: `reached` (2 consec te == 1.0), `persistent` (5 consec te == 1.0); observe 1500 steps after reached.
  - Dual spectroscopy on class-centered logits (5D subspace orthogonal to trivial 1D):
      C6: 5D non-trivial DFT basis
      S3: 1D sign irrep (1D) vs 2D standard irrep (4D), plus 8 random 4D subspaces in the 5D centered space.
    Verifies exact energy conservation E_k = sum_rho E_{k,rho} at every checkpoint.
Outputs -> <root>/results/sprint07_colab/probe_d/: colab_sprint07_d_results.json (R6-P04..P06),
irreducible_functional_spectrum.png.

Strictly obeys `AST assert == 0`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from itertools import permutations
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

N_EL = 6
SEEDS = [5305, 5306]
GROUPS = ["C6", "S3"]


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
    if name == "C6":
        return np.array([[(a + b) % 6 for b in range(6)] for a in range(6)], dtype=np.int64)
    elems = sorted(permutations(range(3)))
    idx = {p: i for i, p in enumerate(elems)}
    return np.array([[idx[tuple(p[q[i]] for i in range(3))] for q in elems] for p in elems], dtype=np.int64)


def build_balanced_dataset(group: str, seed: int) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    tab = group_table(group)
    tr_x, tr_y, te_x, te_y = [], [], [], []
    by_c: dict[int, list[tuple[int, int]]] = {c: [] for c in range(N_EL)}
    for a in range(N_EL):
        for b in range(N_EL):
            by_c[int(tab[a, b])].append((a, b))
    for c in range(N_EL):
        pts = by_c[c]
        perm = rng.permutation(len(pts))
        for idx in perm[:4]:
            tr_x.append([pts[idx][0], pts[idx][1], N_EL])
            tr_y.append(c)
        for idx in perm[4:]:
            te_x.append([pts[idx][0], pts[idx][1], N_EL])
            te_y.append(c)
    return {
        "x_train": torch.tensor(tr_x, dtype=torch.long),
        "y_train": torch.tensor(tr_y, dtype=torch.long),
        "x_test": torch.tensor(te_x, dtype=torch.long),
        "y_test": torch.tensor(te_y, dtype=torch.long),
    }


def build_irrep_bases() -> dict[str, Any]:
    """Orthonormal bases inside the 5D class-centered subspace (orthogonal to all-ones)."""
    # 5D orthonormal basis Q5 of {v in R^6 : sum v = 0}
    ones = np.ones((6, 1)) / math.sqrt(6.0)
    # S3 sign irrep: +1 on even perms, -1 on odd perms
    elems = sorted(permutations(range(3)))
    signs = np.array([1.0 if sum(p[i] > p[j] for i in range(3) for j in range(i + 1, 3)) % 2 == 0 else -1.0 for p in elems])
    u_sign = (signs / np.linalg.norm(signs)).reshape(6, 1)  # (6, 1)

    # 4D standard irrep subspace = orthogonal complement of {ones, u_sign} in R^6
    q_full, _ = np.linalg.qr(np.hstack([ones, u_sign, np.eye(6)]))
    u_std4 = q_full[:, 2:6]  # (6, 4)

    # 5D centered basis for C6 and random 4D subspaces
    q5, _ = np.linalg.qr(np.hstack([ones, np.eye(6)]))
    u_c6_5 = q5[:, 1:6]  # (6, 5)

    rng = np.random.default_rng(7777)
    rand_4d = []
    for _ in range(8):
        r_mat = rng.normal(size=(5, 4))
        q_r, _ = np.linalg.qr(r_mat)
        rand_4d.append(u_c6_5 @ q_r)  # (6, 4) orthonormal in 5D centered space

    return {"C6_5D": u_c6_5, "S3_sign_1D": u_sign, "S3_std_4D": u_std4, "rand_4D": rand_4d}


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
    p = {k: e_k[k] / den for k in range(1, n_bits + 1)}
    p_ge2 = sum(p[k] for k in range(2, n_bits + 1))
    return {
        "P_1": round(p[1], 5),
        "P_ge_2": round(p_ge2, 5),
        "E_1": float(f"{p[1] * e_tot:.6e}"),
        "E_ge_2": float(f"{p_ge2 * e_tot:.6e}"),
        "E_k": {str(k): e_k[k] for k in range(1, n_bits + 1)},
        "H2": None if (e2_within + e2_cross) < 1e-8 else round((e2_within / 12.0) / (e2_within / 12.0 + e2_cross / 16.0), 5),
    }


def dual_spectroscopy(group: str, centered_mbc: np.ndarray, bases: dict[str, Any], degrees: np.ndarray) -> dict[str, Any]:
    # centered_mbc: (256, n_test, 6)
    s_full = walsh_spectrum(centered_mbc.reshape(256, -1), degrees)
    e_tot_full = sum(s_full["E_k"][str(k)] for k in range(1, 9))

    if group == "C6":
        proj = centered_mbc @ bases["C6_5D"]
        s_5d = walsh_spectrum(proj.reshape(256, -1), degrees)
        max_cons_err = max(abs(s_full["E_k"][str(k)] - s_5d["E_k"][str(k)]) / max(e_tot_full, 1e-15) for k in range(1, 9))
        s_full.pop("E_k", None)
        s_5d.pop("E_k", None)
        return {"full": s_full, "C6_5D": s_5d, "irrep_conservation_max_rel_err": float(f"{max_cons_err:.3e}")}

    p_1d = centered_mbc @ bases["S3_sign_1D"]
    p_4d = centered_mbc @ bases["S3_std_4D"]
    s_1d = walsh_spectrum(p_1d.reshape(256, -1), degrees)
    s_4d = walsh_spectrum(p_4d.reshape(256, -1), degrees)
    max_cons_err = max(
        abs(s_full["E_k"][str(k)] - (s_1d["E_k"][str(k)] + s_4d["E_k"][str(k)])) / max(e_tot_full, 1e-15)
        for k in range(1, 9)
    )
    rand_p = []
    for u_r in bases["rand_4D"]:
        sr = walsh_spectrum((centered_mbc @ u_r).reshape(256, -1), degrees)
        rand_p.append(sr["P_ge_2"])
    for d in (s_full, s_1d, s_4d):
        d.pop("E_k", None)
    return {
        "full": s_full,
        "S3_sign_1D": s_1d,
        "S3_std_4D": s_4d,
        "rand_4D_P_ge_2_median": round(float(np.median(rand_p)), 5),
        "irrep_conservation_max_rel_err": float(f"{max_cons_err:.3e}"),
    }


def run_seed(group: str, seed: int, max_steps: int, acc_every: int, cube_every: int, post_reach_steps: int,
             bases: dict[str, Any], device: torch.device) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    data = build_balanced_dataset(group, seed)
    x_tr, y_tr = data["x_train"].to(device), data["y_train"].to(device)
    x_te, y_te = data["x_test"].to(device), data["y_test"].to(device)
    masks_np, deg = hypercube(8)
    masks = torch.tensor(masks_np, device=device)

    model = HeadTransformer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1.0)
    ce = nn.CrossEntropyLoss()

    acc_log = []
    cks = []
    reached_step = persistent_step = None
    consec_100 = 0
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
        consec_100 = consec_100 + 1 if te_acc >= 0.9999 else 0

        tags = []
        if step % cube_every == 0 or step == stop_at:
            tags.append("grid")
        if reached_step is None and consec_100 >= 2:
            reached_step = step
            stop_at = min(max_steps, step + post_reach_steps)
            tags.append("reached_2consec")
        if persistent_step is None and consec_100 >= 5:
            persistent_step = step
            tags.append("persistent_5consec")
        if not tags:
            continue

        with torch.no_grad():
            chunks = []
            for s in range(0, 256, 64):
                lg = model.forward_masks(x_te, masks[s : s + 64])
                chunks.append((lg - lg.mean(dim=-1, keepdim=True)).cpu().numpy())
        centered = np.concatenate(chunks, axis=0)
        spec = dual_spectroscopy(group, centered, bases, deg)
        cks.append({"step": step, "tags": tags, "train_acc": round(tr_acc, 4), "test_acc": round(te_acc, 4),
                    "in_persistent": persistent_step is not None, **spec})

    return {"group": group, "seed": seed, "reached_step": reached_step, "persistent_step": persistent_step,
            "final_train_acc": acc_log[-1]["train_acc"], "final_test_acc": acc_log[-1]["test_acc"],
            "accuracy_log": acc_log, "checkpoints": cks}


def score(runs: list[dict[str, Any]]) -> dict[str, Any]:
    c6_ok = any(r["group"] == "C6" and r["persistent_step"] is not None for r in runs)
    s3_ok = any(r["group"] == "S3" and r["persistent_step"] is not None for r in runs)
    p04 = "CONFIRMED" if (c6_ok and s3_ok) else "FALSIFIED"

    s3_pers = [c for r in runs if r["group"] == "S3" and r["persistent_step"] is not None
               for c in r["checkpoints"] if c["step"] >= r["persistent_step"] and c["test_acc"] >= 0.9999]
    if not s3_pers:
        p05 = p06 = "NOT_TESTED"
        s3_summary = {}
    else:
        m_1d = float(np.mean([c["S3_sign_1D"]["P_ge_2"] for c in s3_pers]))
        m_2d = float(np.mean([c["S3_std_4D"]["P_ge_2"] for c in s3_pers]))
        m_rand = float(np.mean([c["rand_4D_P_ge_2_median"] for c in s3_pers]))
        p05 = "CONFIRMED" if (m_2d - m_1d) >= 0.08 else "FALSIFIED"
        p06 = "CONFIRMED" if (m_2d - m_rand) >= 0.05 else "FALSIFIED"
        s3_summary = {"n_points": len(s3_pers), "P_ge_2_1D": round(m_1d, 5), "P_ge_2_2D": round(m_2d, 5),
                      "P_ge_2_rand4D_med": round(m_rand, 5), "diff_2D_minus_1D": round(m_2d - m_1d, 5),
                      "diff_2D_minus_rand4D": round(m_2d - m_rand, 5)}
    return {
        "s3_persistent_summary": s3_summary,
        "R6-P04": {"outcome": p04, "c6_persistent": c6_ok, "s3_persistent": s3_ok},
        "R6-P05": {"outcome": p05},
        "R6-P06": {"outcome": p06},
    }


def save_figure(out_png: Path, runs: list[dict[str, Any]]) -> tuple[str, str | None]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), dpi=130)
        for idx, grp in enumerate(GROUPS):
            ax = axes[idx]
            for r in [x for x in runs if x["group"] == grp]:
                st = [c["step"] for c in r["checkpoints"]]
                if grp == "C6":
                    ax.plot(st, [c["C6_5D"]["P_ge_2"] for c in r["checkpoints"]], "-o", ms=3, label=f"C6 {r['seed']} 5D")
                else:
                    ax.plot(st, [c["S3_std_4D"]["P_ge_2"] for c in r["checkpoints"]], "-^", ms=3, label=f"S3 {r['seed']} 2D std")
                    ax.plot(st, [c["S3_sign_1D"]["P_ge_2"] for c in r["checkpoints"]], "--s", ms=3, label=f"S3 {r['seed']} 1D sign")
                    ax.plot(st, [c["rand_4D_P_ge_2_median"] for c in r["checkpoints"]], ":x", ms=3, label=f"S3 {r['seed']} rand4D")
            ax.set_xlabel("step")
            ax.set_ylabel("P_>=2")
            ax.set_title(f"{grp} Irrep Spectrum")
            ax.legend(fontsize=7)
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


def main() -> int:
    ap = argparse.ArgumentParser(description="Project SPECTRA Sprint 07 Colab GPU Probe D: IRREP-PRISM")
    ap.add_argument("--output-root", type=str, default="")
    ap.add_argument("--max-steps", type=int, default=10000)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    t0 = time.perf_counter()
    root = resolve_project_root(args.output_root or None)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bases = build_irrep_bases()

    if args.dry_run:
        max_steps, acc_every, cube_every, post = 60, 15, 30, 30
        out_dir = root / "results" / "sprint07_colab" / "probe_d_dryrun"
    else:
        max_steps, acc_every, cube_every, post = args.max_steps, 250, 500, 1500
        out_dir = root / "results" / "sprint07_colab" / "probe_d"

    runs = []
    for grp in GROUPS:
        for sd in SEEDS:
            r = run_seed(grp, sd, max_steps, acc_every, cube_every, post, bases, device)
            runs.append(r)
            print(f"[IRREP-PRISM] {grp} seed {sd}: reached={r['reached_step']} persist={r['persistent_step']} "
                  f"final=({r['final_train_acc']:.3f},{r['final_test_acc']:.3f}) ({time.perf_counter()-t0:.1f}s)")

    max_cons = max(c["irrep_conservation_max_rel_err"] for r in runs for c in r["checkpoints"])
    if max_cons > 1e-8:
        raise RuntimeError(f"Irrep conservation violated: {max_cons}")

    sc = score(runs)
    png = out_dir / "irreducible_functional_spectrum.png"
    renderer, fig_err = save_figure(png, runs)
    payload = {
        "project": "Project SPECTRA", "round": "Round 6", "sprint": "Sprint 07",
        "probe": "Probe D Colab GPU (IRREP-PRISM: C6 vs S3)", "dry_run": bool(args.dry_run),
        "timestamp_utc": utc_now_iso(), "device": str(device),
        "max_irrep_conservation_rel_error": max_cons,
        "prediction_scores": sc, "runs": runs,
        "figure_path": str(png), "figure_renderer": renderer, "figure_error": fig_err,
        "runtime_sec": round(time.perf_counter() - t0, 2),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "colab_sprint07_d_results.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"[COLAB-S07-IRREP] Saved -> {out_json} & {png} ({payload['runtime_sec']}s, device={device}, dry_run={args.dry_run}, renderer={renderer}) "
          f"| ConsErr={max_cons:.2e} | P04={sc['R6-P04']['outcome']} | P05={sc['R6-P05']['outcome']} | P06={sc['R6-P06']['outcome']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
