"""Project SPECTRA — Sprint 03 (Round 2) scorecard integration: GEO-ATLAS (CPU) + HEAD-UNIVERSALITY (Colab T4 GPU).

Generates `results/sprint03/round2_full_scorecard.json` and upserts Sprint 03 anomalies. Strictly `AST assert == 0`.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.spectra_audit import save_json, upsert_anomaly_jsonl, utc_now_iso


def window_stats(run: dict[str, Any], win: dict[str, Any]) -> dict[str, Any]:
    """Absolute E_>=2 and P_2 layer split averaged over memorization vs generalized grid windows."""
    grid = [c for c in run["checkpoints"] if c["on_500_grid"]]
    mem = [c for c in grid if c["step"] in win["memorization_steps"]]
    gen = [c for c in grid if c["step"] >= win["generalized_from_step"]]

    def avg(cs: list[dict[str, Any]], f: Any) -> float:
        return float(np.mean([f(c) for c in cs]))

    return {
        "seed": run["seed"],
        "memorization_steps": win["memorization_steps"],
        "generalized_from_step": win["generalized_from_step"],
        "P_ge_2_mem": win["P_ge_2_mem"],
        "P_ge_2_gen": win["P_ge_2_gen"],
        "Delta_P_ge_2": win["Delta_P_ge_2"],
        "E_1_mem": win["E_1_mem"],
        "E_1_gen": win["E_1_gen"],
        "E_1_ratio": win["E_1_ratio_gen_over_mem"],
        "E_ge_2_mem": round(avg(mem, lambda c: c["E_ge_2"]), 2),
        "E_ge_2_gen": round(avg(gen, lambda c: c["E_ge_2"]), 2),
        "E_ge_2_ratio": round(avg(gen, lambda c: c["E_ge_2"]) / avg(mem, lambda c: c["E_ge_2"]), 4),
        "P2_split_step0": grid[0]["P2_split"],
        "P2_split_mem": {k: round(avg(mem, lambda c, k=k: c["P2_split"][k]), 4) for k in grid[0]["P2_split"]},
        "P2_split_gen": {k: round(avg(gen, lambda c, k=k: c["P2_split"][k]), 4) for k in grid[0]["P2_split"]},
        "P2_split_final": grid[-1]["P2_split"],
    }


def main() -> int:
    geo = json.loads((REPO_ROOT / "results/sprint03/probe_c/sprint03_c_geo_atlas.json").read_text(encoding="utf-8"))
    hu = json.loads((REPO_ROOT / "results/sprint03_colab/probe_d/colab_sprint03_d_results.json").read_text(encoding="utf-8"))
    preds = json.loads((REPO_ROOT / "predictions/round2_predictions.json").read_text(encoding="utf-8"))
    if hu.get("dry_run"):
        raise RuntimeError("HEAD-UNIVERSALITY results are a dry run.")

    gc = geo["prediction_checks"]
    ps = hu["prediction_scores"]
    runs = {r["seed"]: r for r in hu["multiplication_runs"]}
    mul = [window_stats(runs[w["seed"]], w) for w in ps["mul_phase_windows"]]
    evs = ps["R2-P06"]["events"]
    add_ref = [{"seed": r["seed"], **{k: r["phase_windows"].get(k) for k in ("Delta_P_ge_2", "E_1_ratio_gen_over_mem")}}
               for r in hu["addition_reference_sprint02"]["runs"] if r["task"] == "add"]

    verdicts = {
        "R2-P01": (gc["R2-P01_fixed_eps_delta_flip_10pct"]["outcome"],
                   "Fixed epsilon: Delta=0 favors Euclidean (G=-0.250) while Delta>=0.05 favors Poincare (G up to +0.515) in all 4 epsilon columns (3-split means)."),
        "R2-P02": (gc["R2-P02_fixed_delta_eps_flip_10pct"]["outcome"],
                   "Fixed Delta=0.15: eps=0.055 G=-0.187 vs eps=0.075/0.100 G=+0.226/+0.426."),
        "R2-P03": (gc["R2-P03_poincare_20pct_all_3_splits"]["outcome"],
                   "No condition has per-split G >= 0.20 on all 3 splits (split variance very large, e.g. Delta=0: -0.54/-1.15/+0.40)."),
        "R2-P04": (ps["R2-P04"]["outcome"],
                   "Multiplication Delta P_ge2 (mem -> gen) = " + ", ".join(f"{m['seed']}: {m['P_ge_2_mem']:.4f}->{m['P_ge_2_gen']:.4f} ({m['Delta_P_ge_2']:+.4f})" for m in mul)),
        "R2-P05": (ps["R2-P05"]["outcome"],
                   "E_1 gen/mem = " + ", ".join(f"{m['seed']}: {m['E_1_ratio']:.2f}x" for m in mul)
                   + "; absolute E_>=2 gen/mem = " + ", ".join(f"{m['seed']}: {m['E_ge_2_ratio']:.2f}x" for m in mul)),
        "R2-P06": (ps["R2-P06"]["outcome"],
                   f"{len(evs)} post-generalization Slingshots; cos(V_1 pre, recovery) = "
                   + ", ".join(f"{e['seed']}@{e['dip_step']}: {e['M1_cos_pre_vs_recovery']:.4f}" for e in evs) + " (all < 0.90; max 0.892)"),
    }
    counts: dict[str, int] = {}
    rows = []
    for p in preds["predictions"]:
        o, s = verdicts[p["id"]]
        counts[o] = counts.get(o, 0) + 1
        rows.append({"id": p["id"], "title": p["title"], "threshold": p["threshold"], "outcome": o, "summary": s})

    payload = {
        "project": "Project SPECTRA",
        "round_id": "SPECTRA-TOT-R2",
        "sprint": "Sprint 03 (GEO-ATLAS CPU + HEAD-UNIVERSALITY Colab T4 GPU)",
        "timestamp_utc": utc_now_iso(),
        "total_predictions": len(rows),
        "outcome_counts": counts,
        "head_universality_max_parseval_rel_error": hu["max_parseval_identity_rel_error"],
        "multiplication_window_stats": mul,
        "addition_reference_windows": add_ref,
        "post_generalization_slingshots": evs,
        "predictions": rows,
    }
    out = save_json(payload, REPO_ROOT / "results/sprint03/round2_full_scorecard.json")

    upsert_anomaly_jsonl(REPO_ROOT / "anomalies" / "anomaly_registry.jsonl", [
        {
            "id": "ANOM-S03-D-UNIVERSALITY-01",
            "level": "L3",
            "probe": "Probe D Sprint 03 Colab GPU (HEAD-UNIVERSALITY)",
            "title": "Functional Re-Additivization Reproduces on (a*b) mod 53 — Driven by E_1 Growth, Not E_>=2 Loss",
            "summary": "Multiplication P_ge2 " + "; ".join(f"seed {m['seed']}: {m['P_ge_2_mem']:.3f}->{m['P_ge_2_gen']:.3f}, E_1 x{m['E_1_ratio']:.2f}, E_>=2 x{m['E_ge_2_ratio']:.2f}" for m in mul)
                       + ". Matches addition (dP -0.13..-0.18, E_1 x2.2-3.3). The fractional collapse is mainly first-order amplification; absolute higher-order energy stays roughly flat.",
        },
        {
            "id": "ANOM-S03-D-UNIVERSALITY-02",
            "level": "L2",
            "probe": "Probe D Sprint 03 Colab GPU (HEAD-UNIVERSALITY)",
            "title": "First-Order Walsh Direction V_1 Rotates Across Post-Generalization Slingshots (cos 0.78-0.89 < 0.90)",
            "summary": "; ".join(f"seed {e['seed']} dip@{e['dip_step']} te {e['test_acc_pre_dip_rec']}: cos(pre,dip)={e['M1_cos_pre_vs_dip']:.3f}, cos(pre,rec)={e['M1_cos_pre_vs_recovery']:.3f}" for e in evs)
                       + ". Test accuracy fully recovers while the additive head-effect direction does not return (R2-P06 FALSIFIED).",
        },
        {
            "id": "ANOM-S03-C-GEOATLAS-01",
            "level": "L1",
            "probe": "Probe C Sprint 03 (GEO-ATLAS)",
            "title": "Decoupled Delta x Epsilon Atlas: Mean Preference Flips (P01/P02 CONFIRMED) but Split Variance Prevents Robust Poincare Claim (P03 FALSIFIED)",
            "summary": "Common pairs 35 (13 nodes; 3 sparse eps=0.022 conditions excluded), 3 splits of 27/8. Delta=0 -> Euclidean (G=-0.25), Delta>=0.05 -> Poincare (G up to +0.515), "
                       "but per-split G ranges e.g. -1.15..+0.40; reservation: flips are mean-level, not split-robust.",
        },
    ])

    print(f"[SPECTRA-S03-SCORECARD] Saved -> {out} | Counts={counts}")
    for r in rows:
        print(f"  {r['id']}: {r['outcome']} | {r['summary']}")
    for m in mul:
        print(json.dumps(m))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
