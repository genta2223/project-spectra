"""Project SPECTRA — Sprint 05 (Round 4) scorecard integration: BLOCK-SPECTRA (CPU) + FIBER-SPLIT (Colab T4 GPU).

Generates `results/sprint05/round4_full_scorecard.json` and upserts Sprint 05 anomalies. Strictly `AST assert == 0`.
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


def region(run: dict[str, Any]) -> list[dict[str, Any]]:
    return [c for c in run["checkpoints"] if c["after_generalization"] and c["test_acc"] >= 0.95 and c["fiber_L1"]["Q_fiber"] <= 0.20]


def region_stats(run: dict[str, Any]) -> dict[str, Any]:
    reg = region(run)
    if not reg:
        return {"group": run["group"], "seed": run["seed"], "n_points": 0}
    h2 = [c["H2"] for c in reg if c["H2"] is not None]
    return {
        "group": run["group"], "seed": run["seed"], "n_points": len(reg), "steps": [c["step"] for c in reg],
        "test_acc_mean": round(float(np.mean([c["test_acc"] for c in reg])), 4),
        "Q_fiber_L1": round(float(np.mean([c["fiber_L1"]["Q_fiber"] for c in reg])), 5),
        "P_ge_2": round(float(np.mean([c["P_ge_2"] for c in reg])), 5),
        "E_1": round(float(np.mean([c["E_1"] for c in reg])), 1),
        "E_ge_2": round(float(np.mean([c["E_ge_2"] for c in reg])), 1),
        "H2": round(float(np.mean(h2)), 5) if h2 else None,
    }


def main() -> int:
    blk = json.loads((REPO_ROOT / "results/sprint05/probe_b/sprint05_b_block_spectra.json").read_text(encoding="utf-8"))
    fs = json.loads((REPO_ROOT / "results/sprint05_colab/probe_d/colab_sprint05_d_results.json").read_text(encoding="utf-8"))
    preds = json.loads((REPO_ROOT / "predictions/round4_predictions.json").read_text(encoding="utf-8"))
    if fs.get("dry_run"):
        raise RuntimeError("FIBER-SPLIT results are a dry run.")

    bc = blk["prediction_checks"]
    ps = fs["prediction_scores"]
    stats = [region_stats(r) for r in fs["runs"]]
    group_mean: dict[str, dict[str, float]] = {}
    for g in ("C24", "S4"):
        ss = [s for s in stats if s["group"] == g and s["n_points"] > 0]
        group_mean[g] = {k: round(float(np.mean([s[k] for s in ss])), 5) for k in ("Q_fiber_L1", "P_ge_2", "E_1", "E_ge_2", "H2")} if ss else {}
        group_mean[g]["n_seeds_with_region"] = len(ss)

    p05, p06 = ps["R4-P05"], ps["R4-P06"]
    verdicts = {
        "R4-P01": (bc["R4-P01_M2_matches_S3_D4_within_0p03"]["outcome"], f"M2 curve vs S3/D4 max diff {max(bc['R4-P01_M2_matches_S3_D4_within_0p03']['max_abs_diff_per_budget']):.4f} (<= 0.03)."),
        "R4-P02": (bc["R4-P02_mixed_beats_M2_by_5pct"]["outcome"], "Mixed M2+M2 equals independent copy at every budget (0% improvement): additive."),
        "R4-P03": (bc["R4-P03_M3_over_M2_at_B8_ge_1p5"]["outcome"], f"F_3(8)/F_2(8) = {bc['R4-P03_M3_over_M2_at_B8_ge_1p5']['ratio']} (M3 sits at sqrt(3))."),
        "R4-P04": (ps["R4-P04"]["outcome"], "S4 seed 5302 reached te >= 0.95 at 2 consecutive points (established step 8500); seed 5301 did not (final te 0.799)."),
        "R4-P05": (p05["outcome"], f"Region (te>=0.95 & Q_L1<=0.20): P_ge2 S4 {p05['P_ge_2_S4']:.4f} vs C24 {p05['P_ge_2_C24']:.4f}, difference {p05['difference']:.4f} (>= 0.08; margin thin, S4 = 1 seed / 2 points)."),
        "R4-P06": (p06["outcome"], f"Same region: H2 S4 {p06['H2_S4']:.4f} vs C24 {p06['H2_C24']:.4f}, difference {p06['difference']:.4f} (>= 0.15, H2(S4) < 0.5)."),
    }
    counts: dict[str, int] = {}
    rows = []
    for p in preds["predictions"]:
        o, s = verdicts[p["id"]]
        counts[o] = counts.get(o, 0) + 1
        rows.append({"id": p["id"], "title": p["title"], "threshold": p["threshold"], "outcome": o, "summary": s})

    payload = {
        "project": "Project SPECTRA", "round_id": "SPECTRA-TOT-R4",
        "sprint": "Sprint 05 (BLOCK-SPECTRA CPU + FIBER-SPLIT Colab T4 GPU)",
        "timestamp_utc": utc_now_iso(), "total_predictions": len(rows), "outcome_counts": counts,
        "block_spectra_curves_normalized": blk["curves_normalized"],
        "fiber_split_max_parseval_rel_error": fs["max_parseval_identity_rel_error"],
        "fiber_split_region_definition": "after generalization established, te >= 0.95 points only, Layer-1 Q_fiber <= 0.20",
        "fiber_split_region_per_seed": stats, "fiber_split_region_group_mean_over_seeds": group_mean,
        "fiber_split_run_summaries": [{"group": r["group"], "seed": r["seed"], "generalization_established_step": r["generalization_established_step"],
                                       "early_stopped_at": r["early_stopped_at"], "final_train_acc": r["final_train_acc"], "final_test_acc": r["final_test_acc"]} for r in fs["runs"]],
        "predictions": rows,
    }
    out = save_json(payload, REPO_ROOT / "results/sprint05/round4_full_scorecard.json")

    s4 = next(s for s in stats if s["group"] == "S4" and s["n_points"] > 0)
    upsert_anomaly_jsonl(REPO_ROOT / "anomalies" / "anomaly_registry.jsonl", [
        {
            "id": "ANOM-S05-B-BLOCKSPECTRA-01", "level": "L3", "probe": "Probe B Sprint 05 (BLOCK-SPECTRA)",
            "title": "Non-Abelian Saturation Reduces to the M_2(C) Block: M_2 Matches S3/D4 (<= 0.0042), M_2+M_2 Is Additive, M_3 -> sqrt(3)",
            "summary": f"Normalized curves {blk['curves_normalized']}. Mixed M2+M2 never beats the independent copy (0% at all budgets), "
                       "F_3(B>=2) = 1.73205 = sqrt(3) (consistent with a rank-deficiency of one for the 9-dim M_3 target; may be a local optimum under the 2000-step search).",
        },
        {
            "id": "ANOM-S05-D-FIBERSPLIT-01", "level": "L3", "probe": "Probe D Sprint 05 Colab GPU (FIBER-SPLIT)",
            "title": "C24 vs S4 Separation Under Identical 75% Data: Same Fiber Contraction, Higher-Order Function and Within-Layer Index Differ",
            "summary": f"Region (te>=0.95, Q_L1<=0.20): C24 (seeds 5301/5302) Q {group_mean['C24']['Q_fiber_L1']}, P_ge2 {group_mean['C24']['P_ge_2']}, H2 {group_mean['C24']['H2']}; "
                       f"S4 (seed 5302 only, steps {s4['steps']}) Q {s4['Q_fiber_L1']}, P_ge2 {s4['P_ge_2']}, H2 {s4['H2']}. "
                       "Reservations: S4 stable generalization in 1 of 2 seeds with only 2 region points, and it collapsed at the next point (te 0.347 at step 9500); "
                       "P_ge2 margin 0.085 vs 0.08 threshold; E_>=2 for S4 is 2.5-3x C24.",
        },
    ])
    print(f"[SPECTRA-S05-SCORECARD] Saved -> {out} | Counts={counts}")
    for r in rows:
        print(f"  {r['id']}: {r['outcome']} | {r['summary']}")
    for s in stats:
        print(json.dumps(s))
    print(json.dumps(group_mean))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
