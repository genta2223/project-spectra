"""Project SPECTRA — Sprint 07 (Round 6) scorecard integration: DEGENERATION-COMPILER (CPU) + IRREP-PRISM (Colab T4 GPU).

Generates `results/sprint07/round6_full_scorecard.json` and upserts Sprint 07 anomalies. Strictly `AST assert == 0`.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.spectra_audit import save_json, upsert_anomaly_jsonl, utc_now_iso


def main() -> int:
    deg = json.loads((REPO_ROOT / "results/sprint07/probe_b/sprint07_b_degeneration_compiler.json").read_text(encoding="utf-8"))
    irr = json.loads((REPO_ROOT / "results/sprint07_colab/probe_d/colab_sprint07_d_results.json").read_text(encoding="utf-8"))
    preds = json.loads((REPO_ROOT / "predictions/round6_predictions.json").read_text(encoding="utf-8"))
    if irr.get("dry_run"):
        raise RuntimeError("IRREP-PRISM results are a dry run.")

    dc = deg["prediction_checks"]
    ps = irr["prediction_scores"]
    verdicts = {
        "R6-P01": (dc["R6-P01_M2_B4_F2_minus_1_eq_4"]["outcome"],
                   f"M_2 explicit quadratic-weight construction: rel_err <= {max(dc['R6-P01_M2_B4_F2_minus_1_eq_4']['rel_errs'].values()):.2e} (B=4,8,16)."),
        "R6-P02": (dc["R6-P02_M3_7slot_reaches_sqrt2_plus_0p05"]["outcome"],
                   f"M_3 explicit 7-slot construction reaches error {dc['R6-P02_M3_7slot_reaches_sqrt2_plus_0p05']['min_error_B_le_1024']} at B=1024 (<= 1.4642)."),
        "R6-P03": (dc["R6-P03_LP_improves_gamma_20pct"]["outcome"],
                   f"LP on fixed 7-slot support gives gamma={dc['R6-P03_LP_improves_gamma_20pct']['gamma']}, alpha={dc['R6-P03_LP_improves_gamma_20pct']['alpha']} (already optimal)."),
        "R6-P04": (ps["R6-P04"]["outcome"], "All 4 runs (C6: te=0.500/0.333, S3: te=0.167/0.167) failed to generalize at 24 train examples."),
        "R6-P05": (ps["R6-P05"]["outcome"], "No S3 persistent generalization run."),
        "R6-P06": (ps["R6-P06"]["outcome"], "No S3 persistent generalization run."),
    }

    counts: dict[str, int] = {}
    rows = []
    for p in preds["predictions"]:
        o, s = verdicts[p["id"]]
        counts[o] = counts.get(o, 0) + 1
        rows.append({"id": p["id"], "title": p["title"], "threshold": p["threshold"], "outcome": o, "summary": s})

    payload = {
        "project": "Project SPECTRA",
        "round_id": "SPECTRA-TOT-R6",
        "sprint": "Sprint 07 (DEGENERATION-COMPILER CPU + IRREP-PRISM Colab T4 GPU)",
        "timestamp_utc": utc_now_iso(),
        "total_predictions": len(rows),
        "outcome_counts": counts,
        "irrep_prism_max_cons_rel_error": irr["max_irrep_conservation_rel_error"],
        "irrep_prism_runs": [{"group": r["group"], "seed": r["seed"], "final_train_acc": r["final_train_acc"],
                              "final_test_acc": r["final_test_acc"], "reached": r["reached_step"], "persistent": r["persistent_step"]}
                             for r in irr["runs"]],
        "predictions": rows,
    }
    out = save_json(payload, REPO_ROOT / "results/sprint07/round6_full_scorecard.json")

    upsert_anomaly_jsonl(REPO_ROOT / "anomalies" / "anomaly_registry.jsonl", [
        {
            "id": "ANOM-S07-B-DEGCOMPILER-01", "level": "L3", "probe": "Probe B Sprint 07 (DEGENERATION-COMPILER)",
            "title": "Asset Confirmed: M_2 B^4(F^2-1)=4 (rel<=1.42e-14), M_3 7-slot reaches 1.444014 at B=1024, LP optimal gamma=3.0",
            "summary": "Explicit quadratic-weight construction and LP optimality verified on fixed 7-slot support.",
        },
        {
            "id": "ANOM-S07-D-IRREPPRISM-01", "level": "L1", "probe": "Probe D Sprint 07 Colab GPU (IRREP-PRISM)",
            "title": "Retreat Trigger: Order-6 C6/S3 (24 train examples) Fail to Generalize (S3=0.167, C6=0.500/0.333)",
            "summary": f"ConsErr={irr['max_irrep_conservation_rel_error']:.2e}. All 4 runs memorized train (1.000) without generalizing; group-operation track placed on HOLD.",
        },
    ])
    print(f"[SPECTRA-S07-SCORECARD] Saved -> {out} | Counts={counts}")
    for r in rows:
        print(f"  {r['id']}: {r['outcome']} | {r['summary']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
