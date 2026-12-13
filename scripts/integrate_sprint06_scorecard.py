"""Project SPECTRA — Sprint 06 (Round 5) scorecard integration: BORDER-SPECTRA (CPU) + COMMUTATOR-SPECTRUM (Colab T4 GPU).

Generates `results/sprint06/round5_full_scorecard.json` and upserts Sprint 06 anomalies. Strictly `AST assert == 0`.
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
    bs = json.loads((REPO_ROOT / "results/sprint06/probe_b/sprint06_b_border_spectra.json").read_text(encoding="utf-8"))
    cs = json.loads((REPO_ROOT / "results/sprint06_colab/probe_d/colab_sprint06_d_results.json").read_text(encoding="utf-8"))
    preds = json.loads((REPO_ROOT / "predictions/round5_predictions.json").read_text(encoding="utf-8"))
    if cs.get("dry_run"):
        raise RuntimeError("COMMUTATOR-SPECTRUM results are a dry run.")

    bc = bs["prediction_checks"]
    ps = cs["prediction_scores"]
    b4 = {str(int(r["budget"])): round(r["B4_g2"], 4) for r in bs["m2_new_budgets"]}
    reg0 = ps["per_seed_region"][0]

    verdicts = {
        "R5-P01": (bc["R5-P01_M2_B4_g2_in_3p2_4p8_at_B12_B16"]["outcome"],
                   f"B^4 (F_2(B)^2 - 1) at B=8,12,16: {b4['8']} -> {b4['12']} -> {b4['16']} (converges to 4.000, in [3.2, 4.8])."),
        "R5-P02": (bc["R5-P02_M3_below_1p60_via_explicit_7slot"]["outcome"],
                   "No explicit literature border-subrank-7 construction implemented/verified; supplementary I_7 <= M_3 search found exact_restriction_found=false."),
        "R5-P03": (bc["R5-P03_M3_7slot_reaches_sqrt2_plus_0p05"]["outcome"],
                   "Same as R5-P02."),
        "R5-P04": (ps["R5-P04"]["outcome"],
                   "Seed 5303 reached 2-consec te >= 0.95 at step 11500 but not 5-consec (persist=None, final te 0.9236); seed 5304 did not reach."),
        "R5-P05": (ps["R5-P05"]["outcome"],
                   f"Seed 5303 (te>=0.95 & Q_L1<=0.20, 2 pts): P_ge2(z_anti)={reg0['P_ge_2_anti']:.4f} vs P_ge2(z_sym)={reg0['P_ge_2_sym']:.4f}, diff={reg0['diff_P_ge_2']:+.4f} (< 0.08)."),
        "R5-P06": (ps["R5-P06"]["outcome"],
                   f"Seed 5303 same region: H2(z_sym)={reg0['H2_sym']:.4f} vs H2(z_anti)={reg0['H2_anti']:.4f}, diff={reg0['diff_H2']:+.4f} (opposite sign to >= +0.15)."),
    }

    counts: dict[str, int] = {}
    rows = []
    for p in preds["predictions"]:
        o, s = verdicts[p["id"]]
        counts[o] = counts.get(o, 0) + 1
        rows.append({"id": p["id"], "title": p["title"], "threshold": p["threshold"], "outcome": o, "summary": s})

    payload = {
        "project": "Project SPECTRA",
        "round_id": "SPECTRA-TOT-R5",
        "sprint": "Sprint 06 (BORDER-SPECTRA CPU + COMMUTATOR-SPECTRUM Colab T4 GPU)",
        "timestamp_utc": utc_now_iso(),
        "total_predictions": len(rows),
        "outcome_counts": counts,
        "border_spectra_m2_B4_g2": b4,
        "commutator_max_orth_rel_error": cs["max_orthogonal_conservation_rel_error"],
        "commutator_per_seed_region": ps["per_seed_region"],
        "predictions": rows,
    }
    out = save_json(payload, REPO_ROOT / "results/sprint06/round5_full_scorecard.json")

    upsert_anomaly_jsonl(REPO_ROOT / "anomalies" / "anomaly_registry.jsonl", [
        {
            "id": "ANOM-S06-B-BORDERSPECTRA-01",
            "level": "L3",
            "probe": "Probe B Sprint 06 (BORDER-SPECTRA)",
            "title": "M_2 Residual Error-Squared Converges to 4/B^4: B^4(F_2(B)^2 - 1) = 3.9887 -> 3.9983 -> 4.0002 at B=8,12,16",
            "summary": "F_2(B)^2 ~ 1 + 4/B^4 confirmed to 4 significant digits at B=16 (R5-P01 CONFIRMED). M_3 explicit 7-slot construction NOT_TESTED.",
        },
        {
            "id": "ANOM-S06-D-COMMUTATOR-01",
            "level": "L2",
            "probe": "Probe D Sprint 06 Colab GPU (COMMUTATOR-SPECTRUM)",
            "title": "S4 Exchange Spectroscopy: z_sym Surges to Join z_anti at Generalization (Falsifying P05)",
            "summary": (
                f"OrthErr={cs['max_orthogonal_conservation_rel_error']:.2e}. In seed 5303, before generalization z_anti P_ge2 (0.40-0.47) > z_sym (0.18-0.31), "
                f"but at generalization (steps 11000-11500) z_sym P_ge2 surges to 0.334-0.450 (region mean 0.392 vs z_anti 0.433, diff +0.040 < 0.08). "
                "Both commuting and non-commuting pairs on the exchange-closed subset reach P_ge2 ~ 0.41-0.49."
            ),
        },
    ])
    print(f"[SPECTRA-S06-SCORECARD] Saved -> {out} | Counts={counts}")
    for r in rows:
        print(f"  {r['id']}: {r['outcome']} | {r['summary']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
