"""Project SPECTRA — Sprint 04 (Round 3) scorecard integration: ALGEBRA-TWINS (CPU) + FIBER-PRISM (Colab T4 GPU).

Generates `results/sprint04/round3_full_scorecard.json` and upserts Sprint 04 anomalies. Strictly `AST assert == 0`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.spectra_audit import save_json, upsert_anomaly_jsonl, utc_now_iso

KEY_STEPS = [0, 500, 1000, 2000, 4000, 6000, 8000, 10000]


def main() -> int:
    alg = json.loads((REPO_ROOT / "results/sprint04/probe_b/sprint04_b_algebra_twins.json").read_text(encoding="utf-8"))
    fp = json.loads((REPO_ROOT / "results/sprint04_colab/probe_d/colab_sprint04_d_results.json").read_text(encoding="utf-8"))
    preds = json.loads((REPO_ROOT / "predictions/round3_predictions.json").read_text(encoding="utf-8"))
    if fp.get("dry_run"):
        raise RuntimeError("FIBER-PRISM results are a dry run.")

    ac = alg["prediction_checks"]
    ps = fp["prediction_scores"]
    et = alg["error_table"]
    n_of = {"S3": 6, "D4": 8}
    sqrt_n_curve = {g: {b: round(math.sqrt(n_of[g]) * float(et[g][b]), 5) for b in et[g]} for g in n_of}
    win = {(w["group"], w["seed"]): w for w in ps["phase_windows"]}

    verdicts = {
        "R3-P01": (ac["R3-P01_singular_values_1_over_sqrt_n"]["outcome"], "All mode singular values = 1/sqrt(n) within 1.1e-16 for C6, S3, C8, D4."),
        "R3-P02": (ac["R3-P02_abelian_exact_nonabelian_ge_0p05"]["outcome"],
                   f"B=1: C6 {et['C6']['1']:.1e}, C8 {et['C8']['1']:.1e} (explicit DFT) vs S3 {et['S3']['1']:.4f}, D4 {et['D4']['1']:.4f}."),
        "R3-P03": (ac["R3-P03_nonabelian_30pct_reduction_B1_to_B8"]["outcome"],
                   f"B1->B8 reduction S3 {alg['nonabelian_reduction_B1_to_B8']['S3']*100:.1f}%, D4 {alg['nonabelian_reduction_B1_to_B8']['D4']*100:.1f}% (< 30%); sqrt(n) E_B -> {sqrt_n_curve['S3']['8']}, {sqrt_n_curve['D4']['8']}."),
        "R3-P04": (ps["R3-P04"]["outcome"], "S4 did not generalize in either seed (final test acc 0.0376 / 0.0376 at train_frac 0.40)."),
        "R3-P05": (ps["R3-P05"]["outcome"],
                   f"C24 Layer-1 Q_fiber dropped {win[('C24', 5300)]['Q_fiber_L1_rel_change']*100:.1f}% / {win[('C24', 5301)]['Q_fiber_L1_rel_change']*100:.1f}% (both >= 30%), but S4 has no generalized run -> requires both groups."),
        "R3-P06": (ps["R3-P06"]["outcome"], "Requires generalized runs in both groups; S4 none."),
    }
    counts: dict[str, int] = {}
    rows = []
    for p in preds["predictions"]:
        o, s = verdicts[p["id"]]
        counts[o] = counts.get(o, 0) + 1
        rows.append({"id": p["id"], "title": p["title"], "threshold": p["threshold"], "outcome": o, "summary": s})

    traj = {}
    for r in fp["runs"]:
        traj[f"{r['group']}_{r['seed']}"] = [
            {"step": c["step"], "train_acc": c["train_acc"], "test_acc": c["test_acc"], "P_ge_2": c["P_ge_2"], "E_1": c["E_1"],
             "E_2_cross": c["E_2_cross"], "E_2_within": c["E_2_within"], "R_horizontal": c["R_horizontal"],
             "Q_fiber_L0": c["fiber_L0"]["Q_fiber"], "Q_fiber_L1": c["fiber_L1"]["Q_fiber"], "Q_fiber_L1_shuf": c["fiber_L1"]["Q_fiber_shuf"],
             "H_fiber_L0": c["fiber_L0"]["H_fiber"], "H_fiber_L1": c["fiber_L1"]["H_fiber"]}
            for c in r["checkpoints"] if c["step"] in KEY_STEPS
        ]

    payload = {
        "project": "Project SPECTRA", "round_id": "SPECTRA-TOT-R3",
        "sprint": "Sprint 04 (ALGEBRA-TWINS CPU + FIBER-PRISM Colab T4 GPU)",
        "timestamp_utc": utc_now_iso(), "total_predictions": len(rows), "outcome_counts": counts,
        "algebra_twins_error_table": et, "algebra_twins_sqrt_n_scaled_nonabelian": sqrt_n_curve,
        "fiber_prism_max_parseval_rel_error": fp["max_parseval_identity_rel_error"],
        "fiber_prism_phase_windows": ps["phase_windows"], "fiber_prism_key_step_trajectories": traj,
        "predictions": rows,
    }
    out = save_json(payload, REPO_ROOT / "results/sprint04/round3_full_scorecard.json")

    c0, c1 = win[("C24", 5300)], win[("C24", 5301)]
    upsert_anomaly_jsonl(REPO_ROOT / "anomalies" / "anomaly_registry.jsonl", [
        {
            "id": "ANOM-S04-B-ALGEBRATWINS-01", "level": "L2", "probe": "Probe B Sprint 04 (ALGEBRA-TWINS)",
            "title": "Non-Abelian Group Tensors Saturate at sqrt(n) E_B -> 1 (One Unreachable Diagonal Slot; M_2(C) Block Degeneration Curve)",
            "summary": f"sqrt(n) E_B for B=1,2,4,8: S3 {list(sqrt_n_curve['S3'].values())}, D4 {list(sqrt_n_curve['D4'].values())}; abelian C6/C8 exact (<= 5e-15) via DFT. "
                       "Both non-abelian curves converge to 1, consistent with the single M_2(C) block costing exactly one diagonal slot (numerical, unproven).",
        },
        {
            "id": "ANOM-S04-D-FIBERPRISM-01", "level": "L2", "probe": "Probe D Sprint 04 Colab GPU (FIBER-PRISM)",
            "title": "C24 Fiber Contraction (Layer-1 Q_fiber -75%/-81%) Without Strong Re-Additivization; S4 Fails to Generalize at 40% Data",
            "summary": f"C24 seeds 5300/5301 generalized from steps {c0['generalized_from_step']}/{c1['generalized_from_step']}; Layer-1 Q_fiber {c0['Q_fiber_L1_mem']}->{c0['Q_fiber_L1_gen']}, "
                       f"{c1['Q_fiber_L1_mem']}->{c1['Q_fiber_L1_gen']} (shuffled baseline ~0.93); P_ge2 change only {c0['Delta_P_ge_2']}/{c1['Delta_P_ge_2']} (vs -0.14..-0.18 on mod 53). "
                       "C24 seed 5300 R_horizontal explodes (mean 962) as E_2,cross collapses toward 0 during late instability (te 0.67-0.92). "
                       "S4 memorized (train 0.76-1.0) but test acc stayed ~0.04 for 10k steps; Layer-1 Q_fiber only 0.93 -> 0.78-0.84.",
        },
    ])
    print(f"[SPECTRA-S04-SCORECARD] Saved -> {out} | Counts={counts}")
    for r in rows:
        print(f"  {r['id']}: {r['outcome']} | {r['summary']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
