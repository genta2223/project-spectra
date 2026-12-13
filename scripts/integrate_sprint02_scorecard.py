"""Project SPECTRA — Sprint 02 (Round 1-R) scorecard integration: GEO-MORPH (CPU) + HEAD-SPECTRUM (Colab T4 GPU).

Generates `results/sprint02/round1r_full_scorecard.json` and upserts Sprint 02 anomalies.
Strictly complies with `AST assert == 0`.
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

KEY_STEPS = [0, 500, 1000, 1500, 2000, 2500, 4000, 7000, 10000]


def spectrum_row(c: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": int(c["step"]),
        "train_acc": c["train_acc"],
        "test_acc": c["test_acc"],
        "P_1": c["P_1"],
        "P_2": c["P_2"],
        "P_3": c["P_3"],
        "P_4_to_8": c["P_4_to_8"],
        "P_ge_2": c["P_ge_2"],
    }


def main() -> int:
    geo = json.loads((REPO_ROOT / "results/sprint02/probe_c/sprint02_c_geo_morph.json").read_text(encoding="utf-8"))
    hs = json.loads((REPO_ROOT / "results/sprint02_colab/probe_d/colab_sprint02_d_results.json").read_text(encoding="utf-8"))
    preds = json.loads((REPO_ROOT / "predictions/round1r_predictions.json").read_text(encoding="utf-8"))
    if hs.get("dry_run"):
        raise RuntimeError("HEAD-SPECTRUM results are a dry run; production Colab results required.")

    gc = geo["prediction_checks"]
    ps = hs["prediction_scores"]
    p01 = gc["R1R-P01_delta010_tree_beats_euc_15pct_fixed_pairs"]
    p02 = gc["R1R-P02_adjacent_nonzero_deltas_tree_beats_euc"]
    p03 = gc["R1R-P03_intermediate_poincare_or_2plus_switches"]
    shifts = ps["unshuffled_per_seed_shifts"]
    sh_win = ps["shuffled_control_window_P_ge_2"]

    verdicts = {
        "R1R-P01": ("CONFIRMED" if p01["passed"] else "FALSIFIED",
                    f"Delta=0.10 Tree vs Euclidean held-out gain = {p01['delta010_tree_rel_improvement']*100:.1f}% (threshold >= +15%) on N=12 fixed common pairs."),
        "R1R-P02": ("CONFIRMED" if p02["passed"] else "FALSIFIED",
                    f"Adjacent non-zero Delta windows with Tree < Euclidean = {p02['adjacent_winning_pair_count']} (Tree stress 0.96-1.71 at every Delta)."),
        "R1R-P03": ("CONFIRMED" if p03["passed"] else "FALSIFIED",
                    f"Poincare_2D wins 9/10 Deltas (7 intermediate: {p03['intermediate_poincare_winning_deltas']}); winner switches = {p03['total_winner_switches']} (Euclidean re-entry at Delta=0.075)."),
        "R1R-P04": (ps["R1R-P04"]["outcome"],
                    "Delta P_ge2 (pre 500-1500 -> post 4000-10000) = " + ", ".join(f"{s['seed']}: {s['Delta_P_ge_2']:+.4f}" for s in shifts)
                    + f"; {ps['R1R-P04']['same_direction_ge_0p10_seed_count']}/3 seeds same direction (DECREASE) with |dP| >= 0.10."),
        "R1R-P05": (ps["R1R-P05"]["outcome"],
                    f"Shuffled control |Delta P_ge2| = {sh_win['abs_Delta_P_ge_2']:.4f} (INCREASE {sh_win['pre_500_1500']:.4f} -> {sh_win['post_4000_10000']:.4f}); ratios "
                    + ", ".join(f"{s['seed']}: {s['ratio_over_shuffled_abs_delta']:.2f}x" for s in shifts)
                    + f" -> {ps['R1R-P05']['seeds_exceeding_2x_shuffled_count']}/3 seeds >= 2x."),
        "R1R-P06": (ps["R1R-P06"]["outcome"],
                    f"{ps['R1R-P06']['observed_slingshot_events_count']} Slingshot events observed; max |Delta P_ge2| = {ps['R1R-P06']['max_slingshot_abs_Delta_P_ge_2']:.4f} "
                    "(Seed 5300 step 500->1000: 0.3250 -> 0.0701; Seed 5302 step 500->750: 0.2780 -> 0.0732). Only early-phase events exceed 0.10; late post-grok slingshots stay <= 0.03."),
    }

    rows: list[dict[str, Any]] = []
    counts = {"CONFIRMED": 0, "PARTIALLY_CONFIRMED": 0, "FALSIFIED": 0, "NOT_TESTED": 0}
    for p in preds["predictions"]:
        pid = str(p["id"])
        outcome, summary = verdicts[pid]
        counts[outcome] = counts.get(outcome, 0) + 1
        rows.append({"id": pid, "title": p.get("title", ""), "threshold": p.get("threshold", ""), "outcome": outcome, "summary": summary})

    trajectories: dict[str, list[dict[str, Any]]] = {}
    for run in hs["unshuffled_runs"] + [hs["shuffled_control_run"]]:
        trajectories[str(run["seed"])] = [spectrum_row(c) for c in run["checkpoints"] if int(c["step"]) in KEY_STEPS]

    payload = {
        "project": "Project SPECTRA",
        "round_id": "SPECTRA-TOT-R1R",
        "sprint": "Sprint 02 (GEO-MORPH CPU + HEAD-SPECTRUM Colab T4 GPU)",
        "timestamp_utc": utc_now_iso(),
        "total_predictions": len(rows),
        "outcome_counts": counts,
        "head_spectrum_max_parseval_rel_error": hs["max_parseval_identity_rel_error"],
        "head_spectrum_key_step_trajectories": trajectories,
        "head_spectrum_slingshot_events": ps["R1R-P06"]["events"],
        "predictions": rows,
    }
    out = save_json(payload, REPO_ROOT / "results/sprint02/round1r_full_scorecard.json")

    upsert_anomaly_jsonl(
        REPO_ROOT / "anomalies" / "anomaly_registry.jsonl",
        [
            {
                "id": "ANOM-S02-C-GEOMORPH-01",
                "level": "L2",
                "probe": "Probe C Sprint 02 (GEO-MORPH)",
                "title": "Fixed-Pair Control Dissolves Sprint 01-R Tree Advantage; Poincare_2D Wins 9/10 Quantization Steps with Euclidean Re-Entry at Delta=0.075",
                "summary": (
                    "On N=12 common pairs (9 nodes, fixed 7/5 split) across Delta in [0,0.5], Tree_Metric stress 0.96-1.71 never beats Euclidean (P01/P02 FALSIFIED: "
                    "Sprint 01-R Tree win was a reachable-pair attrition confounder). Poincare_2D wins 9/10 (0.1128 vs 0.3866 at Delta=0.15, -70.8%), with a single "
                    "Euclidean re-entry at Delta=0.075 (0.2472 vs 0.3753) -> 2 switches (P03 CONFIRMED). Caveat: only 5 holdout pairs; Delta=0.10 margin 0.0002."
                ),
            },
            {
                "id": "ANOM-S02-D-HEADSPECTRUM-01",
                "level": "L3",
                "probe": "Probe D Sprint 02 Colab GPU (HEAD-SPECTRUM)",
                "title": "Grokking Collapses Higher-Order Head Interaction Energy (P_ge2 -0.14..-0.18, 3/3 seeds) While Shuffled Control Rises (+0.062); Slingshot Dips Reset Spectrum",
                "summary": (
                    "Exact 256-mask Walsh-Fourier spectra (Parseval err 3.62e-16): memorization-phase P_ge2 0.205-0.238 falls to 0.059-0.072 after grokking in all 3 seeds "
                    "(2.20x-2.87x shuffled |dP|), i.e. grokked circuits become near-additive (P_1 ~0.92-0.94) — opposite sign to shuffled memorization (0.154 -> 0.217, "
                    "P_2 up to 0.216). 11 Slingshot events: early dips (Seed 5300 step 1000, Seed 5302 step 750) crash P_ge2 by 0.25/0.20 to the step-0 init level (~0.07)."
                ),
            },
        ],
    )

    print(f"[SPECTRA-S02-SCORECARD] Saved -> {out} | Counts={counts}")
    for r in rows:
        print(f"  {r['id']}: {r['outcome']} | {r['summary']}")
    for seed, traj in trajectories.items():
        print(f"seed {seed}")
        for t in traj:
            print(f"  step {t['step']:>5} tr={t['train_acc']:.3f} te={t['test_acc']:.3f} P1={t['P_1']:.4f} P2={t['P_2']:.4f} P3={t['P_3']:.4f} P4-8={t['P_4_to_8']:.4f} Pge2={t['P_ge_2']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
