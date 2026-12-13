"""Project SPECTRA — Sprint 04 S4 revenge (train_frac 0.65, 20k steps) summary + anomaly registration.

Writes `results/sprint04/s4_revenge_summary.json`. Strictly `AST assert == 0`.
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


def metrics(cs: list[dict[str, Any]]) -> dict[str, Any]:
    def m(f: Any) -> float:
        return float(np.mean([f(c) for c in cs]))

    return {
        "steps": [c["step"] for c in cs] if len(cs) <= 3 else f"{len(cs)} checkpoints ({cs[0]['step']}..{cs[-1]['step']})",
        "test_acc": round(m(lambda c: c["test_acc"]), 4),
        "Q_fiber_L1": round(m(lambda c: c["fiber_L1"]["Q_fiber"]), 4),
        "P_ge_2": round(m(lambda c: c["P_ge_2"]), 4),
        "E_1": float(f"{m(lambda c: c['E_1']):.4e}"),
        "E_ge_2": float(f"{m(lambda c: c['E_ge_2']):.4e}"),
        "within_frac_E2": round(m(lambda c: c["E_2_within"] / max(c["E_2_within"] + c["E_2_cross"], 1e-30)), 4),
        "H_fiber_L1": round(m(lambda c: c["fiber_L1"]["H_fiber"]), 4),
    }


def main() -> int:
    d = json.loads((REPO_ROOT / "results/sprint04_colab/probe_d_s4_revenge/colab_sprint04_d_results.json").read_text(encoding="utf-8"))
    base = json.loads((REPO_ROOT / "results/sprint04/round3_full_scorecard.json").read_text(encoding="utf-8"))
    if d.get("dry_run"):
        raise RuntimeError("S4 revenge results are a dry run.")
    wins = {w["seed"]: w for w in d["prediction_scores"]["phase_windows"]}
    per_seed = []
    for r in d["runs"]:
        cks = r["checkpoints"]
        mem = [c for c in cks if c["step"] in wins[r["seed"]]["memorization_steps"]]
        peak = max(cks, key=lambda c: (c["test_acc"], -c["step"]))
        late = [c for c in cks if c["step"] >= 15000]
        per_seed.append({
            "seed": r["seed"],
            "generalized_by_rule": wins[r["seed"]]["generalized_from_step"] is not None,
            "peak_step": peak["step"],
            "phases": {"init": metrics([cks[0]]), "memorization_mean": metrics(mem), "peak": metrics([peak]),
                       "final": metrics([cks[-1]]), "late_15000_20000_mean": metrics(late)},
        })
    c24 = [w for w in base["fiber_prism_phase_windows"] if w["group"] == "C24"]
    payload = {
        "project": "Project SPECTRA", "sprint": "Sprint 04", "run": "FIBER-PRISM S4 revenge",
        "timestamp_utc": utc_now_iso(), "hyperparameters": d["hyperparameters"],
        "max_parseval_identity_rel_error": d["max_parseval_identity_rel_error"],
        "per_seed": per_seed,
        "c24_reference_train_frac_0p40": [{k: w.get(k) for k in ("seed", "generalized_from_step", "P_ge_2_gen", "Q_fiber_L1_gen")} for w in c24],
        "caveats": ["train_frac 0.65 (vs 0.40 for C24)", "no seed reached 2 consecutive te >= 0.95 checkpoints -> R3-P04..P06 remain NOT_TESTED",
                    "only seed 5301 shows strong fiber contraction (Q ~0.12-0.20); seed 5300 Q ~0.41-0.45 at te ~0.42"],
    }
    out = save_json(payload, REPO_ROOT / "results/sprint04/s4_revenge_summary.json")
    s1 = next(p for p in per_seed if p["seed"] == 5301)
    s0 = next(p for p in per_seed if p["seed"] == 5300)
    upsert_anomaly_jsonl(REPO_ROOT / "anomalies" / "anomaly_registry.jsonl", [{
        "id": "ANOM-S04-D-S4REVENGE-01", "level": "L2", "probe": "Probe D Sprint 04 Colab GPU (FIBER-PRISM S4 revenge)",
        "title": "Decoupling of Representational Fiber Organization and Functional Order Reduction in S4",
        "summary": (f"S4 seed 5301 (train_frac 0.65): Layer-1 Q_fiber contracted to {s1['phases']['late_15000_20000_mean']['Q_fiber_L1']} (late mean; peak te "
                    f"{s1['phases']['peak']['test_acc']} at step {s1['peak_step']} with Q {s1['phases']['peak']['Q_fiber_L1']}) while P_ge2 stayed "
                    f"{s1['phases']['late_15000_20000_mean']['P_ge_2']} (peak {s1['phases']['peak']['P_ge_2']}), vs C24 at 0.40 data: Q 0.15-0.18 with P_ge2 0.09-0.11. "
                    f"Seed 5300: Q {s0['phases']['final']['Q_fiber_L1']}, P_ge2 {s0['phases']['final']['P_ge_2']}, te {s0['phases']['final']['test_acc']}. "
                    "Reservations: train_frac 0.65 != 0.40, te < 0.95 sustained (no rule-generalized seed), n=2 seeds with only 5301 showing strong contraction."),
    }])
    print(f"[S4-REVENGE] Saved -> {out}")
    print(json.dumps(per_seed, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
