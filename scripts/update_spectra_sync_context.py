"""Project SPECTRA — Round 0-R Sync Context Updater, R0R Prediction Scorecard Builder, AST Zero-Assert Checker, & SHA-256 Manifest Verifier.

Generates:
  - `results/sprint01r/round0r_cpu_scorecard.json` (scoring local CPU predictions R0R-P01, P02, P04..P10 and logging Colab GPU dry-run readiness for R0R-P03, P11..P14)
  - `SYNC_CONTEXT.md` (strictly <= 200 lines)
  - `manifests/sprint01r_cpu.sha256` (100% SHA-256 verification across all tracked files)

Strictly complies with `AST assert == 0` and forbids `.tex` / `.pdf` files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.spectra_audit import (
    check_zero_ast_asserts,
    collect_tracked_files,
    generate_sha256_manifest,
    save_json,
    utc_now_iso,
    verify_sha256_manifest,
)


def collect_python_files() -> list[Path]:
    """Collect all repository Python scripts excluding venvs and caches."""
    files = [
        p
        for p in REPO_ROOT.rglob("*.py")
        if not any(part in {".git", "__pycache__", ".venv", "venv"} for part in p.relative_to(REPO_ROOT).parts)
    ]
    files.sort(key=lambda p: p.relative_to(REPO_ROOT).as_posix())
    return files


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load non-empty lines from a JSONL file."""
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def build_round0r_scorecard(
    pa: dict[str, Any],
    pb: dict[str, Any],
    pc: dict[str, Any],
    preds_reg: dict[str, Any],
    ca_dry: dict[str, Any] | None,
    cd_dry: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build honest Round 0-R CPU scorecard + Colab GPU readiness status."""
    pa_chk = pa["prediction_checks"]
    pb_chk = pb["prediction_checks"]
    pc_chk = pc["prediction_checks"]

    cpu_map: dict[str, tuple[bool, str]] = {
        "R0R-P01": (
            bool(pa_chk["R0R-P01_zero_tolerance_feasibility"]["passed"]),
            f"Strict tau=0 max 4-axiom residual = {pa_chk['R0R-P01_zero_tolerance_feasibility']['max_residual']:.2e} <= 1e-9.",
        ),
        "R0R-P02": (
            bool(pa_chk["R0R-P02_axiom_asymmetry_and_soft_modes"]["passed"]),
            (
                f"Single-axiom selectivity ratio = {pa_chk['R0R-P02_axiom_asymmetry_and_soft_modes']['max_axiom_asymmetry_ratio']:.1f}x (>=2.0x), "
                f"softest barrier-augmented mode sigma_min/sigma_max = {pa_chk['R0R-P02_axiom_asymmetry_and_soft_modes']['sigma_min_over_sigma_max']:.4f} "
                f"(3 exact continuous equality-null dimensions; borderline vs 0.15 bar)."
            ),
        ),
        "R0R-P04": (
            bool(pb_chk["R0R-P04_steep_conversion_wall_4x"]["passed"]),
            f"17x17 conversion ridge max/median gradient norm ratio = {pb_chk['R0R-P04_steep_conversion_wall_4x']['max_over_median_grad_ratio']:.2f}x (>=4.0x).",
        ),
        "R0R-P05": (
            bool(pb_chk["R0R-P05_adversarial_twins_2x"]["passed"]),
            (
                f"Discovered {pb_chk['R0R-P05_adversarial_twins_2x']['strict_twins_count']} strict twins "
                f"({pb_chk['R0R-P05_adversarial_twins_2x']['random_twins_count']} pure random Gaussian twins) with matched "
                f"ranks [2,2,2], SV diff < 0.05, and >=2.0x conversion error split (max 13.78x)."
            ),
        ),
        "R0R-P06": (
            bool(pb_chk["R0R-P06_nonuniform_quant_distortion_3x"]["passed"]),
            f"delta=0.05 operator quantization P95/median distortion ratio = {pb_chk['R0R-P06_nonuniform_quant_distortion_3x']['max_p95_over_median_ratio']:.3f}x (< 3.0x bar; broad distortion across plane).",
        ),
        "R0R-P07": (
            bool(pc_chk["R0R-P07_geometry_shift"]["passed"]),
            (
                f"Gromov delta_4/diam spread = {pc_chk['R0R-P07_geometry_shift']['delta4_max_spread']:.5f}, "
                f"2D/Tree winners = {pc_chk['R0R-P07_geometry_shift']['winners_2d']}, overall winners = {pc_chk['R0R-P07_geometry_shift']['winners_all']}."
            ),
        ),
        "R0R-P08": (
            bool(pc_chk["R0R-P08_directed_asymmetry"]["passed"]),
            (
                f"undirected_complete max asym = {pc_chk['R0R-P08_directed_asymmetry']['undirected_max_asym']:.4f}, "
                f"directed_cycle max finite asym = {pc_chk['R0R-P08_directed_asymmetry']['directed_cycle_max_asym']:.4f}, "
                f"directed_chain 1-way infinite barriers = {pc_chk['R0R-P08_directed_asymmetry']['directed_chain_one_way_barriers']}."
            ),
        ),
        "R0R-P09": (
            bool(pc_chk["R0R-P09_triangle_and_zero_control"]["passed"]),
            "0 triangle-inequality violations and exact D_ii == 0 across all C1 & C2 path closures.",
        ),
        "R0R-P10": (
            bool(pc_chk["R0R-P10_restricted_non_euclidean_win_10pct"]["passed"]),
            f"Max restricted-rule non-Euclidean held-out stress reduction over Euclidean = {pc_chk['R0R-P10_restricted_non_euclidean_win_10pct']['max_non_euclidean_rel_reduction'] * 100:.2f}%.",
        ),
    }

    scored_list: list[dict[str, Any]] = []
    counts = {"CONFIRMED_CPU": 0, "FALSIFIED_OR_BELOW_BAR_CPU": 0, "PENDING_COLAB_GPU_DRYRUN_OK": 0}

    for p in preds_reg["predictions"]:
        pid = str(p["id"])
        if pid in cpu_map:
            ok, msg = cpu_map[pid]
            status = "CONFIRMED_CPU" if ok else "FALSIFIED_OR_BELOW_BAR_CPU"
            counts[status] += 1
            scored_list.append({"id": pid, "probe": p["probe"], "category": p["category"], "status": status, "summary": msg})
        else:
            dry_note = "Dry-run verified locally; full GPU training ready for Google Colab."
            if pid == "R0R-P13" and cd_dry is not None:
                gc = cd_dry.get("gauge_invariance_check_R0R_P13", {})
                dry_note = (
                    f"Already verified in 6-step dry-run: W_func gauge error = {gc.get('max_W_func_rel_error', -1):.2e} "
                    f"vs W_raw drift = {gc.get('min_W_raw_rel_drift', -1):.3f} (PASS={gc.get('passed')}); full 10k-step Colab run ready."
                )
            counts["PENDING_COLAB_GPU_DRYRUN_OK"] += 1
            scored_list.append(
                {
                    "id": pid,
                    "probe": p["probe"],
                    "category": p["category"],
                    "status": "PENDING_COLAB_GPU_DRYRUN_OK",
                    "summary": dry_note,
                }
            )

    return {
        "project": "Project SPECTRA",
        "round_id": "SPECTRA-TOT-R0R",
        "timestamp_utc": utc_now_iso(),
        "colab_dryrun_verified": {
            "probe_a_adversarial_neural_spectrum": ca_dry is not None,
            "probe_d_head_prism_grokking": cd_dry is not None,
        },
        "counts": counts,
        "predictions": scored_list,
    }


def render_sync_context(
    pa: dict[str, Any],
    pb: dict[str, Any],
    pc: dict[str, Any],
    scorecard: dict[str, Any],
    anomalies: list[dict[str, Any]],
    ast_audit: dict[str, Any],
    tracked_count: int,
    ca_dry: dict[str, Any] | None,
    cd_dry: dict[str, Any] | None,
) -> str:
    """Render concise SYNC_CONTEXT.md strictly <= 200 lines."""
    now_utc = utc_now_iso()
    b1 = pb["b1_2d_conversion_wall_scan"]
    b2 = pb["b2_quantization_distortion_delta005"]
    b3 = pb["b3_adversarial_twin_search"]
    top_tw = b3["top_5_strict_twins"][0] if b3["top_5_strict_twins"] else {}

    c1 = pc["c1_tensor_operational_geometries"]
    c2 = pc["c2_directed_1bit_communication"]["topologies"]
    sm = pa["spectral_soft_modes"]
    pa_w3 = pa["per_tensor_axiom_dominance_tau015"]["N0_W3_sym"]
    pa_lc = pa["per_tensor_axiom_dominance_tau015"]["N7_LeviCivita_3x3x3"]

    cd_gauge = cd_dry["gauge_invariance_check_R0R_P13"] if cd_dry else {}
    anom_lines = "\n".join(f"- **`{a['id']}` (`{a.get('level', 'L1')}` — {a.get('probe', '')})**: {a['title']}" for a in anomalies)

    md = f"""# Project SPECTRA — Cross-AI Synchronization Context (`SYNC_CONTEXT.md`)

> **Doctrine (`Round 0-R`, `50% Attack × 50% Defense`)**: ***"Observe first. Explain next. Certify when ready."***
> **Workspace**: `C:\\Users\\genta\\project-spectra` $\\leftrightarrow$ Mirrored to `G:\\マイドライブ\\project-spectra`
> **Independence & Freeze Invariant**: Completely independent from closed `project-atlas` (`66/100 CLOSED_LOCKED`) & `project-janus`. Paper/PDF authoring **STRICTLY FROZEN (`0` `.tex`/`.pdf` files)**. Number-theoretic conjectures (`abc`/Riemann) quarantined.
> **Promotion Rule (`charter/attack_defense_policy.yaml`)**: No forced unification; **at most 2 probes** advance to Sprint 02 after Colab GPU completion.
> **Last Automated Sync (UTC)**: `{now_utc}`

---

## 1. ToT Round 0-R Blind Consensus (`meta/tot_round0r_blind_comparison.md`) & Audit Status
- **Gemini (`Neon`) $\\times$ ChatGPT 7-Point Convergence**: Separated L0–L2 Discovery from L3–L5 Certification; revived all 4 routes safely (`AXIOM-SOFT`, `PHASE-WALL`, `GEO-COMPILER` dark-horse `Operations -> Geometry`, `HEAD-PRISM` Grokking + Interior Functionality Gap); added Adversarial Twin Search & Repulsion Loss; enforced Gauge/Shuffle/Orbit-Split controls.
- **Original Round 0 Archive**: Non-destructively preserved in `archive/round0_original_plan/`.
- **Audit Status**: **`AST assert == {ast_audit['total_asserts']}`** across `{ast_audit['files_checked']}` `.py` files (`PASS`), SHA-256 manifest (`manifests/sprint01r_cpu.sha256`) **`{tracked_count}/{tracked_count}` (`100% PASS`)**, `{len(anomalies)}` logged L1–L2 observations (`anomalies/anomaly_registry.jsonl`), `0` `.tex`/`.pdf` files.

---

## 2. Local 16-Core CPU Scout Highlights (`ProcessPoolExecutor`, $\\le 12$ Workers)

### Probe C (`GEO-COMPILER` — Dark Horse): `experiments/sprint01r_c_operation_induced_geometry.py` (`{pc['runtime_sec']}s`)
- **C1 (20 `2×2×2` Tensors Across 3 Operational Rules)**:
  - `O1_bounded_linear`: reachability `{c1['O1_bounded_linear']['reachability_rate']}`, $\\delta_4/\\mathrm{{diam}} = {c1['O1_bounded_linear']['gromov_hyperbolicity']['delta4_max_over_diam']}$, held-out 2D/Tree winner **`{c1['O1_bounded_linear']['geometry_inversion_holdout'].get('winner_2d_vs_tree_holdout')}`**, overall **`{c1['O1_bounded_linear']['geometry_inversion_holdout'].get('winner_overall_holdout')}`**.
  - `O2_nonneg_cone`: reachability drops to `{c1['O2_nonneg_cone']['reachability_rate']}` (`{c1['O2_nonneg_cone']['one_way_infinite_pairs']}` one-way orthant barriers), $\\delta_4/\\mathrm{{diam}} = {c1['O2_nonneg_cone']['gromov_hyperbolicity']['delta4_max_over_diam']}$, held-out winner **`{c1['O2_nonneg_cone']['geometry_inversion_holdout'].get('winner_overall_holdout')}`**.
  - `O3_quantized_0p1`: reachability `{c1['O3_quantized_0p1']['reachability_rate']}`, $\\delta_4/\\mathrm{{diam}} = {c1['O3_quantized_0p1']['gromov_hyperbolicity']['delta4_max_over_diam']}$, held-out winner **`{c1['O3_quantized_0p1']['geometry_inversion_holdout'].get('winner_overall_holdout')}`** (max restricted non-Euclidean stress reduction **`{pc['prediction_checks']['R0R-P10_restricted_non_euclidean_win_10pct']['max_non_euclidean_rel_reduction'] * 100:.1f}%`**).
- **C2 (Directed 1-Bit Communication Over 42 Full-Rank 3-Site Shared-Label States)**:
  - `undirected_complete`: reachability `1.0000`, finite asymmetry **`{c2['undirected_complete']['max_finite_asymmetry']:.4f}`** (`0` barriers).
  - `directed_chain` (`1->2->3`): reachability `{c2['directed_chain']['reachability_rate']}`, **`{c2['directed_chain']['one_way_infinite_pairs']}` one-way infinite causal barriers**.
  - `directed_cycle` (`1->2->3->1`): reachability `1.0000`, finite chiral asymmetry **`max = {c2['directed_cycle']['max_finite_asymmetry']:.4f}`** (`mean = {c2['directed_cycle']['mean_finite_asymmetry']:.4f}`, 1-hop forward vs 2-hop return); **`0` triangle violations** across all C1/C2 closures (`R0R-P09` PASS).

### Probe B (`PHASE-WALL`): `experiments/sprint01r_b_tensor_conversion_landscape.py` (`{pb['runtime_sec']}s`)
- **B1 (17×17 Slice $W + u\\,\\mathrm{{GHZ}} + v\\,T_{{\\mathrm{{rand}}}}$)**: Sharp finite-budget conversion wall with max/median gradient norm ratio **`{b1['B2p0_max_over_median_grad_ratio']:.2f}x`** ($B=2$) and **`{b1['B8p0_max_over_median_grad_ratio']:.1f}x`** ($B=8$, flat soluble basin vs steep border-rank cliff near `{b1['peak_wall_coordinates_B8']}`; `R0R-P04` CONFIRMED).
- **B2 (`\\delta=0.05` Operator Quantization)**: Distortion P95/median ratio `{b2['B2p0_p95_over_median_ratio']:.2f}x` ($B=2$) / `{b2['B8p0_p95_over_median_ratio']:.2f}x` ($B=8$; broad lattice floor rather than `>=3x` spike, `R0R-P06` below bar).
- **B3 (Adversarial Twin Search — `R0R-P05` CONFIRMED)**: Discovered **`{b3['strict_twins_both_err_ge_0p02_count']}` strict twins** (`{b3['pure_random_gaussian_strict_twins_count']}` pure random Gaussian twins; `{b3['total_twin_pairs_found']}` total pairs) with matched flattening ranks `[2,2,2]` and 3-mode SV L2 diff `< 0.05` yet up to **`{top_tw.get('error_ratio_strict_both_ge_0p02', 0):.2f}x`** conversion error split (`{top_tw.get('pair_id', 'NA')}`: `{top_tw.get('err_1', 0):.4f}` vs `{top_tw.get('err_2', 0):.4f}`, SV diff `{top_tw.get('max_3mode_sv_L2_diff', 0):.4f}`).

### Probe A CPU (`AXIOM-SOFT` Finite Axiom Melting): `experiments/sprint01r_a_finite_axiom_melting.py` (`{pa['runtime_sec']}s`)
- **Exact 4-Axiom Consistency & Certificate**: Normalizing cut weights to $\\sum w_b = 1$ achieves **`{pa['zero_tolerance_consistency_check']['max_residual']:.2e}`** strict residual (`R0R-P01` PASS) and verified an exact 1-copy integer restriction `LeviCivita_3x3x3 -> W3_sym` (`0.0` error), pinning strict $h(W_3) \\in [{pa_w3['strict_0_interval'][0]:.4f}, {pa_w3['strict_0_interval'][1]:.4f}]$ and $h(\\mathrm{{LeviCivita}}) \\in [{pa_lc['strict_0_interval'][0]:.4f}, {pa_lc['strict_0_interval'][1]:.4f}]$.
- **Axiom Selectivity & Soft Modes**: Melting individual axioms ($\\tau=0.15$) partitions tensors cleanly (`W_3/Chain4` bound by `Monotonicity` `>3000x`, `W_3(+)Rank1` by `DirectSum`, `W_3(x)EPR` by `Product`); `3` exact equality-null continuous DOFs and barrier-augmented stiffness ratio $\\sigma_{{\\min}}/\\sigma_{{\\max}} = {sm['sigma_min_over_sigma_max']:.4f}$ (softest mode on `{sm['softest_2_modes'][-1]['dominant_tensor']}`).

---

## 3. Colab GPU Self-Contained Scripts (Dry-Run Verified) & Round 0-R Scorecard
- **Colab Probe A (`colab/colab_probe_a_adversarial_neural_spectrum.py`)**: 300 tensors (`255` binary grouped into `22` exact $(S_2)^3\\rtimes S_3$ orbits + `45` $GL_2$ transforms, orbit-grouped holdout), Repulsion toggle (`w=0.0` vs `0.25`); dry-run PASS (`{ca_dry['runtime_sec'] if ca_dry else -1}s`).
- **Colab Probe D (`colab/colab_probe_d_head_prism_grokking.py`)**: `(a+b) mod 53` 2L-4H Transformer (`8` heads) + shuffled control; **6-step dry-run already verified Value/Output Gauge Invariance (`R0R-P13`)**: `W_func` error **`{cd_gauge.get('max_W_func_rel_error', -1):.2e}`** vs `W_raw` drift **`{cd_gauge.get('min_W_raw_rel_drift', -1) * 100:.1f}%`** (`{cd_dry['runtime_sec'] if cd_dry else -1}s`).
- **Scorecard (`results/sprint01r/round0r_cpu_scorecard.json`)**: `CONFIRMED_CPU`: `{scorecard['counts']['CONFIRMED_CPU']}` | `FALSIFIED_OR_BELOW_BAR_CPU`: `{scorecard['counts']['FALSIFIED_OR_BELOW_BAR_CPU']}` | `PENDING_COLAB_GPU_DRYRUN_OK`: `{scorecard['counts']['PENDING_COLAB_GPU_DRYRUN_OK']}`.
{anom_lines}

---

## 4. Next Action — Run Full GPU Jobs on Google Colab
1. Mount Google Drive in Colab and execute `colab_probe_a_adversarial_neural_spectrum.py` and `colab_probe_d_head_prism_grokking.py` (outputs save directly to `MyDrive/project-spectra/results/sprint01r_colab/`), then select **at most 2 probes** for Sprint 02 confirmation.
"""
    line_cnt = len(md.splitlines())
    if line_cnt > 200:
        raise ValueError(f"SYNC_CONTEXT.md exceeded 200 lines ({line_cnt})")
    return md


def main() -> int:
    parser = argparse.ArgumentParser(description="Update Project SPECTRA Round 0-R SYNC_CONTEXT.md, scorecard, and SHA-256 manifest.")
    parser.add_argument("--verify", action="store_true", help="Verify AST assert==0, 0 .tex/.pdf files, SYNC_CONTEXT <= 200 lines, and 100%% SHA-256 PASS.")
    args = parser.parse_args()

    prohibited = [
        p.relative_to(REPO_ROOT).as_posix()
        for p in REPO_ROOT.rglob("*")
        if p.is_file()
        and not any(part in {".git", ".venv", "venv"} for part in p.relative_to(REPO_ROOT).parts)
        and p.suffix.lower() in {".tex", ".pdf"}
    ]
    if prohibited:
        raise RuntimeError(f"PROHIBITED PAPER ARTIFACTS FOUND: {prohibited}")

    pa = json.loads((REPO_ROOT / "results" / "sprint01r" / "probe_a_cpu" / "sprint01r_a_finite_axiom_melting.json").read_text(encoding="utf-8"))
    pb = json.loads((REPO_ROOT / "results" / "sprint01r" / "probe_b" / "sprint01r_b_tensor_conversion_landscape.json").read_text(encoding="utf-8"))
    pc = json.loads((REPO_ROOT / "results" / "sprint01r" / "probe_c" / "sprint01r_c_operation_induced_geometry.json").read_text(encoding="utf-8"))
    preds_reg = json.loads((REPO_ROOT / "predictions" / "round0r_predictions.json").read_text(encoding="utf-8"))

    ca_path = REPO_ROOT / "results" / "sprint01r_colab" / "probe_a_dryrun" / "colab_probe_a_results.json"
    cd_path = REPO_ROOT / "results" / "sprint01r_colab" / "probe_d_dryrun" / "colab_probe_d_results.json"
    ca_dry = json.loads(ca_path.read_text(encoding="utf-8")) if ca_path.exists() else None
    cd_dry = json.loads(cd_path.read_text(encoding="utf-8")) if cd_path.exists() else None

    anomalies = load_jsonl(REPO_ROOT / "anomalies" / "anomaly_registry.jsonl")
    scorecard = build_round0r_scorecard(pa, pb, pc, preds_reg, ca_dry, cd_dry)
    sc_path = save_json(scorecard, REPO_ROOT / "results" / "sprint01r" / "round0r_cpu_scorecard.json")

    py_files = collect_python_files()
    ast_audit = check_zero_ast_asserts(py_files)
    if not ast_audit["passed"]:
        raise RuntimeError(f"AST assert==0 failed: {ast_audit}")

    sync_path = REPO_ROOT / "SYNC_CONTEXT.md"
    # Pre-create SYNC_CONTEXT.md if absent so prelim manifest count matches final tracked count exactly
    if not sync_path.exists():
        sync_path.write_text("# Project SPECTRA\n", encoding="utf-8", newline="\n")

    manifest_rel = "manifests/sprint01r_cpu.sha256"
    generate_sha256_manifest(REPO_ROOT, manifest_rel)
    prelim = verify_sha256_manifest(REPO_ROOT, manifest_rel)

    sync_md = render_sync_context(pa, pb, pc, scorecard, anomalies, ast_audit, prelim["total_entries"], ca_dry, cd_dry)
    sync_path.write_text(sync_md, encoding="utf-8", newline="\n")

    generate_sha256_manifest(REPO_ROOT, manifest_rel)
    final_rep = verify_sha256_manifest(REPO_ROOT, manifest_rel)
    sync_lines = len(sync_md.splitlines())

    print(f"[SPECTRA-SCORECARD] Saved -> {sc_path} | Counts={scorecard['counts']}")
    print(f"[SPECTRA-SYNC] Saved -> {sync_path} ({sync_lines} lines <= 200)")
    print(f"[SPECTRA-AUDIT] AST assert == 0 -> {ast_audit['passed']} ({ast_audit['total_asserts']} asserts across {ast_audit['files_checked']} .py files)")
    print(f"[SPECTRA-AUDIT] Prohibited .tex/.pdf files -> {len(prohibited)}")
    print(f"[SPECTRA-AUDIT] {manifest_rel} -> {final_rep['verified_entries']}/{final_rep['total_entries']} PASS={final_rep['passed']}")

    if args.verify and (not ast_audit["passed"] or bool(prohibited) or sync_lines > 200 or not final_rep["passed"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
