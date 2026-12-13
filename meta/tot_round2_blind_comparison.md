# Project SPECTRA — ToT Round 2 Blind Comparison (Gemini × ChatGPT)

- **Evidence base**: GitHub Public `genta2223/project-spectra` @ `66de6bf` (raw code, result JSON, SHA-256 manifests).
- **Format**: Blind 6-member ToT on each side, then cross-check.
- **Date**: 2026-12-13 (JST)

## 1. Confound findings confirmed by reading the actual code
1. **Δ–ε coupling (`GEO-MORPH`)**: `experiments/sprint02_c_geo_morph.py` applies the acceptance tolerance `tol(Δ) = max(0.022, min(0.145, 0.022 + 0.33·Δ))`.
   So every quantization step Δ also changed the allowed conversion error ε. Sprint 02's Poincaré 9/10 result therefore cannot separate quantization effects from tolerance effects.
2. **Absolute first-order energy amplification (`HEAD-SPECTRUM`)**: $P_{\ge 2}$ is a *fraction* of the total. In the JSON, `total_nonconst_variance` grows by orders of magnitude after grokking.
   A falling $P_{\ge 2}$ could come from $E_1$ growing rather than higher-order energy shrinking. Absolute $E_1$ and $E_{\ge 2}$ must be reported.

## 2. Agreement (both sides unanimous)
| Item | Decision |
|---|---|
| Probe C | **PROMOTE → `GEO-ATLAS`** (CPU): decoupled 5×4 Δ × ε grid, Euclidean vs Poincaré only, 3 fixed splits |
| Probe D | **PROMOTE → `HEAD-UNIVERSALITY`** (Colab GPU): same architecture, new task $(a\cdot b) \bmod 53$, absolute energies, $V_1$ continuity, P_2 layer split |
| Probe B | HOLD |
| Probe A | ARCHIVE |
| Paper | Freeze maintained (`0` `.tex`/`.pdf`) |

## 3. Sprint 03 plan
- Lightweight two-track sprint, with predictions `R2-P01..P06` pre-registered in `predictions/round2_predictions.json` before any Sprint 03 run.
