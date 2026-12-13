# Project SPECTRA

**Spectral Extension and Constraint Testing for Rigidity Analysis** (`Round 0-R`: `50% Attack × 50% Defense`)

- **Guiding Doctrine**: *"Observe first. Explain next. Certify when ready."*
- **Cross-AI Sync Summary**: [`SYNC_CONTEXT.md`](SYNC_CONTEXT.md)
- **Round 0-R Governance & Blind Comparison**: [`charter/attack_defense_policy.yaml`](charter/attack_defense_policy.yaml), [`meta/tot_round0r_blind_comparison.md`](meta/tot_round0r_blind_comparison.md), [`predictions/round0r_predictions.json`](predictions/round0r_predictions.json)

## Four Parallel Probes (`Sprint 01-R`)

1. **Probe C (`GEO-COMPILER` — Local CPU)**: [`experiments/sprint01r_c_operation_induced_geometry.py`](experiments/sprint01r_c_operation_induced_geometry.py) — Operation-induced metric inversion across bounded linear (`O1`), non-negative cone (`O2`), quantized (`O3`), and directed 1-bit communication graphs.
2. **Probe B (`PHASE-WALL` — Local CPU)**: [`experiments/sprint01r_b_tensor_conversion_landscape.py`](experiments/sprint01r_b_tensor_conversion_landscape.py) — 17×17 finite-budget conversion wall scan, operator quantization distortion, and Adversarial Twin Search.
3. **Probe A (`AXIOM-SOFT` — Local CPU Scout + Colab GPU)**:
   - CPU Axiom Melting & Spectral Soft Modes: [`experiments/sprint01r_a_finite_axiom_melting.py`](experiments/sprint01r_a_finite_axiom_melting.py)
   - Colab GPU Adversarial Neural Spectrum (255 binary supports + orbit-grouped holdout + Repulsion toggle): [`colab/colab_probe_a_adversarial_neural_spectrum.py`](colab/colab_probe_a_adversarial_neural_spectrum.py)
4. **Probe D (`HEAD-PRISM` — Colab GPU)**: [`colab/colab_probe_d_head_prism_grokking.py`](colab/colab_probe_d_head_prism_grokking.py) — Modular addition `(a+b) mod 53` Grokking functional convex-hull mean width, Interior Functionality Gap, Value/Output gauge invariance, and shuffled-label control.
