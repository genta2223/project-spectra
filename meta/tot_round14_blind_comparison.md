# Round 14 Blind ToT Comparison (Project SPECTRA — Sprint 15: Functional Stability)

- **Reference Commit**: GitHub Public `f884d8a` (primary evidence)
- **Protocol**: Blind 6-person Tree-of-Thoughts (Gemini & ChatGPT)
- **Portfolio Status**: Probe A = `ARCHIVE`, Probe B = `SUCCESSFUL HOLD`, Probe C = `HOLD`, Probe D = `STRONG GO`, Paper writing = `FROZEN`.
- **Consensus (100% Agreement — Lightweight 2-Track Plan)**:
  1. **CPU (`LAYER-SATURATION-COMPILER`)**: Extends the 1-parameter multiplicative saturation law to a 3-parameter layerwise composition law ($B_\ell(S) = (1 - \prod_{i \in S \cap L_\ell}(1 - \eta_\ell b_i))/\eta_\ell$, $\widehat{b}_{\mathrm{layer}}(S) = B_0 + B_1 - \eta_{01} B_0 B_1$) across all 8 archived models (`Sprint 13 + Sprint 14 raw_logits.npz`), testing whether within-layer saturation ($\eta_0, \eta_1 > 0$) and cross-layer amplification ($\eta_{01} < 0$) explain the non-saturating residuals of `seed 5313` and `seed 5318 coalition`.
  2. **Colab GPU (`STABILITY-FORK`)**: Causal fork intervention at `step 1000` on `seeds = [5317, 5318]` from identical model/optimizer/RNG state (`control`: `wd=1.0` vs `decay_relief`: `wd=0.1`, identical mask sequence, no optimizer recreation), directly testing whether relieving weight decay prevents the late amplitude collapse observed on `seed 5317` while preserving coalition resilience (`R14-P04..P06`).
