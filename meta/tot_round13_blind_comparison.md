# Round 13 Blind ToT Comparison (Project SPECTRA — Sprint 14: Functional Saturation)

- **Reference Commit**: GitHub Public `8fa7d8f` (primary evidence)
- **Protocol**: Blind 6-person Tree-of-Thoughts (Gemini & ChatGPT)
- **Portfolio Status**: Probe A = `ARCHIVE`, Probe B = `SUCCESSFUL HOLD`, Probe C = `HOLD`, Probe D = `STRONG GO` (`PENTA-TWINS`, `DECODER-COMPILER`, `RESPONSE-TWINS` -> `SUCCESSFUL HOLD`; L1 universal dominance & 2nd-order Mobius universal improvement -> `RETIRED`), Paper writing = `FROZEN`.
- **Consensus (100% Agreement — Lightweight 2-Track Plan)**:
  1. **CPU (`SATURATION-COMPILER`)**: Explains the Sprint 13 2nd-order Mobius collapse via a 1-parameter multiplicative saturation law $\widehat{b}_{\mathrm{sat}}(S) = \frac{1 - \prod_{i \in S}(1 - \widehat{\eta} b_i)}{\widehat{\eta}}$ fitted strictly on 37 masks ($|S| \le 2$) and validated on 219 held-out masks ($|S| \ge 3$) using archived `results/sprint13_colab/probe_d/raw_logits.npz`, alongside direction-residual energy $D_{\mathrm{direction}}$ and SVD rank-1 ratio.
  2. **Colab GPU (`HOMOGENEITY-CONTROL`)**: Causal comparison of `baseline` vs `coalition_training` under `independent_binary` decoding from identical initial weights on new seeds `[5317, 5318]`, tracking time evolution (`[500, 1000, 2000]`) of functional homogenization ($C_{\mathrm{mean}}$) and effective amplitude count ($N_{\mathrm{eff}}$), plus full-256 `step 2000` coalition/saturation analysis and `raw_logits.npz` archival.
