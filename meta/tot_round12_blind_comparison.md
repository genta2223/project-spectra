# Round 12 Blind ToT Comparison (Project SPECTRA — Sprint 13: Coalition Reconstruction)

- **Reference Commit**: GitHub Public `c3843fd` (primary evidence)
- **Protocol**: Blind 6-person Tree-of-Thoughts (Gemini & ChatGPT)
- **Portfolio Status**: Probe A = `ARCHIVE`, Probe B = `SUCCESSFUL HOLD`, Probe C = `HOLD`, Probe D = `STRONG GO` (`PENTA-TWINS` & `DECODER-COMPILER` -> `SUCCESSFUL HOLD`), Paper writing = `FROZEN`.
- **Consensus**:
  1. **`DECODER-COMPILER` -> `SUCCESSFUL HOLD`**: Exact expressivity boundary (`146/256` additive scalar vs `256/256` joint 4-class; Task R ceiling `7/8 = 0.875`) and `DECODER-PIVOT` 6/6 sweep completed.
  2. **End of Robustness Competition -> Mechanism Reconstruction**:
     - Sprint 12 observed asymmetric layer-2 head dominance in `independent_binary` models (`seed 5314` `R_1 = 0.50`).
     - **CPU (`RESPONSE-TWINS`)**: Construct exact reverse-direction unidentifiability — identical sufficient coalition family ($k_{\min}=1, N_{\min}=10, R_1=0.5, R_2=1.0, D_{\mathrm{hole}}=0$) with continuously tunable Walsh nonlinearity $P_{\ge 2}(\lambda) = \frac{25.25\lambda^2}{5 + 25.25\lambda^2}$ via positive parity modulation $g_\lambda(m) = 1 + \lambda \prod_i (2m_i - 1)$.
     - **Colab GPU (`MECHANISM-RECONSTRUCTION`)**: Run 4 `independent_binary` seeds (`5313, 5314` ref + `5315, 5316` new), archive raw `(256, 256, 2)` float32 logit cubes (`raw_logits.npz`), measure cross-token mixing projection $\Pi_{\mathrm{mix}} z_S$, layerwise single/pair sufficiency, and leakage-free 1st/2nd-order Möbius reconstruction ($J_1, J_2, \epsilon_1, \epsilon_2$).
