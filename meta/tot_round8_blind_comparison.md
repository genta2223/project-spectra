# Round 8 Blind ToT Comparison (Project SPECTRA — Sprint 09: Double Spectroscopy)

- **Reference Commit**: GitHub Public `daf6c75` (primary evidence)
- **Protocol**: Blind 6-person Tree-of-Thoughts (Gemini & ChatGPT)
- **Consensus**:
  1. **Probe B (`AMPLITUDE-COMPILER`) -> `SUCCESSFUL HOLD`**: Completed mathematical asset ($r + 4r^5/B^4 = 1$, machine-precision `6.66e-16` match, $-48/B^8$ multiprecision convergence).
  2. **Sprint 08 GPU Audit Finding**: In `colab_sprint08_d_routing_prism.py` (L307), the Walsh transform was applied along the 256-input axis rather than the 256-head-mask axis; old `H_2` was `P2_INPUT` and old `Q_fiber` was `MASK_LOSS_VARIANCE`. Consequently, `R7-P04` remains `VALID_CONFIRMED`, while `R7-P05, R7-P06` are reclassified as `INVALID_MEASUREMENT_AXIS` in `round7_scientific_readout.json`.
  3. **Sprint 09 Pivot -> Double Spectroscopy (Input $\times$ Head)**:
     - **CPU (`CIRCUIT-PRISM`)**: Calibrate 2D Walsh spectroscopy $\mathcal{E}_{p,q}$ and signed pairwise interaction $J_{ij}$ on 4 synthetic circuits (I–IV) with an explicit axis-swap failure guard.
     - **Colab GPU (`DUAL-PRISM`)**: Run Task F vs Task R on new seeds `[5309, 5310]`, enforce the 4-circuit self-test at startup, construct exact `(256, 256, 4)` cubes (`axis 0 = head masks, axis 1 = input states, axis 2 = classes`), measure 64-test-input head spectroscopy, and restore canonical $H_2$ and $Q_{\mathrm{fiber}}$.
