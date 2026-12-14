# Round 15 Blind ToT Comparison (Project SPECTRA — Sprint 16: Stability Mechanism)

- **Reference Commit**: GitHub Public `dd27f64` (primary evidence)
- **Protocol**: Blind 6-person Tree-of-Thoughts (Gemini & ChatGPT)
- **Portfolio Status**: Probe A = `ARCHIVE`, Probe B = `SUCCESSFUL HOLD`, Probe C = `HOLD`, Probe D = `STRONG GO` (`LAYER-SATURATION-COMPILER` -> `HOLD`), Paper writing = `FROZEN`.
- **Consensus (Lightweight 2-Track Plan)**:
  1. **CPU (`MARGIN-TRANSPLANT`)**: Exact 3-component orthogonal decomposition $z_S = a_S + b(S)T_{\mathrm{mix}} + e_S$ of archived Sprint 15 `raw_logits.npz`, evaluating all 8 component-transplant combinations (`C, A, B, E, AB, AE, BE, ABE`) between collapsed `seed_5317_control` and healthy `seed_5317_step1000` to compute exact Shapley attributions $\phi_a, \phi_b, \phi_e$ on $A_{\mathrm{mid}}$.
  2. **Colab GPU (`DECAY-STEP-PRISM`)**: 2×2 causal fork from archived `results/sprint15_colab/probe_d/fork_checkpoints.pt` (`step 1000 -> 2000`) decoupling direct decay $\alpha\lambda \in \{0.00150, 0.00015\}$ from adaptive step size $\alpha \in \{0.0015, 0.00075\}$ across 4 branches (`A: 0.0015/1.0`, `B: 0.0015/0.1`, `C: 0.00075/2.0`, `D: 0.00075/0.2`) with 25-step stability logging and 50-step AdamW update/amplitude sensitivity decomposition.
