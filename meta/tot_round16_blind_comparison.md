# Round 16 Blind ToT Comparison (Project SPECTRA — Sprint 17: Functional Margin Geometry)

- **Reference Commit**: GitHub Public `d302519` (primary evidence)
- **Protocol**: Blind 6-person Tree-of-Thoughts (Gemini & ChatGPT)
- **Portfolio Status**: Probe A = `ARCHIVE`, Probe B = `SUCCESSFUL HOLD`, Probe C = `HOLD`, Probe D = `STRONG GO` (Task R existing 2-seed LR/WD sweep -> `SUCCESSFUL HOLD`), Paper writing = `FROZEN`.
- **Consensus (100% Blind Convergence — Lightweight 2-Track Plan)**:
  1. **CPU (`MARGIN-BUDGET-COMPILER`)**: Refines the Sprint 16 3-component decomposition into a 4-component orthogonal decomposition $z_S = b_a t_{\mathrm{add}} + r_a + b_m T_{\mathrm{mix}} + r_m$ (Walsh sign convention $t_{\mathrm{add}} = -(B_0 + B_1)/2$ supported on non-routing region U [$b_0=b_1$], $T_{\mathrm{mix}} = -A(B_0 - B_1)/2$ supported on routing region V [$b_0 \neq b_1$]), evaluating region-U/V error localization, all 16 4-component transplants, exact 4-player Shapley attributions, and the 2D margin budget map.
  2. **Colab GPU (`PURE-MIX-STABILITY`)**: Transfers the direct-decay stability test to a pure cross-token XOR task **`Task_X`** ($y_0 = a_0, y_1 = a_1 \oplus b_0$, zero target additive component $\Pi_{\mathrm{add}} T_X = 0$, $k=0$ ceiling `0.75`) on new seeds `[5319, 5320]` with a step-1000 causal fork (`strong_decay: wd=1.0` vs `weak_decay: wd=0.1`) and head radial update budget $\chi_{\mathrm{head}} = -\cos_{\mathrm{head}} \cdot Q_{\mathrm{update, head}}$.
