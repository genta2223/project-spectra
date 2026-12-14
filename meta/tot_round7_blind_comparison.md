# Round 7 Blind ToT Comparison (Project SPECTRA — Sprint 08)

- **Reference Commit**: GitHub Public `6ef3ec5` (primary evidence)
- **Protocol**: Blind 6-person Tree-of-Thoughts (Gemini & ChatGPT)
- **Consensus**: Lightweight 2-track plan (**Probe B Finalization on CPU** + **Probe D New Track on Colab GPU**). Probe C = HOLD, Probe A = ARCHIVE, Paper writing = FROZEN.

## Summary of Blind Agreement

1. **Probe B (`AMPLITUDE-COMPILER`, CPU — Finalization -> HOLD)**:
   - $M_2$ amplitude-relaxed degeneration law: $r + \frac{4r^5}{B^4} = 1$ ($r \in (0, 1]$), $t = \frac{2r^2}{B^2}$.
   - Explicit 3-matrix construction $(r^{1/3} A_1, r^{1/3} A_2, r^{1/3} A_3)$ yields exact squared Frobenius error $1 + 3(1-r)^2 + \frac{4r^6}{B^4}$ and finite-budget correction $B^8[F_{\mathrm{relaxed}}^2 - 1 - 4/B^4] \to -48$ as $B \to \infty$.
   - Upon verification against Sprint 05/06 numerical search values and multiprecision $-48$ convergence, Probe B moves to **HOLD**.

2. **Probe D (`ROUTING-PRISM`, Colab GPU — Pivot from Group Operations)**:
   - Group operation tracks (including $S_4$ / $A_4$ / irrep prism) are placed on **HOLD**.
   - Pivot to **conditional routing + output-contrast spectroscopy** on 4-bit explicit numerical features ($a, b \in \{0, \dots, 15\}$, 2 tokens $\times$ 4 bits $\to d=64$):
     - **Task F (Independent)**: $y_0 = a_0,\; y_1 = b_0$
     - **Task R (Conditional Routing)**: $y_0 = a_0,\; y_1 = b_0 \text{ (if } a_0 = 0\text{) else } b_1$
   - Project centered 4-class logits onto 3 orthogonal contrasts $u_0, u_1, u_{01}$ and measure Walsh spectral decomposition ($P_{\ge 2}^{(0)}, P_{\ge 2}^{(1)}, P_{\ge 2}^{(01)}, H_2$) with exact energy conservation $E_k = E_k^{(0)} + E_k^{(1)} + E_k^{(01)}$.
