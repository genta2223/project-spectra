# Round 9 Blind ToT Comparison (Project SPECTRA — Sprint 10: Beyond Spectral Identity)

- **Reference Commit**: GitHub Public `015bd00` (primary evidence)
- **Protocol**: Blind 6-person Tree-of-Thoughts (Gemini & ChatGPT)
- **Consensus**:
  1. **Probe B (`AMPLITUDE-COMPILER`) -> `SUCCESSFUL HOLD`** maintained. Probe C = HOLD, Probe A = ARCHIVE, Paper writing = FROZEN.
  2. **Probe D Reframing**:
     - Sprint 09 `DUAL-PRISM` proved that input functional degree ($p=2$) decouples from head-intervention degree ($q=0, 1$), falsifying the naive "conditional routing implies higher head-interaction order" hypothesis (`R8-P04, P05` falsified; `R8-P06` confirmed).
     - Clarified that $q=0$ is the mask-average baseline (not purely residual/MLP), whereas $m=\mathbf{0}$ (all heads ablated) gives exact token-additive separation.
  3. **Sprint 10 Lightweight 2-Track Plan — Functional Coalition Geometry**:
     - **CPU (`COALITION-TWINS`)**: Exhaustive classification of all 4-variable monotone Boolean functions ($f(\mathbf{0})=0, f(\mathbf{1})=1$, modulo $S_4$ permutation symmetry) using exact integer Hadamard transform to find Spectral Circuit Twins with identical 5-degree energy signatures $\Sigma(f)$ but distinct minimal functional coalitions $\mathcal{M}(f)$ and retention reliability $R_k(f)$.
     - **Colab GPU (`COALITION-ATLAS`)**: Train Task R across 4 seeds (`5309, 5310, 5311, 5312`), verify exact cross-token zero mixing at $m=\mathbf{0}$ (`R9-P04`), extract non-monotone-safe minimal sufficient head sets $\mathcal{M}_{0.95}$, reliability curves $R_k$, and signed pairwise interactions $J_{ij}$ across all 28 head pairs.
