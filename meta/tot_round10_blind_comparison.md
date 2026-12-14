# Round 10 Blind ToT Comparison (Project SPECTRA — Sprint 11: Coalition Geometry Control)

- **Reference Commit**: GitHub Public `47a0a4c` (primary evidence)
- **Protocol**: Blind 6-person Tree-of-Thoughts (Gemini & ChatGPT)
- **Portfolio Status**: Probe A = `ARCHIVE`, Probe B = `SUCCESSFUL HOLD`, Probe C = `HOLD`, Probe D = `STRONG GO`, Paper writing = `FROZEN`.
- **Consensus (Lightweight 2-Track Plan)**:
  1. **CPU (`PENTA-TWINS`)**: Exhaustive classification of all 5-variable non-constant monotone Boolean functions (7,579 functions, 208 $S_5$-representatives) via antichain / Dedekind enumeration and exact integer Hadamard transform, testing whether 5-variable spectral twins exhibit same-essential-variable profile divergence (`R10-P02`) and uniform reliability $R_k$ divergence (`R10-P03`), plus non-uniform failure reliability gaps ($p_i \in \{0.1, 0.9\}^5$).
  2. **Colab GPU (`COALITION-CONTROL`)**: Active control of Neural Coalition Geometry via subset coalition training ($\mathcal{L}_{\mathrm{coalition}} = 0.5\,\mathrm{CE}(z_{\mathrm{full}}, y) + 0.5\,\mathrm{CE}(z_S, y)$, $k \in \{4, 6\}$ uniform head subset sampling without inverse-probability scaling) from identical initial weights on new seeds `[5313, 5314]`, quantified by exact Skeleton–Hole decomposition $\mathcal{F}_{0.95} = \uparrow\mathcal{M}_{0.95} \setminus \mathcal{H}_{0.95}$.
