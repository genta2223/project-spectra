# Round 18 Blind ToT Comparison (Project SPECTRA — Sprint 19: Functional Noise Localization)

- **Reference Commit**: GitHub Public `b1b6186` (primary evidence)
- **Protocol**: Blind 6-person Tree-of-Thoughts (Gemini & ChatGPT)
- **Portfolio Status**: Probe A = `ARCHIVE`, Probe B = `SUCCESSFUL HOLD`, Probe C = `HOLD`, Probe D = `STRONG GO` ($\chi_{\mathrm{head}}$-centric hypothesis -> `RETIRED`), Paper writing = `FROZEN`.
- **Scope Boundary**: Final localization sprint on existing 2 `Task_X` seeds (`5319, 5320`).
- **Consensus (Lightweight 2-Track Plan)**:
  1. **CPU (`ADDITIVE-LEAKAGE-COMPILER`)**: 5-component orthogonal decomposition $z_S = b_S t_X + c_S + g_S(a) + h_S(b) + r_S$ across all 10 archived `Task_X` states (Sprint 17 `step1000` + Sprint 18 `A/B/C/D`), with 16-point intra-token Walsh spectroscopy to test whether unwanted additive leakage concentrates in task-relevant degree-1 bits ($a_0, a_1, b_0$) (`R18-P01..P03`).
  2. **Colab GPU (`NORMALIZATION-CONTENT-FORK`)**: 2×2 backbone surgery from archived Sprint 17 `step 1000` checkpoints (`head_wd = 1.0` fixed), splitting `backbone` into `normalization` (`isinstance(m, nn.LayerNorm)`) vs `content` (all other backbone params) with exact 3-group AdamW moment transplantation across `A_strong_all (1.0/1.0)`, `B_norm_relief (0.1/1.0)`, `C_content_relief (1.0/0.1)`, and `D_backbone_relief (0.1/0.1)` (`R18-P04..P06`).
