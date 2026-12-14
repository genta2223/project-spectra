# Round 17 Blind ToT Comparison (Project SPECTRA — Sprint 18: Localized Functional Stability)

- **Reference Commit**: GitHub Public `3685e85` (primary evidence)
- **Protocol**: Blind 6-person Tree-of-Thoughts (Gemini & ChatGPT)
- **Portfolio Status**: Probe A = `ARCHIVE`, Probe B = `SUCCESSFUL HOLD`, Probe C = `HOLD`, Probe D = `STRONG GO` (Task R margin transplant & cross-task transfer -> `SUCCESSFUL HOLD / OBJECTIVE ACHIEVED`), Paper writing = `FROZEN`.
- **Consensus (100% Blind Convergence — Lightweight 2-Track Plan)**:
  1. **CPU (`RESIDUAL-PRISM`)**: Dissects the post-collapse coalition scar ($R_2$ drop from `0.821` to `0.107 / 0.000` under `wd=1.0` on `Task_X`) via 3-component orthogonal decomposition $z_S = b_S t_X + a_S + r_S$, 25-condition $(u, v)$ residual suppression, lost-pair recovery rate, beneficial-residual count, and Cantelli FSNR ($b_S^2 / \sigma_S^2 \ge 19$).
  2. **Colab GPU (`SELECTIVE-DECAY-FORK`)**: 2×2 selective weight-decay surgery from archived Sprint 17 `step 1000` checkpoints (`fork_checkpoints.pt`), splitting parameters into `head` (`head.*`) vs `backbone` (all other params) with exact AdamW moment (`exp_avg`, `exp_avg_sq`, `step`) transplantation across `A_strong_all (1.0/1.0)`, `B_head_relief (1.0/0.1)`, `C_backbone_relief (0.1/1.0)`, and `D_weak_all (0.1/0.1)`.
