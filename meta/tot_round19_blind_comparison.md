# Project SPECTRA — Round 19 Blind ToT Comparison (Reference: `56f8e5b`)

## 1. Blind Convergence Summary
Based on primary evidence from Sprint 19 (`56f8e5b`), both Gemini and ChatGPT blind 6-agent ToT panels independently converged on the following decisions:

- **Existing 2-seed (`5319, 5320`) WD Localization Series**: **`SUCCESSFUL HOLD`** — Cooperative Normalization–Content dynamics (`ANOM-S19-D-COOPERATIVE-NORM-CONTENT-STABILITY-01`) are established; no further retraining or sub-backbone WD localization on seeds `5319, 5320`.
- **Probe Status**: Probe A `ARCHIVE`, Probe B `SUCCESSFUL HOLD`, Probe C `HOLD`, Probe D **`STRONG GO`** (publication freeze maintained).
- **Sprint 20 Pivot (`Structural Generalization`)**:
  1. **CPU (`RESIDUAL-SUBSPACE-COMPILER`)**: Deduplicate archived Sprint 17/18/19 `raw_logits.npz` by array content hash, construct the orthonormal 31-dimensional additive Walsh matrix $C_2 \in \mathbb{R}^{28 \times 31}$ on `seed 5319 / 5320` Sprint 18 `A_strong_all`, and test **Leave-One-Pair-Out (LOO)** shared low-dimensional residual subspace projection (`LOO-RANK1/2/3`) and circuit recovery ($D_r^{\mathrm{LOO}}, R_2, G_r$).
  2. **Colab GPU (`ASYMMETRY-TRANSFER`)**: External replication of Representation–Readout Asymmetry on **two brand-new seeds (`5321, 5322`)** on `Task_X`: shared training `step 0..1000`, then 3 branches (`A_strong_all 1.0/1.0`, `C_backbone_relief 0.1/1.0`, `D_weak_all 0.1/0.1`) over `step 1000..2000` (8,000 steps total), archiving `raw_logits.npz`, `fork_checkpoints.pt`, `final_model_states.pt`, and `pre_head_features.npz` (`(29, 256, 64)`).

## 2. Pre-Registered Predictions (`R19-P01..P06`)
- **Calibration (1)**: `R19-P01` (CPU 31D orthonormal additive Walsh decomposition, LOO projection symmetry/idempotence $\le 10^{-10}$, exact match with Sprint 18 `A_strong_all` `NO-ADD`).
- **Exploration (5)**: `R19-P02, P03` (CPU LOO rank-2 residual subspace explanation $D_2^{\mathrm{LOO}} \ge 0.80$ & recovery ratio $G_2 \ge 0.60$), `R19-P04, P05, P06` (GPU external replication of instability elimination, `FSNR_C / FSNR_D >= 1.10`, and pair preservation $\ge 0.80$ on new seeds `5321, 5322`).
