# Project SPECTRA — Independent ToT Round 1 / 1-R Blind Comparison (`Geometry Playground` 2-Probe Promotion)

- **Round ID**: `SPECTRA-TOT-R1R`
- **Evaluated Baseline**: Sprint 01-R Full 4-Probe Commit `41bd792` (`round0r_full_scorecard.json`: `10` CONFIRMED, `2` PARTIALLY_CONFIRMED, `2` FALSIFIED across Local 16-Core CPU + Colab T4 GPU)
- **Date (JST)**: `2026-12-13`
- **Mode**: **Geometry Playground Mode (`50% Attack × 50% Defense`)** — Lightweight, high-contrast mechanistic experiments; zero forced unification; manuscript/PDF authoring strictly frozen (`0` `.tex`/`.pdf` files).

---

## 1. Unanimous 4-Probe Triage Decision (Gemini $\times$ ChatGPT Complete Match)

Under the pre-committed `max_probes_promoted_to_sprint02: 2` rule (`charter/attack_defense_policy.yaml`), both Gemini and ChatGPT independently evaluated all four Sprint 01-R probes and **matched 4/4 probe dispositions identically**:

| Probe | Sprint 01-R Outcome | Gemini Verdict | ChatGPT Verdict | Sprint 02 Disposition & Rationale |
| :--- | :--- | :---: | :---: | :--- |
| **Probe C (`GEO-COMPILER`)** | **`4/4` CONFIRMED** (`O1` `Euclidean_2D` `0.1535` $\to$ `O3_quant` `Tree_Metric` `0.1790` [`29.8%` stress win] $\to$ `C2` chiral asymmetry `0.6667` / `168` 1-way barriers) | **PROMOTE (#1 CPU)** | **PROMOTE (#1 CPU)** | **`PROMOTED -> GEO-MORPH` (`experiments/sprint02_c_geo_morph.py`)**: Sweep 10 quantization steps $\Delta \in [0.00, 0.50]$ on a *strictly fixed common reachable pair set* & identical holdout split to map the continuous-to-discrete geometric phase transition (`Euclidean_2D` vs. `Poincare_2D` vs. `Tree_Metric`). |
| **Probe D (`HEAD-PRISM`)** | **`3` CONFIRMED + `1` PARTIAL** (`3/3` Grokked `(a+b) mod 53`, `8` Interior Functionality Gap heads, `10x` negative synergy vs. shuffled, `<=1e-8` gauge invariance) | **PROMOTE (#2 GPU)** | **PROMOTE (#2 GPU)** | **`PROMOTED -> HEAD-SPECTRUM` (`colab/colab_sprint02_d_head_spectrum.py`)**: Replace pairwise-only ablations with the **exact $2^8 = 256$ Boolean head-ablation cube** + fast **Walsh–Fourier interaction spectrum** ($P_1, P_2, P_3, P_{4..8}, P_{\ge 2}$) across Grokking & Slingshot checkpoints vs. shuffled control `Seed 5399`. |
| **Probe B (`PHASE-WALL`)** | **`2/3` CONFIRMED** (`49` strict isospectral-marginal twins up to `13.78x` & `156,707x` ridge; `P06` quantization spike falsified at `1.83x`) | **HOLD (Reserve)** | **HOLD (Reserve)** | **`ON_HOLD`**: The `49` isospectral-marginal twins (`R0R-P05`) are preserved as a verified L2 reserve asset while Sprint 02 stays lightweight (`<= 2` active probes). |
| **Probe A (`AXIOM-SOFT`)** | **`P01` CONFIRMED, `P02` PARTIAL, `P03` FALSIFIED** (`82.2%` held-out monotonicity violation rate across `16` GPU seeds) | **ARCHIVE** | **ARCHIVE** | **`ARCHIVED_INFORMATIVE_NEGATIVE`**: Cleanly closed! Proved both 4-axiom normalized cut consistency (`2.22e-16`) and the impossibility of escaping local restriction monotonicity via smooth SVD/amplitude neural pricers. |

---

## 2. Lightweight Two-Pillar Sprint 02 Design (`50% Attack × 50% Defense`)

1. **Pillar 1 — Local 16-Core CPU (`GEO-MORPH`)**:
   - **Attack**: Sweep 10 operator quantization grids $\Delta \in \{0.00, 0.01, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.50\}$ across the 20-tensor $2\times 2\times 2$ conversion graph to watch Euclidean geometry melt into Hyperbolic or Tree geometry—hunting for intermediate curvature crossovers (`R1R-P03`).
   - **Defense**: Enforce a **Common Reachable Pair Mask** (pairs with finite mutual distance across *all* 10 $\Delta$ values), identical 75%/25% train/holdout pair split, and identical optimizer restarts/steps across `Euclidean_2D`, `Poincare_2D`, and `Tree_Metric` so sample-selection shift cannot fake a geometry flip (`R1R-P01, P02`).
2. **Pillar 2 — Google Colab T4 GPU (`HEAD-SPECTRUM`)**:
   - **Attack**: Evaluate all $2^8 = 256$ head-mask combinations on class-centered logits (`128` probe inputs) at 11–12 checkpoints spanning `before_grokking`, `during_grokking`, `after_grokking`, and `Slingshot` instability dips; apply fast 8D **Walsh–Fourier transform** to track exact higher-order cooperative energy $P_{\ge 2} = \sum_{k=2}^8 P_k$ (`R1R-P04, P06`).
   - **Defense**: Automatic variance/scale normalization ($\sum_{k=1}^8 P_k = 1$ after zero-degree mean removal) + direct paired delta comparison against the memorizing shuffled-label control `Seed 5399` (`R1R-P05`).
