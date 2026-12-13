# Project SPECTRA — Cross-AI Synchronization Context (`SYNC_CONTEXT.md`)

> **Doctrine (`Round 0-R`, `50% Attack × 50% Defense`)**: ***"Observe first. Explain next. Certify when ready."***
> **Workspace**: `C:\Users\genta\project-spectra` $\leftrightarrow$ GitHub `https://github.com/genta2223/project-spectra` (`main`, Private) $\leftrightarrow$ `G:\マイドライブ\project-spectra`
> **Independence & Freeze Invariant**: Completely independent from closed `project-atlas` (`66/100 CLOSED_LOCKED`) & `project-janus`. Paper/PDF authoring **STRICTLY FROZEN (`0` `.tex`/`.pdf` files)**. Number-theoretic conjectures (`abc`/Riemann) quarantined.
> **Promotion Cap (`charter/attack_defense_policy.yaml`)**: No forced unification; **at most 2 probes** advance to Sprint 02.
> **Last Automated Sync (UTC)**: `2026-12-13T13:24:49+00:00`

---

## 1. Sprint 01-R Complete Status (Local 16-Core CPU + Colab T4 GPU) & Audit Integrity
- **Full 14-Prediction Scorecard (`results/sprint01r/round0r_full_scorecard.json`)**: **`CONFIRMED: 10` | `PARTIALLY_CONFIRMED: 2` | `FALSIFIED: 2`** (`4/4` control calibrations `100% CONFIRMED`; `5` exploratory/high-risk `CONFIRMED`, `2` `PARTIAL`, `3` `FALSIFIED`).
- **Audit Status**: **`AST assert == 0`** across `9` `.py` files (`PASS`), SHA-256 manifest (`manifests/sprint01r_cpu.sha256`) **`43/43` (`100% PASS`)**, `8` logged L1–L3 anomalies (`anomalies/anomaly_registry.jsonl`), `0` `.tex`/`.pdf` files.

---

## 2. Four-Probe Empirical Results (CPU Scouts + Colab T4 GPU Production Runs)

### Probe C (`GEO-COMPILER` — CPU `25.4s`, `4/4` CONFIRMED: `R0R-P07..P10`)
- **C1 (`20` $2\times 2\times 2$ Tensors Across 3 Rules)**:
  - `O1_bounded_linear`: reachability `0.5789`, $\delta_4/\mathrm{diam} = 0.12698$, held-out winner **`Euclidean_2D` (`0.1535`)** (vs Tree `0.3158`, Poincare 2D `0.2393`).
  - `O2_nonneg_cone`: reachability `0.2526` (`86` one-way orthant barriers $\to$ directed poset/DAG, $\delta_4/\mathrm{diam} = 0.0$).
  - `O3_quantized_0p1`: reachability `0.5789`, $\delta_4/\mathrm{diam} = 0.12839$, held-out winner flips to **`Tree_Metric` (`0.1790` vs `Euclidean_2D` `0.2548` — `29.8%` stress reduction, `R0R-P10` CONFIRMED)**.
- **C2 (Directed 1-Bit Communication, `42` Full-Rank 3-Site Shared States)**: `undirected_complete` reachability `1.0000`, asym **`0.0000`**; `directed_chain` reachability `0.2195`, **`168` one-way infinite barriers**; `directed_cycle` reachability `1.0000`, finite chiral asymmetry **`max = 0.6667`** (`mean = 0.0833`); **`0` triangle violations** (`R0R-P09` CONFIRMED).

### Probe D (`HEAD-PRISM` — Colab T4 GPU `377.9s`, `3` CONFIRMED + `1` PARTIAL: `R0R-P11..P14`)
- **3/3 Unshuffled Seeds Grokked `(a+b) mod 53` (`10,000` steps, `wd=1.0`)**: Step `500` partial-memorization (`tr=1.0000, te=0.3769..0.3982`; Seed `5302` dipped `te=0.1507` at step `1000`) $\to$ Grokked at steps `2000–2500` (`te=0.9858..1.0000`; final `1.0000, 1.0000, 0.9858`).
- **Opposite Raw vs. Functional Geometry (`R0R-P11` PARTIAL, `R0R-P13` CONFIRMED)**: While weight decay crushed raw V-space width $W_{\mathrm{raw}}$ by **`>94%`** (`~2.09 -> 0.084..0.117`), functional logit-ablation hull width $W_{\mathrm{func}}$ **expanded `+38.5%` to `+57.7%`** (`mean +46.5%`, `5.12..5.56 -> 7.09..8.50`). Value/Output gauge transform (`cond(A)~8`) kept $W_{\mathrm{func}}$ invariant to **`<= 1.00e-08`** while drifting $W_{\mathrm{raw}}$ by **`35.7%–43.6%`**.
- **8 Interior Functionality Gap Heads (`R0R-P12` CONFIRMED) & 10x Synergy vs. Shuffled Control (`R0R-P14` CONFIRMED)**:
  - Found **`8` high-importance interior heads** (`norm_I >= 0.25, norm_dW <= 0.05`): Seed `5300` `H4 (I=0.354, dW=0.032), H5 (I=0.306, dW=0.020)`; Seed `5301` **`H7 (I=0.726, dW=0.031)`**, `H1 (I=0.382, dW=0.012), H4 (I=0.343, dW=0.013)`; Seed `5302` **`H1 (I=0.653, dW=0.049), H4 (I=0.583, dW=0.039), H3 (I=0.549, dW=0.046)`**.
  - Pairwise ablation synergy $\sum |S_{ij}|$ surged to **`14.37–30.94`** (peak signed $S_{ij} = -4.4303$, indicating redundant backup heads where single ablation is buffered until both are removed!), whereas **Shuffled-Label Control (`Seed 5399`)** hit `max_tr = 1.0000` (`final 0.9440`), `max_te = 0.0249 <= 0.08`, and `10x` smaller synergy (`final 2.02`, peak `|S_ij| = 0.3341`).

### Probe B (`PHASE-WALL` — CPU `20.5s`, `2/3` CONFIRMED: `R0R-P04, P05` CONFIRMED; `P06` FALSIFIED)
- **Conversion Ridge & Twins**: Max/median gradient wall **`8.54x`** ($B=2$) / **`156,706.9x`** ($B=8$); discovered **`49` strict twins** (`2` pure random Gaussian) with ranks `[2,2,2]` & 3-mode SV diff `< 0.05` splitting finite-budget conversion error up to **`13.78x`** (`0.0322` vs `0.4442`, SV diff `0.0327`). Quantization (`delta=0.05`) P95/median distortion was `1.83x < 3.0x` (`P06` FALSIFIED).

### Probe A (`AXIOM-SOFT` — CPU `1.6s` + Colab T4 GPU `141.3s`: `P01` CONFIRMED, `P02` PARTIAL, `P03` FALSIFIED)
- **CPU Axiom Melting**: Strict 4-axiom residual **`2.22e-16`** (`LeviCivita_3x3x3 -> W3_sym` exact integer certificate, $h(W_3) \in [0.6667, 1.3333]$, $h(\mathrm{LeviCivita}) \in [0.6667, 2.5850]$); single-axiom selectivity `6000x`, `3` equality-null DOFs, barrier $\sigma_{\min}/\sigma_{\max} = 0.1630$.
- **Colab GPU Adversarial Neural Spectrum (`8+8` seeds, `300` tensors, `59` held-out in unseen orbits `[11,14,16,22]`)**: Repulsion Loss doubled held-out QF L1 gap (`0.1308 -> 0.2698`, max `0.4466` on 5-support `BIN_107`), **but adversarial local contractions shattered monotonicity on `74.58%` (`w=0`) and `82.20%` (`w=0.25`) of held-out tensors (`0/16` seeds `<= 10%`, `R0R-P03` FALSIFIED)** — proving smooth SVD/amplitude neural pricers cannot escape local restriction constraints!

---

## 3. Logged Anomaly Ledger (`anomalies/anomaly_registry.jsonl`) & Next Step (ToT Round 1 Pruning to $\le 2$ Probes)
- **`ANOM-S01R-B-01` (`L1` — Probe B (PHASE-WALL B1/B2))**: Localized Border-Rank Conversion Ridge & Non-Uniform Coarse-Quantization Wall Fracture
- **`ANOM-S01R-B-02` (`L2` — Probe B (PHASE-WALL B3))**: Isospectral-Marginal 2x2x2 Adversarial Twins Split Finite-Budget Conversion Error > 2x
- **`ANOM-S01R-A-01` (`L1` — Probe A CPU (AXIOM-SOFT))**: Axiom-Specific Binding Partition & Non-Diagonal Spectral Soft Modes Under Normalized Cut Pricing
- **`ANOM-S01R-C-01` (`L2` — Probe C (GEO-COMPILER))**: Operational Rule Switch Alters Reachability, Gromov Hyperbolicity, and Held-Out Embedding Geometry
- **`ANOM-S01R-C-02` (`L2` — Probe C (GEO-COMPILER C2))**: Directed 1-Bit Communication Splits Symmetric Metric (0.0) Into One-Way Causal Horizon (Chain) and Finite Chiral Asymmetry (Cycle)
- **`ANOM-S01R-A-COLAB-01` (`L2` — Probe A Colab GPU (Adversarial Neural Spectrum))**: Universal Adversarial Monotonicity Collapse of Smooth SVD/Amplitude Neural Pricers (ViolRate 74.6% -> 82.2%, Zero Low-Violation Survivors)
- **`ANOM-S01R-D-COLAB-01` (`L3` — Probe D Colab GPU (HEAD-PRISM))**: 8 Interior Functionality Gap Heads Across 3/3 Grokked Modular-Addition Transformers (High Causal Importance Inside Convex Hull)
- **`ANOM-S01R-D-COLAB-02` (`L3` — Probe D Colab GPU (HEAD-PRISM Grokking vs Shuffled Control))**: Grokking Functional Mean-Width Expansion (+38.5% to +57.7%) & 10x Redundant-Circuit Negative Synergy Surge vs Shuffled Control
- **Next Step**: Convene **ToT Round 1** on `round0r_full_scorecard.json` to select **at most 2 probes** (prime empirical leaders: **Probe C `GEO-COMPILER`** & **Probe D `HEAD-PRISM`**, or targeted **Probe B Twin Invariant**) for Sprint 02 L3–L4 mechanistic confirmation.
