# Project SPECTRA — Cross-AI Synchronization Context (`SYNC_CONTEXT.md`)

> **Doctrine (`Round 0-R`, `50% Attack × 50% Defense`)**: ***"Observe first. Explain next. Certify when ready."***
> **Workspace**: `C:\Users\genta\project-spectra` $\leftrightarrow$ Mirrored to `G:\マイドライブ\project-spectra`
> **Independence & Freeze Invariant**: Completely independent from closed `project-atlas` (`66/100 CLOSED_LOCKED`) & `project-janus`. Paper/PDF authoring **STRICTLY FROZEN (`0` `.tex`/`.pdf` files)**. Number-theoretic conjectures (`abc`/Riemann) quarantined.
> **Promotion Rule (`charter/attack_defense_policy.yaml`)**: No forced unification; **at most 2 probes** advance to Sprint 02 after Colab GPU completion.
> **Last Automated Sync (UTC)**: `2026-12-13T12:53:36+00:00`

---

## 1. ToT Round 0-R Blind Consensus (`meta/tot_round0r_blind_comparison.md`) & Audit Status
- **Gemini (`Neon`) $\times$ ChatGPT 7-Point Convergence**: Separated L0–L2 Discovery from L3–L5 Certification; revived all 4 routes safely (`AXIOM-SOFT`, `PHASE-WALL`, `GEO-COMPILER` dark-horse `Operations -> Geometry`, `HEAD-PRISM` Grokking + Interior Functionality Gap); added Adversarial Twin Search & Repulsion Loss; enforced Gauge/Shuffle/Orbit-Split controls.
- **Original Round 0 Archive**: Non-destructively preserved in `archive/round0_original_plan/`.
- **Audit Status**: **`AST assert == 0`** across `9` `.py` files (`PASS`), SHA-256 manifest (`manifests/sprint01r_cpu.sha256`) **`38/38` (`100% PASS`)**, `5` logged L1–L2 observations (`anomalies/anomaly_registry.jsonl`), `0` `.tex`/`.pdf` files.

---

## 2. Local 16-Core CPU Scout Highlights (`ProcessPoolExecutor`, $\le 12$ Workers)

### Probe C (`GEO-COMPILER` — Dark Horse): `experiments/sprint01r_c_operation_induced_geometry.py` (`25.363s`)
- **C1 (20 `2×2×2` Tensors Across 3 Operational Rules)**:
  - `O1_bounded_linear`: reachability `0.5789`, $\delta_4/\mathrm{diam} = 0.12698$, held-out 2D/Tree winner **`Euclidean_2D`**, overall **`Euclidean_2D`**.
  - `O2_nonneg_cone`: reachability drops to `0.2526` (`86` one-way orthant barriers), $\delta_4/\mathrm{diam} = 0.0$, held-out winner **`None`**.
  - `O3_quantized_0p1`: reachability `0.5789`, $\delta_4/\mathrm{diam} = 0.12839$, held-out winner **`Tree_Metric`** (max restricted non-Euclidean stress reduction **`29.8%`**).
- **C2 (Directed 1-Bit Communication Over 42 Full-Rank 3-Site Shared-Label States)**:
  - `undirected_complete`: reachability `1.0000`, finite asymmetry **`0.0000`** (`0` barriers).
  - `directed_chain` (`1->2->3`): reachability `0.2195`, **`168` one-way infinite causal barriers**.
  - `directed_cycle` (`1->2->3->1`): reachability `1.0000`, finite chiral asymmetry **`max = 0.6667`** (`mean = 0.0833`, 1-hop forward vs 2-hop return); **`0` triangle violations** across all C1/C2 closures (`R0R-P09` PASS).

### Probe B (`PHASE-WALL`): `experiments/sprint01r_b_tensor_conversion_landscape.py` (`20.495s`)
- **B1 (17×17 Slice $W + u\,\mathrm{GHZ} + v\,T_{\mathrm{rand}}$)**: Sharp finite-budget conversion wall with max/median gradient norm ratio **`8.54x`** ($B=2$) and **`156706.9x`** ($B=8$, flat soluble basin vs steep border-rank cliff near `{'u': 2.0, 'v': 1.25}`; `R0R-P04` CONFIRMED).
- **B2 (`\delta=0.05` Operator Quantization)**: Distortion P95/median ratio `1.83x` ($B=2$) / `1.73x` ($B=8$; broad lattice floor rather than `>=3x` spike, `R0R-P06` below bar).
- **B3 (Adversarial Twin Search — `R0R-P05` CONFIRMED)**: Discovered **`49` strict twins** (`2` pure random Gaussian twins; `191` total pairs) with matched flattening ranks `[2,2,2]` and 3-mode SV L2 diff `< 0.05` yet up to **`13.78x`** conversion error split (`S_WDEF_09_vs_S_NEGHD_08__err_from_GHZ_B3p0`: `0.0322` vs `0.4442`, SV diff `0.0327`).

### Probe A CPU (`AXIOM-SOFT` Finite Axiom Melting): `experiments/sprint01r_a_finite_axiom_melting.py` (`1.616s`)
- **Exact 4-Axiom Consistency & Certificate**: Normalizing cut weights to $\sum w_b = 1$ achieves **`2.22e-16`** strict residual (`R0R-P01` PASS) and verified an exact 1-copy integer restriction `LeviCivita_3x3x3 -> W3_sym` (`0.0` error), pinning strict $h(W_3) \in [0.6667, 1.3333]$ and $h(\mathrm{LeviCivita}) \in [0.6667, 2.5850]$.
- **Axiom Selectivity & Soft Modes**: Melting individual axioms ($\tau=0.15$) partitions tensors cleanly (`W_3/Chain4` bound by `Monotonicity` `>3000x`, `W_3(+)Rank1` by `DirectSum`, `W_3(x)EPR` by `Product`); `3` exact equality-null continuous DOFs and barrier-augmented stiffness ratio $\sigma_{\min}/\sigma_{\max} = 0.1630$ (softest mode on `N7_LeviCivita_3x3x3`).

---

## 3. Colab GPU Self-Contained Scripts (Dry-Run Verified) & Round 0-R Scorecard
- **Colab Probe A (`colab/colab_probe_a_adversarial_neural_spectrum.py`)**: 300 tensors (`255` binary grouped into `22` exact $(S_2)^3\rtimes S_3$ orbits + `45` $GL_2$ transforms, orbit-grouped holdout), Repulsion toggle (`w=0.0` vs `0.25`); dry-run PASS (`2.013s`).
- **Colab Probe D (`colab/colab_probe_d_head_prism_grokking.py`)**: `(a+b) mod 53` 2L-4H Transformer (`8` heads) + shuffled control; **6-step dry-run already verified Value/Output Gauge Invariance (`R0R-P13`)**: `W_func` error **`2.00e-08`** vs `W_raw` drift **`37.4%`** (`7.8s`).
- **Scorecard (`results/sprint01r/round0r_cpu_scorecard.json`)**: `CONFIRMED_CPU`: `7` | `FALSIFIED_OR_BELOW_BAR_CPU`: `2` | `PENDING_COLAB_GPU_DRYRUN_OK`: `5`.
- **`ANOM-S01R-B-01` (`L1` — Probe B (PHASE-WALL B1/B2))**: Localized Border-Rank Conversion Ridge & Non-Uniform Coarse-Quantization Wall Fracture
- **`ANOM-S01R-B-02` (`L2` — Probe B (PHASE-WALL B3))**: Isospectral-Marginal 2x2x2 Adversarial Twins Split Finite-Budget Conversion Error > 2x
- **`ANOM-S01R-A-01` (`L1` — Probe A CPU (AXIOM-SOFT))**: Axiom-Specific Binding Partition & Non-Diagonal Spectral Soft Modes Under Normalized Cut Pricing
- **`ANOM-S01R-C-01` (`L2` — Probe C (GEO-COMPILER))**: Operational Rule Switch Alters Reachability, Gromov Hyperbolicity, and Held-Out Embedding Geometry
- **`ANOM-S01R-C-02` (`L2` — Probe C (GEO-COMPILER C2))**: Directed 1-Bit Communication Splits Symmetric Metric (0.0) Into One-Way Causal Horizon (Chain) and Finite Chiral Asymmetry (Cycle)

---

## 4. Next Action — Run Full GPU Jobs on Google Colab
1. Mount Google Drive in Colab and execute `colab_probe_a_adversarial_neural_spectrum.py` and `colab_probe_d_head_prism_grokking.py` (outputs save directly to `MyDrive/project-spectra/results/sprint01r_colab/`), then select **at most 2 probes** for Sprint 02 confirmation.
