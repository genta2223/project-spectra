# Project SPECTRA — Cross-AI Synchronization Context (`SYNC_CONTEXT.md`)

> **Research Phase**: **`THEOREM-GUIDED DISCOVERY`** (Evidence classes: `E: EMPIRICAL` / `M: MATHEMATICAL` / `C: CERTIFIED INSTANCE`; paper/TeX/PDF **STRICTLY FROZEN**)
> **Doctrine (`50% Attack × 50% Defense`)**: ***"Observe first. Explain next. Certify when ready."***
> **Workspace**: `C:\Users\genta\project-spectra` $\leftrightarrow$ GitHub `https://github.com/genta2223/project-spectra` (`main`, Private) $\leftrightarrow$ `G:\マイドライブ\project-spectra`
> **Independence & Freeze Invariant**: Completely independent from closed `project-atlas` (`66/100 CLOSED_LOCKED`) & `project-janus`. Paper/PDF authoring **STRICTLY FROZEN (`0` `.tex`/`.pdf` files)**. Number-theoretic conjectures (`abc`/Riemann) quarantined.
> **Round 1-R Promotion Decision (`meta/tot_round1r_blind_comparison.md`)**: Gemini $\times$ ChatGPT converged unanimously — **Promote Probe C (`GEO-MORPH`, CPU) + Probe D (`HEAD-SPECTRUM`, Colab GPU)**; **HOLD Probe B**; **ARCHIVE Probe A**.
> **Last Automated Sync (UTC)**: `2026-12-16T12:57:39+00:00`

---

## 1. Audit Integrity & Scorecard Overview
- **Audit Status**: **`AST assert == 0`** across `100` `.py` files (`PASS`), SHA-256 manifests (`manifests/sprint02_cpu.sha256` & `manifests/sprint01r_cpu.sha256`) **`554/554` (`100% PASS`)**, `63` logged L1–L3 anomalies (`anomalies/anomaly_registry.jsonl`), `0` `.tex`/`.pdf` files.
- **Round 0-R Scorecard (`results/sprint01r/round0r_full_scorecard.json`)**: **`CONFIRMED: 10` | `PARTIALLY_CONFIRMED: 2` | `FALSIFIED: 2`** (`14` predictions).
- **Round 1-R Scorecard (`predictions/round1r_predictions.json`, `6` predictions)**:
  - **CPU `GEO-MORPH` (`R1R-P01..P03`, Complete)**: **`R1R-P01: FALSIFIED`** | **`R1R-P02: FALSIFIED`** | **`R1R-P03 (Jackpot): CONFIRMED`**.
  - **Colab GPU `HEAD-SPECTRUM` (`R1R-P04..P06`, T4 Complete, `ParsevalErr = 3.62e-16`)**: **`R1R-P04: CONFIRMED`** | **`R1R-P05: CONFIRMED`** | **`R1R-P06 (Jackpot): CONFIRMED`**.
  - **Round 1-R Total (`results/sprint02/round1r_full_scorecard.json`)**: **`4/6 CONFIRMED`, `2/6 FALSIFIED`** (`P01`, `P02`).

---

## 2. Sprint 02 (`Geometry Playground` — Promoted Probes C & D)

### 2.1 CPU Experiment ①: `GEO-MORPH` (`results/sprint02/probe_c/sprint02_c_geo_morph.json`, `25.0s`)
- **Strict Fixed-Pair Defense Protocol**: Extracted the exact intersection of mutually reachable finite-distance pairs across all `10` quantization steps $\Delta \in [0.00, 0.50]$: **`12` common pairs across `9` active nodes** (`7` fixed train / `5` fixed holdout; per-$\Delta$ finite pairs stay `40–45` for $\Delta \le 0.30$ before dropping to `15` at $\Delta = 0.50$; `0` triangle violations).
- **Surprise Mechanistic Finding (`R1R-P01/P02 FALSIFIED`, `R1R-P03 Jackpot CONFIRMED`)**:
  - Once reachable-pair attrition is eliminated (`N=12` fixed common pairs), **Sprint 01-R's Tree advantage disappears** (`Tree_Metric` stress `0.9575..1.7129` vs `Euclidean_2D` `0.2343..0.4809`; $\Delta=0.10$ Tree gain `-159.4%` $\implies$ `R1R-P01` & `R1R-P02` **FALSIFIED** — proving the defense control caught a graph-sparsification confounder!).
  - Instead, **`Poincare_2D` (Hyperbolic) wins `9/10` steps** (including `7` intermediate steps $\Delta \in \{0.01, 0.025, 0.05, 0.10, 0.15, 0.20, 0.30\}$, crushing `Euclidean_2D` by **`70.8%` at $\Delta=0.15$ [`0.1128` vs `0.3866`]** and **`34.0%` at $\Delta=0.30$ [`0.1546` vs `0.2343`]**), interrupted by an **`Euclidean_2D` resonance win at $\Delta=0.075$ (`0.2472` vs `0.3753`)** (`2` winner switches $\implies$ **`R1R-P03` CONFIRMED**!).

| $\Delta$ | Finite Pairs (All 20) | $\delta_4/\mathrm{diam}$ Common (Full) | `Euclidean_2D` | `Poincare_2D` | `Tree_Metric` | Held-Out Winner (`N=12` Fixed) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `0.000` | `40` | `0.0074` (`0.0732`) | `0.3729` | `0.3619` | `0.9811` | **`Poincare_2D`** |
| `0.010` | `40` | `0.0087` (`0.0720`) | `0.3731` | `0.3638` | `0.9806` | **`Poincare_2D`** |
| `0.025` | `42` | `0.0085` (`0.0714`) | `0.4809` | `0.3655` | `0.9733` | **`Poincare_2D`** |
| `0.050` | `43` | `0.0061` (`0.0757`) | `0.3819` | `0.3684` | `0.9863` | **`Poincare_2D`** |
| `0.075` | `42` | `0.0107` (`0.0784`) | `0.2472` | `0.3753` | `0.9742` | **`Euclidean_2D`** |
| `0.100` | `40` | `0.0087` (`0.0833`) | `0.3706` | `0.3704` | `0.9614` | **`Poincare_2D`** |
| `0.150` | `40` | `0.0075` (`0.0887`) | `0.3866` | `0.1128` | `0.9575` | **`Poincare_2D`** |
| `0.200` | `45` | `0.0117` (`0.0915`) | `0.2636` | `0.2314` | `0.9617` | **`Poincare_2D`** |
| `0.300` | `43` | `0.0071` (`0.0882`) | `0.2343` | `0.1546` | `0.9709` | **`Poincare_2D`** |
| `0.500` | `15` | `0.0179` (`0.0179`) | `0.4798` | `0.4733` | `1.7129` | **`Poincare_2D`** |

### 2.2 Colab GPU Script ②: `HEAD-SPECTRUM` (`colab/colab_sprint02_d_head_spectrum.py`)
- Evaluates all $2^8 = 256$ head-ablation masks across `11+` checkpoints (`[0, 500, 1000, 1500, 2000, 2500, 4000, 5500, 7000, 8500, 10000]` + dynamic Slingshot catch) on `Seeds 5300, 5301, 5302` + shuffled control `Seed 5399`, applying exact 8D Fast Walsh–Hadamard Transform (FWHT) to class-centered logits to track higher-order cooperative energy $P_{\ge 2} = \sum_{k=2}^8 P_k$ (`R1R-P04..P06`).
- **Result — Grokking makes head circuits near-additive**: memorization-window $P_{\ge 2}$ (steps 500–1500) `0.231 / 0.238 / 0.205` $\to$ post-grok (4000–10000) `0.072 / 0.059 / 0.068` (Seeds `5300/5301/5302`, $\Delta = -0.159 / -0.179 / -0.138$, all DECREASE, $P_1 \approx 0.92$–`0.95`).
- **Shuffled control (`Seed 5399`) moves the opposite way**: $P_{\ge 2}$ `0.154 -> 0.217` (INCREASE, `+0.062`; step 10000 `0.256`, $P_2$ `0.204`) $\implies$ grokked seeds' $|\Delta|$ = `2.55x / 2.87x / 2.20x` of control.
- **Slingshot (`11` events)**: early dips reset $P_{\ge 2}$ to init level (Seed `5300` step 500 $\to$ 1000: `0.325 -> 0.070`; Seed `5302` 500 $\to$ 750: `0.278 -> 0.073`); late post-grok slingshots change $P_{\ge 2}$ by $\le 0.03$.

---

## 3. Sprint 01-R Baseline Archive (CPU Scouts + Colab T4 GPU Production Runs)
- **Probe C (`GEO-COMPILER`, `4/4` CONFIRMED)**: Unfixed per-rule graphs switched `Euclidean_2D` (`O1: 0.1535`) $\to$ DAG (`O2`: `64` 1-way barriers) $\to$ `Tree_Metric` (`O3` $\Delta=0.1$: `0.1790` vs Euc `0.2548`); C2 `directed_cycle` max chiral asymmetry `0.6667`.
- **Probe D (`HEAD-PRISM`, Colab T4, `3` CONFIRMED + `1` PARTIAL)**: `3/3` unshuffled seeds grokked `(a+b) mod 53` (`steps 2000–2500`), $W_{\mathrm{func}}$ expanded `+38.5%..+57.7%` (gauge error `<= 1e-8`) while $W_{\mathrm{raw}}$ shrank `>94%`; **`8` Interior Functionality Gap heads** (`norm_I` up to `0.726`, `norm_dW <= 0.049`) and `10x` synergy (`~22.3` vs shuffled `2.02`).
- **Probe B (`HOLD`, `2/3` CONFIRMED)**: `156,707x` conversion ridge ($B=8$) & **`49` strict isospectral-marginal twins** splitting error up to `13.78x`.
- **Probe A (`ARCHIVE`, `P03` FALSIFIED)**: CPU strict 4-axiom residual `2.22e-16` ($h(W_3) \in [0.6667, 1.3333]$, $h(\mathrm{LC}) \in [0.6667, 2.5850]$); Colab `8+8` adversarial neural pricers suffered `74.58%` (`w=0`) & `82.20%` (`w=0.25`) held-out monotonicity violation rates (`0/16` survivors, max QF gap `0.4466` on `BIN_107`).

---

## 4. Logged Anomaly Ledger (`anomalies/anomaly_registry.jsonl`) & Immediate Action
- **`ANOM-S01R-B-01` (`L1` — Probe B (PHASE-WALL B1/B2))**: Localized Border-Rank Conversion Ridge & Non-Uniform Coarse-Quantization Wall Fracture
- **`ANOM-S01R-B-02` (`L2` — Probe B (PHASE-WALL B3))**: Isospectral-Marginal 2x2x2 Adversarial Twins Split Finite-Budget Conversion Error > 2x
- **`ANOM-S01R-A-01` (`L1` — Probe A CPU (AXIOM-SOFT))**: Axiom-Specific Binding Partition & Non-Diagonal Spectral Soft Modes Under Normalized Cut Pricing
- **`ANOM-S01R-C-01` (`L2` — Probe C (GEO-COMPILER))**: Operational Rule Switch Alters Reachability, Gromov Hyperbolicity, and Held-Out Embedding Geometry
- **`ANOM-S01R-C-02` (`L2` — Probe C (GEO-COMPILER C2))**: Directed 1-Bit Communication Splits Symmetric Metric (0.0) Into One-Way Causal Horizon (Chain) and Finite Chiral Asymmetry (Cycle)
- **`ANOM-S01R-A-COLAB-01` (`L2` — Probe A Colab GPU (Adversarial Neural Spectrum))**: Universal Adversarial Monotonicity Collapse of Smooth SVD/Amplitude Neural Pricers (ViolRate 74.6% -> 82.2%, Zero Low-Violation Survivors)
- **`ANOM-S01R-D-COLAB-01` (`L3` — Probe D Colab GPU (HEAD-PRISM))**: 8 Interior Functionality Gap Heads Across 3/3 Grokked Modular-Addition Transformers (High Causal Importance Inside Convex Hull)
- **`ANOM-S01R-D-COLAB-02` (`L3` — Probe D Colab GPU (HEAD-PRISM Grokking vs Shuffled Control))**: Grokking Functional Mean-Width Expansion (+38.5% to +57.7%) & 10x Redundant-Circuit Negative Synergy Surge vs Shuffled Control
- **`ANOM-S02-C-GEOMORPH-01` (`L2` — Probe C Sprint 02 (GEO-MORPH))**: Fixed-Pair Control Dissolves Sprint 01-R Tree Advantage; Poincare_2D Wins 9/10 Quantization Steps with Euclidean Re-Entry at Delta=0.075
- **`ANOM-S02-D-HEADSPECTRUM-01` (`L3` — Probe D Sprint 02 Colab GPU (HEAD-SPECTRUM))**: Grokking Collapses Higher-Order Head Interaction Energy (P_ge2 -0.14..-0.18, 3/3 seeds) While Shuffled Control Rises (+0.062); Slingshot Dips Reset Spectrum
- **`ANOM-S03-C-GEOATLAS-01` (`L1` — Probe C Sprint 03 (GEO-ATLAS))**: Decoupled Delta x Epsilon Atlas: Mean Preference Flips (P01/P02 CONFIRMED) but Split Variance Prevents Robust Poincare Claim (P03 FALSIFIED)
- **`ANOM-S03-D-UNIVERSALITY-01` (`L3` — Probe D Sprint 03 Colab GPU (HEAD-UNIVERSALITY))**: Functional Re-Additivization Reproduces on (a*b) mod 53 — Driven by E_1 Growth, Not E_>=2 Loss
- **`ANOM-S03-D-UNIVERSALITY-02` (`L2` — Probe D Sprint 03 Colab GPU (HEAD-UNIVERSALITY))**: First-Order Walsh Direction V_1 Rotates Across Post-Generalization Slingshots (cos 0.78-0.89 < 0.90)
- **`ANOM-S04-B-ALGEBRATWINS-01` (`L2` — Probe B Sprint 04 (ALGEBRA-TWINS))**: Non-Abelian Group Tensors Saturate at sqrt(n) E_B -> 1 (One Unreachable Diagonal Slot; M_2(C) Block Degeneration Curve)
- **`ANOM-S04-D-FIBERPRISM-01` (`L2` — Probe D Sprint 04 Colab GPU (FIBER-PRISM))**: C24 Fiber Contraction (Layer-1 Q_fiber -75%/-81%) Without Strong Re-Additivization; S4 Fails to Generalize at 40% Data
- **`ANOM-S04-D-S4REVENGE-01` (`L2` — Probe D Sprint 04 Colab GPU (FIBER-PRISM S4 revenge))**: Decoupling of Representational Fiber Organization and Functional Order Reduction in S4
- **`ANOM-S05-B-BLOCKSPECTRA-01` (`L3` — Probe B Sprint 05 (BLOCK-SPECTRA))**: Non-Abelian Saturation Reduces to the M_2(C) Block: M_2 Matches S3/D4 (<= 0.0042), M_2+M_2 Is Additive, M_3 -> sqrt(3)
- **`ANOM-S05-D-FIBERSPLIT-01` (`L3` — Probe D Sprint 05 Colab GPU (FIBER-SPLIT))**: C24 vs S4 Separation Under Identical 75% Data: Same Fiber Contraction, Higher-Order Function and Within-Layer Index Differ
- **`ANOM-S06-B-BORDERSPECTRA-01` (`L3` — Probe B Sprint 06 (BORDER-SPECTRA))**: M_2 Residual Error-Squared Converges to 4/B^4: B^4(F_2(B)^2 - 1) = 3.9887 -> 3.9983 -> 4.0002 at B=8,12,16
- **`ANOM-S06-D-COMMUTATOR-01` (`L2` — Probe D Sprint 06 Colab GPU (COMMUTATOR-SPECTRUM))**: S4 Exchange Spectroscopy: z_sym Surges to Join z_anti at Generalization (Falsifying P05)
- **`ANOM-S07-B-DEGEN-01` (`L3` — Probe B Sprint 07 (DEGENERATION-COMPILER))**: Explicit Quadratic-Weight Constructions Verified: M_2 B^4(F^2-1)=4 (rel<1e-13), M_3 7-slot reaches 1.4440 at B=1024; LP gamma=3.0
- **`ANOM-S07-B-DEGCOMPILER-01` (`L3` — Probe B Sprint 07 (DEGENERATION-COMPILER))**: Asset Confirmed: M_2 B^4(F^2-1)=4 (rel<=1.42e-14), M_3 7-slot reaches 1.444014 at B=1024, LP optimal gamma=3.0
- **`ANOM-S07-D-IRREPPRISM-01` (`L1` — Probe D Sprint 07 Colab GPU (IRREP-PRISM))**: Retreat Trigger: Order-6 C6/S3 (24 train examples) Fail to Generalize (S3=0.167, C6=0.500/0.333)
- **`ANOM-S08-B-AMPLITUDE-01` (`L3` — Probe B)**: M_2 amplitude-relaxed law (6.66e-16 match) & -48/B^8 convergence -> HOLD
- **`ANOM-S08-D-ROUTINGPRISM-01` (`L3` — Probe D)**: ROUTING-PRISM selective high-order Walsh energy on conditional bit u1 (R7-P04..P06 CONFIRMED)
- **`ANOM-S08-D-AXIS-SWAP-01` (`L2` — Probe D)**: Sprint 08 GPU axis-swap readout: R7-P04 VALID_CONFIRMED; R7-P05/P06 INVALID_MEASUREMENT_AXIS
- **`ANOM-S09-D-DUALPRISM-01` (`L3` — Probe D)**: DUAL-PRISM proves function-degree (p=2) vs head-intervention-degree (q=0,1) decoupling (R8-P06 CONFIRMED; P04,P05 FALSIFIED)
- **`ANOM-S10-D-COALITION-TWINS-01` (`L2` — Probe D)**: Exhaustive 4-var monotone classification: Circuit A/B is the unique spectral twin (Sigma=(64,48,0,16,0)) with identical R_k
- **`ANOM-S10-D-COALITION-ATLAS-01` (`L3` — Probe D)**: COALITION-ATLAS: near-identical P_>=2^head models diverge dramatically in M_0.95 & R_k (R9-P04..P06 all PASS/CONFIRMED)
- **`ANOM-S11-D-PENTATWINS-01` (`L3` — Probe D)**: PENTA-TWINS (n=5 critical dimension): 2 dual 5-essential-var spectral twin pairs with crossing R_k (delta=0.2000)
- **`ANOM-S11-D-COALITION-CONTROL-01` (`L3` — Probe D)**: COALITION-CONTROL: subset training boosts A_mid by +0.8006, drops n_core->0, and uncovers k=0 attention-free solution (seed 5313)
- **`ANOM-S12-D-DECODER-PIVOT-01` (`L3` — Probe D)**: DECODER-PIVOT 6/6 sweep: sealing 4-class argmax loophole (v1(0)<=0.8047) yields hole-free Attention-dependent coalitions (A_mid=1.00, D_hole=0.00)
- **`ANOM-S13-D-MECHANISM-RECON-01` (`L3` — Probe D)**: MECHANISM-RECONSTRUCTION: 1st-order Mobius recovers coalitions (J1=0.912..0.996) + head homogenization + 2nd-order saturation overshoot
- **`ANOM-S14-D-SATURATION-01` (`L3` — Probe D)**: SATURATION-COMPILER: rank-1 mixing (SVD 98.1%-99.6%) & 1-param multiplicative saturation cuts held-out error by 92%-98%
- **`ANOM-S14-D-HOMOGENEITY-COLLAPSE-01` (`L3` — Probe D)**: HOMOGENEITY-CONTROL: subset training causally aligns heads from step 500 (R13-P05 CONFIRMED); seed 5317 late amplitude collapse -> R13-P04/P06 NOT_TESTED
- **`ANOM-S15-D-SLINGSHOT-FORK-01` (`L3` — Probe D)**: STABILITY-FORK 3/3 hit: wd=1.0 drives recurrent slingshot collapse; wd=0.1 fork eliminates all spikes (A_mid=1.00, V_b=1.49)
- **`ANOM-S16-D-ADDITIVE-COLLAPSE-01` (`L3` — Probe D)**: MARGIN-TRANSPLANT opposite-direction jackpot: additive baseline a_S (Shapley phi_a=+0.7258), not mixing amplitude b, is primary cause of collapse
- **`ANOM-S16-D-DIRECT-DECAY-DOMINANCE-01` (`L3` — Probe D)**: DECAY-STEP-PRISM settles direct-decay dominance: alpha*lambda=0.00150 (A,C) repeatedly collapses even at half-lr, while 0.00015 (B,D) has 0/164 unstable points
- **`ANOM-S17-D-ADDITIVE-RESIDUAL-DRIFT-01` (`L3` — Probe D)**: MARGIN-BUDGET-COMPILER: 100% of B-condition errors lie in region U (R16-P02); unwanted additive residual r_a (phi_ra=+0.3737) is largest collapse driver
- **`ANOM-S17-D-CROSS-TASK-STABILITY-TRANSFER-01` (`L3` — Probe D)**: PURE-MIX-STABILITY (Task_X): direct-decay collapse & wd=0.1 rescue transfer cleanly to pure XOR (R16-P04..P06 all CONFIRMED; chi_head separates across 1.0)
- **`ANOM-S18-D-COALITION-SCAR-ADDITIVE-SUFFOCATION-01` (`L3` — Probe D)**: RESIDUAL-PRISM sweep: zeroing unwanted additive residual a_S (NO-ADD) restores lost pairs by 100.0% (5319) and 87.0% (5320) with 0 beneficial-residual cases
- **`ANOM-S18-D-BACKBONE-LOCALIZED-STABILITY-01` (`L3` — Probe D)**: SELECTIVE-DECAY-FORK opposite-direction jackpot: C_backbone_relief (bb=0.1, head=1.0) achieves 0/82 instability & beats D_weak_all in R2 and FSNR
- **`ANOM-S19-D-SEED-SPECIFIC-LOW-DIM-LEAKAGE-01` (`L3` — Probe D)**: Seed-specific low-dimensional additive leakage modes (a0a1 / DC) dominate post-collapse suffocation
- **`ANOM-S19-D-COOPERATIVE-NORM-CONTENT-STABILITY-01` (`L3` — Probe D)**: Cooperative Normalization-Content dynamics govern Backbone functional stability
- **`ANOM-S20-D-SHARED-RESIDUAL-SUBSPACE-01` (`L3` — Probe D)**: Shared low-dimensional LOO residual subspace (r_eff 1.26-1.53) governs pair suffocation
- **`ANOM-S20-D-ASYMMETRY-TRANSFER-SILENT-DEGRADATION-01` (`L3` — Probe D)**: New seeds 5321/5322 replicate C_backbone_relief advantage + reveal Silent Coalition Degradation & Step-1225 sync spike
- **`ANOM-S21-D-READOUT-RECOVERABILITY-L1-BOUNDARY-01` (`L3` — Probe D)**: 100% linear readout recovery on 5321 A vs rigid L1-only 6-pair boundary on 5322
- **`ANOM-S21-D-LAYER-EXCLUSIVE-MASK-SHOCK-01` (`L3` — Probe D)**: 2-mask averaging fails; layer-exclusive masks (15/240) trigger shocks & 5322 M2 late drop
- **`ANOM-S22-D-REPRESENTATION-VS-ACCESSIBILITY-GAP-01` (`L3` — Probe D)**: Representation vs finite-sample accessibility gap on 5322 L1-only pairs + partial elasticity on 5322 M2
- **`ANOM-S22-D-TRIGGER-AMPLIFICATION-TRADEOFF-01` (`L3` — Probe D)**: Layer-exclusive mask replacement eliminates 5321 instability via Trigger-Amplification but trades off R1/mask15
- **`ANOM-S23-D-TRIPLE-SEPARATION-SPECTRAL-ACCESSIBILITY-01` (`L3` — Probe D)**: Triple separation: pair whitening recovers 5322 C/D L1 6/6=1.000 while common whitened head stays 0/6
- **`ANOM-S23-D-OPTIMIZER-MEMORY-AFTERSHOCK-01` (`L3` — Probe D)**: Optimizer Memory Aftershock: tau=0.05 cap cuts Step 1224 E_add 98.7% but uncapped exp_avg erupts at Step 1225
- **`ANOM-S24-D-SHARED-MARGIN-COLLAPSE-AND-29MASK-INCOMPATIBILITY-01` (`L3` — Probe D)**: 5322 L1+full is feasible with K_compat=0.011-0.107 & train192 MM rescues 4-6/6; all-29 masks infeasible (|W|=65)
- **`ANOM-S24-D-MOMENT-CONSISTENT-CAP-STABILITY-PRESERVATION-SEP-01` (`L3` — Probe D)**: Moment-consistent cap eliminates all 1,001-step bad points with 2 caps (4% of global) yet reveals stability-preservation separation
- **`ANOM-S25-D-EXACT-RATIONAL-FARKAS-CERTIFICATE-01` (`L3` — Probe D)**: First CERTIFIED INSTANCE (C): EXACT zero-residual rational Farkas certificate (|W|=66) on 5322 C SHARED_ALL
- **`ANOM-S25-D-INTERVENTION-FREE-STABILITY-CROSS-ORDER-SEP-01` (`L3` — Probe D)**: New seeds 5323/5324 exhibit intervention-free stability (cap=0) + Cross-Order Robustness Separation on 5324
- **`ANOM-S26-D-INDEPENDENT-AUDIT-AND-8MASK-EXACT-CERT-01` (`L3` — Probe D)**: Independent rational audit PASS on C01 + second C-tier EXACT certificate (C02) on 8-mask subfamily
- **`ANOM-S26-D-FORMATION-RESERVE-4OF4-AND-SINGLETON-DRIFT-01` (`L3` — Probe D)**: Formation Reserve rule predicts 4/4 new seeds (5325..5328) + shock-free singleton erosion on 5325 & head swap on 5328
- **`ANOM-S27-D-MUS-C02-01` (`L3` — Probe D)**: C02 Certified 8-Mask MUS and Sub-FP32 Witness Simplex Radius
- **`ANOM-S27-D-UNIFORM-AUTONOMY-01` (`L3` — Probe D)**: Uniform 10% Singleton Coverage Achieves Full Functional Autonomy Despite Large Updates
- **`ANOM-S28-D-FULLHULL-C02-01` (`L3` — Probe D)**: C02 Full 2,048-Constraint Hull Upper Bound Certified Below FP32 Scale
- **`ANOM-S28-D-PARTIAL-TRANSFER-COMPRESSION-01` (`L3` — Probe D)**: Prospective Transfer Splits by Formation Risk (6/6) and Reveals Compression-Compensation
- **`ANOM-S29-D-SILENT-EROSION-LATE-COLLAPSE-01` (`L3` — Probe D)**: Silent Autonomy Erosion (5330 W) and Late Kept-Coverage Collapse (5330 K)
- **Immediate Action**: Convene **ToT Round 2** on `results/sprint02/round1r_full_scorecard.json` (`4/6 CONFIRMED`) to decide L4 confirmation targets (larger fixed-pair holdout for `GEO-MORPH`; more seeds / finer checkpoints for `HEAD-SPECTRUM`).

---

## 5. Sprint 03 (`Geometry Playground II`, Round 2: Probe C `GEO-ATLAS` + Probe D `HEAD-UNIVERSALITY`)
- **Round 2 decision (`meta/tot_round2_blind_comparison.md`)**: Found two confounds by reading the code: the Δ–ε coupling and absolute $E_1$ amplification. Promote C + D; HOLD B; ARCHIVE A.
- **`GEO-ATLAS` (CPU, `40.3s`)**: tolerance applied after the search; Euclidean_2D vs Poincare_2D; common pairs `35` across `13` nodes (strict all-20 intersection = `0`); 3 fixed splits (`27/8`). Excluded as INCONCLUSIVE: (Δ=0.150, ε=0.022: 0 pairs), (Δ=0.100, ε=0.022: 12 pairs), (Δ=0.075, ε=0.022: 21 pairs).
- **G(Δ, ε) = (Stress_E − Stress_H)/Stress_E** (positive = Poincaré better, mean over 3 splits):

| ε \ Δ | `0.000` | `0.050` | `0.075` | `0.100` | `0.150` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ε=`0.022` | `-0.250` | `+0.364` | `n/a` | `n/a` | `n/a` |
| ε=`0.055` | `-0.250` | `+0.289` | `+0.162` | `+0.223` | `-0.187` |
| ε=`0.075` | `-0.250` | `+0.378` | `+0.162` | `+0.515` | `+0.226` |
| ε=`0.100` | `-0.250` | `+0.451` | `+0.162` | `+0.515` | `+0.426` |

- **Predictions**: `R2-P01: CONFIRMED` | `R2-P02: CONFIRMED` | `R2-P03 (Jackpot): FALSIFIED`.
- **Caveat**: per-split G varies widely (e.g. Δ=0 splits −0.54 / −1.15 / +0.40), so no condition is robust across all 3 splits. The Δ=0 row is identical for every ε because continuous solutions converge to near-zero error.
- **`HEAD-UNIVERSALITY` (Colab T4, `(a*b) mod 53`, seeds 5300/5301, `ParsevalErr = 4.22e-16`)**: `R2-P04: CONFIRMED` | `R2-P05: CONFIRMED` | `R2-P06: FALSIFIED` → **Round 2 total `4/6 CONFIRMED`** (`results/sprint03/round2_full_scorecard.json`).
  - **Re-additivization reproduces on multiplication**: $P_{\ge 2}$ `0.217 -> 0.058` (5300) and `0.213 -> 0.073` (5301), matching addition ($-0.13..-0.18$).
  - **The drop comes from $E_1$ growth**: $E_1$ grows `x2.82 / x4.18`, while absolute $E_{\ge 2}$ changes only `x0.69 / x1.25`. The fraction falls mainly because first-order energy is amplified.
  - **$V_1$ rotation**: across 3 post-generalization Slingshots, cos($V_1$ pre, recovery) = `0.863 / 0.892 / 0.777` (all < 0.90). Test accuracy recovers fully, but the additive head-effect direction rotates.
  - **$P_2$ layer split**: cross-layer (L0×L1) share falls `0.95 (init) -> 0.80/0.83 (memorization) -> 0.61/0.58 (generalized) -> 0.52/0.44 (final)`, with within-layer pairs growing.

---

## 6. Sprint 04 (`Algebra Meets Geometry`, Round 3: Probe B `ALGEBRA-TWINS` + Probe D `FIBER-PRISM`)
- **Round 3 decision (`meta/tot_round3_blind_comparison.md`)**: REVIVE B, CONTINUE D, HOLD C, ARCHIVE A.
- **`ALGEBRA-TWINS` (CPU, `340s`, complex128, 8 restarts × 2500 Adam steps, exact budget projection)**: $E_B(G) = \min \|(A_1\otimes A_2\otimes A_3)T_G - D_n\|_F$:

| Group | Type | B=1 | B=2 | B=4 | B=8 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `C6` | abelian | `2.223e-15` | `2.223e-15` | `2.223e-15` | `1.400e-15` |
| `S3` | non-abelian | `5.274e-01` | `4.399e-01` | `4.113e-01` | `4.085e-01` |
| `C8` | abelian | `5.104e-15` | `5.104e-15` | `5.104e-15` | `5.104e-15` |
| `D4` | non-abelian | `4.570e-01` | `3.809e-01` | `3.562e-01` | `3.537e-01` |

- **Predictions**: `R3-P01: CONFIRMED` | `R3-P02: CONFIRMED` | `R3-P03 (Jackpot): FALSIFIED` (B1→B8 reduction S3 `22.6%`, D4 `22.6%` < 30%).
- **Observation (numerical, unproven)**: non-abelian errors saturate at ≈ $1/\sqrt{n}$ (S3 `0.4085` vs `0.4082`; D4 `0.3537` vs `0.3536`). This is consistent with exactly one diagonal slot being unreachable.
- **`FIBER-PRISM` (Colab T4, `ParsevalErr = 3.46e-16`)**: `R3-P04/P05/P06 = NOT_TESTED` because S4 did not generalize (test acc `0.038 / 0.038` at train_frac 0.40). **Round 3 total: `2 CONFIRMED / 1 FALSIFIED / 3 NOT_TESTED`** (`results/sprint04/round3_full_scorecard.json`).
  - **C24 generalized** (te `0.916 / 1.000`, from steps 4000 / 5000): Layer-1 $Q_{\mathrm{fiber}}$ `0.739 -> 0.184` (−75%) and `0.757 -> 0.146` (−81%), against a shuffled baseline of ≈0.93. $P_{\ge 2}$ dropped only `−0.033 / −0.010`, much less than mod 53 ($-0.14..-0.18$).
  - **C24 seed 5300 $R_{\mathrm{horizontal}}$ is unstable**: mean 962, because $E_{2,\mathrm{cross}} \to 0$ during late test-accuracy dips (0.67–0.92). Seed 5301 stays at ≈0.95.
  - **S4 memorized but did not generalize**: Layer-1 $Q_{\mathrm{fiber}}$ only `0.93 -> 0.78..0.84`.
  - **S4 revenge (`train_frac 0.65`, 20k steps, `results/sprint04/s4_revenge_summary.json`)**: final te `0.416 / 0.782`, peak `0.401@19500 / 0.955@11500` (no seed meets the 2-consecutive te ≥ 0.95 rule, so R3-P04..P06 stay NOT_TESTED).
    - **Seed 5301 separates representation geometry from functional order**: late Layer-1 $Q_{\mathrm{fiber}}$ ≈0.12–0.27 while $P_{\ge 2}$ stays ≈0.17–0.28. C24 at 0.40 data had Q 0.15–0.18 with $P_{\ge 2}$ 0.09–0.11. Seed 5300 reaches only Q ≈0.43, $P_{\ge 2}$ 0.24 (`ANOM-S04-D-S4REVENGE-01`, L2, with reservations).

---

## 7. Sprint 05 (`Geometry Beyond Additivity`, Round 4: Probe B `BLOCK-SPECTRA` + Probe D `FIBER-SPLIT`)
- **Round 4 decision (`meta/tot_round4_blind_comparison.md`)**: B + D; HOLD C; ARCHIVE A. Measurement fixes: bounded $H_2$, Walsh and fiber computed on the same full test set, stable window = te ≥ 0.95 points only, and the same train_frac (0.75) for C24 and S4.
- **`BLOCK-SPECTRA` (CPU, `281s`, complex128, 4 restarts + warm start per budget; M3 lightened to 2000 steps)**, normalized error (B = 1, 2, 4, 8):

| Curve | B=1 | B=2 | B=4 | B=8 |
| :--- | :---: | :---: | :---: | :---: |
| S3 sqrt(6)E_B | `1.29196` | `1.07764` | `1.00751` | `1.00060` |
| D4 sqrt(8)E_B | `1.29267` | `1.07723` | `1.00753` | `1.00052` |
| M2 F_2 | `1.28852` | `1.07660` | `1.00744` | `1.00049` |
| M2+M2 copy /sqrt2 | `1.28852` | `1.07660` | `1.00744` | `1.00049` |
| M2+M2 mixed /sqrt2 | `1.28852` | `1.07660` | `1.00744` | `1.00049` |
| M3 F_3 | `2.01799` | `1.73205` | `1.73205` | `1.73205` |

- **Predictions**: `R4-P01: CONFIRMED` (max diff `0.0042`) | `R4-P02 (Jackpot): FALSIFIED` (mixed = copy at every B) | `R4-P03: CONFIRMED` (ratio `1.73121`).
- **Readout**: the isolated $M_2$ block reproduces the S3/D4 curves to within 0.004. That is direct numerical support that the non-abelian saturation is the $M_2(\mathbb{C})$ block. $M_3$ sits at exactly $\sqrt{3}$ from B=2 onward; this may be a local optimum under the lightened search and needs a check.
- **`FIBER-SPLIT` (Colab T4, train_frac 0.75, seeds 5301/5302, `ParsevalErr = 2.13e-16`)**: `R4-P04/P05/P06 = CONFIRMED` → **Round 4 total `5/6 CONFIRMED`** (`results/sprint05/round4_full_scorecard.json`).
  - **Region = te ≥ 0.95 & Layer-1 $Q_{\mathrm{fiber}} \le 0.20$ (after generalization established)**: C24 `P_ge2 0.077`, `H2 0.575`, `Q 0.048`; S4 (seed 5302, steps 8500/9000) `P_ge2 0.162`, `H2 0.217`, `Q 0.114` → differences `+0.085` (threshold 0.08) and `−0.358` (threshold 0.15).
  - **Reservations**: S4 stable generalization in 1 of 2 seeds (seed 5301 final te 0.799), only 2 region points, and seed 5302 collapsed at the next point (te 0.347 at step 9500). The $P_{\ge 2}$ margin is thin.

---

## 8. Sprint 06 (`Hidden Structure Spectroscopy`, Round 5: Probe B `BORDER-SPECTRA` + Probe D `COMMUTATOR-SPECTRUM`)
- **Round 5 decision (`meta/tot_round5_blind_comparison.md`)**: B + D; HOLD C; ARCHIVE A.
- **`BORDER-SPECTRA` (CPU, `complex128`, Adam + L-BFGS polish)**: $M_2$ $B^{-4}$ law:

| Budget | $F_2(B)$ | $g_2(B) = F_2^2 - 1$ | $B^4 g_2(B)$ |
| :---: | :---: | :---: | :---: |
| `B=8` | `1.000486786` | `9.7381e-04` | `3.9887` |
| `B=12` | `1.000096405` | `1.9282e-04` | `3.9983` |
| `B=16` | `1.000030519` | `6.1039e-05` | `4.0002` |

- **Predictions**: `R5-P01: CONFIRMED` | `R5-P02: NOT_TESTED` | `R5-P03: NOT_TESTED`.
- **$M_3$ supplementary exact restriction ($I_7 \le M_3$)**: `exact_restriction_found=False`, `reported_error=None`, `reported_budget=None`.
- **`COMMUTATOR-SPECTRUM` (Colab T4, S4 `5303/5304`, `OrthErr = 3.70e-10`)**: `R5-P04/P05/P06 = FALSIFIED` → **Round 5 total `1 CONFIRMED / 3 FALSIFIED / 2 NOT_TESTED`** (`results/sprint06/round5_full_scorecard.json`).
  - **Seed 5303** reached `te >= 0.95` at step 11500 (2-consec) but not 5-consec (`final 0.924`); **Seed 5304** did not reach (`final 0.535`).
  - **Exchange spectroscopy**: before generalization `z_anti` $P_{\ge 2}$ (`0.40–0.47`) > `z_sym` (`0.18–0.31`), but at generalization `z_sym` surges to `0.334–0.450` (region mean `0.392` vs `0.433`, diff `+0.040 < 0.08`). `H2_sym=0.088 < H2_anti=0.236` (opposite to P06).

---

## 9. Sprint 07 (`Algebraic Spectroscopy`, Round 6: Probe B `DEGENERATION-COMPILER` + Probe D `IRREP-PRISM`)
- **Round 6 decision (`meta/tot_round6_blind_comparison.md`)**: B + Pivot D ($C_6$ vs $S_3$); retire $S_4$ & exchange-symmetry; HOLD C; ARCHIVE A.
- **`DEGENERATION-COMPILER` (CPU, `0.07s`)**:
  - $M_2$ explicit: `B4*(F^2-1) = 4.000000000000` (`rel_err <= 1.42e-14`, `R6-P01: CONFIRMED`).
  - $M_3$ explicit 7-slot: reaches `1.444014` at $B=1024$ (`<= sqrt(2)+0.05`, `R6-P02: CONFIRMED`).
  - $M_3$ LP: `gamma = 3.0`, `alpha = 0.66666667` (quadratic weight is already LP-optimal on fixed 7-slot support; `R6-P03: FALSIFIED`).
- **`IRREP-PRISM` (Colab T4, C6/S3 `5305/5306`, `ConsErr = 1.22e-15`)**: `R6-P04 = FALSIFIED`, `R6-P05/P06 = NOT_TESTED` (C6 `te=0.500/0.333`, S3 `te=0.167/0.167`, all 4 runs ungeneralized at 24 train examples; group-op track placed on HOLD) → **Round 6 total `2 CONFIRMED / 2 FALSIFIED / 2 NOT_TESTED`** (`results/sprint07/round6_full_scorecard.json`).

## 10. Research Phase Transition (`THEOREM-GUIDED DISCOVERY`) & Sprint 23 Summary
- **Phase**: Transitioned from `PURE DISCOVERY` to **`THEOREM-GUIDED DISCOVERY`** (`E: EMPIRICAL` / `M: MATHEMATICAL` / `C: CERTIFIED INSTANCE`; `theory/theorem_candidate_ledger.md`; `.tex`/`.pdf` strictly frozen).
- **Round 22 Scorecard (`results/sprint23/round22_full_scorecard.json`)**: Calibration `1/1 PASS` (`R22-P01`), Exploration `4/5 CONFIRMED` (`R22-P02..P05`), `1/5 FALSIFIED` (`R22-P06`).
- **Key Findings**: (1) Triple separation on `5322 C/D` L1 pairs (pair whitening `6/6=1.000` vs common whitened `0/6`); (2) Step 1224 `tau=0.05` cap cut `E_add` explosion `98.72%` & `g13` drop `93.69%`; (3) **Optimizer Memory Aftershock** in `5321 B` Step 1225 (`0.1845` low-loss jump) & `5322 B` Step 1214 (`0.1220`); (4) `C_global_cap` achieved `w1=0, I=0, m15_FSNR=35.92` but `R1=0.0, P=0.8261`.
