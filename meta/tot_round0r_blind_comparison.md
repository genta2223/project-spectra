# Project SPECTRA — Independent ToT Round 0-R Blind Comparison (`50% Attack × 50% Defense` Re-Calibration)

- **Round ID**: `SPECTRA-TOT-R0R`
- **Date (JST)**: `2026-12-13`
- **Guiding Doctrine**: ***"Observe first. Explain next. Certify when ready."*** (Separating **Discovery Conditions** from **Certification Conditions** so over-defensive pruning does not strangle unexpected structural discoveries before observation).
- **Archive Preservation**: Original conservative Round 0 artifacts (`S1/S2/S3` plan) are preserved non-destructively in `archive/round0_original_plan/`.

---

## 1. Seven Unanimous Blind Convergences Between Gemini (`Neon`) Round 0-R and ChatGPT Round 0-R

When both ensembles audited Round 0 for **Conservative / Defensive Pruning Bias**, Gemini (`Neon`) and ChatGPT independently converged on **all seven core structural reforms**:

| Reform Dimension | Gemini (`Neon`) Round 0-R Blind Position | ChatGPT Round 0-R Blind Position | Reconciled Sprint 01-R Architecture |
| :--- | :--- | :--- | :--- |
| **1. Separating Discovery vs. Certification** | Demanding exact SymPy proofs & full literature clearance *before* running exploratory scans kills serendipity; observe raw phase walls first, certify exact witnesses later. | Explicitly split **L0–L2 Discovery Observation** (allowed high-risk probes, soft axioms, neural scouts) from **L3–L5 Confirmation & Algebraic Certification**. | Codified in `charter/attack_defense_policy.yaml` (`50% Attack × 50% Defense`, Anomaly Levels `L0..L5`). |
| **2. Full Revival of All 4 Routes (Safe Scientific Reframing)** | Revive Neural/Soft-Axiom scouting (`AXIOM-SOFT`), Conversion Walls (`PHASE-WALL`), Operation-Induced Geometry (`GEO-COMPILER`), and Transformer Grokking Geometry (`HEAD-PRISM`) — keeping number-theoretic `abc`/Riemann strictly excluded. | Revive all 4 routes as independent high-contrast probes (`A, B, C, D`), replacing sterile number-theory speculation with concrete mechanistic representation geometry (`HEAD-PRISM`). | **4 Parallel Probes Launched**: `Probe A (AXIOM-SOFT)`, `Probe B (PHASE-WALL)`, `Probe C (GEO-COMPILER)`, `Probe D (HEAD-PRISM)`. |
| **3. Dark-Horse Promotion of Route 3 (`Operations -> Geometry` Inverse Problem)** | Instead of assuming Euclidean metric prices and asking what operations they allow, **flip the arrow**: fix concrete operational rules (`bounded linear`, `non-negative`, `quantized`, `directed communication`) and *invert* what geometry emerges! | Elevated **Operation-Induced Geometry (`GEO-COMPILER`)** to the #1 dark-horse discovery candidate: test whether changing allowed local operations switches the induced cost metric between **Euclidean**, **Hyperbolic / Tree ($\delta_4 \approx 0$)**, and **Strongly Asymmetric Directed** geometries! | Implemented in **`experiments/sprint01r_c_operation_induced_geometry.py`** (`C1` 3 operator rules, `C2` directed 1-bit communication graphs, `C3` held-out Euclidean vs. Poincaré vs. Tree stress & $\delta_4/\mathrm{diam}$). |
| **4. Revival of Route 4 as Grokking Functional Geometry + Mean-Width Blind Spot (`HEAD-PRISM`)** | Track multi-head Transformer representations during modular-addition Grokking using subset convex-hull mean width $W(S)$ to see geometric phase jumps. | Identified a sharp mathematical blind spot of ETG's mean-width functional: **an essential head whose ablation vector $v_i = f(x) - f_{-i}(x)$ lies *inside* the convex hull of other heads has marginal mean-width $\Delta_i W \approx 0$ despite high ablation loss $I_i$ (`Interior Functionality Gap`)**, plus mandatory Value/Output gauge invariance ($V'=VA, W_O'=A^{-1}W_O$) and label-shuffle controls! | Implemented as self-contained GPU script **`colab/colab_probe_d_head_prism_grokking.py`** (modular addition $\bmod 53$, 2L-4H Transformer, functional vs. raw mean width, gauge & shuffle controls). |
| **5. Introduction of Adversarial Twin Search** | Actively hunt for "twins" that look identical to standard spectral invariants (flattening ranks & local singular-value spectra) yet diverge sharply under finite-budget or quantized conversion. | Mandated **Adversarial Twin Search** in Probe B (`flattening rank` match + local SVD spectrum gap $< 0.05$, yet finite-budget conversion error $E_B$ splits by $\ge 2\times$) and **Repulsion Loss** in Probe A (pushing neural price candidates away from trivial singleton entropies while satisfying axioms). | Implemented in **`experiments/sprint01r_b_tensor_conversion_landscape.py` (`B3`)** and **`colab/colab_probe_a_adversarial_neural_spectrum.py`**. |
| **6. Axiom Melting & Spectral Soft Modes (`AXIOM-SOFT`)** | Melt ETG's rigid axioms (`Monotonicity`, `Direct-Sum log-sum-exp`, `Kronecker Additivity`) individually vs. jointly $(\tau_M, \tau_A, \tau_P)$ to see which axiom actually pins which non-diagonal tensor. | Formulate **Axiom Phase Diagram** + normalized constraint Jacobian singular-value decomposition (**Spectral Soft Modes**) on CPU first, paired with full 255-support **Adversarial Neural Spectrum** on GPU. | Split cleanly into CPU scout **`experiments/sprint01r_a_finite_axiom_melting.py`** and Colab GPU **`colab/colab_probe_a_adversarial_neural_spectrum.py`**. |
| **7. Anti-Forced-Unification & Max-2-Probe Promotion Cap** | Never glue 4 probes into an artificial meta-theory (lesson learned from Project ATLAS `case_B` split). | **Hard Cap**: After Sprint 01-R (`CPU scouts + Colab GPU runs`), **at most 2 probes** may advance to Sprint 02; losing probes are archived cleanly on pre-registered criteria. | Enforced in `charter/attack_defense_policy.yaml` (`max_probes_promoted_to_sprint02: 2`). |

---

## 2. Compute Split: Local 16-Core CPU Fast Scouts vs. Google Colab GPU Self-Contained Runs

1. **Local 16-Core CPU (`ProcessPoolExecutor`, $\le 12$ workers, `torch.set_num_threads(1)`, 1–3 min each)**:
   - **Probe C (`GEO-COMPILER`)**: `experiments/sprint01r_c_operation_induced_geometry.py`
   - **Probe B (`PHASE-WALL`)**: `experiments/sprint01r_b_tensor_conversion_landscape.py`
   - **Probe A CPU (`AXIOM-SOFT` Finite Axiom Melting)**: `experiments/sprint01r_a_finite_axiom_melting.py`
2. **Google Colab GPU (Mirrored to `G:\マイドライブ\project-spectra\colab\`, dry-run verified locally)**:
   - **Probe A GPU (`Adversarial Neural Spectrum` over all 255 $2\times 2\times 2$ binary supports + structured orbits)**: `colab/colab_probe_a_adversarial_neural_spectrum.py`
   - **Probe D GPU (`HEAD-PRISM` Modular Addition $\bmod 53$ Grokking & Interior Functionality Gap)**: `colab/colab_probe_d_head_prism_grokking.py`
