# Project SPECTRA — Theorem Candidate Research Ledger (`theory/theorem_candidate_ledger.md`)

> **Status**: Internal Research Ledger (NOT a paper draft; `.tex`/`.pdf` authoring remains strictly frozen).
> **Evidence Classes**:
> - `E` (`EMPIRICAL`): Empirical measurement across archived/new runs.
> - `M` (`MATHEMATICAL`): Exact mathematical statement with explicit assumptions and proof status.
> - `C` (`CERTIFIED INSTANCE`): Machine-checked certificate (`EXACT` rational or `NUMERICAL` residual-bounded) on a concrete archived model state.

---

## Registered Candidates

### 1. `SPECTRA-D-S01` — Whitened Ridge–Truncated OLS Equivalence
- **Class**: `M`
- **Statement**: Let $X_c \in \mathbb{R}^{N \times d}$ be centered training features with thin SVD $X_c = U_r \Sigma_r V_r^\top$ on retained singular values $\sigma_i > \tau \sigma_1$, and define whitened coordinates $Z(x) = (x - \mu) V_r \operatorname{diag}(\sqrt{N}/\sigma_i)$. Then MSE-normalized Ridge regression on $Z$ with penalty $\lambda > 0$ (unpenalized intercept) satisfies $\hat{w}_z = \frac{1}{1+\lambda} \hat{w}_{\mathrm{OLS}, z}$, i.e., its decision boundary is identical to truncated OLS on $\operatorname{col}(U_r)$ and completely eliminates anisotropic singular-value shrinkage $f_i = \sigma_i^2 / (\sigma_i^2 + N\lambda)$.
- **Explicit Assumptions**: $X_c$ centered on train split; retained singular values $\sigma_1 \ge \dots \ge \sigma_r > 0$; unpenalized intercept.
- **Proof Status**: `PROVED` (elementary SVD algebra, verified empirically in Sprint 23 `R22-P01`, `max_white_cov_err = 1.78e-10`).
- **Counterexamples**: None within assumptions (fails out-of-sample if noise dominates tiny singular values).
- **Instance Certificates**: Sprint 23 `results/sprint23/probe_d/sprint23_d_spectral_accessibility_compiler.json`.
- **Novelty Audit**: `NOT_AUDITED`

### 2. `SPECTRA-D-T01` — Shared Readout Compatibility Certificate (Farkas Lemma)
- **Class**: `M` (instance certificates: `C`)
- **Statement**: Given a family of head masks $\mathcal{F}$ and augmented feature matrix $A_{\mathcal{F}} \in \mathbb{R}^{M \times 65}$ with rows $a_{(S,x)} = t_X(x) [H_S(x), 1]$, there exists a single shared linear readout $u \in \mathbb{R}^{65}$ satisfying $A_{\mathcal{F}} u \ge \mathbf{1}$ if and only if there is **no** probability vector $p \in \Delta^{M-1}$ ($p \ge 0, \mathbf{1}^\top p = 1$) such that $A_{\mathcal{F}}^\top p = \mathbf{0}$.
- **Explicit Assumptions**: Finite input/mask set $M = |\mathcal{F}| \cdot 256$; common 65-dimensional augmented readout space.
- **Proof Status**: `PROVED` (Farkas' Lemma / LP strong duality).
- **Counterexamples**: None.
- **Instance Certificates**: Sprint 24 (`results/sprint24/probe_d/shared_readout_certificates.json`): `SHARED_L1_FULL` is `FEASIBLE` on `5322 A/C/D` (falsifying `R23-P02`), whereas `SHARED_ALL` (all 29 masks) is `INFEASIBLE` on `5322 A` (`NUMERICAL`, residual `3.10e-10`) and `5322 C` (`NUMERICAL`, residual `7.82e-10`), and `FEASIBLE` on `5321 A`.
- **Novelty Audit**: `NOT_AUDITED`

### 3. `SPECTRA-D-T02` — Finite Coalition Incompatibility Witness (Helly / Carathéodory Bound)
- **Class**: `M` (instance witnesses: `C`)
- **Statement**: If $A_{\mathcal{F}} u \ge \mathbf{1}$ is infeasible in $\mathbb{R}^{65}$, then by Carathéodory's theorem on $\operatorname{conv}\{a_i\} \subset \mathbb{R}^{65}$ (equivalently Helly's theorem on open half-spaces), there exists an infeasible witness subset $W \subset \mathcal{F} \times \{0..255\}$ of size $|W| \le 66$ and $p_W \in \Delta^{|W|-1}$ with $A_W^\top p_W = \mathbf{0}$.
- **Explicit Assumptions**: Ambient dimension $d+1 = 65$; infeasibility of $A_{\mathcal{F}} u \ge \mathbf{1}$.
- **Proof Status**: `PROVED` (Carathéodory / Helly theorem in $\mathbb{R}^{65}$).
- **Counterexamples**: None.
- **Instance Witnesses**: Sprint 24 (`results/sprint24/probe_d/shared_readout_certificates.json`): Both `5322 A:SHARED_ALL` and `5322 C:SHARED_ALL` yielded sparse Carathéodory/Farkas witnesses of size **`|W| = 65 <= 66`** (`NUMERICAL`, residual `<= 7.82e-10`).
- **Novelty Audit**: `NOT_AUDITED`

### 4. `SPECTRA-D-T03` — Coalition Readout Margin–Convex Hull Duality
- **Class**: `M` (instance measurements: `E` / `C`)
- **Statement**: Define the normalized linear readout margin $\Gamma(A) = \max_{\|u\|_2 \le 1} \min_i a_i^\top u$. Whenever $A u > \mathbf{0}$ is feasible, strong conic duality yields
  $$\Gamma(A) = \min_{p \in \Delta} \|A^\top p\|_2,$$
  and for any coalition family $\mathcal{F}$, monotonicity over constraint sets implies $\Gamma(A_{\mathcal{F}}) \le \min_{S \in \mathcal{F}} \Gamma(A_S)$, with compatibility ratio $K_{\mathrm{compat}}(\mathcal{F}) = \Gamma(A_{\mathcal{F}}) / \min_{S \in \mathcal{F}} \Gamma(A_S) \in [0, 1]$ (and $\Gamma(A_{\mathcal{F}}) \le 0$ if infeasible).
- **Explicit Assumptions**: Euclidean norm $\|u\|_2 \le 1$ on augmented 65D readout vector; finite constraint set.
- **Proof Status**: `PROVED` (Sion's minimax / convex hull nearest-point duality).
- **Counterexamples**: None.
- **Instance Verification**: Sprint 24 (`results/sprint24/probe_d/sprint24_d_shared_readout_certificate.json`): Zero monotonicity violations (`0`), synthetic primal-dual gap `2.22e-16`; compatibility ratio $K_{\mathrm{compat}}(\mathrm{SHARED\_L1\_FULL})$ drops sharply from `0.939` (`5321 A`) to `0.107` (`5322 A`), `0.049` (`5322 C`), and `0.011` (`5322 D`), yet train192 shared max-margin Head rescues `6/6` (`5322 A, C`) and `4/6` (`5322 D`) on `test64` (falsifying `R23-P03`).
- **Novelty Audit**: `NOT_AUDITED`

### 5. `SPECTRA-D-M01` — Exact AdamW First-Moment Update Decomposition
- **Class**: `M`
- **Statement**: At any AdamW step $t \ge 1$ with first moment $m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$ and bias-corrected denominator $D_t = \sqrt{\hat{v}_t} + \epsilon$, the adaptive parameter step $u_t = -\eta \frac{\hat{m}_t}{D_t}$ decomposes identically into a history term and a current-gradient term:
  $$u_t = u_t^{\mathrm{history}} + u_t^{\mathrm{current}}, \quad u_t^{\mathrm{history}} = -\eta \frac{\beta_1 m_{t-1}}{(1 - \beta_1^t) D_t}, \quad u_t^{\mathrm{current}} = -\eta \frac{(1 - \beta_1) g_t}{(1 - \beta_1^t) D_t}.$$
- **Explicit Assumptions**: Standard PyTorch `AdamW` update rule without AMSGrad.
- **Proof Status**: `PROVED` (exact algebraic identity; dynamical stability theorem: `NOT_ESTABLISHED`).
- **Counterexamples**: None for the algebraic identity.
- **Instance Verification**: Sprint 24 (`results/sprint24_colab/probe_d/colab_sprint24_d_results.json`): Verified numerically across dense windows and Step 1225 counterfactual (`max_adamw_decomp_err = 2.46e-07` in float32).
- **Novelty Audit**: `NOT_AUDITED`

### 6. `SPECTRA-D-M05` — Coalition Compatibility Tax Identity
- **Class**: `M`
- **Statement**: Define the minimum readout norm budget $B_*(A) = \min \{\|u\|_2 : A u \ge \mathbf{1}\}$. Whenever $A u \ge \mathbf{1}$ is feasible, $B_*(A) = 1 / \Gamma(A)$, and for any coalition family $\mathcal{F}$,
  $$\frac{B_*(A_{\mathcal{F}})}{\max_{S \in \mathcal{F}} B_*(A_S)} = \frac{1}{K_{\mathrm{compat}}^{\mathrm{matched}}(\mathcal{F})}, \quad K_{\mathrm{compat}}^{\mathrm{matched}}(\mathcal{F}) = \frac{\Gamma(A_{\mathcal{F}})}{\min_{S \in \mathcal{F}} \Gamma(A_S)}.$$
- **Explicit Assumptions**: Feasibility of $A_{\mathcal{F}} u \ge \mathbf{1}$ in common 65D augmented readout space; denominator includes all masks in $\mathcal{F}$ (including `full` when `full` $\in \mathcal{F}$).
- **Proof Status**: `DERIVED` (`full_mask_denominator_audit: VERIFIED` in Sprint 25: $\Gamma_{\mathrm{full}} = 2.80..5.80 \gg \min_{S \in \mathrm{L1}} \Gamma_S$, yielding $T_{\mathrm{compat}} = 1.07\times$ [`5321 A`] / $9.32\times$ [`5322 A`] / $20.33\times$ [`5322 C`] / $92.52\times$ [`5322 D`]).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 7. `SPECTRA-D-M06` — One-Step Optimizer Memory Response Identity
- **Class**: `M`
- **Statement**: From a fixed parameter/second-moment state with AdamW history step $h = u_t^{\mathrm{history}}$ and current-gradient step $c = u_t^{\mathrm{current}}$, scaling the incoming first moment $m_{t-1} \mapsto s m_{t-1}$ ($s \in [0, 1]$) without altering $g_t$ or $v_t$ yields $u_{\mathrm{kept}} = h + c$, $u_{\mathrm{scaled}} = s h + c$, and exact difference
  $$u_{\mathrm{kept}} - u_{\mathrm{scaled}} = (1 - s) h.$$
- **Explicit Assumptions**: Fixed parameters, $g_t$, $v_t$, and step $t$ across counterfactual branches.
- **Proof Status**: `DERIVED` (verified on `5321@1225`: predicted `0.04434` vs observed `0.0443`).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 8. `SPECTRA-D-M07` — Certificate Hitting Bound
- **Class**: `M`
- **Statement**: If $\{W_j\}_{j=1}^m$ is a collection of infeasible Farkas witness subsets for $A u \ge \mathbf{1}$, then any linear readout $u \in \mathbb{R}^{65}$ must violate the strict positive-margin constraint $a_i^\top u > 0$ on at least one constraint in every $W_j$; in particular, the minimum number of violated constraints is bounded below by the hitting number $\tau(\{W_j\})$ (and $\ge m$ if witnesses are pairwise disjoint).
- **Explicit Assumptions**: Each $W_j$ admits a valid Farkas certificate $p_j \in \Delta^{|W_j|-1}$ with $A_{W_j}^\top p_j = \mathbf{0}$.
- **Proof Status**: `DERIVED`.
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 9. `SPECTRA-D-E06` — Stability–Preservation Separation
- **Class**: `E` (`COUNTEREXAMPLE_ASSET`)
- **Statement**: Achieving zero test-accuracy instability across all 1,001 post-fork steps ($N_{\mathrm{bad,all}} = 0$) does NOT guarantee monotone preservation of pairwise head coalitions.
- **Witness Instance**: Sprint 24 `seed 5321 B_moment_consistent_cap` maintained `te >= 0.95` at all 1,001 steps (`N_bad_all = 0`, `I = 0.0`, only 2 caps) yet exhibited a transient pair drop (`R_2@1250 = 3/28`) and settled at `pair_pres = 20/23` (`0.8696 < 0.90`).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 10. `SPECTRA-D-C01` — Shared Readout Incompatibility of Archived Feature Matrices
- **Class**: **`C` (`CERTIFIED INSTANCE`)** — promoted in Sprint 25 (`R24-P02: CONFIRMED`; `internal_exact_verification: PASS_REPORTED`, **`independent_certificate_audit: PASS`** in Sprint 26 `results/sprint26/probe_d/independent_certificate_verification.json`, tamper rejection `PASS`)
- **Statement**: On archived Sprint 20 feature matrix `seed_5322_C_backbone_relief`, no single 65D linear readout strictly separates all 29 masks (`SHARED_ALL`, 28 pairs + full) across all 256 inputs.
- **Exact Certificate (`results/sprint25/probe_d/exact_coalition_certificates.json`)**: **`EXACT` zero-residual rational Farkas certificate** (`|W| = 66 <= 66`, `21` distinct masks, $p_i \ge 0$, $\sum p_i = 1$, $A_W^\top p = \mathbf{0}$ identically in `fractions.Fraction` on exact IEEE dyadic rationals from stored `float32` features; residual `0.0`). On `seed_5322_A_strong_all`, certificate remains `NUMERICAL` (`|W| = 65`, `22` masks, residual `3.10e-10`).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 11. `SPECTRA-D-M08` — Coalition Error-Budget Certificate
- **Class**: `M`
- **Statement**: Given a coalition family $\mathcal{F}$ with per-mask error budget $k$ (at most $k$ inputs per mask violating $a_{S,x}^\top u > 0$), feasibility of $\max_{S \in \mathcal{F}} e_S(u) \le k$ is certified constructively by any finite readout $u$ verified in exact arithmetic over all $|\mathcal{F}| \cdot 256$ constraints, while infeasibility is lower-bounded by certificate hitting constraints over incompatible witness families $\{W_j\}$.
- **Proof Status**: `DERIVED` (`empirical_application: VERIFIED` in Sprint 26: exact-verified error-budget construction over 7,424 constraints gives `max_viol = 24 (110/7424)` on `5322 C`, `max_viol = 15 (67/7424)` on `5322 A`, `0/7424` on `5321 A`; 2 exact certificates share 3 constraints, hitting bound `>= 1`).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 12. `SPECTRA-D-E07` / `SPECTRA-D-C02` — 8-Mask Localized Exact Incompatibility Certificate
- **Class**: **`C` (`CERTIFIED_STRUCTURAL_ASSET`; `track_status: SUCCESSFUL_HOLD`)** — full-hull upper bound certified in Sprint 28 (`R27-P03: CONFIRMED`)!
- **Statement**: On the pre-fixed reduced 8-mask subfamily $\mathcal{F}_8 = [65, 68, 96, 130, 144, 160, 192, 255]$ (`L0=0, L1=4, cross=3, full=True`) of `5322 C_backbone_relief`, no single 65D linear readout strictly separates all 2,048 constraints, whereas every proper 7-mask deletion admits a strictly positive-margin separating readout.
- **Exact Certificate (`results/sprint26/probe_d/error_budget_certificates.json`, `results/sprint27/probe_d/{exact_deletion_witnesses.json, robust_incompatibility_certificate.json}`, `results/sprint28/probe_d/full_hull_exact_bound_certificates.json`)**: **`EXACT` zero-residual rational Farkas certificate** (`|W| = 66 <= 66`, residual `0.0`, `independent_verification: PASS`; **`inclusion_minimality: CERTIFIED (8/8 EXACT_FEASIBLE)`** over 1,792 constraints with `min_exact_margin = 4.00e-05..5.88e-04`; **`induced_compatibility_complex: BOUNDARY_OF_7_SIMPLEX (H_6)`**; **`witness_simplex_robustness: r_0 = 1.616e-12 (scope: EXISTING_66_VERTEX_WITNESS_SIMPLEX, ratio = 3.20e-6)`**; **`full_constraint_hull: [1.616e-12, 1.572e-08] < eps_ref = 5.100e-07 (ratio = 0.03081, R27-P03 CONFIRMED)`**).
- **Explicit Scope & Caveats**:
  1. 130-point lower-bound construction at $100 r_0$: `attempted=1, certified=0, remaining=NOT_EVALUATED, target_cube_containment=UNKNOWN` (`R27-P02: FALSIFIED`, $L_{\mathrm{hull}}$ retained at $r_0$).
  2. Perturbation domain is the augmented 65-coordinate matrix $A_{\mathcal{F}_8}$ (fixed-bias perturbation and real parameter perturbation remain `NOT_CERTIFIED`).
  3. Reference scale domain difference: Sprint 27 $\epsilon_{\mathrm{ref}} = 5.048 \times 10^{-7}$ (max over 66 support vertices) vs Sprint 28 $\epsilon_{\mathrm{ref}} = 5.100 \times 10^{-7}$ (max over all 2,048 constraints).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 13. `SPECTRA-D-E08` — Intervention-Free Stable Trajectories
- **Class**: `E`
- **Statement**: Brand-new seeds `5323, 5324` under identical Step 0→1000 protocol remained naturally below the `tau=0.05` cap threshold across all 1,000 post-fork updates (`cap = 0`, `N_bad_all = 0`), establishing that shock-prone vs intervention-free trajectories are bifurcated at Step 1000 formation.
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 14. `SPECTRA-D-E09` — Cross-Order Robustness Separation
- **Class**: `E` (`COUNTEREXAMPLE`)
- **Statement**: Even along an intervention-free, zero-instability trajectory (`seed 5324`: `cap = 0`, `N_bad_all = 0`), pairwise robustness can strictly improve (`R_2: 23/28 -> 26/28`, `P_pres = 1.0`) while single-head autonomy simultaneously collapses (`R_1: 0.25 -> 0.0`).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 15. `SPECTRA-D-M09` — Minimal Obstruction Criterion (MUS)
- **Class**: `M`
- **Statement**: An incompatible coalition family $\mathcal{F}$ is inclusion-minimal (MUS) iff $\mathcal{F}$ admits a valid Farkas incompatibility certificate AND every proper deletion $\mathcal{F} \setminus \{S\}$ ($S \in \mathcal{F}$) admits a strictly positive-margin separating readout $u_S$ verified over all constraints in $\mathcal{F} \setminus \{S\}$.
- **Proof Status**: `DERIVED` (`empirical_application: VERIFIED` in Sprint 27 `R26-P02: CONFIRMED` — `C02` certified as an 8-mask MUS with 8/8 `EXACT_FEASIBLE` deletions).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 16. `SPECTRA-D-M10` — Robust Coalition Incompatibility Radius
- **Class**: `M`
- **Statement**: Given an affinely independent 66-constraint Farkas simplex $D = \begin{bmatrix} A_W^\top \\ \mathbf{1}^\top \end{bmatrix} \in \mathbb{Q}^{66 \times 66}$ with strictly positive certificate $p > 0$ and $D^{-1} = [B \mid p]$, any entrywise perturbation $\|\Delta A_W\|_\infty < r_\infty = \min_i \frac{p_i}{\|B_{i,:}\|_1}$ preserves incompatibility (simplex interior containment of the origin).
- **Proof Status**: `DERIVED` (`empirical_application: VERIFIED_SUB_FP32` in Sprint 27 `R26-P03: FALSIFIED` — exact `rank=66`, all `p_i > 0`, `r_inf = 1.616e-12 < 2^-24 * M = 5.048e-07` due to `max_B_row_l1 = 1.86e+08`).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 17. `SPECTRA-D-M11` — Coalition Residual Compensation Identity
- **Class**: `M`
- **Statement**: For a head pair $\{i, j\}$ with non-additive interaction $K_{ij} = z_{ij} - z_i - z_j + z_\varnothing$, additive residual prediction $\widetilde{r}_{ij} = r_i + r_j - r_\varnothing$, and interaction residual $r_K = r_{ij} - \widetilde{r}_{ij}$, the residual energy satisfies the exact algebraic identity
  $$\|r_{ij}\|_2^2 - \|\widetilde{r}_{ij}\|_2^2 = 2 \langle \widetilde{r}_{ij}, r_K \rangle + \|r_K\|_2^2.$$
- **Proof Status**: `DERIVED`.
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 18. `SPECTRA-D-E10` — Formation Reserve Prospective Prediction (`SUCCESSFUL_HOLD`)
- **Class**: `E` (`status: SUCCESSFUL_HOLD`, scope: original `k in {4, 6}` mask distribution)
- **Statement**: Pre-fixed Step-1000 Formation Reserve rule (`Q_reserve < 10.0` or `acc < 0.95` or `b_S <= 0` $\Rightarrow$ `HIGH`) achieved **`6/6` prospective accuracy** across brand-new seeds `[5325..5330]` (`HIGH: [5326, 5328, 5329] -> N_shock > 0`, `LOW: [5325, 5327, 5330] -> N_shock = 0`).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 19. `SPECTRA-D-E11` — Complete Singleton Carrier Swap
- **Class**: `E`
- **Statement**: On `seed 5328`, single-head sufficiency rate remained constant (`R_1: 1/8 -> 1/8`) while the carrier head completely swapped (`h3 -> h7`, `P_1 = 0.0`).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 20. `SPECTRA-D-E12` — Signal Growth Coexisting with Singleton Erosion
- **Class**: `E`
- **Statement**: On shock-free `seed 5325` (`N_shock = 0`, `N_bad_all = 0`, `R_2 = 28/28`, `P_2 = 1.0`), heads `h3` and `h6` lost singleton sufficiency despite increasing target amplitude $b_X$ as their additive leakage $E_{\mathrm{add}}$ grew `~4.6–4.8x`.
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 21. `SPECTRA-D-E13` — Sprint 20 vs Sprint 25 Static Protocol Equivalence (`AUDIT PASS`)
- **Class**: `E` (`AUDIT PASS`)
- **Statement**: Static and bit-level audit verified zero functional differences in Step 0→1000 pre-training protocol between Sprint 20 and Sprint 25 (all 5 dataset arrays bit-identical).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 22. `SPECTRA-D-M12` — Coalition Compatibility Complex
- **Class**: `M`
- **Statement**: Given a coalition family $\mathcal{F}$, define the abstract simplicial complex $\mathcal{K}(\mathcal{F}) = \{ \mathcal{G} \subseteq \mathcal{F} : \mathcal{G} \text{ admits a shared linear readout} \}$. Whenever $\mathcal{F}$ is an inclusion-minimal incompatible family (MUS) of size $m$, the induced complex is the boundary of an $(m-1)$-simplex $\mathcal{K}|_{\mathcal{F}} = \partial\Delta^{m-1} \simeq S^{m-2}$ with non-trivial homology $H_{m-2}(\mathcal{K}|_{\mathcal{F}}) \cong \mathbb{Z}$.
- **Proof Status**: `DERIVED` (`C02` applied in Sprint 27: $\mathcal{K}|_{\mathcal{F}_8} = \partial\Delta^7 \simeq S^6$, $H_6 \cong \mathbb{Z}$).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 23. `SPECTRA-D-M13` — Full-Hull Robustness Duality
- **Class**: `M`
- **Statement**: For a finite constraint set $A \subset \mathbb{R}^{d}$ with convex hull $K = \operatorname{conv}(A)$, the exact $\ell_\infty$ incompatibility perturbation radius satisfies $r_*(K) = \min_{\|v\|_1 = 1} h_K(v)$ where $h_K(v) = \max_{a \in A} a^\top v$. Consequently, any dual direction $v \neq 0$ gives an exact upper bound $r_*(K) \le h_K(v) / \|v\|_1$, while exact convex-hull membership of the $2d$ cross-polytope vertices $\pm d \cdot r_L e_j \in K$ certifies the exact lower bound $r_*(K) \ge r_L$.
- **Proof Status**: `DERIVED` (`empirical_application: VERIFIED` in Sprint 28 — certified exact full-hull interval `[1.616e-12, 1.572e-08]` on `C02` 2,048 constraints; `U_hull = 0.03081 * eps_ref < eps_ref` [`R27-P03 CONFIRMED`], `100*r_0` cross-polytope failed at `e0_pos` [`R27-P02 FALSIFIED`]).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 24. `SPECTRA-D-M14` — Additive Margin Budget
- **Class**: `M`
- **Statement**: Defining the exact additive pair proxy $z_{ij}^{\mathrm{ADD}} = z_i + z_j - z_\varnothing$ and per-input signed margin $m_S(x) = t_X(x) z_S(x)$, the additive proxy satisfies the exact pointwise margin budget identity $m_{ij}^{\mathrm{ADD}}(x) = m_i(x) + m_j(x) - m_\varnothing(x)$, and differs from the true pair margin by $m_{ij}(x) - m_{ij}^{\mathrm{ADD}}(x) = t_X(x) K_{ij}(x)$.
- **Proof Status**: `DERIVED`.
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 25. `SPECTRA-D-E14` — Amplitude-Fixed Non-Additive Residual Compensation
- **Class**: `E`
- **Statement**: On Sprint 27 `seed 5325 A_original` (exact Sprint 26 reproduction, `max_abs_diff=0.0`), all 13/13 sufficient pairs containing eroded singletons `h3` or `h6` exhibit strictly positive residual compensation $C_{ij} > 0$, of which `2/13` (`h1_h3`, `h1_h6`) lose 95% sufficiency under amplitude-fixed residual-interaction ablation (`all28 = 6/28`, `R26-P04: CONFIRMED`).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 26. `SPECTRA-D-E15` — Uniform Singleton Coverage and Functional Autonomy
- **Class**: `E` (`status: PARTIAL_SUCCESS / LONG_TERM_LIMIT` — exploratory `2/2` [`5325, 5328`], prospective `1/2` [`5330`], long-term Step 2000→3000 shows late collapse on `5330 K` [`R_1: 8/8 -> 2/8, N_shock=39, bad=2`])
- **Statement**: Fixed 10% uniform cyclic single-head coverage (`C_uniform_singleton`, `100/1000` steps) achieved complete single-head autonomy (`R_1 = 1.0`, `min_h acc_256({h}) = 1.0`, `R_2 = 1.0`) on `5325, 5328, 5330` at Step 2000 (`R27-P04: CONFIRMED`), failed on `HIGH`-risk `5329` (`S1 = 3/8, bad = 85`), and in Sprint 29 long-term continuation (`5330 K`) suffered late collapse after Step 2900. Selective singleton preservation `B_preserve_singleton` remains `CONDITIONAL_SUCCESS / HOLD`.
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 27. `SPECTRA-D-E16` — Coexistence of Large Updates and High Robustness (`COUNTEREXAMPLE_ASSET`)
- **Class**: `E` (`COUNTEREXAMPLE_ASSET`)
- **Statement**: Frequent post-fork updates exceeding the shadow threshold $\tau = 0.05$ do NOT imply test instability or coalition degradation: Sprint 27 `C_matched_singleton` logged `N_shock = 185 (5325)` and `306 (5328)` yet achieved `N_bad_all = 0` across all 1,001 steps and the highest robustness metrics (`R_1 = R_2 = P_1 = P_2 = A_mid = 1.0`).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 28. `SPECTRA-D-M15` — Compression–Compensation 4-Condition Decomposition
- **Class**: `M`
- **Statement**: For any non-empty head subset $S$, write $z_S = b_S t_X + r_S$ and $z_S^{\mathrm{ADD}} = \sum_{h \in S} z_{\{h\}} - (|S|-1) z_\varnothing = b_S^{\mathrm{ADD}} t_X + r_S^{\mathrm{ADD}}$. The 4 conditions `ORIG` ($b_S t_X + r_S$), `RI` ($b_S t_X + r_S^{\mathrm{ADD}}$), `ADD` ($b_S^{\mathrm{ADD}} t_X + r_S^{\mathrm{ADD}}$), and `SR` ($b_S^{\mathrm{ADD}} t_X + r_S$) cleanly separate target-amplitude compression $D_S = b_S^{\mathrm{ADD}} - b_S$ from residual interaction $r_S - r_S^{\mathrm{ADD}}$.
- **Proof Status**: `DERIVED`.
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 29. `SPECTRA-D-M16` — Exact Functional Margin Threshold
- **Class**: `M`
- **Statement**: For bit-1 logit $z = b t_X + r$ on all 256 inputs ($t_X(x) \in \{\pm 1\}$), the strict positive-margin accuracy satisfies $\mathrm{acc}_>(z) \ge 244/256$ ($\approx 0.953125 \ge 0.95$) if and only if $b > q_{(244)}(r)$, where $q_{(244)}(r)$ is the 244th order statistic of $-t_X(x) r(x)$ across $x \in \{0..255\}$.
- **Proof Status**: `DERIVED`.
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 30. `SPECTRA-D-M17` — Compression–Compensation Balance Identity
- **Class**: `M`
- **Statement**: Defining the 95%-threshold functional margin excess $\rho_{\mathrm{ORIG}} = b_S - q_{(244)}(r_S)$, $\rho_{\mathrm{ADD}} = b_S^{\mathrm{ADD}} - q_{(244)}(r_S^{\mathrm{ADD}})$, compression $D_S = b_S^{\mathrm{ADD}} - b_S$, and threshold-relief $H_S = q_{(244)}(r_S^{\mathrm{ADD}}) - q_{(244)}(r_S)$, the exact balance identity holds:
  $$\rho_{\mathrm{ORIG}} - \rho_{\mathrm{ADD}} = H_S - D_S.$$
- **Proof Status**: `DERIVED`.
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 31. `SPECTRA-D-E18` — Coexistence of Full `ADD` Sufficiency and `RI` Failure (`SCALE_CONDITIONAL_INTERPRETATION`)
- **Class**: `E` (`SCALE_CONDITIONAL_INTERPRETATION` — per `SPECTRA-D-M18`, `RI` vs `RI-norm` difference is governed by positive gain scaling $\kappa > 0$)
- **Statement**: In Sprint 28, both `5329 C` (`ADD 28/28, RI 19/28, M11_crit 9/28`) and `5330 C` (`ADD 28/28 [both-bit 100%], RI 22/28, M11_crit 6/28, b_K in [-4.89, -3.81]`) exhibited complete additive pair sufficiency alongside `RI` failure, reflecting strong target-amplitude compression $b_K < 0$ compensated by residual suppression (scale-conditional under unnormalized `RI`).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 32. `SPECTRA-D-E19` — All-255 Non-Empty Mask OR-Type Sufficiency
- **Class**: `E`
- **Statement**: On prospective seed `5330 C_uniform_singleton`, every single one of the 255 non-empty head subsets achieved $\ge 95\%$ sufficiency (`R_k = [0, 1, 1, 1, 1, 1, 1, 1, 1]`, `D_hole = 0.0`, `min_h acc_256({h}) = 1.0`).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 33. `SPECTRA-D-E20` — Shared-Readout Margin Amplification under Uniform Coverage
- **Class**: `E`
- **Statement**: On Sprint 27 `5325, 5328`, `C_matched_singleton` amplified shared-readout $\Gamma_{\ell_2}$ by `23.9x / 30.3x` on `SHARED_SINGLE_FULL` (9 masks) and `3.8x / 6.8x` on `SHARED_ALL` (29 masks) relative to `A_original` (with the caveat of unnormalized pre-head feature scale change).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 34. `SPECTRA-D-E21` / `SPECTRA-D-E22` — Transient Instability and High-Risk Destabilization under Uniform Coverage
- **Class**: `E`
- **Statement**: (`E21`) On `LOW`-risk `5330 C`, complete functional autonomy coexisted with brief mid-trajectory instability (`N_bad_all = 5`). (`E22`) On `HIGH`-risk `5329 C`, uniform singleton coverage exacerbated instability (`N_bad_all = 85`, `min_t P_2 = 0.0`, `N_shock = 765`), establishing risk-stratified limits of uniform coverage.
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 35. `SPECTRA-D-M18` — Positive-Scale Classification Equivalence (`CALIBRATION_ASSET`)
- **Class**: `M` (`CALIBRATION_ASSET` — `RI-norm` reclassified from discovery to calibration identity)
- **Statement**: For $\kappa = b_S / b_S^{\mathrm{ADD}} > 0$, $z_{\mathrm{RI-norm}} = b_S t_X + \kappa r_S^{\mathrm{ADD}} = \kappa (b_S^{\mathrm{ADD}} t_X + r_S^{\mathrm{ADD}}) = \kappa z_{\mathrm{ADD}}$, which is strictly sign-equivalent to $z_{\mathrm{ADD}}$ on every input.
- **Proof Status**: `DERIVED`.
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 36. `SPECTRA-D-M19` — Scale-Invariant Functional Margin Reserve
- **Class**: `M`
- **Statement**: For $b > 0$, define normalized residual $e = r / b$ and scale-invariant 95% / 100% functional margin reserves $\widehat\rho_{95} = 1 - q_{(244)}(r/b) = \rho_{95} / b$ and $\widehat\rho_{100} = 1 - q_{(256)}(r/b) = \rho_{100} / b$. Both are strictly invariant under arbitrary positive scalar rescaling $z \mapsto c z$ ($c > 0$).
- **Proof Status**: `DERIVED`.
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 37. `SPECTRA-D-M20` — Cardinality-Constrained Additive Margin Bound
- **Class**: `M`
- **Statement**: Writing per-head additive margin increment $a_h(x) = m_{\{h\}}(x) - m_\varnothing(x)$ with ascending order statistics $a_{(1)}(x) \le \dots \le a_{(8)}(x)$, the worst-case 1st-order additive margin over all size-$k$ coalitions satisfies the exact closed form $\min_{|S|=k} m_S^{\mathrm{ADD}}(x) = m_\varnothing(x) + \sum_{i=1}^k a_{(i)}(x)$.
- **Proof Status**: `DERIVED`.
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 38. `SPECTRA-D-M21` — Universal Input Core
- **Class**: `M`
- **Statement**: Define $G_*^{\mathrm{ADD}} = \{x \in \{0..255\} : \min_{1 \le k \le 8} \min_{|S|=k} m_S^{\mathrm{ADD}}(x) > 0\}$. Then $|G_*^{\mathrm{ADD}}| \ge 244$ is a sufficient (but not necessary) condition for all 255 non-empty additive masks to achieve $\ge 95\%$ strict positive-margin accuracy.
- **Proof Status**: `DERIVED`.
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 39. `SPECTRA-D-C03` (Candidate) & `SPECTRA-D-C04` (Candidate) — Exact Rational Margin Certificates
- **Class**: `C` (Candidate finite instances; Sprint 29 `results/sprint29/probe_d/exact_functional_margin_certificates.json`)
- **Statement**: (`C03`) All `15/15` existing critical pairs (`5329 C: 9/9`, `5330 C: 6/6`) satisfy the exact dyadic rational order chain $q_{(244)}(r) < b \le q_{(244)}(r_{\mathrm{ADD}}) < b_{\mathrm{ADD}}$. (`C04`) On `5330 C` Step 2000, exact dyadic arithmetic certifies System B both-bit `ADD` sufficiency on `221/255` non-empty masks (`min_ok = 199/256`).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 40. `SPECTRA-D-E23` & `SPECTRA-D-E24` — Higher-Order Compression-Compensation & Bit-0 Extrapolation Barrier
- **Class**: `E`
- **Statement**: (`E23`) On `5330 C` Step 2000, all `219/219` higher-order masks ($k \ge 3$; non-independent subsets of one model) satisfy $D_S > 0$, $C_S > 0$, `ORIG` & `ADD` sufficient, and `RI` insufficient (`R28-P03: CONFIRMED`). (`E24`) On `5330 C`, System A (`bit-1 ADD`) achieves `255/255` whereas System B (`both-bit ADD`) drops to `221/255` (`34` failures from bit-0 additive extrapolation).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 41. `SPECTRA-D-E25`, `SPECTRA-D-E26` (`COUNTEREXAMPLE_ASSET`), & `SPECTRA-D-E27` — Silent Autonomy Erosion, Late Kept-Coverage Collapse, and Dynamic Separation
- **Class**: `E` (`E26: COUNTEREXAMPLE_ASSET`)
- **Statement**: (`E25`) Under `5330 W_withdraw_coverage`, zero shocks/bad steps (`N_shock=0, N_bad_all=0`, `FSNR: 786 -> 1248`) masked severe silent autonomy erosion (`R_1: 8/8 -> 2/8`, `ADD_255: 221 -> 107`). (`E26`) Under `5330 K_keep_coverage`, `8/8` autonomy held through Step 2900 before collapsing (`N_shock=39, bad=2, R_1=2/8, R_2=16/28, F_all=212/255, FSNR=9.0`). (`E27`) Real-model sufficiency and 1st-order `ADD` sufficiency diverged in opposite directions between `5330 K` (`F_all=212, ADD=234`) and `5330 W` (`F_all=247, ADD=107`). Note: `5328 W` retained `8/8` 95%-sufficient singletons (`min_s = 0.9922`, `F_all=255/255`, `ADD_both=255/255`) over Step 2000→3000 with caveat of growing `h5` residual.
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 42. `SPECTRA-D-M22` — Pure Additive Extrapolation Mean-Margin Criterion
- **Class**: `M`
- **Statement**: For a $k$-head coalition $S$ with $m_\varnothing(x) > 0$, the 1st-order additive margin $m_S^{\mathrm{ADD}}(x) = \sum_{h \in S} m_{\{h\}}(x) - (k-1) m_\varnothing(x) \le 0$ holds if and only if the mean singleton margin $\overline{m}_S(x) = \frac{1}{k}\sum_{h \in S} m_{\{h\}}(x)$ satisfies $\frac{\overline{m}_S(x)}{m_\varnothing(x)} \le 1 - \frac{1}{k}$.
- **Proof Status**: `DERIVED` (`empirical_application: PENDING` in Sprint 31 CPU).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 43. `SPECTRA-D-M23` — Normalized Temporal Interaction Decomposition
- **Class**: `M`
- **Statement**: For any pair $S$ and step $t$ with $b_{\mathrm{ADD},t}, b_{\mathrm{ORIG},t} > 0$, define normalized margins $A_t(x) = t_X(x) z_{\mathrm{ADD},t}(x) / b_{\mathrm{ADD},t}$, $O_t(x) = t_X(x) z_{\mathrm{ORIG},t}(x) / b_{\mathrm{ORIG},t}$, and normalized interaction $J_t(x) = O_t(x) - A_t(x)$. Temporal cross-transplantation (`BASE` $A_{t_0}+J_{t_0}$, `CURRENT` $A_{t_1}+J_{t_1}$, `FROZEN_INTERACTION` $A_{t_1}+J_{t_0}$, `TRANSPLANTED_INTERACTION` $A_{t_0}+J_{t_1}$) separates initial latent compensation from temporally acquired compensation.
- **Proof Status**: `DERIVED` (`empirical_application: PENDING` in Sprint 31 CPU).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 44. `SPECTRA-D-M24` — Exact Compensation-Change Functional Accounting Identity
- **Class**: `M`
- **Statement**: Comparing `CURRENT` ($m_{11} = A_{t_1} + J_{t_1}$) against `FROZEN_INTERACTION` ($m_{10} = A_{t_1} + J_{t_0}$) under strict positive-margin counts $N_{11}, N_{10}$ with additional rescue set $G_\Delta^+ = \{x : m_{10}(x) \le 0 < m_{11}(x)\}$ and additional damage set $G_\Delta^- = \{x : m_{10}(x) > 0 \ge m_{11}(x)\}$, the exact accounting identity holds: $N_{11} - N_{10} = |G_\Delta^+| - |G_\Delta^-|$.
- **Proof Status**: `DERIVED` (`empirical_application: PENDING` in Sprint 31 CPU).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 45. `SPECTRA-D-M25` — Order-Statistic Lipschitz Stability Bound for Normalized Margin Reserve
- **Class**: `M`
- **Statement**: For a head $h$ with normalized residual $e_h(t) = r_h(t)/b_h(t)$ ($b_h > 0$) and step-wise $\ell_\infty$ change $L_h(t) = \|e_h(t) - e_h(t-1)\|_\infty$, the 1-step change in scale-invariant margin reserve satisfies $|\widehat\rho_{95,h}(t) - \widehat\rho_{95,h}(t-1)| \le L_h(t)$ (1-Lipschitz property of order statistics in $\ell_\infty$).
- **Proof Status**: `DERIVED` (`empirical_application: PENDING` in Sprint 31 GPU).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 46. `SPECTRA-D-E28`, `SPECTRA-D-E29`, & `SPECTRA-D-E30` — Sprint 30 Official Findings (`R29-P01..P06`)
- **Class**: `E` (`R29-P01: PASS`, `R29-P02/P03/P04: CONFIRMED`, `R29-P05/P06: FALSIFIED`; all 4 GPU replays `final_logit_max_abs_diff = 0.0`)
- **Statement**:
  - (`E28`) Exact dyadic verification confirmed `34/34` failing System B masks on `5330@2000` have strict majority `PURE_ADDITIVE_EXTRAPOLATION_FAILURE` (`R29-P02`), and `6/6` `ORIG`-sufficient / `ADD_B`-insufficient pairs on `5330 W@3000` exhibit strict scale-invariant non-additivity $\widehat\rho_{95}^{\mathrm{ORIG}} > \widehat\rho_{95}^{\mathrm{ADD}}$ (`R29-P03`). `5328 W@3000` achieved `255/255` exact strict `ADD_B` (`|G*_ADD(both)| = 253 >= 244`).
  - (`E29`) On `5330 W`, `6/6` eroded heads exhibited `HALF_RESERVE_EROSION` 80–300 steps before first 95% loss (`R29-P04 CONFIRMED`), **with explicit caveat that specificity of the 50% rule is NOT established** (`2` non-losing heads `h4, h6` on `5330 W` and `1` head `h5` on `5328 W` also crossed 50% without losing 95% by Step 3000; `R29-P05 FALSIFIED`).
  - (`E30`) On `5330 K`, collapse at `t_c = 2970` occurred abruptly between 10-step samples without a 50% median reserve precursor by Step 2960 (`R29-P06 FALSIFIED`), motivating 1-step localization in Sprint 31.
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 47. `SPECTRA-D-C08` (Candidate) & `SPECTRA-D-E31..E35` — Sprint 31 Official Findings (`R30-P01..P06`)
- **Class**: `C` (`C08`) / `E` (`E31..E35`) — `R30-P01: PASS`, `R30-P03/P06: CONFIRMED`, `R30-P02/P04/P05: FALSIFIED`
- **Statement**:
  - (`C08` / `E31`) On `5330 W`, frozen Step-2000 normalized interaction $J_{2000}$ alone rescues **all `6/6`** fixed pairs (`h1_h3, h0_h7, h1_h7, h2_h7, h3_h7, h5_h7`) in exact dyadic rational arithmetic (`FROZ10 = 248..256 >= 244`, `G- = 0`, `Gd- = 0`, `corr(A,J) = -0.744..-0.979`; `R30-P03 CONFIRMED`, `R30-P02 FALSIFIED 0/6`; `5/6` have `FROZ10 == CURR11`, `h5_h7` `249 -> 256`).
  - (`E32`) `M22` mean-margin criterion verified on `8,704/8,704` (`0` mismatches) mask-input pairs on `5330@2000`.
  - (`E33`) Bit-exact 1-step replay of `5330 K` (`final_logit_max_abs_diff = 0.0`, `max_m25_viol = 5.55e-17`) localized majority collapse to `t_c1 = 2962` (`C_10 = 0.4478 < 0.50`, `R30-P04 FALSIFIED`), with a two-step cascade: `L=3` (`h1, h2, h3`) at Step `2961` followed by `L=1` (`h0`) at Step `2962` (`u=0.0881`, `R30-P05 FALSIFIED`).
  - (`E34`) Within 1–5 steps before first loss, `5/8` heads (`h0, h4, h5, h6, h7`) exhibited a $\ge 0.25\,\widehat\rho_{95}(2000)$ precursor drop while still $\ge 95\%$ sufficient (`R30-P06 CONFIRMED`).
  - (`E35`) On collapsing heads `h0..h3`, `E_add` spiked `> 3x` at Step `2961` strictly before `b_X` dropped `< 0.75x` at Step `2962..2963`.
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 48. `SPECTRA-D-M26` — Frozen Orthogonal Cancellation Decomposition
- **Class**: `M`
- **Statement**: Writing $a_0 = A_0 - \mathbf{1}$ and $J_0 = O_0 - A_0$ at $t_0$ ($\|a_0\|_2 > 0$), define $\alpha_0 = -\langle a_0, J_0 \rangle / \|a_0\|_2^2$, parallel cancellation $J_{\parallel,0} = -\alpha_0 a_0$, and orthogonal component $J_{\perp,0} = J_0 - J_{\parallel,0}$. Then $J_0 = J_{\parallel,0} + J_{\perp,0}$, $\langle a_0, J_{\perp,0} \rangle = 0$, and $\|O_0 - \mathbf{1}\|_2^2 = (1 - \alpha_0)^2 \|a_0\|_2^2 + \|J_{\perp,0}\|_2^2$.
- **Proof Status**: `DERIVED` (`empirical_application: PENDING` in Sprint 32 CPU).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 49. `SPECTRA-D-M27` — Frozen Component Transplantation & Rescue Interaction
- **Class**: `M`
- **Statement**: Applying frozen $J_{\parallel,0}$ and $J_{\perp,0}$ to $A_1$ defines 5 strict positive-margin counts $N_A, N_P, N_Q, N_F, N_C$ (`ADD`, `PARALLEL_ONLY`, `ORTHOGONAL_ONLY`, `FULL_FROZEN`, `CURRENT`) and component synergy $I_{\mathrm{rescue}} = N_F - N_P - N_Q + N_A$.
- **Proof Status**: `DERIVED` (`empirical_application: PENDING` in Sprint 32 CPU).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 50. `SPECTRA-D-M28` — Symmetric Normalized Residual Drift Decomposition
- **Class**: `M`
- **Statement**: For $b_0, b_1 > 0$ and $e_t = r_t / b_t$, the 1-step normalized residual change decomposes symmetrically into residual-driven and amplitude-driven drifts:
  $$\Delta e = e_1 - e_0 = \underbrace{\frac{1}{2}\left(\frac{1}{b_0} + \frac{1}{b_1}\right)\Delta r}_{\Delta e_{\mathrm{res}}} + \underbrace{\frac{r_0 + r_1}{2}\left(\frac{1}{b_1} - \frac{1}{b_0}\right)}_{\Delta e_{\mathrm{amp}}}.$$
- **Proof Status**: `DERIVED` (`empirical_application: PENDING` in Sprint 32 GPU).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 51. `SPECTRA-D-M29` — Two-Factor Shapley Margin Attribution (Amplitude vs Residual)
- **Class**: `M`
- **Statement**: For $F(b, r) = 1 - q_{(244)}(r / b)$, the exact 2-factor Shapley attribution of $\Delta F = F(b_1, r_1) - F(b_0, r_0) = \phi_b + \phi_r$ is $\phi_b = \frac{1}{2}[(F(b_1, r_0) - F(b_0, r_0)) + (F(b_1, r_1) - F(b_0, r_1))]$ and $\phi_r = \frac{1}{2}[(F(b_0, r_1) - F(b_0, r_0)) + (F(b_1, r_1) - F(b_1, r_0))]$, with residual damage share $\Lambda_r = [-\phi_r]_+ / ([-\phi_r]_+ + [-\phi_b]_+)$.
- **Proof Status**: `DERIVED` (`empirical_application: PENDING` in Sprint 32 GPU).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 52. `SPECTRA-D-M30` — One-Step AdamW History vs Current-Gradient Shapley Attribution
- **Class**: `M`
- **Statement**: Holding direct weight decay $d$ and head update fixed, evaluating Backbone counterfactuals `BASE` ($\theta+d$), `HISTORY_ONLY` ($\theta+d+u_H$), `CURRENT_ONLY` ($\theta+d+u_G$), and `FULL` ($\theta+d+u_H+u_G$) yields exact 2-factor Shapley attributions $\phi_H, \phi_G$ ($\Delta = \phi_H + \phi_G$) and interaction $I_{HG} = (\mathrm{FULL}-\mathrm{BASE}) - (\mathrm{HIST}-\mathrm{BASE}) - (\mathrm{CURR}-\mathrm{BASE})$, with aggregated negative damage shares $\Lambda_H = D_H / (D_H + D_G)$ and $\Lambda_G = 1 - \Lambda_H$.
- **Proof Status**: `DERIVED` (`known_5330_K_collapse: CLOSED`; prospective application on fresh seeds `[5331, 5332]` in Sprint 33).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 53. `SPECTRA-D-C09` (Candidate) & `SPECTRA-D-C10` (Candidate) — Frozen Parallel Rescue & Orthogonal Damage
- **Class**: `C` (Candidate finite instances; Sprint 32 `results/sprint32/probe_d/exact_frozen_cancellation_certificates.json`)
- **Statement**:
  - (`C09`) On `5330 W` fixed 6 pairs, frozen Step-2000 1D parallel cancellation $J_{\parallel,0} = -\alpha_0 a_0$ alone achieves **`256/256` on all `6/6` pairs (`1,536/1,536` total; `R31-P02 CONFIRMED`)** in exact rational arithmetic (explicitly noted as an oracle construction over archived finite inputs).
  - (`C10`) Adding the orthogonal component $J_{\perp,0}$ to `PARALLEL_ONLY` causes exactly `15` strict-margin damages across the 6 pairs (`h1_h3: 256 -> 248`, `h5_h7: 256 -> 249`), while `ORTHOGONAL_ONLY` rescues `0/6` (`1,374/1,536`; `R31-P03 FALSIFIED`).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 54. `SPECTRA-D-M31..M36` (Candidates) — Frozen Tail Margins, Signed Functional Accounting, First-Moment Origin, & LOO Shared Cancellation
- **Class**: `M`
- **Statement**:
  - (`M31`) **Frozen Cancellation Tail Condition**: Under $m_P = A_1 + J_{\parallel,0} = 1 + a_1 - \alpha_0 a_0$, an additive-failing input $x \in E_A$ ($a_1(x) \le -1$) is rescued iff $\alpha_0 a_0(x) < a_1(x) + 1$.
  - (`M32`) **Rescue & Non-Damage Margins**: $\mu_{\mathrm{rescue}} = \min_{x \in E_A} m_P(x)$ and $\mu_{\mathrm{safe}} = \min_{x \notin E_A} m_P(x)$ quantify strict rescue and non-damage margins alongside $\rho_P^{95}, \rho_P^{100}$.
  - (`M33`) **Orthogonal Tail Interference**: $m_F(x) = m_P(x) + J_{\perp,0}(x) \le 0$ on $x$ with $m_P(x) > 0$ occurs iff $J_{\perp,0}(x) \le -m_P(x)$ (15 instances on `h1_h3, h5_h7`).
  - (`M34`) **Signed Functional Accounting**: Decomposing head-wise $\phi_H, \phi_G$ into damage $D_H, D_G$, improvement $I_H, I_G$, and net polarity $P_H = I_H - D_H$, $P_G = I_G - D_G$.
  - (`M35`) **First-Moment Origin Decomposition**: At Aftershock step $s+1$, the history step decomposes exactly into the preceding impulse gradient contribution and older momentum: $u_H(s+1) = u^{(s)}(s+1) + u^{(\mathrm{older})}(s+1)$ via $m_s = (1-\beta_1) g_s + \beta_1 m_{s-1}$.
  - (`M36`) **Leave-One-Pair-Out (LOO) Shared Cancellation**: For $p \ni h_7$, $v_{H,-p} = \frac{1}{6}\sum_{q \ni h_7, q \neq p} c_q$ with Step-2000-only projection $\lambda_p(v) = -\langle a_{p,0}, v \rangle / \|v\|_2^2$ tests whether parallel cancellation is shared across head $h_7$ without target-pair leakage.
- **Proof Status**: `DERIVED` (`empirical_application: PENDING` in Sprint 33).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 55. `SPECTRA-D-E36..E38` (Candidates) — Conditional Memory-Residual Attribution & Shared Cancellation Hypothesis (`known_5330_K_collapse: CLOSED`)
- **Class**: `E` (`known_5330_K_collapse: CLOSED` — no further reruns on `5330 K`)
- **Statement**:
  - (`E36`, `CONDITIONAL`) In Sprint 32 `5330 K` (calibration failed at `max_full_logit_err = 1.51e-5 > 1.00e-5`, so `R31-P04..P06` are officially `NOT_TESTED`), conditional observations showed $\Lambda_G(2960) = 0.9704$ and $\Lambda_H(2961) = 1.0000$ (`WOULD_CONFIRM`).
  - (`E37`, `CONDITIONAL / CALIBRATION FAILED`) Conditionally at Step 2961, `3/3` failing heads (`h1, h2, h3`) reproduced solo failure under `HISTORY_ONLY` (`WOULD_CONFIRM`), while residual share $\Lambda_r$ was `[0.816, 0.792, 0.701]` (`2/3 >= 0.75`, `WOULD_FALSIFY`).
  - (`E38`, `HYPOTHESIS`) Shared head-level cancellation across `h7`-containing pairs is tested prospectively in Sprint 33 CPU (`M36`), while Trigger–Aftershock transfer is tested on unused fresh seeds `[5331, 5332]` in Sprint 33 GPU.
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 56. `SPECTRA-D-C11` (Candidate) & `SPECTRA-D-E39..E42` — Sprint 33 Official Findings (`R32-P01..P06`)
- **Class**: `C` (`C11`) / `E` (`E39..E42`) — `R32-P01: PASS` (`native=0.0, analytic=3.04e-6`), `R32-P02/P04/P05: CONFIRMED`, `R32-P03/P06: FALSIFIED`
- **Statement**:
  - (`C11`) On `5330 W` fixed 5 `h7` pairs, both LOO `SHARED_HEAD` (`256, 256, 256, 256, 253`) and `NONSHARED_HEAD` (`256, 256, 256, 256, 248`) achieve strict `5/5` exact rational rescue (`R32-P02 CONFIRMED`, `R32-P03 FALSIFIED`).
  - (`E39`) All 28 pairs' initial parallel cancellation matrix $C_0 \in \mathbb{R}^{256 \times 28}$ is approximately rank-1 (`top1_energy_share = 96.6%`, `effective_rank = 1.21`, disjoint-pair cosine `= 0.951`).
  - (`E40`, **`status: SUCCESSFUL_HOLD`**) Calibrated prospective Trigger–Aftershock transfer succeeded `2/2` on fresh seeds `5331@(1120,1121)` (`LG=0.971, LH=0.999`) and `5332@(1130,1131)` (`LG=0.966, LH=0.998`; `R32-P04/P05 CONFIRMED`). Moved to `SUCCESSFUL_HOLD` after Sprint 34 confirmed 0 eligible events in mature Step 2001–3000 continuation (`R33-P04 FALSIFIED`).
  - (`E41`) Delayed Functional Polarity Reversal (DFPR): the singleton impulse gradient switches from current-gradient damage at $s$ to history-carried damage at $s+1$.
  - (`E42`, `HYPOTHESIS`) Pre-update margin reserve buffering absorbed history damage at Steps `1121/1131` (`0` solo history failures, `R32-P06 FALSIFIED`); tested in Sprint 34 GPU.
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 57. `SPECTRA-D-M37..M40` (Candidates) — Incidence Factorization, Common-Baseline Origin, Impulse-Origin Attribution, & Reserve-Damage Boundary
- **Class**: `M`
- **Statement**:
  - (`M37`) **Cancellation Matrix Incidence Factorization & Rank Bound**: Writing $\widetilde r_\varnothing = r_\varnothing / b_\varnothing$ (or signed base residual $t_X \odot z_\varnothing$), singletons $R \in \mathbb{Q}^{256 \times 8}$, and edge-incidence matrix $B \in \{0,1\}^{8 \times 28}$ ($\mathbf{1}_8^\top B = 2\mathbf{1}_{28}^\top$), the additive residual matrix factorizes exactly as $C_0 = (\widetilde r_\varnothing \mathbf{1}_{28}^\top - R B)\operatorname{diag}(s) = (\frac{1}{2}\widetilde r_\varnothing \mathbf{1}_8^\top - R) B \operatorname{diag}(s)$, giving exact rank bound $\operatorname{rank}(C_0) \le 8$ (or $\le 9$ with separate constant-shift term).
  - (`M38`) **Common-Baseline Origin Decomposition**: Three fixed Step-2000 origin directions `BASE_ONLY` ($v_{\mathrm{base}} = \widetilde r_\varnothing$), `SINGLE_MEAN` ($v_{\mathrm{single}} = -\frac{1}{8}\sum_h \widetilde r_h$), and `INCIDENCE_MEAN` ($v_{\mathrm{pair}} = \widetilde r_\varnothing - \frac{1}{4}\sum_h \widetilde r_h$) separate shared empty-mask baseline cancellation from singleton-mean cancellation.
  - (`M39`) **Impulse-Origin Functional Attribution**: Holding $d, u_G$, denominator, and head update fixed at Aftershock $s+1$, decomposing $u_H = u_I + u_O$ (`BASE_ORIGIN`, `IMPULSE_ONLY`, `OLDER_ONLY`, `FULL_ORIGIN`) yields exact 2-factor Shapley attributions $\phi_I, \phi_O$ and impulse-origin damage share $\Lambda_I = D_I / (D_I + D_O)$.
  - (`M40`) **Reserve–Damage Boundary Crossing Condition**: Under 1-step margin drop $d_h = \rho_h^{\mathrm{pre}} - \rho_h^{\mathrm{post}}$, a sufficient head ($\rho_h^{\mathrm{pre}} > 0$) crosses the 95% failure boundary iff $d_h \ge \rho_h^{\mathrm{pre}}$ (equivalently $\mathcal{B}_h = \rho_h^{\mathrm{pre}} - d_h \le 0$).
- **Proof Status**: `DERIVED` (`M37/M38` verified in Sprint 34 CPU `R33-P02/P03 CONFIRMED`; `M39/M40` calibrated `err=0.0`, no mature-phase events in Step 2001–3000).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 58. `SPECTRA-D-C12..C14` (Candidates) & `SPECTRA-D-E43..E44` — Sprint 34 Official Findings (`R33-P01..P06`)
- **Class**: `C` (`C12..C14`) / `E` (`E43..E44`) — `R33-P01: PASS`, `R33-P02/P03: CONFIRMED`, `R33-P04: FALSIFIED`, `R33-P05/P06: NOT_TESTED`
- **Statement**:
  - (`C12` / `C13` / `C14`) Exact rational certification on `5330 W`: `BASE_ONLY` ($\widetilde r_\varnothing$) explains `92.9763%` of $C_0$ Frobenius energy (`C14`, `R33-P02 CONFIRMED`) and rescues `4/6` fixed pairs (`C12`, `h0_h7..h3_h7 = 256/256`; `R33-P03 CONFIRMED`), while `INCIDENCE_MEAN` explains `96.5665%` (vs SVD `96.6106%`) and rescues all `6/6` (`C13`). `M37` factorization holds identically on `7,168/7,168` entries (`num_rank = 8 <= 8`).
  - (`E43`, **`CONFIRMED`**) Silent FSNR Decay: on `5332 K` (Step 2000→3000), full-retained FSNR dropped `12.66x` (`1644.9 -> 129.9`, peak ratio `15.08x`) while maintaining `R_1 = R_2 = F_all = 1.0` and `N_bad_all = 0`.
  - (`E44`, **`SPECIFIC_PREDICTION_FALSIFIED`**) Silent Classification Robustness Erosion under FSNR decay: on `5332 K` full-retained mask, exact $\rho_{100}$ dropped only `+0.0569` (`0.9477 -> 0.8908 < 0.10`, `R34-P04 FALSIFIED`), showing full-retained worst-case margin is much better buffered than quadratic FSNR decay suggests.
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 59. `SPECTRA-D-M41..M46` (Candidates) — Complete-Graph Common-Mode Decomposition, Spectral Concentration, Log-FSNR Budget, & Perturbation Radius
- **Class**: `M`
- **Statement**:
  - (`M41`) **Complete-Graph Common-Mode Decomposition**: For $q_{ij} = r_0 - r_i - r_j$, $v = r_0 - 2\bar r$, and centered singletons $d_h = r_h - \bar r$ ($\sum_h d_h = 0$), the unweighted matrix $Q \in \mathbb{Q}^{256 \times 28}$ satisfies $Q Q^\top = 28 v v^\top + 6 D D^\top$ and $\|Q\|_F^2 = 28\|v\|^2 + 6\|D\|_F^2$.
  - (`M42`) **Spectral Concentration Bound**: Defining common-mode energy fraction $\eta_{\mathrm{common}} = 28\|v\|^2 / \|Q\|_F^2$ and orthogonal dispersion $\Delta_\perp = 6\|(I - P_v)D\|_F^2 / \|Q\|_F^2 = 1 - \mathcal{E}_Q(v)$, $\Delta_\perp$ exactly measures the residual Frobenius energy outside the incidence common mode $v$.
  - (`M43`) **Weighted Common-Mode Decomposition**: For $C_0 = Q \operatorname{diag}(s)$, $w_{ij} = s_{ij}^2$, $W = \sum w_{ij}$, $\mu_w = \frac{1}{W}\sum w_{ij} q_{ij}$, $\|C_0\|_F^2 = W \|\mu_w\|^2 + \sum w_{ij} \|q_{ij} - \mu_w\|^2$.
  - (`M44`) **Log-FSNR Signal–Residual Budget**: $\Delta \log \mathrm{FSNR} = 2\Delta \log b - \Delta \log(E_{\mathrm{tot}}/256)$ exactly partitions FSNR change into amplitude vs total-residual (`E_add + E_mix_res`) contributions.
  - (`M45`) **FSNR–Tail Margin Lower Bounds**: By Markov/Cantelli on $e = r/b$ ($\frac{1}{256}\sum e_x^2 = 1/\mathrm{FSNR}$), $\rho_{100} \ge 1 - \sqrt{256 / \mathrm{FSNR}}$ and $\rho_{95} \ge 1 - \sqrt{256 / (13 \cdot \mathrm{FSNR})}$.
  - (`M46`) **Normalized Logit Perturbation Radius**: Under additive worst-case normalized margin shift $\delta < 0$, $\rho_{100}$ is the exact 100%-accuracy margin radius and $\rho_{95}$ is the exact 95%-strict-sufficiency margin radius.
- **Proof Status**: `DERIVED` (`empirical_application: VERIFIED` in Sprint 35 CPU+GPU; `R34-P01 PASS`, `R34-P02/P03/P05 CONFIRMED`, `R34-P04 FALSIFIED`, `R34-P06 CONFIRMED_AFTER_EVALUATOR_CORRECTION`).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 60. `SPECTRA-D-C15` (Candidate) & `SPECTRA-D-E45..E48` — Sprint 35 Official Assets & Residual-Tail / Parameter-Geometry Hypotheses
- **Class**: `C` (`C15`) / `E` (`E45..E48`) — **Research Track Status**: Track A/B/C = `SUCCESSFUL_HOLD`, Track D (fixed K/W withdrawal) = `CLOSED_WITH_EMPIRICAL_ASSETS`, Track E (Residual Tail & Parameter Geometry) = `STRONG_PROMOTE`
- **Statement**:
  - (`C15`) Exact rational orthogonal dispersion gap on Step-2000 unweighted $Q$: $\Delta_\perp(5332) = 0.1875$ vs $\Delta_\perp(5330) = 0.0374$, $\Delta_\perp(5331) = 0.0288$ (exact gap `+0.1501 >= +0.0500`, `R34-P02 CONFIRMED`); weighted $C_0$ top-1 SVD vs `INCIDENCE_MEAN` gap $g_s = 0.000087 (5331), 0.004329 (5332) \le 0.02$ (`R34-P03 CONFIRMED`).
  - (`E45`, **`CONFIRMED`**) Separation of FSNR and Negative-Tail Shape: `5332 K/W` full-retained FSNR fell sharply while $N_{\mathrm{eff}}$ increased `1.579x / 1.557x` (`R35-P02 CONFIRMED`) due to non-target flat mode $a_0$ (`98.69% / 97.70%` of `E_add`), buffering $\rho_{100}$ (`0.8908`).
  - (`E46`, **`CLOSED_WITH_ASSETS`**) Singleton Withdrawal Erosion on Fresh Seeds: same-seed `K` vs `W` at Step 3000 yielded median singleton reserve gap `M_{1,K} - M_{1,W} = +0.2916 (5331), +0.3713 (5332) >= +0.15` (`R34-P05 CONFIRMED 2/2`), with `5332 W` losing `3/8` singletons (`h3, h4, h6`) and `5331 W` losing `1/8` (`h3`) while preserving `P_2 = 1.0`, `N_shock = 0`, `N_bad_full_trajectory = 0` (`R34-P06 CONFIRMED_AFTER_EVALUATOR_CORRECTION`).
  - (`E47`, **`CONFIRMED (3/4)`**) Additive–Mixed Residual Cooperation in Singleton Failure: verified via `M50` (`R35-P03 CONFIRMED 3/4`) and exact squared-comparison `SCALE_ONLY / SHAPE_ONLY` (`R35-P04 CONFIRMED 3/4`) on `5331_W_h3, 5332_W_h4, 5332_W_h6`.
  - (`E48`, **`SUPPORTED`**) Separation of Logit Margin Reserve and Directional Parameter Sensitivity: verified via zero-training JVP & fixed `±0.001` parameter perturbation (`M51/M52`, `R35-P05 CONFIRMED 12/12 [min=0.8668]`, `R35-P06 CONFIRMED 2/2`).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 61. `SPECTRA-D-M47..M52` (`VERIFIED` / `VERIFIED_APPLICATION`) — Spectral Direction Alignment, Tail Concentration, Scale–Shape Budget, Additive–Mixed Tail Attribution, & Parameter-Space Sandwich
- **Class**: `M`
- **Statement**:
  - (`M47`) **Spectral Direction Alignment Upper Bound**: For unit direction $v$ and positive-semidefinite Gram matrix $G = C_0 C_0^\top$ with top eigenvalues $\lambda_1 > \lambda_2$ and gap $g = (\lambda_1 - v^\top G v) / \operatorname{tr}(G)$, the angle $\theta$ between $v$ and the top eigenvector $u_1$ satisfies $\sin^2\theta \le g \cdot \operatorname{tr}(G) / (\lambda_1 - \lambda_2)$.
  - (`M48`) **Negative-Tail Concentration Factors**: For signed normalized residual $e(x) = t_X(x) r(x) / b$ with RMS $\sigma_e = \sqrt{\frac{1}{256}\sum_x e(x)^2} = \mathrm{FSNR}^{-1/2}$, define $\kappa_{100} = q_{(256)}(-e)/\sigma_e$, $\kappa_{95} = q_{(244)}(-e)/\sigma_e$, and effective support $N_{\mathrm{eff}} = (\sum e_x^2)^2 / \sum e_x^4$. Then $\rho_{100} = 1 - \sigma_e \kappa_{100}$ and $\rho_{95} = 1 - \sigma_e \kappa_{95}$.
  - (`M49`) **Scale–Shape Margin Budget**: Across $t_0 \to t_1$, $\Delta(1 - \rho_q) = \sigma_1 \kappa_1 - \sigma_0 \kappa_0 = B_{\mathrm{scale}} + B_{\mathrm{shape}}$ with $B_{\mathrm{scale}} = \frac{\kappa_0+\kappa_1}{2}(\sigma_1 - \sigma_0)$ and $B_{\mathrm{shape}} = \frac{\sigma_0+\sigma_1}{2}(\kappa_1 - \kappa_0)$ (shape compensation ratio $C_{\mathrm{shape}} = -B_{\mathrm{shape}} / B_{\mathrm{scale}}$ when $B_{\mathrm{scale}} > 0$).
  - (`M50`) **Additive–Mixed Tail Attribution**: Decomposing $e = a + m$ (additive + cross-token mixed residual), evaluating `CLEAN (1)`, `ADD_RES_ONLY (1+a)`, `MIX_RES_ONLY (1+m)`, `FULL_RES (1+a+m)` yields exact 2-factor Shapley attributions $\phi_A, \phi_M$ and tail synergy $I_{\mathrm{tail}}$ (distinguishing `I_tail_count`, `I_tail_rho95`, `I_tail_rho100`).
  - (`M51`) **Directional Parameter Functional Margin**: With baseline $b_X(\theta_0)$ fixed, first-order JVP $j_x(d) = D_\theta f_x(\theta_0)[d]$ defines linear prediction $f_{\mathrm{lin}}(x; \pm\epsilon d) = f_0(x) \pm \epsilon j_x(d)$ and directional sensitivity $\mathcal{S}_{q,S}(d)$ vs adverse-direction loss $D_{q,S}(d)$.
  - (`M52`) **First-Order Residual Sandwich**: Defining $\delta_{\epsilon,d} = \|f_{\mathrm{actual}} - f_{\mathrm{lin}}\|_\infty$ over $x \in \{0..255\}$, exact strict counts and margins satisfy $N_{\mathrm{lin}}^- \le N_{\mathrm{actual}} \le N_{\mathrm{lin}}^+$ and $|\rho_q^{\mathrm{actual}} - \rho_q^{\mathrm{lin}}| \le \delta_{\epsilon,d}$.
- **Proof Status**: `VERIFIED` / `VERIFIED_APPLICATION` (Sprint 36 CPU+GPU `6/6` sweep: `R35-P01 PASS`, `R35-P02..P06 CONFIRMED`; `M47` `5330/5331/5332` angles `1.23°/0.54°/4.23°`; `M52` 100% pass across all 24 perturbed states).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 62. `SPECTRA-D-C16..C18` & `SPECTRA-D-E49..E54` — Nuisance-Fiber Hold, Local Compatibility, & Shared Gradient Geometry
- **Class**: `C` (`C16..C18`) / `E` (`E49..E54`) — **Research Track Status**: `nuisance_fiber_geometry = SUCCESSFUL_HOLD`, `shared_functional_recovery = STRONG_PROMOTE`, `functional_gradient_geometry = STRONG_PROMOTE`
- **Statement**:
  - (`C16`, **`CERTIFIED_INSTANCE_REPORTED`**) Exact rational Walsh-$a_0$ leakage & adverse-fiber structure on `5332 K/W` Step 3000 (`T_13` adverse occupancy `13/13` on both, `L_structured = 0.8728 / 0.8807` with gaps `0.0181 / 0.0334`; `R36-P02/P03 CONFIRMED`).
  - (`C17`, `CERTIFICATE_REPORTED`) Exact rational cooperative failure input sets $E_{\mathrm{coop}}$ certified in Sprint 37 CPU (`results/sprint37/probe_d/cooperative_failure_sets.json`).
  - (`C18`, **`FINITE_WITNESS_REPORTED`**) Fixed 2-direction local functional compatibility witness on `5332_W_step3000`: BOTH `H6_GRADIENT` (`+0.5067` on `h6`, `h3_h4 = +0.1781`) and `FIXED_MEAN_GRADIENT` (`+0.4789`, `h3_h4 = +0.0691`) at `-0.001` achieve full compatibility + jackpot (`0` new singleton failures, `R36-P05/P06 CONFIRMED`).
  - (`E49`, **`CONFIRMED / HOLD`**) Structured Non-Target Bit Leakage: non-target Walsh-1 bit $a_0 \in \{\pm 1\}$ dominates `5332 K/W` `E_add` explosion (`187.5x / 108.9x`) and concentrates 100% (`13/13`) of `T_13` into $G_-$. Track moved to `SUCCESSFUL_HOLD`.
  - (`E50`, **`MAINTAIN`**) Direction-Dependent Functional Trade-Off: on `5332_W_step3000`, `FULL_GRADIENT -0.001` rescued `h6` (`239 -> 244`) while breaking `h3_h4` (`+0.0449 -> -0.0422`, `NONADD_shift = -0.2414`).
  - (`E51`, **`CONFIRMED`**) Local Functional Compatibility via Function-Derived Directions (`H6_GRADIENT`, fixed 1:1 `FIXED_MEAN_GRADIENT`), verified in Sprint 37 GPU (`R36-P05/P06 CONFIRMED`).
  - (`E52`, **`CONFIRMED`**) Residual-reduction dominance (`E_add 985.07->505.05`, `E_mix_res 156.44->79.94`, `noise_share_abs = 0.7932 >= 0.70`) in `H6_GRADIENT` recovery (`R37-P02 CONFIRMED`).
  - (`E53`, **`FALSIFIED_AS_UNIVERSAL_CLAIM`**) Collective alignment gap $\mathcal{A}_W - \mathcal{A}_K \ge 0.10$ held on `5332 (+0.2083)` but failed on `5331 (-0.1061)` (`R37-P04 FALSIFIED 1/2`).
  - (`E54`, **`CONFIRMED_FINITE_INSTANCE`**) Target-excluding `LOO_SHARED_GRADIENT -0.001` recovered `5332_W h6` (`+0.3626`, `239 -> 252`, `min_28pair = +0.2938`, `8/8` improved; `R37-P05/P06 CONFIRMED`), while `5331_W h3` improved (`8/8` improved) without crossing `244` (`240`).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 63. `SPECTRA-D-M53..M59` (`M53..M58: VERIFIED_APPLICATION`, `M59: MAINTAIN`) — Flat Walsh Leakage, Structured Bound, Adverse Fiber, Cooperative Failure, Symmetric Response, & Local Compatibility
- **Class**: `M`
- **Statement**:
  - (`M53`) **Flat Walsh Leakage Theorem**: Projecting $z_X = b t_X + c u + w$ onto fixed non-target Walsh mode $u = a_0 \in \{\pm 1\}$ ($b > 0$, $\ell = c/b$, $\chi(x) = t_X(x) u(x) \in \{\pm 1\}$, $e(x) = t_X(x) w(x)/b$) yields $f(x) = 1 + \ell \chi(x) + e(x)$ with exact orthogonal energy $\mathrm{FSNR}^{-1} = \ell^2 + \|e\|_2^2/256$.
  - (`M54`) **Structured Leakage Residual Lower Bound**: $\rho_{100} \ge L_{\mathrm{structured}} = 1 - |\ell| - \|e\|_\infty$ (vs unstructured energy bound $L_{\mathrm{energy}} = 1 - \sqrt{256/\mathrm{FSNR}}$).
  - (`M55`) **Adverse-Fiber Tail Decomposition**: Partitioning $\{0..255\} = G_- \sqcup G_+$ by $\ell \chi(x) = \mp |\ell|$, every adverse-fiber input satisfies $f(x) = 1 - |\ell| + e(x)$, concentrating lowest-margin tails into $G_-$.
  - (`M56`) **Cooperative Failure Input Set**: $E_{\mathrm{coop}} = \{x : 1+a(x)>0, 1+m(x)>0, 1+a(x)+m(x) \le 0\}$ necessarily satisfies $-1 < a(x) < 0$ and $-1 < m(x) < 0$ on every $x \in E_{\mathrm{coop}}$.
  - (`M57`) **Even–Odd Directional Response Decomposition**: For $f_+ = f(\theta_0 + \epsilon d)$, $f_- = f(\theta_0 - \epsilon d)$, $E_d = \frac{f_+ + f_-}{2} - f_0$ isolates even nonlinear curvature while $R_{\mathrm{odd}} = \frac{f_+ - f_-}{2} - \epsilon j$ isolates odd higher-order remainder, with $f_\pm - (f_0 \pm \epsilon j) = E_d \pm R_{\mathrm{odd}}$.
  - (`M58`) **Model-Nonlinearity vs Rank-Switch Decomposition**: For $q$-th order statistic margin $\rho_q$ with baseline critical input $x_k$, $\Delta \rho_q^\pm = \pm \epsilon j_{x_k} + R_{\mathrm{model}}^\pm + R_{\mathrm{switch}}^\pm$ where $R_{\mathrm{model}}^\pm = (f_\pm(x_k) - f_0(x_k)) \mp \epsilon j_{x_k}$ and $R_{\mathrm{switch}}^\pm = \rho_q^\pm - f_\pm(x_k)$.
  - (`M59`, `MAINTAIN`) **Local Functional Compatibility Constraint**: Simultaneous recovery of failed head $h$ and preservation of all pairs/full mask under $-\epsilon d$ requires aligned local margin derivatives along $d$ with bounded curvature $R_{\mathrm{model}} + R_{\mathrm{switch}}$.
- **Proof Status**: `M53..M58: VERIFIED_APPLICATION` (Sprint 37 CPU+GPU `official 5/5`, `novel 4/4`); `M59: MAINTAIN`.
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 64. `SPECTRA-D-M60..M67` (`VERIFIED_APPLICATION`) — Singleton Gradient Gram Geometry, Collective Alignment, LOO Shared Direction, Linear-Quantile Budget, & Directional Coalition Interaction
- **Class**: `M`
- **Statement**:
  - (`M60`) **Singleton Gradient Gram Geometry**: Normalized backbone gradients $V = [v_0, \dots, v_7]$ define the $8\times 8$ positive-semidefinite Gram matrix $G = V^\top V$ with top eigenvalue share $\gamma_1 = \lambda_{\max}(G)/8$ and spectral effective rank.
  - (`M61`) **Common Descent Direction Condition**: A unit direction $u$ simultaneously descends all 8 singleton losses iff $u^\top v_h > 0$ for all $h = 0..7$ (convex cone non-empty when $\min_h (G\mathbf{1})_h > 0$).
  - (`M62`) **Collective Alignment Index**: $\mathcal{A} = \|\frac{1}{8}\sum_{h=0}^7 v_h\|_2^2 = \frac{1}{64}\mathbf{1}^\top G \mathbf{1} = \frac{1}{8} + \frac{7}{8}\bar c$, where $\bar c = \frac{1}{56}\sum_{i\neq j} G_{ij}$.
  - (`M63`) **Leave-One-Head-Out (LOO) Shared Descent Direction**: $v_{-h} = (\sum_{j \neq h} v_j) / \|\sum_{j \neq h} v_j\|_2$ tests cross-head shared recovery with strict zero leakage of target head $h$'s gradient.
  - (`M64`) **Loss-Gradient vs Margin-Gradient Separation**: Quantifies alignment and divergence between BCE loss gradient $g_h$ and quantile-margin directional derivative $j_{h, x_k}$.
  - (`M65`) **Linear Quantile-Switch vs Nonlinear Margin Budget**: $\Delta \rho_q = A + S_{\mathrm{lin}} + C_{\mathrm{nl}}$ where $A = -\epsilon j_{x_k}$ (baseline critical-input linear gain), $S_{\mathrm{lin}} = \rho_q^{\mathrm{lin}} - (f_0(x_k) - \epsilon j_{x_k})$ (linear quantile switch), and $C_{\mathrm{nl}} = \rho_q^{\mathrm{actual}} - \rho_q^{\mathrm{lin}}$ (nonlinear residual correction).
  - (`M66`) **Functional Response Matrix**: The $8 \times 3$ matrices $R_{h,d} = \Delta \rho_{95, h}(d)$ and $R^{\mathrm{lin}}_{h,d} = \Delta \rho_{95, h}^{\mathrm{lin}}(d)$ capture per-direction improvement $I_d$, damage $D_d$, sign agreement, and response rank.
  - (`M67`) **Directional Coalition Non-Additive Attribution**: For a pair $(i,j)$ under perturbation $0 \to 1$ with baseline denominator $b_0$ fixed, writing $f_{\mathrm{ORIG}} = f_{\mathrm{ADD}} + J$ ($f_{\mathrm{ADD}} = (z_i + z_j - z_\varnothing)t_X/b_0$), 2-factor Shapley over `(ADD_0+J_0, ADD_1+J_0, ADD_0+J_1, ADD_1+J_1)` yields exact $\Delta \rho_{95} = \phi_A + \phi_J$.
- **Proof Status**: `VERIFIED_APPLICATION` (Sprint 38 CPU+GPU: `R37-P01 PASS`, `R37-P02/P05/P06 CONFIRMED`, `R37-P03/P04 FALSIFIED`, `m62=5.55e-17`, `m65=5.55e-17`, `m67 recon=0.0`).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 65. `SPECTRA-D-C19` & `SPECTRA-D-E55..E59` — Sprint 38 Assets & Modular Tangent Geometry Hypotheses
- **Class**: `C` (`C19`) / `E` (`E55..E59`) — **Research Track Status**: `fixed_target_directional_recovery = CLOSED_WITH_EMPIRICAL_ASSETS`, `common_descent_convex_geometry = STRONG_PROMOTE`, `modular_functional_origin = STRONG_PROMOTE`
- **Statement**:
  - (`C19`, **`FINITE_WITNESS_REPORTED`**) Target-excluding `LOO_SHARED_GRADIENT -0.001` witness on `5332_W_step3000`: recovers `h6` (`239 -> 252`, `+0.3626`) and `h4` (`252`) with `min_28pair = +0.2938`, `full_rho100 = 0.9060`, `8/8` singletons improved.
  - (`E55..E59`, Candidates; `E59 -> VERIFIED`): (`E55`) ADD-dominated directional response on `h3_h4` (`FULL phi_A=-0.0820`, `H6 phi_A=+0.1579`, `R37-P03 FALSIFIED`); (`E56`) Linear prediction recovery via quantile recalculation (`M65`); (`E57`) Low-dimensional concentration of 8×3 functional response (`M66`); (`E58`) `EMBED_LN` gradient energy localization observed in Sprint 38 `loo_direction_manifest.json`; (`E59`, **`VERIFIED`**, Sprint 39 commit `95b4c63`) Module-resolved common descent & tangent geometry (`R38-P02/P04/P06 CONFIRMED`, `R38-P03/P05 FALSIFIED`; `5331_W q_E=0.8928`, `5332_W q_E=0.8239`, `I_tan=+0.6033..+0.8369`, `L_A=0.0224..0.0560`, `C_mod=0.0538..0.1217`).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 66. `SPECTRA-D-M68..M73` (`VERIFIED_APPLICATION`, Sprint 39 commit `95b4c63`) — Common-Descent Convex Hull Dual, Module Gram Decomposition, & Module-Resolved Tangent Response
- **Class**: `M`
- **Statement**:
  - (`M68`) **Common-Descent Convex Hull Dual**: For unit gradients $V = [v_0,\dots,v_7]$ with Gram matrix $G = V^\top V$, the maximum worst-head cosine margin $\Gamma_* = \max_{\|u\|_2 \le 1} \min_h u^\top v_h$ equals the minimum-norm point in the convex hull $\Gamma_* = \min_{p \in \Delta_8} \sqrt{p^\top G p}$ (certified via exact KKT upper/lower bounds $\min_h (Gp)_h / \sqrt{p^\top G p} \le \Gamma_* \le \sqrt{p^\top G p}$).
  - (`M69`) **Positive-Definite Equalizing Witness**: When $G \succ 0$, $d_{\mathrm{eq}} = V G^{-1} \mathbf{1} / \sqrt{\mathbf{1}^\top G^{-1} \mathbf{1}}$ equalizes all 8 cosines at $\Gamma_{\mathrm{eq}} = 1 / \sqrt{\mathbf{1}^\top G^{-1} \mathbf{1}} \le \Gamma_*$ (with equality iff $G^{-1}\mathbf{1} \ge 0$).
  - (`M70`) **Equal-Weight Mean Margin & Efficiency Ratio**: $\Gamma_{\mathrm{mean}} = \min_h (G\mathbf{1})_h / \sqrt{\mathbf{1}^\top G \mathbf{1}}$ and efficiency ratio $R_{\mathrm{mean}} = \Gamma_{\mathrm{mean}} / \Gamma_* \le 1$.
  - (`M71`) **Additive Module Gram Decomposition**: Partitioning backbone parameters disjointly into $E$ (`EMBED_LN`), $M$ (`MLP`), $A$ (`ATTN`) without within-module renormalization gives $G = G^{(E)} + G^{(M)} + G^{(A)}$ with each $G^{(m)} \succeq 0$ and $\mathcal{A} = \mathcal{A}_E + \mathcal{A}_M + \mathcal{A}_A$.
  - (`M72`) **Module-Constrained Common-Descent Margin & Complementarity**: Solving $\Gamma_m = \min_{p \in \Delta_8} \sqrt{p^\top G^{(m)} p}$ yields $\Gamma_E^2 + \Gamma_M^2 + \Gamma_A^2 \le \Gamma_*^2$ and complementarity index $\mathcal{C}_{\mathrm{mod}} = 1 - (\Gamma_E^2 + \Gamma_M^2 + \Gamma_A^2)/\Gamma_*^2 \in [0, 1]$.
  - (`M73`) **Module-Resolved Tangent Response Decomposition**: For $d_{\mathrm{avg}} = d_E + d_M + d_A$, linearity of JVP gives $J d_{\mathrm{avg}} = J d_E + J d_M + J d_A$, partitioning concatenated 8-singleton tangent energy into diagonal terms $T_E, T_M, T_A$ and cross-module interaction $X = 2\sum_{m<n}\langle U_m, U_n \rangle$, with amplification $\mathcal{L}_m = q_m / p_m$ and $\mathcal{I}_{\mathrm{tan}} = X / (T_E + T_M + T_A)$.
- **Proof Status**: `VERIFIED_APPLICATION` (Sprint 39 commit `95b4c63`: `max_full_gap=1.33e-15`, `max_mod_gap=4.86e-15`, `m71=2.22e-16..5.55e-16`, `m73_add=2.49e-7`, `cross_bal=3.49e-16`, `actual_parameter_perturbations=0`, `optimizer_steps=0`).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 67. `SPECTRA-D-C20..C21` & `SPECTRA-D-E60..E64` — Sprint 39 Assets & Architectural Gradient Separability Hypotheses
- **Class**: `C` (`C20..C21`) / `E` (`E60..E64`) — **Research Track Status**: `existing_four_model_local_diagnostics = SUCCESSFUL_HOLD`, `architectural_gradient_separability = STRONG_PROMOTE`, `independent_model_generalization = STRONG_PROMOTE`
- **Statement**:
  - (`C20`, **`NUMERICALLY_CERTIFIED [FLOAT64_PRIMAL_DUAL_BOUNDS]`**) Existing 4-model common-descent certificates (`5331_K/W`, `5332_K/W`, `max_gap <= 4.86e-15`); explicitly distinguished from formal exact rational/interval proofs.
  - (`C21`, **`STRUCTURAL_CERTIFICATE_CANDIDATE`**) Exact diagonal support of bias-free pre-projection masked Attention (`G^(A) = diag(a_0..a_7)`, `offdiag == 0.0`, $\tilde{\mathcal{A}}_A = 1/n$).
  - (`E60..E64`, Sprint 40 commit `d94df84`): (`E60`, **`CONFIRMED`**) Shared-layer (`EMBED_LN + MLP`) dominance in tangent response ($q_S \ge 0.95$) across `REF` and `DEEP` (`4/4: 0.9888..0.9990`, `R39-P02 CONFIRMED`); (`E61`, **`FALSIFIED`**) Layer-block alignment $B_{\mathrm{layer}} \ge 0.10$ in 4-layer `DEEP` (`0/2: 0.0446, 0.0887`, `R39-P03 FALSIFIED`); (`E62`, **`CONFIRMED`**) Cross-module constructive tangent interference $\mathcal{I}_{\mathrm{tan}} \ge 0.20$ transfer (`4/4: +0.6528..+0.9626`, `R39-P04 CONFIRMED`); (`E63`, **`FALSIFIED`**) Equal-weight mean inefficiency $R_{\mathrm{mean}} \le 0.50$ at Step 1000 (`0/4: 0.7292..0.9333`, `R39-P05 FALSIFIED`); (`E64`, **`CONFIRMED`**) Shared-to-private directional sensitivity ratio $\mathcal{T}_{S/A} \ge 3.0$ in `DEEP` (`2/2: 6.4927, 5.5675`, all 4 `>= 3.77`, `R39-P06 CONFIRMED`).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 68. `SPECTRA-D-M74..M80` (`VERIFIED_APPLICATION`, Sprint 40 commit `d94df84`) — Mask-Induced Support Separation, Private–Shared Gram Decomposition, & Directional Sensitivity Ratio
- **Class**: `M`
- **Statement**:
  - (`M74`) **Mask-Induced Support Separation**: In bias-free multi-head attention (`qkv/proj` `bias=False`) with pre-projection head mask $m = e_h$, the singleton gradient on `ATTN` parameters is strictly supported on head $h$'s disjoint slice, so $\langle v_{h,A}, v_{h',A}\rangle = 0$ for all $h \neq h'$.
  - (`M75`) **ATTN Structural Orthogonality Baseline**: Under `M74`, independently within-module renormalized ATTN gradients satisfy $\tilde{G}^{(A)} = I_n$ and $\tilde{\mathcal{A}}_A = 1/n$ identically.
  - (`M76`) **Private–Shared Gram Decomposition**: $G = G_S + D_A$ where $G_S = G^{(E)} + G^{(M)} \succeq 0$ is the shared-parameter Gram matrix and $D_A = G^{(A)} = \operatorname{diag}(a_0,\dots,a_{n-1}) \succeq 0$ is strictly diagonal.
  - (`M77`) **Closed-Form ATTN Common-Descent Margin**: When $a_h > 0$ for all $h$, $\Gamma_A = \min_{p \in \Delta_n} \sqrt{\sum_h a_h p_h^2} = (\sum_h a_h^{-1})^{-1/2}$ (with $\Gamma_A = 0$ if any $a_h = 0$).
  - (`M78`) **Layer-Block Alignment Index**: For fixed architecture partition into layers, $B_{\mathrm{layer}} = C_{\mathrm{within}} - C_{\mathrm{between}}$ measures within-layer vs between-layer off-diagonal cosine excess without post-hoc clustering.
  - (`M79`) **Dual-Minimizer Mismatch Identity**: $\Gamma_*^2 \mathcal{C}_{\mathrm{mod}} = \sum_{m \in \{E,M,A\}} [F_m(p^*) - F_m(p_m^*)] \ge 0$, where $F_m(p) = p^\top G^{(m)} p$.
  - (`M80`) **Shared-to-Private Directional Sensitivity Ratio**: $\mathcal{T}_{S/A} = \frac{\|U_E + U_M\|_2 / \|d_E + d_M\|_2}{\|U_A\|_2 / \|d_A\|_2}$ compares per-unit-parameter tangent response gain of shared layers vs private Attention slices.
- **Proof Status**: `VERIFIED_APPLICATION` (Sprint 40 commit `d94df84`: `attn_offdiag=0.0`, `M77_err<=2.78e-17`, `M79_err<=6.94e-17`, all 4 fresh models `FORMAL_INTERVAL_CERTIFIED` with `duality_gap<=2.22e-16`, `R39-P02/P04/P06 CONFIRMED`).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 69. `SPECTRA-D-M81..M83` (`VERIFIED_APPLICATION`) & `SPECTRA-D-E65..E69` (Sprint 41 / Round 40 Official Results) — Formation Dual-Regret Decomposition & Trajectory Decoupling
- **Class**: `M` (`M81..M83`) / `E` (`E65..E69`)
- **Statement**:
  - (`M81`) **Uniform-Regret Identity**: For uniform vector $u = \frac{1}{n}\mathbf{1}$, full minimizer $p^* \in \Delta_n$, and module minimizers $p_m^* \in \Delta_n$, $\sum_m [F_m(u) - F_m(p_m^*)] = D_U + \Gamma_*^2 \mathcal{C}_{\mathrm{mod}}$ where $D_U = F(u) - F(p^*) \ge 0$.
  - (`M82`) **Quadratic–Boundary Dual-Regret Decomposition**: Writing $\delta_m = p^* - p_m^*$, $F_m(p^*) - F_m(p_m^*) = Q_m + L_m$ where $Q_m = \delta_m^\top G^{(m)} \delta_m \ge 0$ (interior curvature) and $L_m = 2\delta_m^\top G^{(m)} p_m^* \ge 0$ (boundary KKT linear regret, $= 0$ whenever $p_m^* \in \mathrm{int}(\Delta_n)$).
  - (`M83`) **Boundary Regret Fraction**: When $\sum_m (Q_m + L_m) > 0$, $\beta_{\mathrm{bdry}} = \frac{\sum_m L_m}{\sum_m (Q_m + L_m)} \in [0, 1]$ (undefined / `null` when total regret $= 0$; tier-restricted under non-unique minimizers).
  - (`E65..E69`, Sprint 41 on unused seeds `[5335, 5336, 5337]` × Steps `[500, 1000, 2000]`):
    - (`E65`, **`CONFIRMED 3/3`**) Early Step-500 shared-layer dominance (`q_S = 0.9981, 0.9990, 0.9983 >= 0.90`, `T_{S/A} = 7.1551, 12.4812, 7.1516 >= 2.0`, `R40-P02 CONFIRMED`).
    - (`E66`, **`CONFIRMED 2/3`**) Mid-to-late formation $\mathcal{C}_{\mathrm{mod}}$ decline (`5335: -0.1886`, `5337: -0.1815 <= -0.025`; `5336: +0.0144`; `R40-P03 CONFIRMED`).
    - (`E67`, **`FALSIFIED 1/3`**) Trajectory decoupling criterion passed on `5337` only (`|dbeta| = 0.2025`), failing on `5335` (`|dbeta| = 0.0099`) and `5336` (`|dlogTSA| = 0.7165 > log 2`, `|dbeta| = 0.0612`; `R40-P04 FALSIFIED`).
    - (`E68`, **`CONFIRMED 2/3`**) Mid-to-late $R_{\mathrm{mean}}$ erosion (`5335: 0.2841 -> 0.0106 [-0.2735]`, `5336: 0.8831 -> 0.0180 [-0.8651]`; `5337: -0.4012 -> +0.3968`; `R40-P05 CONFIRMED`).
    - (`E69`, **`CONFIRMED 3/3`**) Interior-dominated dual regret at Step 1000 (`beta_bdry = 0.1017, 0.2261, 0.0311 <= 0.30`; `R40-P06 CONFIRMED`).
- **Proof Status**: `VERIFIED_APPLICATION` (Sprint 41: `R40-P01 PASS`, `4/5` exploration `CONFIRMED`, `max_gram_err=2.22e-16`, `attn_offdiag=0.0`, `max_m81_err=1.11e-16`, `max_m82_err=2.78e-17`, `max_gap=2.50e-15`, `non_unique=0/9`; `5/9` CPs `FORMAL_INTERVAL_CERTIFIED`, `4/9` CPs `FLOAT64_PRIMAL_DUAL_BOUNDS`).
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)

### 70. `SPECTRA-D-M84..M89` (`VERIFIED_APPLICATION`) & `SPECTRA-D-E70..E74` (Sprint 42 / Round 41 Official Results) — Functional Gradient Span Geometry & Functional–Geometric Role Asymmetry
- **Class**: `M` (`M84..M89`) / `E` (`E70..E74`)
- **Statement**:
  - (`M84`) **Module-Resolved Functional Response Gram**: For singleton basis JVP columns $W_m = [J_m v_1^{(m)}, \dots, J_m v_8^{(m)}] \in \mathbb{R}^{2048 \times 8}$ ($m \in \{E, M, A\}$), the $8 \times 8$ module functional Gram matrices $K_m = W_m^\top W_m \succeq 0$ and cross-Grams $W_m^\top W_{m'}$ capture exact quadratic tangent energy $T_m(p) = p^\top K_m p$ for any linear combination $p \in \mathbb{R}^8$.
  - (`M85`) **Shared–Total Functional Gram Decomposition**: Defining $K_S = (W_E + W_M)^\top (W_E + W_M) \succeq 0$ and $K_T = K_E + K_M + K_A \succeq 0$, the shared-layer response share for mixture $p$ is $q_S(p) = \frac{p^\top (K_E + K_M) p}{p^\top K_T p} = 1 - q_A(p)$.
  - (`M86`) **Simplex Uniform Functional Dominance Inequality**: $\inf_{p \in \Delta_8} q_S(p) \ge \alpha$ holds iff $H_\alpha = (1-\alpha)(K_E + K_M) - \alpha K_A$ is copositive on $\Delta_8$ (sufficient conditions: $H_\alpha \succeq 0$ or entrywise $(H_\alpha)_{ij} \ge 0$).
  - (`M87`) **Exact Rational Simplex Subdivision Certificate**: Partitioning $\Delta_8$ into rational sub-simplices $B \Delta_8$ certifies copositivity of $H_\alpha$ whenever $B^\top H_\alpha B$ is entrywise non-negative (or PSD) on every leaf, yielding rigorous global interval $[L_\Delta, U_\Delta]$ on $q_{\min}^\Delta$.
  - (`M88`) **Optimal-Mixture Directional Sensitivity Ratio**: Evaluating $\mathcal{T}_{S/A}(p^*) = \frac{\sqrt{{p^*}^\top K_S p^*} / \sqrt{{p^*}^\top (G_E + G_M) p^*}}{\sqrt{{p^*}^\top K_A p^*} / \sqrt{{p^*}^\top G_A p^*}}$ at the exact rational KKT common-descent optimum $p^*$ transfers shared-layer dominance beyond the equal-weight mean $u$.
  - (`M89`) **Functional–Geometric Role Asymmetry (FGRA)**: Contrasting Attention's functional tangent share $q_A(p^*)$ against its dual-regret share $\mathcal{R}_A / \mathcal{R}_{\mathrm{mod}}$ separates geometric bottlenecking from functional response amplitude.
  - (`E70..E74`, Sprint 42 on unused seeds `[5338, 5339]` × `{REF, DEEP}` × Steps `[1000, 2000]`):
    - (`E70`, **`CONFIRMED 4/4`**) Optimal-mixture shared dominance at Step 2000 across BOTH `REF` and `DEEP` (`5338_REF: q_S=0.9736, T=3.9748`; `5338_DEEP: q_S=0.9569, T=3.3169`; `5339_REF: q_S=0.9887, T=5.2340`; `5339_DEEP: q_S=0.9853, T=3.4906`; `R41-P02 CONFIRMED`).
    - (`E71`, **`FALSIFIED`**) Uniform simplex lower bound $q_{\min}^\Delta \ge 0.90$ at Step 2000 falsified by concrete simplex counterexample witnesses $U_\Delta < 0.90$ on 2/4 models (`5338_REF: U_\Delta=0.8489`, `5339_REF: U_\Delta=0.8986`; `DEEP` models `[0.5796, 0.9179]` and `[0.0874, 0.9366]`; `R41-P03 FALSIFIED`).
    - (`E72`, **`CONFIRMED 4/4`**) Concrete signed unit-sphere counterexample witnesses achieving $q_S(p) \le 0.80$ found on all 4/4 models at Step 2000 (`5338_REF: 0.6527`, `5338_DEEP: 0.5796`, `5339_REF: 0.4988`, `5339_DEEP: 0.0874`; `R41-P04 CONFIRMED`).
    - (`E73`, **`CONFIRMED 3/4`**) Attention FGRA at Step 2000 ($q_A(p^*) \le 0.05$ with $\mathcal{R}_A / \mathcal{R}_{\mathrm{mod}} \ge 0.40$) confirmed on 3/4 models (`5338_REF: 0.0264 / 0.5033`, `5338_DEEP: 0.0431 / 0.8118`, `5339_REF: 0.0113 / 0.5167`; `5339_DEEP: 0.0147 / 0.1653` fails share; `R41-P05 CONFIRMED`).
    - (`E74`, **`NOT_TESTED`**) Temporal decoupling $|q_{\min}^\Delta(2000)-q_{\min}^\Delta(1000)| \le 0.10$ with $|R_{\mathrm{mean}}(2000)-R_{\mathrm{mean}}(1000)| \ge 0.20$: 2/4 models (`5339_REF: |dR|=0.1519`, `5339_DEEP: |dR|=0.1121`) fail $|dR_{\mathrm{mean}}| \ge 0.20$, while the other 2/4 (`5338_REF: |dR|=0.2318`, `5338_DEEP: |dR|=1.6498`) have `RATIONAL_PSD` intervals $[L_\Delta, U_\Delta]$ straddling `0.10` (`pass=0, fail=2, uncertain=2`; `R41-P06 NOT_TESTED`).
- **Proof Status**: `VERIFIED_APPLICATION` (Sprint 42: `R41-P01 PASS`, `3/5` exploration `CONFIRMED`, `1/5 FALSIFIED`, `1/5 NOT_TESTED`; GPU `146.35s`, `max_gram_add_err=2.22e-16`, `max_attn_offdiag=0.0`, `max_jvp_recon_rel=1.95e-07`, `all_invariance_ok=True`; CPU Phase B `1.48s`, **`32/32` parameter QPs `FORMAL_INTERVAL_CERTIFIED` & `32/32` Exact Rational KKT**, `8/8` `all_m82_exact=True`, zero simplex subdivision timeouts; plus read-only Sprint 41 recertification upgrading old `5/9` full -> `9/9` full & `36/36` `FORMAL_INTERVAL_CERTIFIED` / `36/36` Exact Rational KKT with Round 40 verdicts unchanged).
- **Functional Evaluation Scope Clarification (`Task F07`)**:
  1. Sprint 42 Functional Grams $K_E, K_M, K_A \in \mathbb{R}^{8 \times 8}$ are evaluated strictly on the **8 singleton masks × 256 inputs = 2,048-dimensional** tangent space (the full mask is included in the batched 9-mask forward pass for training/evaluation diagnostics, but excluded from $K_E, K_M, K_A$).
  2. Sprint 42's basis JVP linear reconstruction guard (`max_jvp_recon_rel = 1.95e-07`) compares direct JVP against linear combination of basis JVPs on the **module-summed response** across 4 fixed directions per checkpoint (`uniform`, `nonuniform`, `signed`, `singleton_basis`).
- **Final Evidence Closure Audit (`SPECTRA-FINAL-EVIDENCE-CLOSURE-AUDIT`)**: Executed CPU-only & append-only (`audits/final_evidence_closure_audit.json`, `audits/exploration_closure_verdict.json`, `audits/final_claim_evidence_manifest.json` freezing `N01..N10`): Round 40 from-scratch exact re-scoring `5/5` matches official; `68/68` QPs (Sprint 41 + 42) pass `FORMAL_INTERVAL_CERTIFIED`, `Exact Rational KKT`, and strict rational SPD; Round 41 exact rational threshold & witness & `Fraction` interval checks `5/5` match official -> `exploration_phase: CLOSED_FOR_NOVELTY_AUDIT`, `sprint43_new_gpu_experiment: NO_GO`, `novelty_audit_ready: true`.
- **Novelty Audit**: `NOT_AUDITED` (`publication: FROZEN`)
