# Project SPECTRA — Research Charter & Primary Scientific Questions

- **Project Name**: **Project SPECTRA** (*Spectral Extension and Constraint Testing for Rigidity Analysis*)
- **Workspace**: `C:\Users\genta\project-spectra` (Mirrored to `G:\マイドライブ\project-spectra`)
- **Independence Invariant**: Completely independent Pure Discovery project; predecessor repositories (`project-atlas`, `project-janus`) are closed/frozen and never touched.
- **Current Phase**: **PURE DISCOVERY PHASE (`Gate 0: LOCKED`)** — Manuscript/preprint/PDF authoring (`.tex` / `.pdf`) is **STRICTLY PROHIBITED (`0` files)**.
- **Out-of-Scope Quarantine**: Number-theoretic conjectures (`abc` conjecture, Riemann Hypothesis, arithmetic height conjectures) and premature deep-neural-network black-box fitting are strictly excluded.

---

## 1. Scientific Premise: Anatomical Dissection of Euclidean Tensor Geometry (ETG)

OpenAI's **Euclidean Tensor Geometry (ETG)** assigns geometric "shared prices" to multi-site diagonal / resource states by embedding $n$ sites into Euclidean space (measuring subset span via Steiner / Crofton / mean-width functionals $N(S)$) and extending resource pricing through tensor restriction, Kronecker product additivity (in log-price $H = \log_q \Phi$ or normalized asymptotic exponent), and direct-sum convex / log-sum-exp aggregation.

Two foundational structural questions remain open once known representation-theoretic machinery (**Strassen's Asymptotic Spectrum of Tensors** and **Quantum Functionals** $F_\theta$) is stripped of geometric metaphor:

---

## 2. Primary Question A (`Route 1 — PRIMARY`): Spectral Rigidity vs. Hidden Algebraic Freedom

> **Question A**: *To what exact extent does fixing the Euclidean / cut-cone diagonal price geometry across all non-trivial subsets $S \subset [n]$ rigidly force the prices of genuinely non-diagonal tensors ($W_n$, matrix multiplication $\langle 2,2,2 \rangle$, sparse non-diagonal $0/1$ tensors), and where does irreducible spectral / non-diagonal algebraic freedom survive beyond flattening ranks and known quantum functionals?*

### 2.1 Sub-Layers Tested in Sprint 01 (`S1` & `S2`)
1. **Cut-Cone Identifiability (`S1`)**:
   - Pairwise site distances $M w$ ($|S|=2$, $\binom{n}{2}$ equations) vs. Full multi-site shared-price functional $D w$ ($2 \le |S| \le n$, $2^n - n - 1$ equations) over all $N_{\mathrm{cuts}} = 2^{n-1} - 1$ non-trivial bipartition cuts.
   - Exact rational kernel analysis (`SymPy` over $\mathbb{Q}$) for $n \in \{3, 4, 5, 6, 7, 8\}$: proving $n=3$ pairwise uniqueness ($\dim \ker M = 0$) vs. $n \ge 4$ hidden higher-arity cut freedom ($\dim \ker M = 2^{n-1} - 1 - \binom{n}{2} > 0$, witnessed at $n=4$ by 4 singleton cuts $w_A$ vs. 3 balanced $2|2$ cuts $w_B$), and verifying whether full subset prices $D w$ achieve $\ker D = \{0\}$ via exact Boolean / Möbius inversion.
2. **Non-Diagonal Price Interval Tightening & Spectral Obstruction (`S2`)**:
   - Across four exact metric geometries (`three_sites_collinear`, `three_sites_equilateral`, `four_sites_square`, and 3D `four_sites_regular_tetrahedron` using exact 3D mean width rather than planar semiperimeter), fix exact diagonal anchor prices (`Rank-1`, `GHZ`, bipartite `EPR` pairs & products).
   - Measure the admissible log-price interval $[L_N(T), U_N(T)]$ of non-diagonal targets ($W_3, W_4, \langle 2,2,2\rangle$, non-diagonal $0/1$ tensors) under:
     - **(Stage 0)** Coarse algebraic bounds (flattening slice bounds & trivial rank decompositions),
     - **(Stage 1)** Certified **`exact_local_restriction`** morphisms ($S = (A_1 \otimes \dots \otimes A_n) T$, machine-verified and stored in `certificates/exact_restrictions/`),
     - **(Stage 2)** Known **Singleton & Non-Crossing Bipartition Quantum Functionals** (kept strictly separate from certified exact restrictions; asymptotic border/degeneration inequalities are logged separately and never conflated with exact 1-copy local restrictions).

---

## 3. Conditional Challenger Question B (`Route 2 — CHALLENGER`): Finite-Budget 2-Copy Collective Conversion Advantage

> **Question B**: *Under a strict finite local operator-norm budget $B$, can a 2-copy collective local transformation $(A_1^{(2)} \otimes A_2^{(2)} \otimes A_3^{(2)}) T^{\otimes 2} \approx S^{\otimes 2}$ ($A_i^{(2)} \in \mathbb{R}^{4 \times 4}$) achieve strictly smaller 2-copy Frobenius approximation error than ANY independent single-copy product transformation $(A_1^{(1)} \otimes \tilde{A}_1^{(1)})\dots T^{\otimes 2}$ under exact two-copy error accounting ($\varepsilon_{\mathrm{ind}} \leftrightarrow \varepsilon_1, \varepsilon_2$)?*

### 3.1 Falsification & Prior-Art Guardrails (`S3`)
- **Mandatory Calibrations First**:
  1. Exact matrix SVD conversion threshold $B_0(T \to S) = \max_{j: s_j > 0}(s_j / t_j)$ across 32 ill-conditioned trials.
  2. Exact centered-difference $\mathrm{GHZ}_3 \to W_3$ border-rank-2 degeneration $D_t = \frac{(e_0+te_1)^{\otimes 3}-(e_0-te_1)^{\otimes 3}}{2t} = W_3 + t^2 e_{111}$, verifying the known $O(\varepsilon^{-1/2})$ divergence exponent (`novelty = 0` calibration; directly overlapping border-rank minimal divergence & entanglement degeneration error exponents `arXiv:2409.01130`).
- **Upper-Bound Honesty**: Non-convex `PyTorch float64` multi-restart optimization provides **upper-bound candidates** $\widehat{E}_B^{(2)} \le \widehat{E}_B^{(1\otimes 1)}$, never a proof of the global minimum of $E_B^{(1\otimes 1)}$ unless certified by an analytical lower bound (e.g., matrix unfolding / Schmidt singular-value obstruction).

---

## 4. Governance Principles: Anti-Forced-Unification & Early Exit

1. **No Forced Unification**: Route 1 (`Spectral Rigidity`) and Route 2 (`Finite-Budget Collective Conversion`) are evaluated on their own merits. If one fails its pre-registered threshold in Sprint 01, it is pruned immediately without dragging down or artificially merging with the survivor.
2. **Known vs. Exploratory Separation**: Exact identities and calibrations (`P01, P02, P03, P07, P08`) earn **zero novelty credit**; only pre-registered exploratory hypotheses (`P04, P05, P06, P09, P10`) count toward future discovery progression.
3. **Zero `assert` & 100% SHA-256 Auditability**: All Python scripts satisfy `AST assert == 0`, store explicit algebraic certificates under `certificates/`, and verify `100%` against `manifests/sprint01.sha256`.
