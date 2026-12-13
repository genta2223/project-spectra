# Project SPECTRA — Independent 6-Persona ToT Round 0 Blind Comparison & Project Launch Record

- **Round ID**: `SPECTRA-TOT-R0`
- **Launch Date (JST)**: `2026-12-13`
- **Originating Stimulus**: Structural anatomy and critical mathematical dissection of OpenAI's **Euclidean Tensor Geometry (ETG)** (strictly quarantined away from number-theoretic conjectures such as `abc` or the Riemann Hypothesis).
- **Participating Ensembles**: Independent 6-Persona Tree-of-Thoughts (`3 Domain Geniuses + 3 Adversarial / Anti-Consensus Assistants`) run blindly across **Gemini** and **ChatGPT**, synthesized and implemented by **Antigravity**.

---

## 1. Blind Route Ranking Comparison (`Route 1`–`Route 4`)

Four candidate research routes were evaluated independently in Round 0 before any code or repository creation:

| Candidate Route | Core Idea | Gemini Round 0 Blind Verdict | ChatGPT Round 0 Blind Verdict | Reconciled Project SPECTRA Disposition |
| :--- | :--- | :---: | :---: | :--- |
| **Route 1: Spectral Rigidity vs. Hidden Algebraic Freedom** | Fix exact Euclidean / cut-cone diagonal shared prices $N(S)$ across all $S \subseteq [n]$; determine how tightly restriction + product + direct-sum axioms constrain non-diagonal tensors ($W_n$, $\langle 2,2,2\rangle$, sparse $0/1$) vs. known Quantum Functionals. | **Rank #1 (`PRIMARY`)** | **Rank #1 (`PRIMARY`)** | **Adopted as Primary Question A (`S1` + `S2`)** |
| **Route 2: Finite-Budget Approximate Restriction & Multi-Copy Conversion** | Replace asymptotic border-rank degenerations ($\varepsilon \to 0$) with explicit finite operator-norm budgets $B$; test trade-off curves and collective $m=2$ vs. independent $m=1\otimes 1$ local conversions. | **Rank #2 (`CHALLENGER`)** | **Rank #2 (`CONDITIONAL CHALLENGER` — High Collision Alert!)** | **Adopted as Conditional Challenger B (`S3`) — Refocused strictly on $m=2$ vs. $m=1\otimes 1$ (`1`-copy $\varepsilon^{-1/2}$ relegated to `novelty=0` calibration)** |
| **Route 3: Neural / ML Surrogate Discovery of ETG Prices or Tensor Networks** | Train neural networks or learned embeddings to predict ETG tensor prices or discover low-price decompositions on synthetic/real datasets. | **Rank #3 *(Deferred / Skeptical)*** | **REJECTED (`SEALED` in Sprint 01)** | **SEALED / REJECTED for Sprint 01** (No black-box NN fitting before exact algebraic & convex intervals are mapped) |
| **Route 4: Arithmetic / Number-Theoretic Height Analogies (`abc` / Zeta)** | Carry ETG's geometric shared-price metaphor back toward Diophantine / number-theoretic height inequalities. | **Rank #4 (`REJECTED`)** | **REJECTED (`HARD QUARANTINE`)** | **PERMANENTLY QUARANTINED / PROHIBITED** |

---

## 2. Four Decisive ChatGPT Round 0 Catches Adopted Into Sprint 01 Architecture

While both blind ensembles converged on **Route 1 = #1**, **Route 2 = #2**, and **Route 4 = Immediate Reject**, ChatGPT's Turn 3 Adversarial Assistants contributed four sharp structural corrections that directly shaped Project SPECTRA's Sprint 01 design:

1. **Explicit 4-Site Cut-Cone Counterexample ($w_A$ vs. $w_B$) & Exact Möbius Inversion (`S1`)**:
   - At $n=3$, $\binom{3}{2} = 3$ pairwise distances equal $2^{3-1}-1 = 3$ cuts, so 2-point metrics uniquely determine all cut weights and singleton quantum-functional weights (`P03`, `novelty = 0`).
   - At $n=4$ ($N_{\mathrm{cuts}} = 7$), **pairwise distances fail to identify the cut measure**: $w_A = (1,1,1,1,0,0,0)$ (`4` singleton cuts $1|3$) and $w_B = (0,0,0,0,1,1,1)$ (`3` balanced cuts $2|2$) produce the **exact same 6 pairwise distances** $M w_A = M w_B = (2,2,2,2,2,2)^\top$, yet disagree on the 4-party shared price: $(D w_A)_{\{1,2,3,4\}} = 4 \neq 3 = (D w_B)_{\{1,2,3,4\}}$!
   - Furthermore, observing the full diagonal subset-price vector $D w$ ($2 \le |S| \le n$) restores full identifiability ($\ker D = \{0\}$ for all $n=3..8$) via exact Boolean / Möbius inversion from $W_{\mathrm{total}} - (Dw)_S = \sum_{b \subseteq S \text{ or } b \subseteq S^c} w_b$.
2. **Prior-Art Collision Interception on Route 2 Single-Copy Divergence (`S3`)**:
   - Flagged that single-copy $\mathrm{GHZ}_3 \to W_3$ norm divergence $\propto \varepsilon^{-1/2}$ is already classical in **Border-Rank-2 Minimal Divergence** (Bini–Lotti–Romani 1980; Landsberg 2012) and **Entanglement Degeneration Error Exponents** (`arXiv:2409.01130`), and therefore **must not be claimed as novel**.
   - Re-assigned centered-difference $D_t = \frac{(e_0+te_1)^{\otimes 3} - (e_0-te_1)^{\otimes 3}}{2t} = W_3 + t^2 e_{111}$ strictly to **Calibration 2 (`P08`, zero novelty credit)**, narrowing Route 2's genuine exploratory test (`P09`) to **finite-budget 2-copy collective local operators ($A_i^{(2)} \in \mathbb{R}^{4\times 4}$) vs. 1-copy product operators ($A_i^{(1)} \otimes \tilde{A}_i^{(1)}$)** under exact two-copy error accounting ($\varepsilon_1 + \varepsilon_2 + \varepsilon_1\varepsilon_2$ cross-term awareness) and explicit non-convex upper-bound disclosure.
3. **3D Mean-Width Trap on `four_sites_regular_tetrahedron` & Strict Certificate Typing (`S2`)**:
   - Warned against copying 2D Crofton planar semiperimeter ($\frac{1}{2}\text{perimeter}(\mathrm{conv}(S))$) onto 3D non-planar subsets: for `four_sites_regular_tetrahedron` of unit edge length, every 2-point edge has 3D mean width $1$ (normalized so unit segment $= 1$), every 3-point equilateral face has planar perimeter $3 \implies$ normalized 3D mean width $\frac{3}{2} = 1.5$, whereas the 3D regular tetrahedron itself has **exact 3D mean width** $W_{3\mathrm{D}}(\mathrm{Tetra}_1) = \frac{3}{\pi}\arccos\!\left(-\frac{1}{3}\right) \approx 1.824537$ (strictly greater than $1.5$ and strictly less than half the sum of 6 edge lengths $= 3$, with all 7 cut weights strictly positive!).
   - Enforced strict separation between **`exact_local_restriction`** ($m=1$ explicit finite matrices $S = (A_1\otimes\dots\otimes A_n)T$ verified to machine/rational zero, under which $\mathrm{GHZ}_3 \not\to W_3$) and asymptotic border degenerations / quantum functionals (`Christandl–Vrana–Zuiddam`, `Sakabe–Doğan–Walter 2026`, `arXiv:2611.34664`, `arXiv:2604.18283`).
4. **Sealing Premature Neural Networks (Route 3) & Splitting Known vs. Exploratory Scorecard (`P01..P10`)**:
   - Sealed all neural-network fitting in Sprint 01 and partitioned `predictions/sprint01_round0_predictions.json` cleanly into `5` **`known_identity_or_calibration`** checks (`P01, P02, P03, P07, P08` — required for scientific validity, `0` novelty points) and `5` **`exploratory`** thresholded hypotheses (`P04, P05, P06, P09, P10`).
