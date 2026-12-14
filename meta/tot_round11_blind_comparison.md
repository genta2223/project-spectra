# Round 11 Blind ToT Comparison (Project SPECTRA — Sprint 12: Decoder Boundary)

- **Reference Commit**: GitHub Public `a8ca471` (primary evidence)
- **Protocol**: Blind 6-person Tree-of-Thoughts (Gemini & ChatGPT)
- **Portfolio Status**: Probe A = `ARCHIVE`, Probe B = `SUCCESSFUL HOLD`, Probe C = `HOLD`, Probe D = `STRONG GO` (`PENTA-TWINS` -> `SUCCESSFUL HOLD`), Paper writing = `FROZEN`.
- **Consensus**:
  1. **`PENTA-TWINS` -> `SUCCESSFUL HOLD`**: Critical dimension $n=5$ established (2 dual pairs with identical 6-degree Walsh signature, reliability polynomial difference $-p^2(1-p)(1-2p)^2 \le 0$, uniform $R_k$ crossing gap `0.2000`).
  2. **Mechanism of Sprint 11 `seed 5313` $k=0$ Anomaly**: Joint 4-class $\arg\max$ decoding is nonlinear in the logits, allowing purely token-additive logits $z_{ij}(a,b) = g_{ij}(a) + h_{ij}(b)$ (zero cross-token attention) to route $y_1 = \text{select}(a_0, b_0, b_1)$ with 100% accuracy.
  3. **Sprint 12 Lightweight 2-Track Plan — Decoder Boundary**:
     - **CPU (`DECODER-COMPILER`)**: Exact classification of all 256 binary functions on effective 3 bits $(a_0, b_0, b_1)$ under additive scalar decoding (`146/256` realizable, Task R max acc `7/8 = 0.875`) vs joint 4-class decoding (`256/256` realizable with zero cross-token Walsh mixing).
     - **Colab GPU (`DECODER-PIVOT`)**: Controlled comparison of `joint_four_class` vs `independent_binary` under subset coalition training ($k \in \{4, 6\}$, identical backbone init & mask RNG, seeds `[5313, 5314]`), testing whether removing the 4-class $\arg\max$ loophole enforces true Attention-dependent redundant coalitions (`R11-P03..P06`).
