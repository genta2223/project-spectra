# Project SPECTRA — ToT Round 6 Blind Comparison (Gemini × ChatGPT)

- **Evidence base**: GitHub Public `genta2223/project-spectra` @ `9382ba8`
- **Format**: Blind 6-member ToT on each side, then cross-check. Date: 2026-12-14 (JST)

## 1. Agreement (both sides unanimous)
| Item | Decision |
|---|---|
| Probe B | **`DEGENERATION-COMPILER`** (CPU): explicit quadratic-weight degeneration $w_s(i,j) = \frac{i^2+j^2}{2} + 2ij - s(i+j) + \frac{s^2}{3}$ for $M_2$ ($s=1$, 3 slots) and $M_3$ ($s=3$, 7 slots), verified directly via `complex128` matrix application across $B \in \{4..1024\}$, plus LP weight optimization (`scipy.optimize.linprog`) to minimize $\gamma = -(\ell_A+\ell_B+\ell_C)$ |
| Probe D | **PIVOT → `IRREP-PRISM`** (Colab GPU): retire $S_4$ learning & input-exchange hypotheses; pivot to order-6 $C_6$ vs $S_3$ (balanced split 24 train / 12 test, seeds `5305, 5306`, `max_steps=10000`) with Group Fourier × Walsh dual spectroscopy ($S_3$ 1D sign vs 2D standard irrep + 8 random 4D subspace controls + exact $E_k = \sum_\rho E_{k,\rho}$ conservation) |
| Probe C | HOLD |
| Probe A | ARCHIVE |
| Paper | Freeze maintained (`0` `.tex`/`.pdf`) |

## 2. Pre-registration
`predictions/round6_predictions.json` (`R6-P01..P06`) is registered before any Sprint 07 run.
