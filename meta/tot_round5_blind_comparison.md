# Project SPECTRA — ToT Round 5 Blind Comparison (Gemini × ChatGPT)

- **Evidence base**: GitHub Public `genta2223/project-spectra` @ `1de04b0`
- **Format**: Blind 6-member ToT on each side, then cross-check. Date: 2026-12-14 (JST)

## 1. Agreement (both sides unanimous)
| Item | Decision |
|---|---|
| Probe B | **`BORDER-SPECTRA`** (CPU): test $M_2$ $B^{-4}$ law ($B^4(F_2(B)^2 - 1) \approx 4$) at $B=12, 16$, and test $M_3$ explicit border-subrank-7 degeneration to $I_7 \oplus 0_2$ ($B \le 1024$) to break the $\sqrt{3}$ wall (if no explicit literature construction is verified, score `R5-P02, P03 = NOT_TESTED` without random-search substitution) |
| Probe D | **`COMMUTATOR-SPECTRUM`** (Colab GPU): $S_4$ (`train_frac=0.75`, new seeds `5303, 5304`, `max_steps=20000`) with two-stage generalization (`reached`: 2 consecutive `te >= 0.95`, `persistent`: 5 consecutive `te >= 0.95`), input-exchange symmetric/antisymmetric decomposition $(z_{\mathrm{sym}}, z_{\mathrm{anti}})$ on the exchange-closed test subset, and orthogonal energy conservation check $E_k(z) = E_k(z_{\mathrm{sym}}) + E_k(z_{\mathrm{anti}})$ |
| Probe C | HOLD |
| Probe A | ARCHIVE |
| Paper | Freeze maintained (`0` `.tex`/`.pdf`) |

## 2. Pre-registration
`predictions/round5_predictions.json` (`R5-P01..P06`) is registered before any Sprint 06 run.
