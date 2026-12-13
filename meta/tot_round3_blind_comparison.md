# Project SPECTRA — ToT Round 3 Blind Comparison (Gemini × ChatGPT)

- **Evidence base**: GitHub Public `genta2223/project-spectra` @ `26a9c04`
- **Format**: Blind 6-member ToT on each side, then cross-check. Date: 2026-12-13/14 (JST)

## 1. Key readings of the Sprint 03 evidence
1. **$P_2$ reorganizes from "vertical" to "horizontal"**: in absolute terms, $E_{\ge 2}$ stays roughly flat (×0.69 / ×1.25) while $E_1$ grows ×2.8–4.2.
   Within $P_2$, the cross-layer (L0×L1) share falls from 0.95 to 0.44–0.52 and the within-layer share grows.
   The next step therefore tracks the absolute energies $E_{2,\mathrm{cross}}$ and $E_{2,\mathrm{within}}$ and the per-pair ratio $R_{\mathrm{horizontal}}$.
2. **GEO-ATLAS preference flips hold only on the mean**, not across splits (P03 FALSIFIED), so Probe C goes on HOLD.

## 2. Agreement (both sides unanimous)
| Item | Decision |
|---|---|
| Probe B | **REVIVE → `ALGEBRA-TWINS`** (CPU): group multiplication tensors $C_6, S_3, C_8, D_4$ (identical mode spectra $1/\sqrt{n}$) under budgeted conversion to the diagonal $D_n$ |
| Probe D | **CONTINUE → `FIBER-PRISM`** (Colab GPU): same order 24, $C_{24}$ (abelian) vs $S_4$ (non-abelian); head spectrum + algebraic fiber geometry ($Q_{\mathrm{fiber}}$, $H_{\mathrm{fiber}}$) |
| Probe C | HOLD |
| Probe A | ARCHIVE |
| Paper | Freeze maintained (`0` `.tex`/`.pdf`) |

## 3. Pre-registration
`predictions/round3_predictions.json` (`R3-P01..P06`) is registered before any Sprint 04 run.
