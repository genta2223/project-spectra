# Project SPECTRA — ToT Round 4 Blind Comparison (Gemini × ChatGPT)

- **Evidence base**: GitHub Public `genta2223/project-spectra` @ `11429c7`
- **Format**: Blind 6-member ToT on each side, then cross-check. Date: 2026-12-14 (JST)

## 1. Agreement (both sides unanimous)
| Item | Decision |
|---|---|
| Probe B | **`BLOCK-SPECTRA`** (CPU): test the Sprint 04 claim "$\sqrt{n}E_B \to 1$ is carried by the $M_2(\mathbb{C})$ block" directly, on $M_2$, $M_2\oplus M_2$ (copy control vs mixed local maps) and $M_3$ |
| Probe D | **`FIBER-SPLIT`** (Colab GPU): $C_{24}$ vs $S_4$ under identical conditions (`train_frac=0.75`, seeds 5301/5302, 20k steps, early stop) |
| Probe C | HOLD |
| Probe A | ARCHIVE |
| Paper | Freeze maintained (`0` `.tex`/`.pdf`) |

## 2. Measurement fixes adopted
1. Replace the unbounded $R_{\mathrm{horizontal}}$, which exploded to a mean of 962 in C24 seed 5300, with the bounded $H_2 = \frac{E_{2,w}/12}{E_{2,w}/12 + E_{2,c}/16}$. It is missing if $E_2 < 10^{-8}$.
2. Compute the Walsh spectrum and fiber geometry on the **same full held-out test set**. In Sprint 04, Walsh used 128 probe inputs while fiber used the full test set.
3. Aggregate the stable-generalization window over **te ≥ 0.95 points only**, excluding Slingshot collapse points.
4. Use the same `train_frac` for both groups. This removes the 0.40 vs 0.65 confound of the S4 revenge run.

## 3. Pre-registration
`predictions/round4_predictions.json` (`R4-P01..P06`) is registered before any Sprint 05 run.
