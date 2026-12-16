# Project SPECTRA — Permanent Research Workflow Protocol

This document defines the immutable research, verification, and synchronization pipeline for **Project SPECTRA** so that scientific rigor and operational continuity are preserved across context resets and sessions.

---

## 1. Canonical Repository & Sync Endpoints
- **GitHub Repository**: `https://github.com/genta2223/project-spectra` (branch: `origin/main`)
- **Local Workspace**: `C:\Users\genta\project-spectra`
- **Google Drive Mirror**: `G:\マイドライブ\project-spectra` (Colab mount: `/content/drive/MyDrive/project-spectra`)
- **Workspace Isolation**: Never touch `project-atlas` or `project-janus`.

---

## 2. Standard Per-Round Execution Loop
Every round strictly follows this 5-step closed loop:

1. **Step 1 — Anti Implementation, CPU Phase A, GPU Dry-Run & Sync**:
   - Update `theory/theorem_candidate_ledger.md` and pre-register `predictions/round{R}_predictions.json`.
   - Implement and run the CPU experiment (Phase A) and implement + `--dry-run` the Colab T4 GPU script (cleaning up dry-run directories afterward).
   - Run `python scripts/update_spectra_sync_context.py` (`AST assert == 0`, `.tex/.pdf == 0`, SHA-256 `100% PASS`).
   - `git add -A && git commit && git push origin main`, then mirror to Google Drive via `robocopy /MIR`.
2. **Step 2 — User Colab T4 GPU Execution**:
   - User executes the Colab GPU script on Google Colab T4 with Google Drive mounted.
3. **Step 3 — Anti GPU Retrieval, CPU Phase B, Scorecard Finalization & Sync**:
   - Retrieve GPU artifacts from Google Drive (`robocopy /E`) into `results/sprint{S}_colab/probe_d/`.
   - Re-run the CPU script (auto-detecting GPU outputs for Phase B when applicable).
   - Finalize `results/sprint{S}/round{R}_full_scorecard.json` (preserving raw logs unmodified) and update `theory/theorem_candidate_ledger.md`.
   - Run SPECTRA audit, `git commit / push origin main`, and Drive `robocopy /MIR`.
4. **Step 4 — Blind Cross-Verification Prompt Generation (Gemini -> ChatGPT)**:
   - Gemini generates a **strictly blind prompt** citing the exact latest GitHub commit SHA and primary evidence file paths (**no URL placeholders, no leakage of Gemini's own hypotheses or conclusions**), which the user passes to ChatGPT (independent 6-person ToT panel).
5. **Step 5 — Independent ToT Synthesis & Next Sprint Lock**:
   - Compare Gemini's 6-person ToT and ChatGPT's independent ToT, lock the next round's predictions and experimental design, and issue the next Anti implementation specification.

---

## 3. Immutable Scientific Guards
- **`AST assert == 0`**: Zero `assert` statements across all `.py` files. Runtime checks must use explicit guard dicts and `if not ...: raise RuntimeError(...)`.
- **Publication Freeze**: Zero `.tex` and zero `.pdf` files in the repository (`novelty: NOT_AUDITED`).
- **SHA-256 Manifests**: Every commit must pass `100%` SHA-256 verification via `scripts/update_spectra_sync_context.py`.
- **Prior-Exposure Audit**: Before locking exploration predictions, statically audit prior sprint JSON/NPZ artifacts to prove no exploration target is already exposed (`prediction_prior_exposure_audit.json`). Already-observed items are moved to calibration (`P01`).
- **Unused-Seed Audit**: Whenever new training seeds are introduced, scan `results/`, `experiments/`, and `colab/` to verify those seeds were never previously used.
- **Certificate Tier Distinction**: Strictly distinguish numerical primal-dual certificates (`FLOAT64_PRIMAL_DUAL_BOUNDS`) from formal exact proofs (`EXACT_RATIONAL` / `FORMAL_INTERVAL_CERTIFIED` via dyadic rationals + outward-rounded interval arithmetic). Never conflate the two.
- **Zero Interpolation / No Missing-Data Fabrication**: If an artifact required for a metric is absent (e.g. `empty` mask or GPU module Gram matrix), record an explicit `PENDING_*` status and defer cleanly rather than guessing or interpolating.
- **Closure & Hold Protocols**: Respect `CLOSED_WITH_EMPIRICAL_ASSETS` and `SUCCESSFUL_HOLD` declarations (e.g., never reopen `5330 K` collapse, `5329` rescue, `C02` radius search, or `5332_W h6` recovery direction search).
