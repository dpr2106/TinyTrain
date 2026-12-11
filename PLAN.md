# LeanML — Build Plan

_This document is the source of truth for what LeanML is and everything we intend to build. It is
forward-looking; `README.md` documents what already ships. Last updated: 2026-12-11._

## What LeanML is

LeanML is an **offline, CPU-only desktop app** that lets a non-technical person train and use
classical machine-learning models on **tabular CSV data** — on an ordinary, low-spec laptop, with no
GPU, no cloud, and no internet.

The product thesis is simple: serious tabular ML should be usable by people who are not data
scientists, on machines they already own. Every feature is judged against that goal.

## Current state (shipped)

LeanML is the renamed continuation of this codebase (formerly "TinyTrain"). The V1 engine and
desktop shell are already complete and verified:

- CSV import (delimiter/encoding detection, bounded streaming to Parquet).
- Dataset inspection, preview, profiling, distributions, class balance, warnings.
- Models: Logistic Regression, Random Forest, Histogram Gradient Boosting, Ridge.
- Training options: split/seed, cross-validation, randomized tuning, class weights, calibration,
  `maxSeconds`, per-column rename/type/ignore.
- Result diagnostics: accuracy/F1, confusion matrix, ROC/calibration curves, per-class metrics,
  feature importance, residual quantiles, Brier score, tuning best-vs-default.
- Portable SHA-verified model bundles + self-contained HTML report.
- In-app **Predict** view (bundle + CSV, drift checks, probability preview, CSV export).
- **History** view (filters, pagination, delete, JSON/CSV export, compare).
- Worker-process training/prediction with hard cancellation.
- PyInstaller engine bundle + Windows NSIS installer; CI/release workflows.

## Rename to LeanML (in progress)

Full rename from TinyTrain to LeanML:

- [x] Product name, window title, brand strings, report titles.
- [x] `appId: com.leanml.app`, installer product name.
- [x] npm workspaces `@tinytrain/*` → `@leanml/*`.
- [x] Python distribution `tinytrain-engine` → `leanml-engine`, package `leanml_engine`.
- [x] Env vars `TINYTRAIN_*` → `LEANML_*`, data/cache dirs, SQLite DB name.
- [x] Contract schema `$id` domain `schemas.leanml.local`.
- [x] Regenerated `pnpm-lock.yaml` and `uv.lock`.
- [ ] Full verification pass (tests, types, lint, contract check, build, packaged run).
- [ ] Note: the local checkout folder is still named `TinyTrain/`; rename it manually if desired.

## What we are going to build next

### 1. Guided "Simple mode" (primary UX)

The default experience becomes a short, guided flow instead of a control panel.

Flow:

1. **Upload CSV** (picker or drag-drop).
2. App **reads columns** and shows them as clickable choices: "What do you want to predict?"
3. User **clicks a target column**.
4. App **infers the task** and confirms:
   - low-cardinality text / few unique values → classification
   - numeric with many distinct values → regression
   - shows "Looks like classification — change?" so inference is never silent.
5. App **auto-configures and trains** with one strong default model.
6. Result screen shows plain-language metrics + charts, and a **Predict** button.

Default model strategy:

- **Histogram Gradient Boosting** as the default (fast, strong, CPU-friendly, handles numeric +
  missing).
- **Random Forest** as fallback when HGB cannot run.
- Auto: 80/20 split, 3–5 fold CV, ignore ID-like / constant / leakage-prone columns, one-hot
  categoricals, no tuning by default (slow on low-spec CPU); tuning stays optional.

Constraints:

- Always CPU-only.
- Never hide what was chosen: show target, inferred task, model, and why in a compact summary.
- Advanced mode (current UI) remains available behind a toggle for power users.

### 2. From-scratch histogram gradient boosting (technical depth)

A portfolio-grade algorithm implementation, integrated into LeanML behind the existing
`ModelProvider` contract (not a throwaway repo).

Scope:

- Quantile binning (≤255 bins) with a missing-value bin.
- Histogram-based split finding with second-order gradients, gain with `lambda`, `gamma`,
  min-child-weight.
- Depth-wise tree growth (leaf-wise as stretch).
- Boosting loop for logloss, squared error; learning rate; early stopping.
- Binary + multiclass + regression.
- Determinism (seeded), unit tests, parity tests vs scikit-learn on small datasets.

Evaluation (what makes it credible):

- Benchmark vs sklearn `HistGradientBoosting`, XGBoost, LightGBM on ~15–25 tabular tasks.
- Report metric + fit time + inference time + peak memory.
- Ablations: bins, depth, learning rate, subsampling, regularization.
- One command reproduces the results table; writeup in `docs/`.

Non-goals: GPU, distributed training, LLMs, exotic objectives.

### 3. Optional model providers (architecture already in place)

- V1.1: LightGBM and XGBoost (classification + regression).
- V2: small CPU Torch MLP (classification + regression).
- Keep them optional extras so the default install stays lean; extend handshake `capabilities`.

### 4. Hardening and polish

- One consistent error surface (inline + toast) with a single `aria-live` region.
- Inline per-column rename/type in the feature pane.
- Edge-state pass: mismatched predict schema, empty history, tiny datasets, regression without
  residual quantiles, class weight hidden on regression.
- Clean-directory / fresh-install offline verification.
- Refresh docs and screenshots; short demo recording.

## Non-goals

- Not a chatbot, not an LLM trainer, not a general AutoML cloud service.
- No image/text/NLP, no time-series forecasting, no unsupervised clustering (V1 scope).
- No GPU dependency anywhere.

## Architecture (current)

```
apps/desktop      Electron + React/TypeScript UI (main, preload, renderer)
apps/engine       Python engine, sidecar over stdio JSON-RPC (leanml_engine)
packages/contracts JSON Schema contracts + generated TypeScript types
fixtures          License-clean demo/test datasets
docs              Architecture notes, ADRs, benchmarks, case study
scripts           Build / benchmark / packaged-verification helpers
```

Runtime pieces: Electron main process spawns the Python engine; a typed preload bridge
(`window.leanml`) exposes RPC; training and prediction run in worker subprocesses; results become
SHA-verified bundles and SQLite history entries.

## Milestones

- [x] M0–M7: engine + contract + desktop parity (shipped as TinyTrain).
- [x] Rename to LeanML (code + docs + lockfiles).
- [ ] P0: Full verification of the rename (all commands in `README.md`).
- [ ] P1: Guided Simple mode — task inference helper + minimal flow.
- [ ] P2: Auto-config training (default model, CV, column hygiene).
- [ ] P3: Simple-mode result screen + Predict CTA; advanced toggle.
- [ ] P4: Tests for inference/auto-config; edge-state pass.
- [x] P5: From-scratch histogram GBM: binning + tree + boosting loop.
- [x] P6: GBM correctness tests + benchmark harness vs baselines
      (`scripts/benchmark_hist_gbm.py`, `docs/from-scratch-gbm.md`).
- [ ] P7: GBM ablations; integration and writeup done (registry provider + UI + docs), ablations
      pending.
- [ ] P8 (optional): LightGBM/XGBoost/Torch providers.

## Definition of done (per milestone)

- Code compiles/type-checks and passes lint.
- Engine tests (unit, golden, contract) pass; contracts regenerate cleanly.
- Behavior is documented; benchmarks are reproducible with one command.
- The packaged app still trains and predicts offline with no external request.

## Verification commands

```powershell
pnpm check:contracts
uv run --project apps/engine pytest -q
uv run --project apps/engine ruff check apps/engine/src apps/engine/tests
uv run --project apps/engine mypy --config-file apps/engine/pyproject.toml apps/engine/src
pnpm --filter @leanml/desktop run typecheck
pnpm --filter @leanml/desktop run lint
pnpm --filter @leanml/desktop run test
pnpm --filter @leanml/desktop run build
```
