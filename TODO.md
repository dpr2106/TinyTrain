# LeanML — TODO

_Last updated: 2026-12-11. Working tree clean, `main` up to date with `origin/main` (`b978f46`).
Start each session with `git pull` and the verification commands below._

## Status snapshot

- Rename to LeanML is complete (product, packages, Python engine, installer, docs, CI).
- From-scratch histogram gradient boosting shipped: selectable model, tests, benchmark,
  `docs/from-scratch-gbm.md`.
- 106 engine tests pass; ruff, strict mypy, contracts, desktop typecheck/lint/test/build are green.
- Next major product feature: **Guided Simple mode**.

## Verification commands (run before every push)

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

## Tomorrow — start here (in order)

### 1. Guided Simple mode (primary, biggest win)

Goal: a non-technical user opens a CSV, sees the columns, clicks "what do you want to predict?",
and gets a trained model with sensible defaults — no model picking.

Key fact: the dataset profile already exposes everything needed. Each column has `inferredTask`
(`classification`/`regression`/`null`), plus `suggestedTarget` and `inferredTaskByTarget`
(`apps/engine/src/leanml_engine/data/schema.py`, `dataset-profile.schema.json`). No engine change
is required for inference.

Files: `apps/desktop/src/renderer/src/App.tsx`, `styles.css` (and a small component if it helps).

Steps:
- [ ] Add a persisted `mode: 'simple' | 'advanced'` (localStorage key `leanml.mode`); default simple.
- [ ] Simple flow: upload/drop CSV -> show clickable column chips from `profile.columns`.
- [ ] On target click: read `column.inferredTask`, show a confirm chip ("Looks like classification —
      change?"), allow override.
- [ ] Preconfigure training from the confirm: task from inference, model
      `hist_gradient_boosting_classifier`/`_regressor`, test split 0.2, CV on, tuning off, export off.
- [ ] Add a clear **Train** button (do not auto-train on click) then reuse the existing result view.
- [ ] Keep the advanced toggle; simple mode hides split/CV/tuning/columns/model cards.
- [ ] Persist the chosen target/task so reload resumes.
- [ ] Keyboard + screen-reader pass on the new flow.

Acceptance:
- From CSV to trained model in two clicks (pick target -> Train), with task auto-inferred.
- Wrong inference can be overridden in one click.
- Advanced mode still reachable and unchanged.
- All verification commands pass.

Note: use the scikit-learn `hist_gradient_boosting_*` as the guided default for reliability; the
from-scratch `scratch_hist_gradient_boosting_*` stays an advanced option.

### 2. GBM ablations (small, high portfolio value)

- [ ] Extend `scripts/benchmark_hist_gbm.py` with `--ablations`: sweep `max_bins`, `max_depth`,
      `learning_rate`, `max_features` on 2 datasets.
- [ ] Add an ablation table to `docs/from-scratch-gbm.md` (accuracy vs params, fit time).
- [ ] Keep it reproducible with one command.

Acceptance: ablation table committed and reproducible; no change to model correctness.

### 3. Quick renderer wins (small, no backend)

- [ ] Inline per-column `rename`/`type` controls in the feature pane (today only in advanced panel).
- [ ] Consolidate per-panel `.error` blocks into one error surface (keep main `aria-live`).
- [ ] Edge-state sanity pass: mismatched predict schema, empty history, tiny dataset (e.g. <10 rows),
      regression without residual quantiles, class weight hidden on regression.

Files: `App.tsx`, `PredictPanel.tsx`, `HistoryPanel.tsx`, `styles.css`.

### 4. Packaged verification (release confidence)

- [ ] Rebuild engine (`uv run pyinstaller build/engine.spec ...`) and installer
      (`pnpm --filter @leanml/desktop run package`).
- [ ] Run `node scripts/verify_packaged.mjs artifacts\installers\win-unpacked\LeanML.exe` and fix
      anything it surfaces.
- [ ] Note the clean-directory / fresh-install offline check in `README.md` if it is re-run.

## Backlog (later, in priority order)

### Optional model providers (V1.1 / V2)
- [ ] Implement LightGBM and XGBoost behind `ModelSpec`/registry (classification + regression).
- [ ] Optional extras in `apps/engine/pyproject.toml`; extend handshake `capabilities.models` and
      `MODEL_META` in `App.tsx`.
- [ ] Torch CPU MLP provider (V2).
- [ ] Unit + golden tests, benchmark entries, and PyInstaller spec check for native deps.

### Architecture / docs
- [ ] Move renderer into `packages/ui`; extract the three views into shared components.
- [ ] Refresh `docs/images/*` and record a short demo (upload -> train -> predict).
- [ ] Refresh `docs/architecture.md` and `docs/case-study.md` for the Simple mode + scratch GBM.

### Code signing (blocked: needs a certificate)
- [ ] Provide an OV/EV cert or Azure Trusted Signing; verify `signtool verify /pa` on app,
      uninstaller, installer; document the production signing flow.

## Done recently (do not redo)

- Product rename to LeanML across app, packages, engine, installer, docs, CI.
- Tuning panel exposes `searchSpace`/`defaultParams` with best-vs-default UI.
- From-scratch histogram gradient boosting (NumPy) + tests + benchmark + writeup.
- Distribution/class-balance/residual charts wired engine -> contract -> UI.
- Predict/History views, deep-links, copy-to-clipboard, confirm-delete, keyboard nav, responsive
  topbar, accessible error `aria-live`, loading skeletons.
- ESLint + Vitest harness, CI typecheck/build/lint/test, release workflow.

## Known-good references

- Contracts are the source of truth: `packages/contracts/schemas/v1/*.schema.json`; regenerate with
  `pnpm generate:contracts`; never hand-edit `packages/contracts/generated/v1.ts`.
- Dataset profile / task inference: `apps/engine/src/leanml_engine/data/schema.py`.
- Result diagnostics: `apps/engine/src/leanml_engine/evaluation/metrics.py`.
- From-scratch GBM: `apps/engine/src/leanml_engine/models/hist_gbm.py`, tests in
  `apps/engine/tests/unit/test_hist_gbm.py`, benchmark `scripts/benchmark_hist_gbm.py`.
- IPC bridge: `apps/desktop/src/main/index.ts`, `engine.ts`, `src/preload/index.ts`,
  `src/shared/types.ts`, `src/renderer/src/env.d.ts`.
