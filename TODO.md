# TinyTrain — Remaining Work (TODO)

_Last updated: 2026-12-08. Everything below is post-M7. Verify before starting that the tree is clean
and `git pull` is current._

## Verification commands

```powershell
pnpm --filter @tinytrain/desktop run typecheck
pnpm --filter @tinytrain/desktop run build
pnpm check:contracts
uv run --project apps/engine pytest -q
uv run --project apps/engine ruff check apps/engine/src apps/engine/tests
uv run --project apps/engine mypy --config-file apps/engine/pyproject.toml apps/engine/src
```

## Done recently (do not redo)

- Advanced training UI: split/seed, CV folds, tuning, class weight, calibration, `maxSeconds`,
  per-column rename/type/ignore overrides (`apps/desktop/src/renderer/src/App.tsx`).
- In-app **Predict** view: bundle + CSV, SHA-verified load, probability preview, drift warnings,
  optional CSV output (`PredictPanel.tsx`).
- **History** view: filters, pagination, delete, JSON/CSV export (`HistoryPanel.tsx`).
- Result diagnostics: CV mean±std, tuning score + best params, permutation importance (± std),
  Brier score, calibration/class-weight, dataset warnings, **ROC curve**, **calibration curve**,
  **per-class precision/recall/F1/support**, **residual quantiles**.
- Main/preload IPC: `dialog:chooseBundle`, `dialog:chooseSave`; typed `predict` and history methods.
- Docs updated: `README.md`, `docs/architecture.md`, `docs/case-study.md`.

## Priority 1 — CI / release hardening

- [x] `.github/workflows/ci.yml` desktop job now runs `typecheck` **and** `build` on every PR.
- [x] Added `.github/workflows/release.yml`: on `v*` tags (or manual) it bundles the engine with
      PyInstaller, builds the Windows installer (signing via `CSC_LINK`/`CSC_KEY_PASSWORD`
      secrets), and uploads to a GitHub Release.
- [ ] Add TypeScript linting (there is none today). Suggest ESLint + `@typescript-eslint` +
      `eslint-plugin-react-hooks` with a `lint` script, wired into CI. **Needs a dependency install.**
- [ ] Consider a lightweight desktop test harness (Vitest + @testing-library/react) for pure helpers
      (`friendlyError`, `primaryMetric`, formatting, view switching) since only `tsc` guards the UI.

## Priority 2 — Extend packaged verification

- [x] `scripts/verify_packaged.mjs` now also opens **History** (asserts rows rendered) and
      **Predict** (asserts the view renders), still failing on any external `http(s)`/`ws(s)` request.
- [ ] Fully drive a predict *scoring* run end-to-end. This needs either a data-test hook to inject
      the bundle/CSV paths or automation of the native file dialogs; the Predict view currently
      uses `chooseBundle`/`chooseCsv`. Add a hidden `window.__tinytrainTest` path or a drag-drop
      CSV + preset bundle env var to remove the dialog dependency.
- [ ] Re-run the clean-directory / fresh-install offline checks after adding those flows.

## Priority 3 — Code signing (blocked: needs a certificate)

- [ ] Wiring exists (`CSC_LINK`/`CSC_KEY_PASSWORD`, `scripts/sign-dev.ps1`). To remove SmartScreen
      warnings, provide a real OV/EV code-signing certificate or configure **Azure Trusted
      Signing**, then verify `signtool verify /pa` on app, uninstaller, and installer.
- [ ] Document the production signing flow in `README.md` once a cert is available.

## Priority 4 — V1.1 / V2 model providers (architecture-only today)

- [ ] Implement optional providers behind the existing `ModelProvider` contract in
      `apps/engine/src/tinytrain_engine/models/registry.py`:
      - V1.1: LightGBM and XGBoost (classification + regression).
      - V2: small CPU Torch MLP (classification + regression).
- [ ] Keep them optional (extras in `apps/engine/pyproject.toml`) so the default install stays
      lean; extend the handshake `capabilities.models` list and `MODEL_META` in `App.tsx`.
- [ ] Add unit + golden tests and benchmark entries (`scripts/benchmark.py`, `docs/benchmarks.md`).
- [ ] Confirm PyInstaller `apps/engine/build/engine.spec` bundles any new native deps.

## Priority 5 — Architecture / polish (lower urgency)

- [ ] Move the renderer into `packages/ui` (currently lives in `apps/desktop/src/renderer`) as the
      architecture notes intend. Extract the three views into shared components.
- [ ] Refresh `docs/images/desktop-workbench.png` and `desktop-result.png` to show the advanced
      panel, predict view, history view, and the new charts.
- [ ] Optional: confusion-matrix heatmap (data already in `metrics.confusionMatrix` but not rendered).
- [ ] Sanity-check empty/edge states: predict with a mismatched schema, history with 0 runs,
      regression results without residual quantiles, class weight on regression is hidden.

## Known-good references

- Contracts are the source of truth: `packages/contracts/schemas/v1/*.schema.json`; regenerate with
  `pnpm generate:contracts` and never hand-edit `packages/contracts/generated/v1.ts`.
- Engine result keys for diagnostics live in
  `apps/engine/src/tinytrain_engine/evaluation/metrics.py`
  (`rocCurve`, `calibrationCurve`, `perClass`, `confusionMatrix`, `residualQuantiles`, `brierScore`).
- Bundle loading / drift checks: `apps/engine/src/tinytrain_engine/inference/predict.py`.
- IPC bridge: `apps/desktop/src/main/index.ts`, `engine.ts`, `src/preload/index.ts`,
  `src/shared/types.ts`, `src/renderer/src/env.d.ts`.
