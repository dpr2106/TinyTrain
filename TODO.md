# TinyTrain — Remaining Work (TODO)

_Last updated: 2026-12-10. Everything below is post-M7. Verify before starting that the tree is clean
and `git pull` is current. Items marked `[x]` were verified in the current working tree._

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

## Resume here (next session)

Status: renderer polish is complete; distribution/class-balance/residual charts are wired end-to-end
(engine profile + metrics → contract → UI). Topbar responsive collapse and main error `aria-live`
landed; contrast audit done. All verification commands above pass and commits are pushed to
`origin/main`.

Next, in priority order:

1. **Quick renderer wins:** inline per-column `rename`/`type` in the feature pane (today only in the
   advanced panel); consolidate per-panel `.error` blocks into one error surface; edge-state sanity
   pass (mismatched predict schema, empty history, tiny datasets).
2. **Tuning panel:** engine tuning result should expose `searchSpace` and `defaultParams` so the UI can
   show best params **vs** defaults (iterations/folds/scoring already shown).
3. **Backend-dependent / heavy:** predicted-vs-actual scatter (optional); clean-directory
   fresh-install offline check; code signing (blocked on a cert); V1.1/V2 model providers
   (CatBoost/LightGBM/XGBoost) behind `ModelProvider`; renderer migration to `packages/ui`;
   refresh docs screenshots.

## Priority 1 — CI / release hardening

- [x] `.github/workflows/ci.yml` desktop job now runs `typecheck` **and** `build` on every PR.
- [x] Added `.github/workflows/release.yml`: on `v*` tags (or manual) it bundles the engine with
      PyInstaller, builds the Windows installer (signing via `CSC_LINK`/`CSC_KEY_PASSWORD`
      secrets), and uploads to a GitHub Release.
- [x] Add TypeScript linting. ESLint + `@typescript-eslint` + `eslint-plugin-react-hooks` with a
      `lint` script, wired into CI (`apps/desktop/eslint.config.mjs`).
- [x] Lightweight desktop test harness (Vitest + @testing-library/react) for pure helpers
      (`lib/format`, `lib/history`, `lib/storage`, `lib/summary`), wired into CI.

## Priority 2 — Extend packaged verification

- [x] `scripts/verify_packaged.mjs` now also opens **History** (asserts rows rendered) and
      **Predict** (asserts the view renders), still failing on any external `http(s)`/`ws(s)` request.
- [x] Fully drive a predict *scoring* run end-to-end via `TINYTRAIN_TEST` hooks
      (`TINYTRAIN_TEST_BUNDLE`, `TINYTRAIN_TEST_CSV`, `TINYTRAIN_TEST_EXPORT_DIR`, `TINYTRAIN_TEST_SAVE_PATH`)
      in `apps/desktop/src/main/index.ts`; `scripts/verify_packaged.mjs` now enables export, runs predict,
      and asserts preview rows.
- [ ] Re-run the clean-directory / fresh-install offline checks after adding those flows.

## Priority 2.5 — UI/UX visibility backlog (no backend needed)

The engine already returns everything below; these are renderer-only improvements. Files:
`apps/desktop/src/renderer/src/App.tsx`, `PredictPanel.tsx`, `HistoryPanel.tsx`,
`styles.css`.

### Cross-view & shell
- [x] Persist view + settings across reloads via `localStorage` (dataset path, advanced options,
      history filters, last bundle) so users don't re-enter state each launch.
- [x] Global engine status handling: when state is `starting`/`error`/`stopped`, show a blocking
      banner with a **Retry** action and disable Train/Predict.
- [ ] One consistent error surface (inline panel + toast) and an `aria-live="polite"` region for
      progress/errors; avoid duplicated `.error` blocks per panel. (Main error now has
      `role="alert"`/`aria-live`; still need to consolidate the per-panel `.error` blocks.)
- [x] Keyboard navigation for the top view tabs (arrow keys, roving `tabindex`, Home/End) and
      focus management when switching views (moves focus to the new card heading).
- [x] Topbar gets crowded at ~800px (brand + 3 tabs + engine pill). Add a responsive collapse
      (icon-only tabs already at 620px; verify 700–900px) and hide `pill-meta` earlier.
      (`pill-meta`/`brand-sub` hide at ≤900px; brand text and gaps collapse at ≤780px.)
- [x] Loading skeletons for Predict/History first paint and disabled states while engine is not ready.
- [x] Deep-link CTAs: **Result → Predict** (prefill bundle path), **History → Configure**
      ("train like this"), **History → open artifacts**.
- [x] Copy-to-clipboard on paths, job ids, and tuning params (small copy icon + toast).
- [x] Confirm before destructive actions: delete a history run requires a confirm step.
- [x] `Ctrl/Cmd+Enter` to run Train (and Predict); documented in a help popover.

### Dataset view (visibility of data)
- [x] Feature distribution mini-charts in the Dataset card: numeric histograms/sparklines and
      categorical top-N counts (profile now emits `min`/`max`/`mean`/`histogram` and `topValues`).
- [x] Target/class balance indicator under stats (counts per class) for classification targets
      (`classBalance`/`classBalanceColumn` in the profile contract).
- [x] Make dataset warnings actionable: clicking a warning scrolls to / highlights that column in the
      preview and feature pane.
- [x] Column search/filter box in the feature pane for wide CSVs; show "N of M shown".
- [ ] Inline per-column `rename`/`type` controls in the feature pane (today only in the advanced
      panel, easy to miss). Keep advanced panel as the power view.
- [x] Per-column hover tooltip with min/max/mean/unique/missing (from profile stats) and target
      highlight.

### Configure view
- [x] "Reset advanced to defaults" button; show a changed-from-default marker on the advanced
      summary.
- [x] Tooltip/help text for each advanced option (CV, tuning, calibration, class weight, budget)
      explaining trade-offs and cost.
- [x] Inline validation instead of silent clamps (e.g. test split 5–50%, folds 2–10, iterations ≥1)
      with a visible message.
- [x] Model cards: capability chips (supports calibration / class weights / tuning / CV), a
      "recommended for this task/size" hint, and disable models the engine can't run.
- [x] Respect engine `capabilities` from the handshake: hide/disable advanced options the engine
      doesn't advertise.
- [x] Live estimate of train/test row counts as the split changes, and resolved export filename.

### Result view
- [x] **Confusion matrix heatmap** (data already in `metrics.confusionMatrix`) with row/column labels
      and a legend.
- [x] ROC/calibration charts: axis labels, 0.0/0.5/1.0 ticks, and a numeric text summary for
      screen readers.
- [x] Per-fold CV scores list/sparkline (currently only mean±std) so variance is visible.
- [ ] Tuning panel: show search space, best params **vs** defaults, and iterations/folds used.
      (iterations/folds/scoring now shown; search space + defaults comparison still missing.)
- [x] Feature importance: add a sort toggle, show sign for linear models, and tooltips defining
      permutation vs impurity importance.
- [x] Regression: residual histogram or predicted-vs-actual scatter (not just quantile chips).
      (Residual histogram rendered from `metrics.residualHistogram`; predicted-vs-actual scatter
      remains optional.)
- [x] Show run metadata (dataset path, target, class labels, timing, params) in a collapsible
      summary; add "Export metrics JSON" and "Copy summary".
- [x] "Predict with this bundle" CTA from the result card when a bundle was exported.

### Predict view
- [x] After choosing a bundle, show its metadata (task, target, feature list, labels, classes) so
      users know what they loaded before scoring.
- [x] Drag-and-drop CSV support in addition to the picker.
- [x] Prediction column-override editor (engine `columns` is already supported by the request).
- [x] Visualize probabilities: per-class bars and highlight the predicted class / confidence.
- [x] Preflight: warn about missing required feature columns or unexpected extras before running.
- [x] Paginate larger previews ("showing N of M") with a controlled `previewLimit`.
- [x] After writing a CSV, add "Open output folder" / "Open file" actions and a toast with the path.

### History view
- [x] Auto-apply filters with a short debounce; show an active-filter chip row with one-click
      clearing.
- [x] Sortable columns (date, model, metric, timing) and relative timestamps ("2m ago").
- [x] Row detail drawer: metrics, CV, tuning, artifacts, and a copyable bundle path.
- [x] Per-row quick actions: open artifact folder, "train like this", delete (with confirm).
- [x] Show CV score (and Brier for classification) in the table, not just the primary metric.
- [x] Compare two selected runs side-by-side (metric deltas) — high-value for iteration.
- [x] Empty state CTA: "Train your first model" that jumps to the Train view.

### Progress & feedback
- [x] ETA + elapsed time and a phase timeline.
- [x] Persistent job indicator: a mini progress chip in the topbar visible from any view, with
      Cancel available without switching back to Train.
- [x] Completed toasts link to the relevant Result entry.

### Accessibility & tables
- [x] `aria-live` announcements for progress milestones and errors; `role="alert"` on errors.
- [x] Table `<caption>` + `scope="col"` on all data tables (preview, per-class, confusion, history,
      predict).
- [x] Contrast/legibility audit of muted text (`--muted`) and warning colors on dark backgrounds.
      (`--muted: #93a4c1` on `--bg: #060a14` is ~7.7:1; warning/danger colors already use brighter
      variants. Revisit only if new surfaces introduce lighter backgrounds.)
- [x] Verify reduced-motion still disables the new chart/bar animations and `@number-flow`.

### Quick wins (low risk, do first)
- [x] Persist view + advanced options
- [x] Confirm-delete runs
- [x] Bundle metadata summary on Predict
- [x] "Predict with bundle" CTA
- [x] Reset advanced to defaults
- [x] Copy paths / job ids / tuning params
- [x] Axis labels + screen-reader summaries on charts
- [x] Debounced history auto-apply
- [x] Confusion-matrix heatmap
- [x] Run details + Copy summary + Export metrics JSON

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
