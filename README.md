# LeanML

LeanML is a desktop app that makes classical machine-learning training accessible on
ordinary, low-spec computers. V1 targets offline, CPU-only tabular (CSV) classification and
regression; the architecture leaves room for small CPU deep-learning models in V2.

> Planning the next phase (guided Simple mode, from-scratch gradient boosting)? See
> [`PLAN.md`](PLAN.md).

## Status

**M7 — desktop parity: complete (2026-12-08).** The desktop UI now exposes the full V1 engine
surface: advanced training controls, an in-app prediction screen, and run-history management, on
top of the production-hardened M6 backend.

Measured outcomes:

- 106 engine tests pass (unit, schema, golden/determinism, export, storage, JSON-Schema + live-pipe
  contract); Ruff, strict mypy (source), `tsc`, and the renderer/main/preload build are clean.
- CSV import streams into Parquet in bounded chunks above 32 MB, promoting int→float and
  int→nullable dtypes without loading the whole file; inspect/preview read the Parquet cache.
- `columns` accepts per-column `rename`, `type` (`numeric`/`categorical`/`ignore`), and `drop`;
  overrides are validated, persisted in the bundle, and re-applied during prediction.
- Training supports `classWeight` (`balanced`) for logistic/RF/HGB classifiers and
  `calibration` (`sigmoid`/`isotonic`) with cross-validated calibration; metrics add `brierScore`.
- A from-scratch NumPy histogram gradient-boosting provider (binary/multiclass/regression) is
  selectable in the UI and benchmarked against scikit-learn in
  [`docs/from-scratch-gbm.md`](docs/from-scratch-gbm.md).
- Training results carry `crossValidation`, `tuning`, `permutationImportance` (held-out), and
  rich diagnostics (per-class metrics, ROC/calibration curves, residual quantiles); progress reports
  granular `tuning` and per-fold `cross_validation` phases.
- Bundles record SHA-256 digests (`manifest.json`), training feature baselines, and a self-contained
  inline-SVG HTML report; `load_bundle` verifies SHA-256 integrity before loading.
- In-app inference: `prediction.start` / `prediction.cancel` load a saved bundle, select stored
  features, coerce training feature dtypes, check for missingness/numeric/category drift, and
  return preview probabilities plus an optional CSV.
- Run history supports filters (task/model/job/time), pagination, totals, delete, and JSON/CSV
  export through RPC and CLI; storage failures never fail training.
- Contracts are generated from JSON Schema into `packages/contracts/generated/v1.ts`; CI fails on
  drift via `pnpm check:contracts`. `additionalProperties: false` remains enforced.
- The desktop shows a live preview, feature switches, model/task selection, cancellation, and
  export; main-process options forward split/CV/tuning/columns/class weights/calibration.
- Configure now exposes split size/seed, CV folds, randomized tuning, class weights, calibration,
  `maxSeconds`, and per-column rename/type/ignore overrides behind an advanced panel.
- An in-app prediction view loads a saved bundle (SHA-256 verified), scores a CSV, previews
  class probabilities, reports drift warnings, and can write a predictions CSV.
- A run-history view lists, filters, paginates, deletes, and exports runs as JSON or CSV.
- Results surface cross-validation, tuning score/params, permutation importance, Brier score,
  calibration/class-weight, and dataset health warnings.
- Training and prediction run in separate worker processes; cancellation hard-kills the job
  (Windows process-tree kill).
- Engine bundles with PyInstaller (`onedir`, ~241 MB); the packaged engine completes handshake,
  inspection, preview, training, export, and cancellation.
- Windows NSIS installer builds at ~188 MB; unsigned (dev).

Known gaps carried forward: V1.1/V2 providers (LightGBM/XGBoost/Torch CPU) remain
architecture-only; UI still lives in `apps/desktop` (not `packages/ui`); and the public installer is
unsigned — the signing pipeline is wired up but a real OV/EV certificate is needed to avoid
SmartScreen warnings. A full clean-VM run is approximated by the clean-directory and fresh-install
offline checks in `scripts/verify_packaged.mjs`.

See [`docs/case-study.md`](docs/case-study.md) for an end-to-end walkthrough and
[`docs/benchmarks.md`](docs/benchmarks.md) for low-spec performance numbers.

## Repository layout

```
apps/desktop      Electron + React/TypeScript desktop shell
apps/engine       Python training engine (sidecar, stdio JSON-RPC)
packages/contracts JSON Schema contracts shared by UI and engine
fixtures          Small, license-clean datasets used by demos and tests
docs              Architecture notes and ADRs
scripts           Dev/build/verify helpers
```

## Quick start (development)

Requires Node 20+, pnpm (via corepack), and uv.

```powershell
# Install dependencies
uv sync --project apps/engine
pnpm install

# Train from the CLI
uv run --project apps/engine python -m leanml_engine train `
  --csv fixtures/datasets/iris.csv --target species --model logistic_regression

# Add 5-fold cross-validation, randomized search, class weights, and calibration
uv run --project apps/engine python -m leanml_engine train `
  --csv fixtures/datasets/iris.csv --target species --model logistic_regression `
  --cv 5 --tune --tune-iterations 12 --class-weight balanced --calibrate sigmoid

# Override column types/names (repeatable): rename, force numeric, ignore
uv run --project apps/engine python -m leanml_engine train `
  --csv fixtures/datasets/iris.csv --target species --model random_forest `
  --rename "sepal length (cm)=sepal_length" --type sepal_length=numeric `
  --ignore "sepal width (cm)"

# Train and export a portable bundle + HTML report, then predict with it
uv run --project apps/engine python -m leanml_engine train `
  --csv fixtures/datasets/iris.csv --target species --model logistic_regression `
  --drop "sepal width (cm)" --output artifacts/models/iris
uv run --project apps/engine python -m leanml_engine predict `
  --bundle artifacts/models/iris --csv fixtures/datasets/iris.csv --output predictions.csv

# List, filter, export, and delete local history
uv run --project apps/engine python -m leanml_engine history --limit 10 --task classification
uv run --project apps/engine python -m leanml_engine history --export history.csv --format csv
uv run --project apps/engine python -m leanml_engine history --delete-job <job-id>

# Profile or preview a dataset
uv run --project apps/engine python -m leanml_engine inspect --csv fixtures/datasets/iris.csv
uv run --project apps/engine python -m leanml_engine preview --csv fixtures/datasets/iris.csv --limit 5

# Tests / lint / types
uv run --project apps/engine pytest
uv run --project apps/engine ruff check apps/engine/src apps/engine/tests
uv run --project apps/engine mypy --config-file apps/engine/pyproject.toml apps/engine/src
pnpm check:contracts
pnpm --filter @leanml/desktop run typecheck

# Desktop shell (development)
pnpm --filter @leanml/desktop run dev

# Bundle the engine, then build the Windows installer
Push-Location apps/engine
uv run pyinstaller build/engine.spec --noconfirm --distpath dist --workpath build/.pyi
Pop-Location
pnpm --filter @leanml/desktop run package
```

Everything must work with the network disabled at runtime. No telemetry, no auto-update.

## Verification

```powershell
# Drive a packaged build end to end and fail on any external network request
node scripts/verify_packaged.mjs artifacts\installers\win-unpacked\LeanML.exe

# Low-spec benchmark (OpenMP/BLAS capped to approximate a low-end CPU)
uv run --project apps/engine python scripts/benchmark.py --threads 2
```

`verify_packaged.mjs` launches the app with the DevTools protocol enabled, records every renderer
network request, then loads the sample, excludes a feature, and trains — failing if any
`http(s)`/`ws(s)` request is seen or if the metrics stay at zero.

## Code signing

electron-builder signs automatically when `CSC_LINK` (a PFX path or base64) and `CSC_KEY_PASSWORD`
are set. For real distribution, provide an OV/EV code-signing certificate (or configure Azure
Trusted Signing) before packaging.

To smoke-test the signing pipeline locally with a throwaway self-signed certificate:

```powershell
./scripts/sign-dev.ps1
```

This signs the app, uninstaller, and installer with `signtool.exe` and prints the signature status.
A self-signed certificate is **not trusted** by other machines (`UnknownError`), so it does not
remove SmartScreen warnings — it only proves the pipeline works.
