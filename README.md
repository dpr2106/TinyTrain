# TinyTrain

TinyTrain is a desktop app that makes classical machine-learning training accessible on
ordinary, low-spec computers. V1 targets offline, CPU-only tabular (CSV) classification and
regression; the architecture leaves room for small CPU deep-learning models in V2.

## Status

**M3 — CSV import, dataset profiling & backend hardening: complete (2026-12-06).** Bring any CSV:
TinyTrain profiles it, suggests a target, shows per-column type/missing/unique stats, previews rows,
and trains on the chosen target with optional feature-column exclusion.

Measured outcomes:

- 42 engine tests pass (unit, schema, golden/determinism, export, JSON-Schema + live-pipe
  contract); Ruff and `tsc` are clean.
- `dataset.inspect` returns row/column counts, per-column dtype/missing/unique/inferred task, a
  suggested target, missing-cell totals, and the Zstd Parquet cache path; `dataset.preview` returns
  JSON-safe rows (NaN and NumPy scalars normalized).
- Typed error kinds (`dataset.not_found`, `dataset.parse_error`, `request.invalid`,
  `model.incompatible`, `training.insufficient_data`, `training.cancelled`) flow from the worker to
  the client through an atomic result envelope; duplicate/blank CSV headers and parse failures are
  rejected before training.
- Training validates split size, target presence/type, class count, minimum rows, and remaining
  features; stratified splits fall back safely; `dropColumns` (CLI `--drop`) excludes features.
- The desktop shows a live row preview with type dots and target highlighting, a feature-set panel
  with per-column exclusion switches, a target selector with detected-task hints, model/task
  selection, cancellation, and optional bundle export with report actions. Engine status is cached
  so the UI never misses the startup handshake.
- The interface is fully animated with Framer Motion and Lucide icons: an aurora-lit hero with a
  pulsing brand mark, staggered card entrances, a skeleton-to-table preview transition, spring
  feature switches, count-up metrics, growing importance bars, and a spring-in result card. All
  motion honors `prefers-reduced-motion`. Fonts (Space Grotesk, JetBrains Mono) are bundled via
  Fontsource and load offline — no CDN calls at runtime.
- Training runs in a separate worker process; `training.cancel` hard-kills the job (Windows
  process-tree kill) and the UI reports cancellation as a notice.
- Engine bundles with PyInstaller (`onedir`, ~241 MB); the packaged engine completes handshake,
  inspection, preview, training, export, and cancellation.
- Windows NSIS installer builds at ~188 MB; unsigned (dev).

Known gaps carried forward: no column renaming/type overrides, cross-validation, or hyperparameter
UI yet; contracts are hand-written (no codegen); UI still lives in `apps/desktop` (not
`packages/ui`); and the installer is unsigned with no clean-VM air-gap run.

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
uv run --project apps/engine python -m tinytrain_engine train `
  --csv fixtures/datasets/iris.csv --target species --model logistic_regression

# Profile or preview a dataset
uv run --project apps/engine python -m tinytrain_engine inspect --csv fixtures/datasets/iris.csv
uv run --project apps/engine python -m tinytrain_engine preview --csv fixtures/datasets/iris.csv --limit 5

# Train and export a portable bundle + HTML report (optionally drop feature columns)
uv run --project apps/engine python -m tinytrain_engine train `
  --csv fixtures/datasets/iris.csv --target species --model logistic_regression `
  --drop "sepal width (cm)" --output artifacts/models/iris

# Tests / lint / types
uv run --project apps/engine pytest
uv run --project apps/engine ruff check apps/engine/src apps/engine/tests
pnpm --filter @tinytrain/desktop run typecheck

# Desktop shell (development)
pnpm --filter @tinytrain/desktop run dev

# Bundle the engine, then build the Windows installer
Push-Location apps/engine
uv run pyinstaller build/engine.spec --noconfirm --distpath dist --workpath build/.pyi
Pop-Location
pnpm --filter @tinytrain/desktop run package
```

Everything must work with the network disabled at runtime. No telemetry, no auto-update.
