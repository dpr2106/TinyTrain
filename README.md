# TinyTrain

TinyTrain is a desktop app that makes classical machine-learning training accessible on
ordinary, low-spec computers. V1 targets offline, CPU-only tabular (CSV) classification and
regression; the architecture leaves room for small CPU deep-learning models in V2.

## Status

**M3 — CSV import & dataset profiling: complete (2026-12-05).** Bring any CSV: TinyTrain profiles
it, suggests a target, shows per-column type/missing/unique stats, and trains on the chosen target
— no longer limited to the bundled Iris sample.

Measured outcomes:

- 28 engine tests pass (unit, schema, golden/determinism, export, JSON-Schema + live-pipe
  contract); Ruff and `tsc` are clean.
- `dataset.inspect` returns row/column counts, per-column dtype/missing/unique/inferred task, a
  suggested target, missing-cell totals, and the Zstd Parquet cache path.
- The desktop has a CSV picker plus sample loader, a column table, a target selector with detected
  task hints, model/task selection, cancellation, and optional bundle export with report actions.
- Training runs in a separate worker process; `training.cancel` hard-kills the job (Windows
  process-tree kill) and the UI reports cancellation as a notice.
- Engine bundles with PyInstaller (`onedir`, ~241 MB); the packaged engine completes handshake,
  inspection, training, export, and cancellation.
- Windows NSIS installer builds at ~188 MB; unsigned (dev).

Known gaps carried forward: no row preview/sampling or column-exclusion UI yet; contracts are
hand-written (no codegen); UI still lives in `apps/desktop` (not `packages/ui`); and the installer
is unsigned with no clean-VM air-gap run.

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

# Train and export a portable bundle + HTML report
uv run --project apps/engine python -m tinytrain_engine train `
  --csv fixtures/datasets/iris.csv --target species --model logistic_regression `
  --output artifacts/models/iris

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
