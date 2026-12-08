# TinyTrain — Architecture (V1 / M7)

## Layers

```
UI (Electron renderer, React/TS)
  └─ preload bridge (typed window.tinytrain API)
Host (Electron main, Node)         # window, dialogs, engine supervision
  └─ stdio NDJSON JSON-RPC
Engine service (long-lived Python) # job lifecycle, registries, validation
  └─ workers (ephemeral subprocesses: ingest / train / predict)
Training core (pure Python lib)    # profiling, preprocessing, splits, metrics, export
  └─ ModelProvider implementations # sklearn (V1); LightGBM/XGBoost (V1.1); Torch CPU (V2)
Storage                            # SQLite metadata, Parquet cache, bundles, JSONL logs
```

Dependency direction is strictly downward. The UI never imports ML code; the training core never
touches IPC, UI, or the database.

## Data flow

1. **Import:** CSV → detect encoding/delimiter → typed Parquet cache + dataset profile. Files above
   32 MB stream through bounded chunks (dtype promotion) instead of loading fully into memory.
2. **Configure:** user selects target, task, features, model, split/seed, optional column
   rename/type/ignore overrides, class weights, calibration, CV, and tuning.
3. **Train:** training worker loads Parquet, applies overrides, fits preprocessing *inside* each CV
   fold, optionally runs k-fold cross-validation and randomized hyperparameter search on the
   training split only, optionally calibrates probabilities with cross-validation, trains, evaluates
   on a held-out split, and writes a versioned `.tinytrain` bundle. Overrides and calibration
   settings are persisted in the bundle.
4. **Events:** worker emits JSONL progress events → engine → UI, including `tuning` and per-fold
   `cross_validation` phases.
5. **Predict:** `prediction.start` loads a bundle, re-applies stored column overrides, selects the
   stored feature set, and returns preview probabilities plus an optional CSV.
6. **Export:** bundle + self-contained HTML report; prediction script and pinned requirements.
7. **History:** each run is recorded best-effort to SQLite (`tinytrain.db`) and `logs/runs.jsonl`
   under the data dir; `history.list/delete/export` and the `history` CLI manage recent runs.

The desktop renderer is organized as three views over the same typed bridge: **Train** (import,
profile, feature set, advanced options, result diagnostics), **Predict** (bundle + CSV scoring with
drift warnings), and **History** (filter/paginate/delete/export). All three drive the identical
JSON-RPC methods the CLI uses; the UI never talks to SQLite or scikit-learn directly.

## Contracts

`packages/contracts/schemas/v1/*.schema.json` is the single source of truth. `scripts/generate-contracts.mjs`
generates `packages/contracts/generated/v1.ts` for the desktop; `pnpm check:contracts` fails CI on
drift. The engine validates payloads directly against the same schema shapes. Protocol version is
independent of app semver.

## V2 plug-in

A V2 deep-learning backend implements the same `ModelProvider` contract (build/fit/predict/export
plus capabilities). The engine's generic `report(step, metrics)` and `iter_batches()` data view
let an epoch-based trainer plug in without UI or job-system rewrites.
