# TinyTrain — Architecture (M0 baseline)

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

1. **Import:** CSV → detect encoding/delimiter → typed Parquet cache + dataset profile.
2. **Configure:** user selects target, task, features, model, split/seed.
3. **Train:** training worker loads Parquet, fits preprocessing *inside* each CV fold, trains,
   evaluates on a held-out split, writes a versioned `.tinytrain` bundle.
4. **Events:** worker emits JSONL progress events → engine → UI.
5. **Export:** bundle + self-contained HTML report; prediction script and pinned requirements.

## Contracts

`packages/contracts/schemas/v1/*.schema.json` is the single source of truth. TypeScript types and
Pydantic models are generated from it (M1). Protocol version is independent of app semver.

## V2 plug-in

A V2 deep-learning backend implements the same `ModelProvider` contract (build/fit/predict/export
plus capabilities). The engine's generic `report(step, metrics)` and `iter_batches()` data view
let an epoch-based trainer plug in without UI or job-system rewrites.
