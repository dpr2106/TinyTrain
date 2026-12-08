# Case study: training a classifier offline on a low-spec laptop

TinyTrain is built for a specific, common situation: you have a CSV, a CPU-only
laptop (about 16 GB of RAM), and no reliable network or no willingness to upload
your data. This walkthrough trains a model end to end — import, profile, shape
the feature set, train, evaluate, and export — without a single network request.

## Scenario

- **Dataset:** the bundled Iris sample (150 rows, 4 numeric features, 3 classes).
- **Goal:** predict the `species` column.
- **Constraints:** offline, CPU-only, ~16 GB RAM baseline.

## Walkthrough

### 1. Import and profile

Choosing a CSV (or the bundled sample) profiles the file immediately: row and
column counts, per-column type (numeric/categorical dots), missing-cell totals,
and a suggested target. A 12-row preview appears with the target column
highlighted.

The feature-set panel lets you toggle any column off before training. Here
`sepal length (cm)` is excluded, so the model trains on the remaining three
features.

![Desktop workbench showing the live preview, type dots, target highlight, and feature toggles](images/desktop-workbench.png)

### 2. Configure and train

The target defaults to the suggested column and the task auto-detects
(`classification` here). Pick a model — Logistic Regression in this run — and
train. Progress streams from the isolated worker process; training can be
cancelled at any time.

### 3. Evaluate

The result card reports holdout metrics and the most important features:

![Result card showing accuracy 0.933 and ranked feature importance](images/desktop-result.png)

| Metric | Value |
|---|---:|
| Accuracy | 0.933 |
| Balanced accuracy | 0.933 |
| Macro F1 | 0.933 |
| Train / test rows | 120 / 30 |
| Excluded features | 1 (`sepal length (cm)`) |

Top features by importance: `petal width (cm)`, `petal length (cm)`,
`sepal width (cm)`.

### 4. Export

Enabling export writes a self-contained `.tinytrain` bundle plus a standalone
HTML report and a `predict.py` script, so the trained model can be reused without
the app.

## Performance

The same engine was benchmarked on synthetic tabular data (6 numeric + 2
categorical features) with threads capped at 2 to approximate a low-end CPU. See
[`benchmarks.md`](benchmarks.md) for the full table. Headline numbers:

| Rows | Model | Fit time | Peak RAM |
|---:|---|---:|---:|
| 10,000 | Histogram Gradient Boosting | ~1.0 s | ~165 MB |
| 50,000 | Histogram Gradient Boosting | ~1.4 s | ~182 MB |
| 50,000 | Logistic Regression | ~1.0 s | ~181 MB |
| 50,000 | Random Forest | ~27 s | ~338 MB |

Histogram gradient boosting and linear models stay comfortably within a
low-spec budget. Random forests are heavier (a 50k-row regression forest took
~96 s and ~874 MB) but still well within 16 GB.

## Offline guarantee

`scripts/verify_packaged.mjs` launches a packaged build with the Chrome DevTools
Protocol enabled, records every renderer network request, and drives the full
flow. It fails if any `http(s)`/`ws(s)` request is observed. The clean-directory
and fresh-install runs both completed training with **zero external network
requests** (only local `file://` asset loads). Fonts (Space Grotesk, JetBrains
Mono) are bundled at build time, and the Python engine ships as a PyInstaller
bundle — nothing is fetched at runtime.

## Reproduce

```powershell
# Install and run the packaged app
pnpm --filter @tinytrain/desktop run package
# ...or drive it headlessly against a build:
node scripts/verify_packaged.mjs artifacts\installers\win-unpacked\TinyTrain.exe
```

## Limitations

- V1 covers classical models (linear, random forest, histogram gradient
  boosting) for classification and regression; deep learning is a V2 item.
- The implementation covers cross-validation, hyperparameter search, class
  weights, calibration, column overrides, in-app prediction, and run history,
  but the public installer is unsigned; a real code-signing certificate is
  required to avoid SmartScreen warnings on other machines.
