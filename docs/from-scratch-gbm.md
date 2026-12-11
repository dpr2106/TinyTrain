# From-scratch histogram gradient boosting

LeanML includes a NumPy-only implementation of histogram-based gradient boosting in
`apps/engine/src/leanml_engine/models/hist_gbm.py`. It is the same family of algorithm as
XGBoost, LightGBM, and scikit-learn's `HistGradientBoosting*`, written from scratch instead of
wrapping a library.

## Why

The rest of the engine delegates estimators to scikit-learn. This model exists to demonstrate the
actual algorithm — objective functions, gradients and Hessians, feature binning, histogram-based
split search, and regularized leaf values — and to make those decisions measurable against
established implementations.

## Design

- **Quantile binning.** Each continuous feature is mapped to at most `max_bins` buckets using
  quantile edges fitted on the training split. Fewer unique values than bins are used directly.
- **Histogram split finding.** For every candidate node and feature, gradient/Hessian sums are
  accumulated per bin with `np.bincount`, then prefix sums evaluate every threshold in `O(bins)`.
- **Second-order (Newton) leaves.** Leaf values are `-G / (H + λ)`; split gain is the standard
  `0.5 * (G_L²/(H_L+λ) + G_R²/(H_R+λ) - G²/(H+λ)) - γ`.
- **Regularization and constraints.** L2 leaf regularization (`l2_regularization`), minimum gain to
  split (`min_gain_to_split`), `min_samples_leaf`, `max_depth`, per-split feature subsampling
  (`max_features`), and a seeded RNG for determinism.
- **Objectives.** Binary log-loss, multiclass softmax (one tree per class per round), and
  squared-error regression.
- **Feature importance.** Accumulated split gain per feature, normalized to sum to 1.

Missing values are handled upstream by LeanML's preprocessing pipeline (median/most-frequent
imputation), which keeps the core implementation focused and matches how the app builds pipelines.

### Intentionally out of scope (for now)

- Native missing-value routing inside the tree.
- Native categorical splits (LeanML one-hot encodes upstream).
- Early stopping and leaf-wise (LightGBM-style) growth.
- Performance tuning (Numba/Cython); this is a readable reference implementation.

## Results

Small, offline, reproducible benchmark on built-in scikit-learn datasets (70/30 split, 100
iterations, depth 3, learning rate 0.1, `min_samples_leaf=10`, seed 0). `scratch` is this
implementation; `sklearn` is `HistGradientBoosting*`. XGBoost/LightGBM are included automatically
when installed.

| dataset | task | model | score | fit (s) | predict (s) |
| --- | --- | --- | ---: | ---: | ---: |
| iris | classification | scratch | 0.9333 | 1.089 | 0.0574 |
| iris | classification | sklearn | 0.9778 | 0.884 | 0.0266 |
| breast_cancer | classification | scratch | 0.9532 | 2.475 | 0.0041 |
| breast_cancer | classification | sklearn | 0.9649 | 0.161 | 0.0019 |
| wine | classification | scratch | 0.9815 | 0.823 | 0.0340 |
| wine | classification | sklearn | 1.0000 | 0.871 | 0.0384 |
| diabetes | regression | scratch | 0.2922 | 0.772 | 0.0053 |
| diabetes | regression | sklearn | 0.2928 | 0.378 | 0.0138 |

Interpretation:

- Accuracy/R² is within a few points of scikit-learn's optimized implementation on these datasets,
  which validates the algorithm and math.
- It is slower in wall-clock time, as expected for pure Python/NumPy versus a compiled Cython/C++
  backend. The gap is compute, not correctness.
- Reproduce with:

```powershell
uv run --project apps/engine python scripts/benchmark_hist_gbm.py `
  --out docs/from-scratch-gbm-results.md
```

## Testing

`apps/engine/tests/unit/test_hist_gbm.py` covers:

- binary and multiclass classification beating the majority-class baseline,
- probability validity (rows sum to 1),
- regression learning a signal (R² threshold),
- determinism for a fixed seed,
- normalized feature importances,
- `clone`/`get_params`/`set_params` round-trips,
- end-to-end use inside LeanML's preprocessing pipeline (numeric + categorical + missing),
- end-to-end training through `train_from_frame`.

## Next steps

- Add native missing-value routing and categorical splits.
- Add early stopping (internal validation split) and leaf-wise growth.
- Optimize the histogram loop (Numba or Cython) and re-benchmark.
- Extend the benchmark to OpenML tasks and publish ablations over bins/depth/learning rate.
