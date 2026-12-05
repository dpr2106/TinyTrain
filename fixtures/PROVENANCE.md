# Fixture provenance

All fixture datasets are either generated deterministically or derived from permissively
licensed, bundled scikit-learn datasets. No PII is present.

| File | Source | License | How produced |
|---|---|---|---|
| `datasets/iris.csv` | scikit-learn `load_iris` (UCI Iris) | Public domain / CC0-style (UCI) | `scripts/gen_fixtures.py` |
| `datasets/synth_clf.csv` | Synthetic (`make_classification`) | N/A (generated) | `scripts/gen_fixtures.py` |
| `datasets/synth_reg.csv` | Synthetic (`make_regression`) | N/A (generated) | `scripts/gen_fixtures.py` |

Regenerate with:

```powershell
uv run --project apps/engine python scripts/gen_fixtures.py
```
