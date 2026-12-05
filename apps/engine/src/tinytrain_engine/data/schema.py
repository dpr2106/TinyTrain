"""Dataset schema inference and profiling."""

from __future__ import annotations

from typing import Any

import pandas as pd

MAX_CLASSES = 20


def infer_task(target: pd.Series, max_classes: int = MAX_CLASSES) -> str:
    cleaned = target.dropna()
    if cleaned.empty:
        raise ValueError("target column has no non-missing values")
    if cleaned.dtype == bool or not pd.api.types.is_numeric_dtype(cleaned):
        return "classification"
    if cleaned.nunique() <= max_classes:
        return "classification"
    return "regression"


def profile_frame(frame: pd.DataFrame, target: str | None = None) -> dict[str, Any]:
    columns: list[dict[str, Any]] = []
    for name in frame.columns:
        series = frame[name]
        is_numeric = bool(
            pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
        )
        entry: dict[str, Any] = {
            "name": str(name),
            "dtype": str(series.dtype),
            "numeric": is_numeric,
            "missing": int(series.isna().sum()),
            "unique": int(series.nunique(dropna=True)),
        }
        columns.append(entry)

    inferred: dict[str, str] = {}
    if target and target in frame.columns:
        inferred[target] = infer_task(frame[target])

    return {
        "rows": int(len(frame)),
        "columns": columns,
        "inferredTaskByTarget": inferred,
    }
