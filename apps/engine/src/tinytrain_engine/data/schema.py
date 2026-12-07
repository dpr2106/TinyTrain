"""Dataset schema inference and profiling."""

from __future__ import annotations

import math
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

MAX_CLASSES = 20

_TARGET_NAMES = ("target", "label", "class", "y", "outcome", "result", "species")


def infer_task(target: pd.Series, max_classes: int = MAX_CLASSES) -> str:
    cleaned = target.dropna()
    if cleaned.empty:
        raise ValueError("target column has no non-missing values")
    if cleaned.dtype == bool or not pd.api.types.is_numeric_dtype(cleaned):
        return "classification"
    if cleaned.nunique() <= max_classes:
        return "classification"
    return "regression"


def _task_for(series: pd.Series) -> str | None:
    try:
        return infer_task(series)
    except ValueError:
        return None


def _is_numeric(series: pd.Series) -> bool:
    return bool(
        pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    )


def suggest_target(frame: pd.DataFrame) -> str | None:
    if frame.shape[1] == 0:
        return None

    lookup = {str(column).strip().lower(): str(column) for column in frame.columns}
    for name in _TARGET_NAMES:
        if name in lookup:
            return lookup[name]

    categorical: list[str] = []
    numeric: list[str] = []
    for column in frame.columns:
        series = frame[column]
        unique = int(series.nunique(dropna=True))
        if unique < 2 or unique > MAX_CLASSES:
            continue
        name = str(column)
        if _is_numeric(series):
            numeric.append(name)
        else:
            categorical.append(name)

    if categorical:
        return categorical[-1]
    if numeric:
        return numeric[-1]
    return str(frame.columns[-1])


def _suggest_from_columns(columns: list[dict[str, Any]]) -> str | None:
    if not columns:
        return None
    lookup = {entry["name"].strip().lower(): entry["name"] for entry in columns}
    for name in _TARGET_NAMES:
        if name in lookup:
            return str(lookup[name])

    categorical: list[str] = []
    numeric: list[str] = []
    for entry in columns:
        unique = int(entry["unique"])
        if unique < 2 or unique > MAX_CLASSES:
            continue
        name = str(entry["name"])
        if entry["numeric"]:
            numeric.append(name)
        else:
            categorical.append(name)

    if categorical:
        return categorical[-1]
    if numeric:
        return numeric[-1]
    return str(columns[-1]["name"])


def profile_frame(frame: pd.DataFrame, target: str | None = None) -> dict[str, Any]:
    columns: list[dict[str, Any]] = []
    for name in frame.columns:
        series = frame[name]
        columns.append(
            {
                "name": str(name),
                "dtype": str(series.dtype),
                "numeric": _is_numeric(series),
                "missing": int(series.isna().sum()),
                "unique": int(series.nunique(dropna=True)),
                "inferredTask": _task_for(series),
            }
        )

    suggested = suggest_target(frame)
    inferred: dict[str, str] = {}
    for candidate in (target, suggested):
        if candidate and candidate in frame.columns and candidate not in inferred:
            task = _task_for(frame[candidate])
            if task is not None:
                inferred[candidate] = task

    return {
        "rows": int(len(frame)),
        "columnCount": len(columns),
        "columns": columns,
        "suggestedTarget": suggested,
        "inferredTaskByTarget": inferred,
        "missingCells": int(frame.isna().sum().sum()),
        "numericColumns": sum(1 for entry in columns if entry["numeric"]),
        "categoricalColumns": sum(1 for entry in columns if not entry["numeric"]),
    }


def profile_parquet(parquet_path: str | Path, target: str | None = None) -> dict[str, Any]:
    """Profile a cached Parquet file one column at a time to bound memory."""
    path = Path(parquet_path)
    metadata = pq.ParquetFile(path)
    names = [str(name) for name in metadata.schema_arrow.names]

    columns: list[dict[str, Any]] = []
    for name in names:
        series = pd.read_parquet(path, columns=[name])[name]
        columns.append(
            {
                "name": name,
                "dtype": str(series.dtype),
                "numeric": _is_numeric(series),
                "missing": int(series.isna().sum()),
                "unique": int(series.nunique(dropna=True)),
                "inferredTask": _task_for(series),
            }
        )

    suggested = _suggest_from_columns(columns)
    lookup = {str(entry["name"]): entry for entry in columns}
    inferred: dict[str, str] = {}
    for candidate in (target, suggested):
        if candidate and candidate in lookup and candidate not in inferred:
            task = lookup[candidate]["inferredTask"]
            if task is not None:
                inferred[candidate] = str(task)

    return {
        "rows": int(metadata.metadata.num_rows),
        "columnCount": len(columns),
        "columns": columns,
        "suggestedTarget": suggested,
        "inferredTaskByTarget": inferred,
        "missingCells": sum(int(entry["missing"]) for entry in columns),
        "numericColumns": sum(1 for entry in columns if entry["numeric"]),
        "categoricalColumns": sum(1 for entry in columns if not entry["numeric"]),
    }


def preview_parquet(parquet_path: str | Path, limit: int = 10) -> dict[str, Any]:
    """Preview the first rows of a cached Parquet file without loading it all."""
    path = Path(parquet_path)
    capped = max(1, min(int(limit), 100))
    metadata = pq.ParquetFile(path)
    try:
        batch = next(metadata.iter_batches(batch_size=capped))
        frame = batch.to_pandas()
    except StopIteration:
        return {
            "columns": [str(name) for name in metadata.schema_arrow.names],
            "rows": [],
            "truncated": False,
        }
    preview = preview_frame(frame, capped)
    preview["truncated"] = int(metadata.metadata.num_rows) > int(len(frame))
    return preview


def _json_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (int, float)):
        return value if not isinstance(value, float) or math.isfinite(value) else None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def preview_frame(frame: pd.DataFrame, limit: int = 10) -> dict[str, Any]:
    capped = max(1, min(int(limit), 100))
    head = frame.head(capped)
    rows = [
        {str(column): _json_value(row[column]) for column in frame.columns}
        for _, row in head.iterrows()
    ]
    return {
        "columns": [str(column) for column in frame.columns],
        "rows": rows,
        "truncated": int(len(frame)) > int(len(head)),
    }
