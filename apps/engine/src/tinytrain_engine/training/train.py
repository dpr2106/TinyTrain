"""End-to-end training on a single in-memory tabular dataset (M0 core)."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ..data.schema import infer_task
from ..errors import InsufficientData, InvalidRequest
from ..evaluation.metrics import classification_metrics, regression_metrics
from ..models.registry import resolve_model
from ..preprocess.builders import build_preprocessor, split_feature_types

ProgressCallback = Callable[[str, float, str], None]

DEFAULT_TEST_SIZE = 0.2
DEFAULT_SEED = 42


def _noop(phase: str, value: float, message: str) -> None:
    return None


def _feature_importance(pipe: Pipeline, feature_names: list[str]) -> list[dict[str, Any]] | None:
    model = pipe.named_steps.get("model")
    importances: Any = None
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        coef = model.coef_
        importances = abs(coef).mean(axis=0) if getattr(coef, "ndim", 1) > 1 else abs(coef)
    if importances is None:
        return None
    pairs = zip(feature_names, importances, strict=False)
    ranked = sorted(pairs, key=lambda item: float(item[1]), reverse=True)
    return [{"feature": name, "importance": float(value)} for name, value in ranked]


def train_from_frame(
    frame: pd.DataFrame,
    *,
    target: str,
    model_id: str = "auto",
    task: str = "auto",
    test_size: float = DEFAULT_TEST_SIZE,
    seed: int = DEFAULT_SEED,
    progress: ProgressCallback | None = None,
    export_dir: str | Path | None = None,
    drop_columns: list[str] | None = None,
) -> dict[str, Any]:
    report = progress or _noop
    started = perf_counter()

    if not 0 < test_size < 1:
        raise InvalidRequest("testSize must be between 0 and 1")
    if target not in frame.columns:
        raise InvalidRequest(f"target column not found: {target}")

    report("validating", 0.05, f"target={target}")
    total_rows = int(len(frame))
    data = frame.dropna(subset=[target]).reset_index(drop=True)
    dropped = total_rows - int(len(data))
    if data.empty:
        raise InsufficientData("no rows remain after dropping missing targets")
    if len(data) < 2:
        raise InsufficientData("dataset needs at least 2 rows with a target")

    requested = [str(column) for column in (drop_columns or [])]
    unknown = sorted(set(requested) - {str(column) for column in frame.columns})
    if unknown:
        raise InvalidRequest(f"unknown dropColumns: {unknown}")
    if target in requested:
        raise InvalidRequest("target cannot be in dropColumns")

    resolved_task = infer_task(data[target]) if task in {"", "auto"} else task
    if resolved_task not in {"classification", "regression"}:
        raise InvalidRequest(f"unsupported task: {resolved_task}")
    if resolved_task == "regression" and not pd.api.types.is_numeric_dtype(data[target]):
        raise InvalidRequest("regression target must be numeric")
    if resolved_task == "classification" and data[target].nunique() < 2:
        raise InsufficientData("classification target needs at least 2 classes")

    spec = resolve_model(resolved_task, model_id)

    features = data.drop(columns=[target, *requested])
    constants = [
        column for column in features.columns if features[column].nunique(dropna=True) <= 1
    ]
    if constants:
        features = features.drop(columns=constants)
    if features.shape[1] == 0:
        raise InsufficientData("no usable feature columns remain")

    y = data[target]
    if resolved_task == "classification":
        y = y.astype(str)

    stratify: pd.Series | None = None
    if resolved_task == "classification":
        counts = y.value_counts()
        classes = int(len(counts))
        n_test = math.ceil(len(y) * test_size)
        if counts.min() >= 2 and n_test >= classes and len(y) - n_test >= classes:
            stratify = y

    try:
        x_train, x_test, y_train, y_test = train_test_split(
            features,
            y,
            test_size=test_size,
            random_state=seed,
            stratify=stratify,
        )
    except ValueError as exc:
        if stratify is None:
            raise InsufficientData(f"could not split dataset: {exc}") from exc
        x_train, x_test, y_train, y_test = train_test_split(
            features,
            y,
            test_size=test_size,
            random_state=seed,
            stratify=None,
        )

    numeric, categorical = split_feature_types(x_train)
    pipeline = Pipeline(
        [
            ("preprocess", build_preprocessor(x_train, scale=spec.scale)),
            ("model", spec.factory(seed)),
        ]
    )

    report("preprocessing", 0.25, "fitting preprocessing pipeline")
    report("fitting", 0.45, f"training {spec.label}")
    pipeline.fit(x_train, y_train)

    report("evaluating", 0.8, "scoring holdout split")
    y_pred = pipeline.predict(x_test)

    metrics: dict[str, Any]
    if resolved_task == "classification":
        y_proba = None
        if hasattr(pipeline, "predict_proba"):
            y_proba = pipeline.predict_proba(x_test)
        class_labels = [str(label) for label in pipeline.classes_]
        metrics = classification_metrics(
            y_test.to_numpy(), y_pred, y_proba=y_proba, labels=class_labels
        )
    else:
        metrics = regression_metrics(y_test.to_numpy(), y_pred)

    feature_names: list[str] = []
    try:
        transformer = pipeline.named_steps["preprocess"]
        feature_names = [str(name) for name in transformer.get_feature_names_out()]
    except Exception:
        feature_names = [str(column) for column in x_train.columns]

    importance = _feature_importance(pipeline, feature_names)
    labels = [str(label) for label in y.unique()] if resolved_task == "classification" else []

    result: dict[str, Any] = {
        "task": resolved_task,
        "model": spec.id,
        "modelLabel": spec.label,
        "target": target,
        "rows": {
            "total": total_rows,
            "used": int(len(data)),
            "train": int(len(x_train)),
            "test": int(len(x_test)),
            "droppedMissingTarget": dropped,
        },
        "features": {
            "numeric": numeric,
            "categorical": categorical,
            "droppedConstant": constants,
            "droppedRequested": requested,
        },
        "metrics": metrics,
        "labels": labels,
        "featureImportance": importance,
        "timingMs": int((perf_counter() - started) * 1000),
    }

    if export_dir is not None:
        from ..export.bundle import write_bundle

        report("writing", 0.9, "writing model bundle")
        result["artifacts"] = write_bundle(
            pipeline=pipeline,
            result=result,
            feature_columns=[str(column) for column in x_train.columns],
            export_dir=export_dir,
            seed=seed,
        )

    report("done", 1.0, "training complete")
    return result
