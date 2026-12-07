"""In-app batch inference for exported TinyTrain bundles."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ..errors import InvalidRequest
from ..preprocess.columns import apply_overrides, coerce_feature_columns

ProgressCallback = Callable[[str, float, str], None]

DEFAULT_PREVIEW_LIMIT = 50
MAX_PREVIEW_LIMIT = 1000
SUPPORTED_BUNDLE_FORMAT = "1"


def _noop(phase: str, value: float, message: str) -> None:
    return None


@dataclass(frozen=True)
class Bundle:
    path: Path
    pipeline: Any
    feature_columns: list[str]
    numeric_columns: list[str]
    categorical_columns: list[str]
    task: str
    target: str | None
    labels: list[str]
    class_labels: list[str]
    column_overrides: dict[str, Any]


def load_bundle(path: str | Path) -> Bundle:
    resolved = Path(path)
    if resolved.is_dir():
        resolved = resolved / "pipeline.joblib"
    if not resolved.exists():
        raise InvalidRequest(f"bundle model not found: {resolved}")
    try:
        artifact = joblib.load(resolved)
    except Exception as exc:  # noqa: BLE001 - surface as a typed request error
        raise InvalidRequest(f"could not load bundle: {exc}") from exc
    if not isinstance(artifact, dict) or "pipeline" not in artifact:
        raise InvalidRequest("file is not a TinyTrain bundle")
    version = str(artifact.get("formatVersion") or "")
    if version != SUPPORTED_BUNDLE_FORMAT:
        raise InvalidRequest(f"unsupported bundle format version: {version or 'missing'}")
    feature_columns = [str(column) for column in artifact.get("featureColumns") or []]
    if not feature_columns:
        raise InvalidRequest("bundle is missing feature columns")
    task = str(artifact.get("task") or "")
    if task not in {"classification", "regression"}:
        raise InvalidRequest("bundle has an unsupported task")
    pipeline = artifact["pipeline"]
    stored_labels = [str(label) for label in artifact.get("labels") or []]
    class_labels: list[str] = []
    labels = stored_labels
    if task == "classification":
        class_labels = [str(label) for label in getattr(pipeline, "classes_", [])]
        if class_labels:
            if not stored_labels:
                labels = class_labels
            elif len(stored_labels) != len(class_labels) or set(stored_labels) != set(class_labels):
                labels = class_labels
        if not labels:
            raise InvalidRequest("classification bundle is missing class labels")
        if not class_labels:
            class_labels = list(labels)
    return Bundle(
        path=resolved,
        pipeline=pipeline,
        feature_columns=feature_columns,
        numeric_columns=[str(column) for column in artifact.get("numericColumns") or []],
        categorical_columns=[
            str(column) for column in artifact.get("categoricalColumns") or []
        ],
        task=task,
        target=str(artifact["target"]) if artifact.get("target") else None,
        labels=labels,
        class_labels=class_labels,
        column_overrides=dict(artifact.get("columnOverrides") or {}),
    )


def _scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return str(value)


def _output_path(output: Mapping[str, Any] | None) -> Path | None:
    if not output:
        return None
    if output.get("path"):
        return Path(str(output["path"]))
    if output.get("dir"):
        return Path(str(output["dir"])) / "predictions.csv"
    return None


def predict_frame(
    bundle: Bundle,
    frame: pd.DataFrame,
    *,
    columns: Mapping[str, Any] | None = None,
    output: Mapping[str, Any] | None = None,
    preview_limit: int = DEFAULT_PREVIEW_LIMIT,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    report = progress or _noop
    raw_overrides = columns if columns is not None else bundle.column_overrides
    working, _, _ = apply_overrides(
        frame, None, raw_overrides, strict=columns is not None
    )

    missing = [name for name in bundle.feature_columns if name not in working.columns]
    if missing:
        raise InvalidRequest(f"missing required columns: {missing}")

    working = coerce_feature_columns(
        working,
        numeric_columns=bundle.numeric_columns,
        categorical_columns=bundle.categorical_columns,
    )

    report("evaluating", 0.4, f"predicting {len(working)} rows")
    features = working[bundle.feature_columns]
    predictions = bundle.pipeline.predict(features)
    probabilities: np.ndarray | None = None
    if bundle.task == "classification" and hasattr(bundle.pipeline, "predict_proba"):
        probabilities = bundle.pipeline.predict_proba(features)
        if probabilities.shape[1] != len(bundle.labels):
            raise InvalidRequest("bundle labels do not match model classes")
        if bundle.class_labels and bundle.labels != bundle.class_labels:
            position_by_label = {
                label: index for index, label in enumerate(bundle.class_labels)
            }
            if all(label in position_by_label for label in bundle.labels):
                order = [position_by_label[label] for label in bundle.labels]
                probabilities = probabilities[:, order]

    limit = max(1, min(int(preview_limit), MAX_PREVIEW_LIMIT))
    rows = int(len(working))
    preview: list[dict[str, Any]] = []
    for index in range(min(limit, rows)):
        entry: dict[str, Any] = {"prediction": _scalar(predictions[index])}
        if probabilities is not None:
            entry["probabilities"] = {
                str(label): float(probabilities[index, position])
                for position, label in enumerate(bundle.labels)
            }
        preview.append(entry)

    output_frame = pd.DataFrame({"prediction": predictions})
    if bundle.task == "classification":
        output_frame["prediction"] = output_frame["prediction"].astype(str)
    if probabilities is not None:
        for position, label in enumerate(bundle.labels):
            output_frame[f"probability_{label}"] = probabilities[:, position]

    written: Path | None = _output_path(output)
    if written is not None:
        report("writing", 0.9, f"writing {len(output_frame)} predictions")
        written.parent.mkdir(parents=True, exist_ok=True)
        output_frame.to_csv(written, index=False)

    report("done", 1.0, "prediction complete")
    return {
        "task": bundle.task,
        "target": bundle.target,
        "rows": rows,
        "featureColumns": bundle.feature_columns,
        "labels": bundle.labels,
        "preview": preview,
        "truncated": rows > len(preview),
        "outputPath": str(written) if written is not None else None,
    }
