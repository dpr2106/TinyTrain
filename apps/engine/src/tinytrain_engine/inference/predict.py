"""In-app batch inference for exported TinyTrain bundles."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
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
    feature_baseline: dict[str, dict[str, Any]] = field(default_factory=dict)
    sha256: str | None = None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_bundle(path: str | Path, *, verify_integrity: bool = True) -> Bundle:
    resolved = Path(path)
    if resolved.is_dir():
        resolved = resolved / "pipeline.joblib"
    if not resolved.exists():
        raise InvalidRequest(f"bundle model not found: {resolved}")

    feature_baseline: dict[str, dict[str, Any]] = {}
    actual_sha256 = _sha256(resolved)
    manifest_path = resolved.parent / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise InvalidRequest(f"could not read bundle manifest: {exc}") from exc
        if isinstance(manifest, dict):
            expected_sha = manifest.get("bundleSha256")
            if verify_integrity and isinstance(expected_sha, str) and expected_sha:
                if actual_sha256 != expected_sha:
                    raise InvalidRequest(
                        "bundle integrity check failed: pipeline.joblib SHA-256 mismatch"
                    )
            raw_baseline = manifest.get("featureBaseline")
            if isinstance(raw_baseline, dict):
                feature_baseline = dict(raw_baseline)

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
        feature_baseline=feature_baseline,
        sha256=actual_sha256,
    )


def _drift_warnings(
    features: pd.DataFrame, bundle: Bundle
) -> list[dict[str, Any]]:
    warnings: list[dict[str, Any]] = []
    if not bundle.feature_baseline or features.empty:
        return warnings

    rows = max(1, int(len(features)))
    for column in bundle.feature_columns:
        stats = bundle.feature_baseline.get(column)
        if not isinstance(stats, dict) or column not in features.columns:
            continue
        series = features[column]
        missing_rate = float(series.isna().sum() / rows)
        train_missing = float(stats.get("missingRate", 0.0))
        if missing_rate > max(0.25, train_missing + 0.15):
            warnings.append(
                {
                    "code": "missingness_spike",
                    "column": column,
                    "severity": "warning",
                    "message": (
                        f"Column '{column}' missing rate rose from "
                        f"{train_missing:.0%} to {missing_rate:.0%}."
                    ),
                }
            )

        if stats.get("kind") == "numeric":
            numeric = pd.to_numeric(series, errors="coerce").dropna()
            if numeric.empty:
                continue
            train_min = stats.get("min")
            train_max = stats.get("max")
            train_mean = stats.get("mean")
            train_std = stats.get("std")
            val_min = float(numeric.min())
            val_max = float(numeric.max())
            val_mean = float(numeric.mean())
            if (
                isinstance(train_std, int | float)
                and isinstance(train_mean, int | float)
                and float(train_std) > 0
                and abs(val_mean - float(train_mean)) > 3.0 * float(train_std)
            ):
                warnings.append(
                    {
                        "code": "numeric_shift",
                        "column": column,
                        "severity": "warning",
                        "message": (
                            f"Column '{column}' mean shifted significantly from "
                            f"training ({float(train_mean):.3g} -> {val_mean:.3g})."
                        ),
                    }
                )
            elif (
                isinstance(train_min, int | float)
                and isinstance(train_max, int | float)
                and (val_min < float(train_min) or val_max > float(train_max))
            ):
                warnings.append(
                    {
                        "code": "out_of_range",
                        "column": column,
                        "severity": "info",
                        "message": (
                            f"Column '{column}' contains values outside the training range "
                            f"[{float(train_min):.3g}, {float(train_max):.3g}]."
                        ),
                    }
                )
        elif stats.get("kind") == "categorical":
            known = {str(item) for item in stats.get("categories") or []}
            valid = series.dropna().astype(str)
            if known and not valid.empty:
                unseen_rate = float((~valid.isin(known)).mean())
                if unseen_rate >= 0.10:
                    warnings.append(
                        {
                            "code": "unseen_categories",
                            "column": column,
                            "severity": "warning" if unseen_rate >= 0.25 else "info",
                            "message": (
                                f"Column '{column}' has {unseen_rate:.0%} unseen categories "
                                "not present in training."
                            ),
                        }
                    )
    return warnings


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
    drift_warnings = _drift_warnings(features, bundle)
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
        "warnings": drift_warnings,
    }
