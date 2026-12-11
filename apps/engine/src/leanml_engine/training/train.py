"""End-to-end training on a single in-memory tabular dataset (M0 core)."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from pathlib import Path
from time import perf_counter
from typing import Any, cast

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.inspection import permutation_importance
from sklearn.metrics import get_scorer
from sklearn.model_selection import (
    KFold,
    ParameterSampler,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from ..data.schema import infer_task
from ..errors import InsufficientData, InvalidRequest
from ..evaluation.metrics import classification_metrics, regression_metrics
from ..models.registry import ModelSpec, resolve_model
from ..preprocess.builders import build_preprocessor, split_feature_types
from ..preprocess.columns import apply_overrides, sanitize_frame

ProgressCallback = Callable[[str, float, str], None]

DEFAULT_TEST_SIZE = 0.2
DEFAULT_SEED = 42
DEFAULT_TUNE_ITERATIONS = 12
DEFAULT_TUNE_FOLDS = 3
MAX_TUNE_ITERATIONS = 200
MAX_FOLDS = 20
MAX_PERMUTATION_ROWS = 2000
PERMUTATION_REPEATS = 5

CLASS_WEIGHT_VALUES = {"none", "balanced"}
CALIBRATION_VALUES = {"none", "sigmoid", "isotonic"}
DEFAULT_CALIBRATION_FOLDS = 3


def _noop(phase: str, value: float, message: str) -> None:
    return None


def _scoring_for(task: str) -> str:
    return "f1_macro" if task == "classification" else "r2"


def _make_splitter(
    task: str, y: pd.Series, folds: int, seed: int
) -> tuple[KFold | StratifiedKFold, int]:
    if task == "classification":
        counts = y.value_counts()
        min_count = int(counts.min()) if len(counts) else 0
        effective = min(folds, min_count)
        if effective < 2:
            raise InsufficientData(
                "cross-validation needs at least 2 samples per class"
            )
        return (
            StratifiedKFold(n_splits=effective, shuffle=True, random_state=seed),
            effective,
        )
    effective = min(folds, int(len(y)) // 2)
    if effective < 2:
        raise InsufficientData(
            "regression cross-validation needs at least 4 training rows"
        )
    return KFold(n_splits=effective, shuffle=True, random_state=seed), effective


def _space_size(space: dict[str, list[Any]]) -> int:
    return math.prod(len(values) for values in space.values())


def _param_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def _configure_class_weight(estimator: Any, class_weight: str) -> Any:
    if class_weight != "none":
        estimator.set_params(class_weight="balanced")
    return estimator


def _pipeline(spec: ModelSpec, frame: pd.DataFrame, seed: int, class_weight: str) -> Pipeline:
    model = _configure_class_weight(spec.factory(seed), class_weight)
    return Pipeline(
        [
            ("preprocess", build_preprocessor(frame, scale=spec.scale)),
            ("model", model),
        ]
    )


def _base_pipeline(pipeline: Any) -> Pipeline:
    if isinstance(pipeline, CalibratedClassifierCV):
        calibrated = getattr(pipeline, "calibrated_classifiers_", None)
        if calibrated:
            fitted = getattr(calibrated[0], "estimator", None)
            if isinstance(fitted, Pipeline):
                return fitted
        inner = getattr(pipeline, "estimator", None)
        if isinstance(inner, Pipeline):
            return inner
    return cast(Pipeline, pipeline)


def _score(estimator: Any, x: pd.DataFrame, y: pd.Series, scorer: Any) -> float:
    return float(scorer(estimator, x, y))


def _tune(
    pipeline: Pipeline,
    space: dict[str, list[Any]],
    x_train: pd.DataFrame,
    y_train: pd.Series,
    splitter: KFold | StratifiedKFold,
    folds: int,
    scoring: str,
    n_iter: int,
    seed: int,
    report: ProgressCallback,
) -> tuple[Pipeline, dict[str, Any]]:
    scorer = get_scorer(scoring)
    splits = list(splitter.split(x_train, y_train))
    candidates = list(ParameterSampler(space, n_iter=n_iter, random_state=seed))
    best_score: float | None = None
    best_params: dict[str, Any] = {}
    total = len(candidates)

    for index, params in enumerate(candidates, start=1):
        candidate = clone(pipeline).set_params(**params)
        scores: list[float] = []
        for train_index, valid_index in splits:
            fold = clone(candidate).fit(
                x_train.iloc[train_index], y_train.iloc[train_index]
            )
            scores.append(
                _score(
                    fold,
                    x_train.iloc[valid_index],
                    y_train.iloc[valid_index],
                    scorer,
                )
            )
        if not scores or not all(math.isfinite(score) for score in scores):
            continue
        mean_score = float(sum(scores) / len(scores))
        if math.isfinite(mean_score) and (best_score is None or mean_score > best_score):
            best_score = mean_score
            best_params = dict(params)
        report(
            "tuning",
            0.35 + 0.2 * (index / total),
            f"candidate {index}/{total} score={mean_score:.4f}",
        )

    if best_score is None:
        raise InsufficientData("could not produce a finite validation score during tuning")

    tuned = clone(pipeline).set_params(**best_params)
    defaults = pipeline.get_params(deep=True)
    info = {
        "strategy": "random",
        "iterations": int(total),
        "folds": int(folds),
        "scoring": scoring,
        "bestScore": float(best_score),
        "bestParams": {str(key): _param_value(value) for key, value in best_params.items()},
        "defaultParams": {
            str(key): _param_value(defaults[key])
            for key in space
            if key in defaults
        },
        "searchSpace": {
            str(key): [_param_value(value) for value in values]
            for key, values in space.items()
        },
    }
    return tuned, info


def _raw_importances(model: Any) -> np.ndarray | None:
    if hasattr(model, "feature_importances_"):
        return np.asarray(model.feature_importances_, dtype=float)
    if hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        return np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
    return None


def _feature_importance(pipeline: Any, feature_names: list[str]) -> list[dict[str, Any]] | None:
    importances: np.ndarray | None = None
    if isinstance(pipeline, CalibratedClassifierCV):
        vectors: list[np.ndarray] = []
        for entry in getattr(pipeline, "calibrated_classifiers_", []):
            fold_pipe = getattr(entry, "estimator", None)
            if not isinstance(fold_pipe, Pipeline):
                continue
            raw = _raw_importances(fold_pipe.named_steps.get("model"))
            if raw is not None and len(raw) == len(feature_names):
                vectors.append(raw)
        if vectors:
            importances = np.mean(vectors, axis=0)
    if importances is None:
        base = _base_pipeline(pipeline)
        importances = _raw_importances(base.named_steps.get("model"))
    if importances is None:
        return None
    pairs = zip(feature_names, importances.tolist(), strict=False)
    ranked = sorted(pairs, key=lambda item: float(item[1]), reverse=True)
    return [{"feature": name, "importance": float(value)} for name, value in ranked]


def _permutation_importance(
    pipeline: Any,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    scoring: str,
    seed: int,
) -> list[dict[str, Any]] | None:
    if len(x_test) < 2 or x_test.shape[1] == 0:
        return None
    eval_x = x_test
    eval_y = y_test
    if len(eval_x) > MAX_PERMUTATION_ROWS:
        sampled = eval_x.sample(n=MAX_PERMUTATION_ROWS, random_state=seed)
        eval_x = sampled
        eval_y = eval_y.loc[sampled.index]
    perm = permutation_importance(
        pipeline,
        eval_x,
        eval_y,
        scoring=scoring,
        n_repeats=PERMUTATION_REPEATS,
        random_state=seed,
        n_jobs=1,
    )
    entries: list[dict[str, Any]] = [
        {
            "feature": str(name),
            "importance": float(mean) if math.isfinite(float(mean)) else 0.0,
            "std": float(std) if math.isfinite(float(std)) else 0.0,
        }
        for name, mean, std in zip(
            eval_x.columns, perm.importances_mean, perm.importances_std, strict=False
        )
    ]
    entries.sort(key=lambda item: float(item["importance"]), reverse=True)
    return entries


def _feature_baseline(
    x_train: pd.DataFrame, numeric: list[str], categorical: list[str]
) -> dict[str, dict[str, Any]]:
    baseline: dict[str, dict[str, Any]] = {}
    rows = max(1, int(len(x_train)))
    for column in numeric:
        series = pd.to_numeric(x_train[column], errors="coerce")
        valid = series.dropna()
        entry: dict[str, Any] = {
            "kind": "numeric",
            "missingRate": float(series.isna().sum() / rows),
        }
        if not valid.empty:
            mean = float(valid.mean())
            std = float(valid.std(ddof=0))
            entry.update(
                {
                    "min": float(valid.min()),
                    "max": float(valid.max()),
                    "mean": mean if math.isfinite(mean) else 0.0,
                    "std": std if math.isfinite(std) else 0.0,
                }
            )
        baseline[str(column)] = entry
    for column in categorical:
        series = x_train[column]
        valid = series.dropna().astype(str)
        baseline[str(column)] = {
            "kind": "categorical",
            "missingRate": float(series.isna().sum() / rows),
            "categories": sorted(valid.unique().tolist())[:50],
        }
    return baseline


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
    columns: Mapping[str, Any] | None = None,
    class_weight: str = "none",
    calibration: str = "none",
    calibration_folds: int = DEFAULT_CALIBRATION_FOLDS,
    cv_folds: int = 0,
    tune: bool = False,
    tune_iterations: int = DEFAULT_TUNE_ITERATIONS,
    tune_folds: int = DEFAULT_TUNE_FOLDS,
) -> dict[str, Any]:
    report = progress or _noop
    started = perf_counter()

    if not 0 < test_size < 1:
        raise InvalidRequest("testSize must be between 0 and 1")
    if target not in frame.columns:
        raise InvalidRequest(f"target column not found: {target}")
    if cv_folds < 0 or cv_folds == 1:
        raise InvalidRequest("cvFolds must be 0 (off) or at least 2")
    if cv_folds > MAX_FOLDS:
        raise InvalidRequest(f"cvFolds must be at most {MAX_FOLDS}")
    if not 1 <= tune_iterations <= MAX_TUNE_ITERATIONS:
        raise InvalidRequest(f"tuneIterations must be between 1 and {MAX_TUNE_ITERATIONS}")
    if tune_folds < 2 or tune_folds > MAX_FOLDS:
        raise InvalidRequest(f"tuneFolds must be between 2 and {MAX_FOLDS}")
    if class_weight not in CLASS_WEIGHT_VALUES:
        raise InvalidRequest(f"classWeight must be one of {sorted(CLASS_WEIGHT_VALUES)}")
    if calibration not in CALIBRATION_VALUES:
        raise InvalidRequest(f"calibration must be one of {sorted(CALIBRATION_VALUES)}")
    if not 2 <= calibration_folds <= MAX_FOLDS:
        raise InvalidRequest(f"calibrationFolds must be between 2 and {MAX_FOLDS}")

    report("validating", 0.05, f"target={target}")
    total_rows = int(len(frame))

    requested = [str(column) for column in (drop_columns or [])]
    unknown = sorted(set(requested) - {str(column) for column in frame.columns})
    if unknown:
        raise InvalidRequest(f"unknown dropColumns: {unknown}")
    if target in requested:
        raise InvalidRequest("target cannot be in dropColumns")

    working, resolved_target, override_summary = apply_overrides(
        sanitize_frame(frame), target, columns
    )
    assert resolved_target is not None

    data = working.dropna(subset=[resolved_target]).reset_index(drop=True)
    dropped = total_rows - int(len(data))
    if data.empty:
        raise InsufficientData("no rows remain after dropping missing targets")
    if len(data) < 2:
        raise InsufficientData("dataset needs at least 2 rows with a target")

    renamed = override_summary.get("renamed") or {}
    drop_final = [renamed.get(name, name) for name in requested]
    if resolved_target in drop_final:
        raise InvalidRequest("target cannot be in dropColumns")
    data = data.drop(columns=[name for name in drop_final if name in data.columns])

    resolved_task = infer_task(data[resolved_target]) if task in {"", "auto"} else task
    if resolved_task not in {"classification", "regression"}:
        raise InvalidRequest(f"unsupported task: {resolved_task}")
    if resolved_task == "regression" and not pd.api.types.is_numeric_dtype(
        data[resolved_target]
    ):
        raise InvalidRequest("regression target must be numeric")
    if resolved_task == "classification" and data[resolved_target].nunique() < 2:
        raise InsufficientData("classification target needs at least 2 classes")

    spec = resolve_model(resolved_task, model_id)
    if class_weight != "none":
        if resolved_task != "classification":
            raise InvalidRequest("classWeight only applies to classification")
        if not spec.supports_class_weight:
            raise InvalidRequest(f"model {spec.id} does not support classWeight")
    if calibration != "none" and resolved_task != "classification":
        raise InvalidRequest("calibration only applies to classification")
    scoring = _scoring_for(resolved_task)

    features = data.drop(columns=[resolved_target])
    constants = [
        column for column in features.columns if features[column].nunique(dropna=True) <= 1
    ]
    if constants:
        features = features.drop(columns=constants)
    if features.shape[1] == 0:
        raise InsufficientData("no usable feature columns remain")

    y = data[resolved_target]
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
    pipeline = _pipeline(spec, x_train, seed, class_weight)

    tuning_info: dict[str, Any] | None = None
    if tune:
        if not spec.tuning_space:
            raise InvalidRequest(f"model {spec.id} does not support tuning")
        inner_splitter, inner_folds = _make_splitter(
            resolved_task, y_train, tune_folds, seed
        )
        n_iter = min(tune_iterations, _space_size(spec.tuning_space))
        report("tuning", 0.35, f"searching {spec.label} ({n_iter} candidates)")
        pipeline, tuning_info = _tune(
            pipeline,
            spec.tuning_space,
            x_train,
            y_train,
            inner_splitter,
            inner_folds,
            scoring,
            n_iter,
            seed,
            report,
        )

    calibration_info: dict[str, Any] | None = None
    if calibration != "none":
        calib_splitter, calib_folds = _make_splitter(
            resolved_task, y_train, calibration_folds, seed
        )
        report("fitting", 0.6, f"calibrating probabilities ({calibration})")
        calibrator = CalibratedClassifierCV(
            estimator=pipeline, method=calibration, cv=calib_splitter
        )
        calibrator.fit(x_train, y_train)
        pipeline = calibrator
        calibration_info = {"method": calibration, "folds": int(calib_folds)}
    else:
        report("preprocessing", 0.25, "fitting preprocessing pipeline")
        report("fitting", 0.55, f"training {spec.label}")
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

    cross_validation: dict[str, Any] | None = None
    if cv_folds >= 2:
        splitter, effective_folds = _make_splitter(resolved_task, y_train, cv_folds, seed)
        report("cross_validation", 0.85, f"{effective_folds}-fold cross-validation")
        scorer = get_scorer(scoring)
        splits = list(splitter.split(x_train, y_train))
        scores: list[float] = []
        for index, (train_index, valid_index) in enumerate(splits, start=1):
            fold = clone(pipeline).fit(
                x_train.iloc[train_index], y_train.iloc[train_index]
            )
            scores.append(
                _score(
                    fold,
                    x_train.iloc[valid_index],
                    y_train.iloc[valid_index],
                    scorer,
                )
            )
            report(
                "cross_validation",
                0.85 + 0.1 * (index / effective_folds),
                f"fold {index}/{effective_folds} score={scores[-1]:.4f}",
            )
        cross_validation = {
            "folds": int(effective_folds),
            "scoring": scoring,
            "scores": scores,
            "mean": float(sum(scores) / len(scores)),
            "std": float(pd.Series(scores).std(ddof=0)),
        }

    base = _base_pipeline(pipeline)
    feature_names: list[str] = []
    try:
        transformer = base.named_steps["preprocess"]
        feature_names = [str(name) for name in transformer.get_feature_names_out()]
    except Exception:
        feature_names = [str(column) for column in x_train.columns]

    importance = _feature_importance(pipeline, feature_names)
    report("evaluating", 0.9, "computing held-out permutation importance")
    perm_importance = _permutation_importance(
        pipeline, x_test, y_test, scoring=scoring, seed=seed
    )
    baseline = _feature_baseline(x_train, numeric, categorical)
    labels = (
        [str(label) for label in pipeline.classes_]
        if resolved_task == "classification"
        else []
    )

    result: dict[str, Any] = {
        "task": resolved_task,
        "model": spec.id,
        "modelLabel": spec.label,
        "target": resolved_target,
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
        "permutationImportance": perm_importance,
        "timingMs": int((perf_counter() - started) * 1000),
    }

    if class_weight != "none":
        result["classWeight"] = class_weight
    if calibration_info is not None:
        result["calibration"] = calibration_info
    if cross_validation is not None:
        result["crossValidation"] = cross_validation
    if tuning_info is not None:
        result["tuning"] = tuning_info
    if any(override_summary.values()):
        result["columnOverrides"] = override_summary

    if export_dir is not None:
        from ..export.bundle import write_bundle

        report("writing", 0.95, "writing model bundle")
        result["artifacts"] = write_bundle(
            pipeline=pipeline,
            result=result,
            feature_columns=[str(column) for column in x_train.columns],
            export_dir=export_dir,
            seed=seed,
            column_overrides=dict(columns) if columns else None,
            column_summary=override_summary,
            class_weight=class_weight,
            calibration=calibration_info,
            feature_baseline=baseline,
        )

    report("done", 1.0, "training complete")
    return result
