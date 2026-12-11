from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from leanml_engine.errors import InsufficientData, InvalidRequest
from leanml_engine.training.train import train_from_frame


def _frame() -> pd.DataFrame:
    features, target = make_classification(
        n_samples=180,
        n_features=5,
        n_informative=3,
        n_redundant=0,
        random_state=7,
    )
    frame = pd.DataFrame(features, columns=[f"f{i}" for i in range(5)])
    frame["label"] = np.where(target == 1, "yes", "no")
    return frame


def test_cross_validation_reports_fold_scores() -> None:
    result = train_from_frame(
        _frame(),
        target="label",
        model_id="logistic_regression",
        seed=42,
        cv_folds=5,
    )
    cv = result["crossValidation"]
    assert cv["folds"] == 5
    assert cv["scoring"] == "f1_macro"
    assert len(cv["scores"]) == 5
    assert 0.0 <= cv["mean"] <= 1.0
    assert cv["std"] >= 0.0


def test_tuning_searches_and_reports_best_params() -> None:
    result = train_from_frame(
        _frame(),
        target="label",
        model_id="logistic_regression",
        seed=42,
        tune=True,
        tune_iterations=3,
        tune_folds=3,
    )
    tuning = result["tuning"]
    assert tuning["strategy"] == "random"
    assert tuning["iterations"] == 3
    assert "model__C" in tuning["bestParams"]
    assert "bestScore" in tuning
    assert "model__C" in tuning["defaultParams"]
    assert "model__C" in tuning["searchSpace"]
    assert isinstance(tuning["searchSpace"]["model__C"], list)
    assert result["metrics"]["accuracy"] >= 0.6


def test_scratch_hist_gradient_boosting_trains_end_to_end() -> None:
    result = train_from_frame(
        _frame(),
        target="label",
        model_id="scratch_hist_gradient_boosting_classifier",
        seed=42,
    )
    assert result["model"] == "scratch_hist_gradient_boosting_classifier"
    assert result["metrics"]["accuracy"] >= 0.6
    assert result["featureImportance"]


def test_cv_and_tuning_can_combine() -> None:
    result = train_from_frame(
        _frame(),
        target="label",
        model_id="logistic_regression",
        seed=7,
        cv_folds=3,
        tune=True,
        tune_iterations=2,
        tune_folds=2,
    )
    assert result["crossValidation"]["folds"] == 3
    assert result["tuning"]["iterations"] == 2


def test_invalid_cv_folds_rejected() -> None:
    with pytest.raises(InvalidRequest):
        train_from_frame(_frame(), target="label", cv_folds=1)


def test_invalid_tune_iterations_rejected() -> None:
    with pytest.raises(InvalidRequest):
        train_from_frame(_frame(), target="label", tune=True, tune_iterations=0)


def test_class_weight_is_applied() -> None:
    result = train_from_frame(
        _frame(),
        target="label",
        model_id="logistic_regression",
        class_weight="balanced",
    )
    assert result["classWeight"] == "balanced"
    assert "balancedAccuracy" in result["metrics"]


def test_probability_calibration_is_applied() -> None:
    result = train_from_frame(
        _frame(),
        target="label",
        model_id="logistic_regression",
        calibration="sigmoid",
        calibration_folds=3,
    )
    assert result["calibration"]["method"] == "sigmoid"
    assert result["calibration"]["folds"] == 3
    assert "brierScore" in result["metrics"]
    assert result["featureImportance"]
    assert len(result["featureImportance"]) == 5
    assert result["permutationImportance"]
    assert len(result["permutationImportance"]) == 5


def test_regression_cv_rejects_under_four_training_rows() -> None:
    small = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [2.0, 4.0, 6.0, 8.0]})
    with pytest.raises(InsufficientData):
        train_from_frame(
            small,
            target="y",
            task="regression",
            model_id="ridge_regression",
            test_size=0.25,
            cv_folds=3,
        )


def test_progress_reports_tuning_and_each_cv_fold() -> None:
    events: list[tuple[str, float, str]] = []

    def progress(phase: str, value: float, message: str) -> None:
        events.append((phase, value, message))

    result = train_from_frame(
        _frame(),
        target="label",
        model_id="logistic_regression",
        cv_folds=3,
        tune=True,
        tune_iterations=2,
        tune_folds=2,
        progress=progress,
    )
    phases = [phase for phase, _, _ in events]
    assert "tuning" in phases
    fold_events = [
        message
        for phase, _, message in events
        if phase == "cross_validation" and message.startswith("fold ")
    ]
    assert len(fold_events) == 3
    assert result["crossValidation"]["folds"] == 3
    assert max(value for _, value, _ in events) == 1.0
    assert events[-1][0] == "done"


def test_calibration_requires_classification() -> None:
    frame = _frame().rename(columns={"label": "target"})
    frame["target"] = range(len(frame))
    with pytest.raises(InvalidRequest):
        train_from_frame(
            frame,
            target="target",
            task="regression",
            model_id="ridge_regression",
            calibration="sigmoid",
        )
