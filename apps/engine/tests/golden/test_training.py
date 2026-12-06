import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression

from tinytrain_engine.errors import InvalidRequest
from tinytrain_engine.training.train import train_from_frame


def _classification_frame() -> pd.DataFrame:
    features, target = make_classification(
        n_samples=200,
        n_features=5,
        n_informative=3,
        n_redundant=0,
        random_state=0,
    )
    frame = pd.DataFrame(features, columns=[f"f{i}" for i in range(5)])
    frame["region"] = np.where(features[:, 0] > 0, "north", "south")
    frame["label"] = np.where(target == 1, "yes", "no")
    return frame


def _regression_frame() -> pd.DataFrame:
    features, target = make_regression(
        n_samples=200,
        n_features=5,
        n_informative=3,
        noise=3.0,
        random_state=0,
    )
    frame = pd.DataFrame(features, columns=[f"f{i}" for i in range(5)])
    frame["target"] = target
    return frame


@pytest.mark.golden
def test_classification_golden() -> None:
    result = train_from_frame(
        _classification_frame(), target="label", model_id="logistic_regression", seed=42
    )
    assert result["task"] == "classification"
    assert result["metrics"]["accuracy"] >= 0.7
    assert 0.0 <= result["metrics"]["rocAuc"] <= 1.0
    assert result["features"]["categorical"] == ["region"]


@pytest.mark.golden
def test_regression_golden() -> None:
    result = train_from_frame(
        _regression_frame(),
        target="target",
        model_id="hist_gradient_boosting_regressor",
        seed=42,
    )
    assert result["task"] == "regression"
    assert result["metrics"]["r2"] > 0.5
    assert result["labels"] == []


@pytest.mark.golden
def test_training_is_deterministic() -> None:
    frame = _classification_frame()
    first = train_from_frame(
        frame, target="label", model_id="hist_gradient_boosting_classifier", seed=42
    )
    second = train_from_frame(
        frame, target="label", model_id="hist_gradient_boosting_classifier", seed=42
    )
    assert first["metrics"] == second["metrics"]
    assert first["featureImportance"] == second["featureImportance"]


def test_unknown_model_rejected() -> None:
    with pytest.raises(InvalidRequest):
        train_from_frame(_classification_frame(), target="label", model_id="nope")


def test_missing_target_rejected() -> None:
    with pytest.raises(InvalidRequest):
        train_from_frame(_classification_frame(), target="does-not-exist")
