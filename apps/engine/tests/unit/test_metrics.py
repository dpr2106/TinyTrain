import math

import numpy as np
import pytest

from tinytrain_engine.evaluation.metrics import classification_metrics, regression_metrics


def test_classification_metrics_perfect() -> None:
    y_true = np.array(["a", "b", "b", "a"])
    y_pred = y_true.copy()
    metrics = classification_metrics(y_true, y_pred, labels=["a", "b"])
    assert metrics["accuracy"] == 1.0
    assert metrics["f1Macro"] == 1.0
    assert metrics["confusionMatrix"]["matrix"] == [[2, 0], [0, 2]]


def test_classification_roc_auc_binary() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_pred = y_true.copy()
    proba = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]])
    metrics = classification_metrics(y_true, y_pred, y_proba=proba)
    assert metrics["rocAuc"] == pytest.approx(1.0)
    assert metrics["logLoss"] == pytest.approx(0.1643, abs=1e-3)


def test_classification_roc_auc_respects_label_order() -> None:
    y_true = np.array(["yes", "yes", "no", "no"])
    y_pred = y_true.copy()
    # Column 0 aligns with labels[0] ("yes"), column 1 aligns with labels[1] ("no").
    proba = np.array([[0.95, 0.05], [0.9, 0.1], [0.1, 0.9], [0.05, 0.95]])
    metrics = classification_metrics(
        y_true, y_pred, y_proba=proba, labels=["yes", "no"]
    )
    assert metrics["rocAuc"] == pytest.approx(1.0)
    assert metrics["logLoss"] < 0.2
    assert metrics["brierScore"] < 0.02
    assert "rocCurve" in metrics
    assert "perClass" in metrics
    assert metrics["perClass"]["yes"]["f1"] == 1.0


def test_classification_roc_auc_multiclass() -> None:
    y_true = np.array(["a", "b", "c", "a", "b", "c"])
    y_pred = y_true.copy()
    proba = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
            [0.7, 0.2, 0.1],
            [0.2, 0.7, 0.1],
            [0.1, 0.2, 0.7],
        ]
    )
    metrics = classification_metrics(
        y_true, y_pred, y_proba=proba, labels=["a", "b", "c"]
    )
    assert metrics["rocAuc"] == pytest.approx(1.0)
    assert metrics["logLoss"] > 0.0


def test_regression_metrics_known_values() -> None:
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 4.0])
    metrics = regression_metrics(y_true, y_pred)
    assert metrics["mae"] == pytest.approx(1 / 3)
    assert metrics["rmse"] == pytest.approx(math.sqrt(1 / 3))
    assert metrics["r2"] == pytest.approx(0.5)


def test_regression_mape_none_with_zero_target() -> None:
    metrics = regression_metrics(np.array([0.0, 1.0]), np.array([0.1, 1.1]))
    assert metrics["mape"] is None


def test_regression_r2_is_none_for_single_sample() -> None:
    metrics = regression_metrics(np.array([2.0]), np.array([2.5]))
    assert metrics["r2"] is None
    assert metrics["residualQuantiles"]["median"] == pytest.approx(-0.5)


def test_regression_metrics_include_residual_histogram() -> None:
    metrics = regression_metrics(
        np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 2.0, 2.5, 3.5])
    )
    histogram = metrics["residualHistogram"]
    assert histogram is not None
    assert len(histogram["counts"]) == len(histogram["bins"]) - 1
    assert sum(histogram["counts"]) == 4
