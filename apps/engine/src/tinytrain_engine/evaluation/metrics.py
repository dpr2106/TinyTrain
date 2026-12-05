"""Task-aware evaluation metrics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    labels: list[str] | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balancedAccuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1Macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precisionMacro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recallMacro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }

    if y_proba is not None and getattr(y_proba, "ndim", 0) == 2 and y_proba.shape[1] == 2:
        try:
            result["rocAuc"] = float(roc_auc_score(y_true, y_proba[:, 1]))
        except ValueError:
            pass

    if labels is not None:
        matrix = confusion_matrix(y_true, y_pred, labels=labels)
        result["confusionMatrix"] = {
            "labels": [str(label) for label in labels],
            "matrix": matrix.astype(int).tolist(),
        }
    return result


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    mse = float(np.mean((y_true_arr - y_pred_arr) ** 2))
    mape: float | None
    if np.any(y_true_arr == 0):
        mape = None
    else:
        mape = float(mean_absolute_percentage_error(y_true_arr, y_pred_arr))
    return {
        "mae": float(mean_absolute_error(y_true_arr, y_pred_arr)),
        "rmse": math.sqrt(mse),
        "r2": float(r2_score(y_true_arr, y_pred_arr)),
        "mape": mape,
    }
