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
    log_loss,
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

    y_true_eval: np.ndarray = np.asarray(y_true).astype(str) if labels is not None else y_true
    y_pred_eval: np.ndarray = np.asarray(y_pred).astype(str) if labels is not None else y_pred

    if y_proba is not None and getattr(y_proba, "ndim", 0) == 2:
        aligned_labels: list[str] | None = None
        aligned_proba = y_proba
        if labels is not None:
            raw_labels = [str(label) for label in labels]
            if y_proba.shape[1] == len(raw_labels):
                sorted_order = sorted(
                    range(len(raw_labels)), key=lambda index: raw_labels[index]
                )
                aligned_labels = [raw_labels[index] for index in sorted_order]
                aligned_proba = y_proba[:, sorted_order]
            else:
                aligned_labels = raw_labels

        if aligned_proba.shape[1] == 2:
            try:
                if aligned_labels is not None and len(aligned_labels) == 2:
                    pos_label = aligned_labels[1]
                    neg_label = aligned_labels[0]
                    truth_str = np.asarray(y_true_eval).astype(str)
                    present = set(np.unique(truth_str))
                    if len(present) == 2 and present.issubset({neg_label, pos_label}):
                        y_binary = (truth_str == pos_label).astype(int)
                        result["rocAuc"] = float(roc_auc_score(y_binary, aligned_proba[:, 1]))
                else:
                    result["rocAuc"] = float(roc_auc_score(y_true, aligned_proba[:, 1]))
            except ValueError:
                pass
        elif aligned_labels is not None and aligned_proba.shape[1] == len(aligned_labels):
            try:
                result["rocAuc"] = float(
                    roc_auc_score(
                        y_true_eval,
                        aligned_proba,
                        multi_class="ovr",
                        labels=aligned_labels,
                        average="macro",
                    )
                )
            except ValueError:
                pass
        try:
            result["logLoss"] = float(log_loss(y_true_eval, aligned_proba, labels=aligned_labels))
        except (ValueError, TypeError):
            pass
        if aligned_labels is not None and aligned_proba.shape[1] == len(aligned_labels):
            truth = np.asarray(y_true_eval).astype(str)
            index = {label: position for position, label in enumerate(aligned_labels)}
            if all(value in index for value in truth):
                one_hot = np.zeros_like(aligned_proba, dtype=float)
                for row, value in enumerate(truth):
                    one_hot[row, index[value]] = 1.0
                result["brierScore"] = float(
                    np.mean(np.sum((one_hot - aligned_proba) ** 2, axis=1))
                )

    if labels is not None:
        matrix = confusion_matrix(y_true_eval, y_pred_eval, labels=labels)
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
    r2: float | None = None
    if len(y_true_arr) >= 2:
        value = float(r2_score(y_true_arr, y_pred_arr))
        r2 = value if math.isfinite(value) else None
    return {
        "mae": float(mean_absolute_error(y_true_arr, y_pred_arr)),
        "rmse": math.sqrt(mse),
        "r2": r2,
        "mape": mape,
    }
