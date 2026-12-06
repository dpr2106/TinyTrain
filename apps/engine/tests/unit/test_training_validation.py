from __future__ import annotations

import pandas as pd
import pytest

from tinytrain_engine.errors import InsufficientData, InvalidRequest
from tinytrain_engine.training.train import train_from_frame


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "amount": list(range(20)),
            "region": ["north", "south"] * 10,
            "label": ["no", "yes"] * 10,
        }
    )


def test_drop_columns_are_excluded_from_features() -> None:
    result = train_from_frame(
        _frame(),
        target="label",
        model_id="logistic_regression",
        drop_columns=["amount"],
    )
    assert result["features"]["droppedRequested"] == ["amount"]
    assert "amount" not in result["features"]["numeric"]


def test_unknown_drop_column_is_rejected() -> None:
    with pytest.raises(InvalidRequest):
        train_from_frame(_frame(), target="label", drop_columns=["nope"])


def test_target_cannot_be_dropped() -> None:
    with pytest.raises(InvalidRequest):
        train_from_frame(_frame(), target="label", drop_columns=["label"])


def test_regression_requires_numeric_target() -> None:
    with pytest.raises(InvalidRequest):
        train_from_frame(_frame(), target="label", task="regression")


def test_single_class_target_is_rejected() -> None:
    frame = pd.DataFrame({"amount": range(10), "label": ["yes"] * 10})
    with pytest.raises(InsufficientData):
        train_from_frame(frame, target="label", model_id="logistic_regression")


def test_invalid_test_size_is_rejected() -> None:
    with pytest.raises(InvalidRequest):
        train_from_frame(_frame(), target="label", test_size=0)


def test_no_features_after_drop_is_rejected() -> None:
    frame = pd.DataFrame({"amount": range(10), "label": ["no", "yes"] * 5})
    with pytest.raises(InsufficientData):
        train_from_frame(frame, target="label", drop_columns=["amount"])


def test_too_few_rows_is_rejected() -> None:
    frame = pd.DataFrame({"amount": [1], "label": ["yes"]})
    with pytest.raises(InsufficientData):
        train_from_frame(frame, target="label")
