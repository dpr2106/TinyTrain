from __future__ import annotations

import pandas as pd
import pytest

from tinytrain_engine.errors import InvalidRequest
from tinytrain_engine.training.train import train_from_frame


def _frame() -> pd.DataFrame:
    rows = 60
    return pd.DataFrame(
        {
            "id": range(rows),
            "income": [str(1000 + value) for value in range(rows)],
            "city": ["north", "south", "east"] * (rows // 3),
            "label": ["yes" if value % 2 else "no" for value in range(rows)],
        }
    )


def test_rename_type_and_ignore_overrides() -> None:
    result = train_from_frame(
        _frame(),
        target="label",
        model_id="logistic_regression",
        columns={
            "id": {"type": "ignore"},
            "income": {"type": "numeric"},
            "city": {"rename": "region", "type": "categorical"},
        },
    )
    assert "id" not in result["features"]["numeric"]
    assert "income" in result["features"]["numeric"]
    assert "region" in result["features"]["categorical"]
    assert "city" not in result["features"]["categorical"]
    assert result["columnOverrides"]["renamed"] == {"city": "region"}
    assert result["columnOverrides"]["ignored"] == ["id"]


def test_type_override_can_use_renamed_column() -> None:
    result = train_from_frame(
        _frame(),
        target="label",
        columns={
            "city": {"rename": "region"},
            "region": {"type": "categorical"},
            "income": {"type": "numeric"},
        },
    )
    assert "region" in result["features"]["categorical"]
    assert result["columnOverrides"]["typed"] == {"region": "categorical", "income": "numeric"}


def test_target_can_be_renamed() -> None:
    result = train_from_frame(
        _frame(),
        target="label",
        columns={"label": {"rename": "outcome"}},
    )
    assert result["target"] == "outcome"


def test_numeric_override_rejects_bad_values() -> None:
    frame = _frame()
    frame.loc[0, "income"] = "not-a-number"
    with pytest.raises(InvalidRequest):
        train_from_frame(
            frame,
            target="label",
            columns={"income": {"type": "numeric"}},
        )


def test_rename_collision_rejected() -> None:
    with pytest.raises(InvalidRequest):
        train_from_frame(
            _frame(),
            target="label",
            columns={"city": {"rename": "income"}},
        )


def test_unknown_override_column_rejected() -> None:
    with pytest.raises(InvalidRequest):
        train_from_frame(
            _frame(),
            target="label",
            columns={"missing": {"type": "numeric"}},
        )


def test_categorical_override_handles_missing_values() -> None:
    frame = _frame()
    frame.loc[[0, 5, 10], "city"] = None
    frame.loc[[1, 7], "income"] = None
    result = train_from_frame(
        frame,
        target="label",
        model_id="logistic_regression",
        columns={
            "city": {"type": "categorical"},
            "income": {"type": "categorical"},
        },
    )
    assert "city" in result["features"]["categorical"]
    assert "income" in result["features"]["categorical"]
    assert 0.0 <= result["metrics"]["accuracy"] <= 1.0


def test_nullable_extension_dtypes_with_na_train_cleanly() -> None:
    frame = pd.DataFrame(
        {
            "city": pd.Series(
                ["north", "south", pd.NA, "north", "south", pd.NA] * 4,
                dtype="string",
            ),
            "age": pd.Series(
                [20, 30, pd.NA, 40, 50, pd.NA] * 4,
                dtype="Int64",
            ),
            "vip": pd.Series(
                [True, False, pd.NA, True, False, True] * 4,
                dtype="boolean",
            ),
            "label": ["yes" if index % 2 else "no" for index in range(24)],
        }
    )
    result = train_from_frame(frame, target="label", model_id="logistic_regression")
    assert 0.0 <= result["metrics"]["accuracy"] <= 1.0
