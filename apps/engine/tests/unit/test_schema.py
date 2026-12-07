from __future__ import annotations

import pandas as pd

from tinytrain_engine.data.schema import profile_frame, suggest_target


def test_suggest_target_prefers_named_label() -> None:
    frame = pd.DataFrame(
        {
            "id": range(10),
            "x": [float(value) for value in range(10)],
            "label": ["no", "yes"] * 5,
        }
    )

    assert suggest_target(frame) == "label"
    profile = profile_frame(frame)
    assert profile["suggestedTarget"] == "label"
    assert profile["inferredTaskByTarget"]["label"] == "classification"
    assert profile["categoricalColumns"] == 1


def test_suggest_target_falls_back_to_last_continuous_column() -> None:
    frame = pd.DataFrame(
        {
            "x": [float(value) for value in range(100)],
            "price": [value * 1.5 for value in range(100)],
        }
    )

    profile = profile_frame(frame)
    assert profile["suggestedTarget"] == "price"
    assert profile["inferredTaskByTarget"]["price"] == "regression"


def test_profile_reports_target_inference_when_explicit() -> None:
    frame = pd.DataFrame(
        {
            "x": [float(value) for value in range(40)],
            "category": ["a", "b", "c", "d"] * 10,
        }
    )

    profile = profile_frame(frame, target="category")
    assert profile["inferredTaskByTarget"]["category"] == "classification"
    assert profile["rows"] == 40
    assert profile["missingCells"] == 0


def test_profile_reports_health_and_leakage_warnings() -> None:
    rows = 30
    frame = pd.DataFrame(
        {
            "row_id": list(range(rows)),
            "const_col": ["same"] * rows,
            "sparse": [1.0 if i < 5 else None for i in range(rows)],
            "label": ["maj"] * 26 + ["min"] * 4,
        }
    )
    profile = profile_frame(frame, target="label")
    codes = {warning["code"] for warning in profile["warnings"]}
    assert {"suspected_id", "constant_column", "high_missingness", "class_imbalance"}.issubset(
        codes
    )
