from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import pytest

from tinytrain_engine.errors import InvalidRequest
from tinytrain_engine.inference.predict import load_bundle, predict_frame
from tinytrain_engine.training.train import train_from_frame


def _training_frame() -> pd.DataFrame:
    rows = 120
    return pd.DataFrame(
        {
            "x1": [float(value) for value in range(rows)],
            "city": ["north", "south"] * (rows // 2),
            "label": ["yes" if value % 3 else "no" for value in range(rows)],
        }
    )


def test_predict_from_bundle_applies_stored_overrides(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundle"
    result = train_from_frame(
        _training_frame(),
        target="label",
        model_id="logistic_regression",
        columns={"city": {"rename": "region"}},
        export_dir=bundle_dir,
    )
    assert result["target"] == "label"

    inference = pd.DataFrame(
        {
            "x1": [1.0, 2.0, 3.0],
            "city": ["north", "south", "north"],
        }
    )
    output = tmp_path / "predictions.csv"
    prediction = predict_frame(
        load_bundle(bundle_dir),
        inference,
        output={"path": str(output)},
        preview_limit=2,
    )

    assert prediction["rows"] == 3
    assert prediction["truncated"] is True
    assert prediction["featureColumns"] == ["x1", "region"]
    assert len(prediction["preview"]) == 2
    assert "prediction" in prediction["preview"][0]
    assert "probabilities" in prediction["preview"][0]
    assert output.exists()
    written = pd.read_csv(output)
    assert list(written.columns)[0] == "prediction"
    assert len(written) == 3


def test_predict_reports_missing_features(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundle"
    train_from_frame(_training_frame(), target="label", export_dir=bundle_dir)
    frame = pd.DataFrame({"x1": [1.0]})
    with pytest.raises(InvalidRequest):
        predict_frame(load_bundle(bundle_dir), frame)


def test_predict_rejects_non_bundle(tmp_path: Path) -> None:
    path = tmp_path / "not-a-bundle.joblib"
    path.write_bytes(b"not a pickle")
    with pytest.raises(InvalidRequest):
        load_bundle(path)


def test_predict_aligns_probabilities_when_stored_label_order_differs(
    tmp_path: Path,
) -> None:
    bundle_dir = tmp_path / "bundle"
    train_from_frame(
        _training_frame(),
        target="label",
        model_id="logistic_regression",
        export_dir=bundle_dir,
    )
    model_path = bundle_dir / "pipeline.joblib"
    artifact = joblib.load(model_path)
    original_labels = list(artifact["labels"])
    reversed_labels = list(reversed(original_labels))
    artifact["labels"] = reversed_labels
    joblib.dump(artifact, model_path)

    inference = pd.DataFrame({"x1": [0.0, 50.0, 100.0], "city": ["north", "south", "north"]})
    bundle = load_bundle(bundle_dir)
    prediction = predict_frame(bundle, inference, preview_limit=3)
    direct_proba = bundle.pipeline.predict_proba(inference[["x1", "city"]])

    assert prediction["labels"] == reversed_labels
    for row_index, entry in enumerate(prediction["preview"]):
        for class_index, class_label in enumerate(bundle.class_labels):
            assert entry["probabilities"][class_label] == pytest.approx(
                float(direct_proba[row_index, class_index])
            )


def test_predict_coerces_numeric_csv_column_to_string_for_categorical_feature(
    tmp_path: Path,
) -> None:
    bundle_dir = tmp_path / "bundle"
    train_df = pd.DataFrame(
        {
            "code": ["101", "102", "other"] * 10,
            "y": ["no", "yes", "no"] * 10,
        }
    )
    train_from_frame(
        train_df,
        target="y",
        model_id="logistic_regression",
        export_dir=bundle_dir,
    )
    bundle = load_bundle(bundle_dir)
    as_strings = predict_frame(bundle, pd.DataFrame({"code": ["101", "102"]}))
    as_ints = predict_frame(bundle, pd.DataFrame({"code": [101, 102]}))
    assert as_ints["preview"] == as_strings["preview"]
