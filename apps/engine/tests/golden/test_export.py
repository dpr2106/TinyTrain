from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from tinytrain_engine.training.train import train_from_frame


def _frame() -> pd.DataFrame:
    features, target = make_classification(
        n_samples=160,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        random_state=0,
    )
    frame = pd.DataFrame(features, columns=[f"f{i}" for i in range(4)])
    frame["label"] = np.where(target == 1, "yes", "no")
    return frame


@pytest.mark.golden
def test_export_bundle_and_predict(tmp_path: Path) -> None:
    frame = _frame()
    bundle_dir = tmp_path / "bundle"

    result = train_from_frame(
        frame,
        target="label",
        model_id="logistic_regression",
        seed=42,
        export_dir=bundle_dir,
    )
    artifacts = result["artifacts"]
    for key in (
        "bundleDir",
        "modelPath",
        "manifestPath",
        "reportPath",
        "predictScript",
        "requirementsPath",
    ):
        assert Path(artifacts[key]).exists()

    manifest = json.loads(Path(artifacts["manifestPath"]).read_text(encoding="utf-8"))
    assert manifest["task"] == "classification"
    assert manifest["target"] == "label"
    assert manifest["seed"] == 42
    assert "environment" in manifest
    assert manifest["bundleSha256"]
    assert manifest["featureBaseline"]

    artifact = joblib.load(artifacts["modelPath"])
    pipeline = artifact["pipeline"]
    predictions = pipeline.predict(frame[artifact["featureColumns"]])
    assert len(predictions) == len(frame)

    input_csv = tmp_path / "input.csv"
    frame.drop(columns=["label"]).to_csv(input_csv, index=False)
    output_csv = tmp_path / "output.csv"
    proc = subprocess.run(
        [sys.executable, artifacts["predictScript"], str(input_csv), str(output_csv)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    written = pd.read_csv(output_csv)
    assert len(written) == len(frame)
    assert "prediction" in written.columns
    for label in manifest["labels"]:
        assert f"probability_{label}" in written.columns
    assert manifest["labels"] == [str(label) for label in pipeline.classes_]

    report = Path(artifacts["reportPath"]).read_text(encoding="utf-8")
    assert "TinyTrain" in report
    assert "accuracy" in report.lower()
    assert "<svg" in report
    assert "SHA-256" in report
