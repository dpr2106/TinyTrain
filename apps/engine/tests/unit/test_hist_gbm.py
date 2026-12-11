from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification, make_regression
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from leanml_engine.models.hist_gbm import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from leanml_engine.preprocess.builders import build_preprocessor


def _binary() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    features, target = make_classification(
        n_samples=400,
        n_features=8,
        n_informative=5,
        n_redundant=0,
        random_state=1,
    )
    return train_test_split(features, target, test_size=0.25, random_state=0, stratify=target)


def test_binary_classification_beats_majority() -> None:
    x_train, x_test, y_train, y_test = _binary()
    model = HistGradientBoostingClassifier(
        max_iter=60, max_depth=3, min_samples_leaf=5, random_state=0
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    majority = max(np.mean(y_test == 0), np.mean(y_test == 1))
    assert accuracy_score(y_test, predictions) > majority
    assert accuracy_score(y_test, predictions) >= 0.72


def test_multiclass_probabilities_are_valid() -> None:
    features, target = make_classification(
        n_samples=400,
        n_features=8,
        n_informative=5,
        n_redundant=0,
        n_classes=3,
        random_state=2,
    )
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.25, random_state=0, stratify=target
    )
    model = HistGradientBoostingClassifier(
        max_iter=60, max_depth=3, min_samples_leaf=5, random_state=0
    )
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)
    assert probabilities.shape == (x_test.shape[0], 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert accuracy_score(y_test, model.predict(x_test)) >= 0.7


def test_regression_learns_signal() -> None:
    features, target = make_regression(
        n_samples=400, n_features=8, n_informative=5, noise=10.0, random_state=3
    )
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.25, random_state=0
    )
    model = HistGradientBoostingRegressor(
        max_iter=100, max_depth=3, min_samples_leaf=5, random_state=0
    )
    model.fit(x_train, y_train)
    assert r2_score(y_test, model.predict(x_test)) >= 0.7


def test_training_is_deterministic() -> None:
    x_train, x_test, y_train, _ = _binary()
    first = HistGradientBoostingClassifier(max_iter=30, min_samples_leaf=5, random_state=7)
    second = HistGradientBoostingClassifier(max_iter=30, min_samples_leaf=5, random_state=7)
    first.fit(x_train, y_train)
    second.fit(x_train, y_train)
    assert np.array_equal(first.predict(x_test), second.predict(x_test))


def test_feature_importances_are_normalized() -> None:
    x_train, _, y_train, _ = _binary()
    model = HistGradientBoostingClassifier(max_iter=40, min_samples_leaf=5, random_state=0)
    model.fit(x_train, y_train)
    assert model.feature_importances_.shape == (x_train.shape[1],)
    assert model.feature_importances_.sum() == pytest.approx(1.0)


def test_clone_and_set_params_roundtrip() -> None:
    model = HistGradientBoostingClassifier(max_iter=10, max_depth=2, random_state=1)
    params = clone(model).get_params()
    assert params["max_iter"] == 10
    assert params["max_depth"] == 2
    model.set_params(max_iter=25)
    assert model.get_params()["max_iter"] == 25


def test_works_inside_preprocessing_pipeline() -> None:
    frame = pd.DataFrame(
        {
            "height": [1.7, 1.8, np.nan, 1.6, 1.75, 1.9, 1.55, 1.82],
            "color": ["red", "blue", "red", "green", "blue", "red", "green", "blue"],
            "label": ["a", "b", "a", "b", "a", "b", "a", "b"],
        }
    )
    pipeline = Pipeline(
        [
            ("preprocess", build_preprocessor(frame[["height", "color"]])),
            ("model", HistGradientBoostingClassifier(max_iter=20, min_samples_leaf=1)),
        ]
    )
    pipeline.fit(frame[["height", "color"]], frame["label"])
    predictions = pipeline.predict(frame[["height", "color"]])
    assert set(predictions) <= {"a", "b"}
