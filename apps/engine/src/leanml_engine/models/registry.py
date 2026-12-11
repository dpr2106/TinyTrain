"""Model registry for V1 (scikit-learn only).

Each entry hides estimator construction behind a factory so that V1.1 providers
(LightGBM, XGBoost) and a V2 Torch-CPU provider can be added without touching the
training orchestrator or the UI.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge

from ..errors import IncompatibleModel, InvalidRequest
from .hist_gbm import (
    HistGradientBoostingClassifier as ScratchHistGradientBoostingClassifier,
)
from .hist_gbm import (
    HistGradientBoostingRegressor as ScratchHistGradientBoostingRegressor,
)

Task = str


@dataclass(frozen=True)
class ModelSpec:
    id: str
    task: Task
    label: str
    scale: bool
    factory: Callable[[int], Any]
    tuning_space: dict[str, list[Any]] | None = None
    supports_class_weight: bool = False


MODELS: dict[str, ModelSpec] = {
    "logistic_regression": ModelSpec(
        id="logistic_regression",
        task="classification",
        label="Logistic Regression",
        scale=True,
        factory=lambda seed: LogisticRegression(max_iter=1000, random_state=seed),
        tuning_space={"model__C": [0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0]},
        supports_class_weight=True,
    ),
    "random_forest_classifier": ModelSpec(
        id="random_forest_classifier",
        task="classification",
        label="Random Forest (classification)",
        scale=False,
        factory=lambda seed: RandomForestClassifier(
            n_estimators=200, n_jobs=1, random_state=seed
        ),
        tuning_space={
            "model__n_estimators": [100, 200, 400],
            "model__max_depth": [None, 8, 16, 32],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": [None, "sqrt", "log2"],
        },
        supports_class_weight=True,
    ),
    "hist_gradient_boosting_classifier": ModelSpec(
        id="hist_gradient_boosting_classifier",
        task="classification",
        label="Histogram Gradient Boosting (classification)",
        scale=False,
        factory=lambda seed: HistGradientBoostingClassifier(random_state=seed),
        tuning_space={
            "model__learning_rate": [0.03, 0.06, 0.1, 0.2],
            "model__max_iter": [100, 200, 400],
            "model__max_leaf_nodes": [15, 31, 63],
            "model__l2_regularization": [0.0, 0.1, 1.0],
        },
        supports_class_weight=True,
    ),
    "scratch_hist_gradient_boosting_classifier": ModelSpec(
        id="scratch_hist_gradient_boosting_classifier",
        task="classification",
        label="Histogram GB (from scratch)",
        scale=False,
        factory=lambda seed: ScratchHistGradientBoostingClassifier(
            max_iter=120, max_depth=3, learning_rate=0.1, random_state=seed
        ),
        tuning_space={
            "model__learning_rate": [0.05, 0.1, 0.2],
            "model__max_iter": [80, 120, 200],
            "model__max_depth": [2, 3, 4],
            "model__l2_regularization": [0.0, 0.1, 1.0],
        },
    ),
    "scratch_hist_gradient_boosting_regressor": ModelSpec(
        id="scratch_hist_gradient_boosting_regressor",
        task="regression",
        label="Histogram GB (from scratch)",
        scale=False,
        factory=lambda seed: ScratchHistGradientBoostingRegressor(
            max_iter=120, max_depth=3, learning_rate=0.1, random_state=seed
        ),
        tuning_space={
            "model__learning_rate": [0.05, 0.1, 0.2],
            "model__max_iter": [80, 120, 200],
            "model__max_depth": [2, 3, 4],
            "model__l2_regularization": [0.0, 0.1, 1.0],
        },
    ),
    "ridge_regression": ModelSpec(
        id="ridge_regression",
        task="regression",
        label="Ridge Regression",
        scale=True,
        factory=lambda seed: Ridge(random_state=seed),
        tuning_space={"model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]},
    ),
    "random_forest_regressor": ModelSpec(
        id="random_forest_regressor",
        task="regression",
        label="Random Forest (regression)",
        scale=False,
        factory=lambda seed: RandomForestRegressor(
            n_estimators=200, n_jobs=1, random_state=seed
        ),
        tuning_space={
            "model__n_estimators": [100, 200, 400],
            "model__max_depth": [None, 8, 16, 32],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": [None, "sqrt", 1.0],
        },
    ),
    "hist_gradient_boosting_regressor": ModelSpec(
        id="hist_gradient_boosting_regressor",
        task="regression",
        label="Histogram Gradient Boosting (regression)",
        scale=False,
        factory=lambda seed: HistGradientBoostingRegressor(random_state=seed),
        tuning_space={
            "model__learning_rate": [0.03, 0.06, 0.1, 0.2],
            "model__max_iter": [100, 200, 400],
            "model__max_leaf_nodes": [15, 31, 63],
            "model__l2_regularization": [0.0, 0.1, 1.0],
        },
    ),
}


def models_for_task(task: Task) -> list[ModelSpec]:
    return [spec for spec in MODELS.values() if spec.task == task]


def resolve_model(task: Task, model_id: str) -> ModelSpec:
    if model_id in {"", "auto"}:
        chosen = (
            "hist_gradient_boosting_classifier"
            if task == "classification"
            else "hist_gradient_boosting_regressor"
        )
        return MODELS[chosen]
    spec = MODELS.get(model_id)
    if spec is None:
        raise InvalidRequest(f"unknown model: {model_id}")
    if spec.task != task:
        raise IncompatibleModel(f"model {model_id} does not support task {task}")
    return spec
