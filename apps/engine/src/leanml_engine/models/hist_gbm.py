"""From-scratch histogram gradient boosting (CPU, NumPy only).

This module implements the core of modern gradient-boosted trees (the family that
XGBoost/LightGBM/sklearn's ``HistGradientBoosting*`` belong to) without delegating the
algorithm to a library:

* quantile binning of continuous features (at most ``max_bins`` buckets per feature),
* histogram-based split finding over those bins,
* second-order (Newton) leaf values with L2 regularization and a minimum-gain threshold,
* binary log-loss, multiclass softmax, and squared-error objectives.

Missing values are expected to be handled upstream by the preprocessing pipeline
(median/most-frequent imputation), matching how LeanML builds its pipelines.

The estimators implement the small scikit-learn API surface the rest of the engine needs
(``fit``/``predict``/``predict_proba``/``get_params``/``set_params``) so they can drop into
a ``Pipeline`` and be tuned like any other model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

EPS = 1e-12


@dataclass(frozen=True)
class _Params:
    max_iter: int
    learning_rate: float
    max_depth: int
    max_bins: int
    min_samples_leaf: int
    l2_regularization: float
    min_gain_to_split: float
    max_features: float


class _Binner:
    """Quantile binner fitted on a numeric feature matrix."""

    def __init__(self, max_bins: int) -> None:
        self.max_bins = max(2, int(max_bins))
        self.edges: list[np.ndarray] = []

    def fit(self, x: np.ndarray) -> _Binner:
        self.edges = []
        for column in range(x.shape[1]):
            values = x[:, column]
            values = values[np.isfinite(values)]
            if values.size == 0:
                self.edges.append(np.empty(0, dtype=float))
                continue
            unique = np.unique(values)
            if unique.size <= self.max_bins:
                edges = unique[:-1]
            else:
                quantiles = np.linspace(0.0, 1.0, self.max_bins + 1)[1:-1]
                edges = np.unique(np.quantile(values, quantiles))
            self.edges.append(edges.astype(float))
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        bins = np.zeros((x.shape[0], len(self.edges)), dtype=np.int32)
        for column, edges in enumerate(self.edges):
            if edges.size:
                bins[:, column] = np.searchsorted(edges, x[:, column], side="left")
        return bins

    @property
    def n_bins(self) -> list[int]:
        return [int(edges.size) + 1 for edges in self.edges]


class _Tree:
    """A single regression tree stored as flat arrays for cheap traversal."""

    def __init__(self) -> None:
        self.feature: list[int] = []
        self.threshold: list[int] = []
        self.left: list[int] = []
        self.right: list[int] = []
        self.value: list[float] = []
        self.leaf: list[bool] = []

    def add_node(self) -> int:
        index = len(self.value)
        self.feature.append(-1)
        self.threshold.append(-1)
        self.left.append(-1)
        self.right.append(-1)
        self.value.append(0.0)
        self.leaf.append(True)
        return index

    def apply(self, bins: np.ndarray) -> np.ndarray:
        output = np.zeros(bins.shape[0], dtype=float)
        stack: list[tuple[int, np.ndarray]] = [(0, np.arange(bins.shape[0]))]
        while stack:
            node, indices = stack.pop()
            if indices.size == 0:
                continue
            if self.leaf[node]:
                output[indices] = self.value[node]
                continue
            feature = self.feature[node]
            go_left = bins[indices, feature] <= self.threshold[node]
            stack.append((self.left[node], indices[go_left]))
            stack.append((self.right[node], indices[~go_left]))
        return output


def _sigmoid(raw: np.ndarray) -> np.ndarray:
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(raw, -35.0, 35.0))))


def _softmax(raw: np.ndarray) -> np.ndarray:
    shifted = raw - raw.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return np.asarray(exp / exp.sum(axis=1, keepdims=True))


class _Booster:
    """Shared boosting engine for classification and regression."""

    def __init__(self, task: str, params: _Params, seed: int) -> None:
        self.task = task
        self.params = params
        self.seed = seed
        self.binner = _Binner(params.max_bins)
        self.trees: list[list[_Tree]] = []
        self.classes_: np.ndarray = np.empty(0)
        self.init_: float | np.ndarray = 0.0
        self.n_features_: int = 0
        self.feature_gain: np.ndarray = np.empty(0)

    def fit(self, x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> None:
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        self.n_features_ = x.shape[1]
        bins = self.binner.fit(x).transform(x)
        self.feature_gain = np.zeros(x.shape[1], dtype=float)
        rng = np.random.default_rng(self.seed)
        weights = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
        if self.task == "classification":
            self._fit_classification(bins, np.asarray(y), rng, weights)
        else:
            self._fit_regression(bins, np.asarray(y, dtype=float), rng, weights)

    def predict_raw(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        bins = self.binner.transform(x)
        if self.task == "regression":
            raw = np.full(bins.shape[0], float(self.init_), dtype=float)
            for tree in self.trees[0]:
                raw += self.params.learning_rate * tree.apply(bins)
            return raw
        if self.trees and len(self.trees) == 1:
            raw = np.full(bins.shape[0], float(self.init_), dtype=float)
            for tree in self.trees[0]:
                raw += self.params.learning_rate * tree.apply(bins)
            return raw
        init = np.asarray(self.init_, dtype=float)
        raw = np.tile(init, (bins.shape[0], 1))
        for class_index, class_trees in enumerate(self.trees):
            for tree in class_trees:
                raw[:, class_index] += self.params.learning_rate * tree.apply(bins)
        return raw

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        raw = self.predict_raw(x)
        if len(self.trees) == 1:
            positive = _sigmoid(raw)
            return np.column_stack([1.0 - positive, positive])
        return _softmax(raw)

    def importances(self) -> np.ndarray:
        total = float(self.feature_gain.sum())
        if total <= EPS:
            return np.zeros_like(self.feature_gain)
        return self.feature_gain / total

    def _fit_regression(
        self,
        bins: np.ndarray,
        y: np.ndarray,
        rng: np.random.Generator,
        weights: np.ndarray | None,
    ) -> None:
        self.init_ = float(np.average(y, weights=weights))
        raw = np.full(y.shape[0], self.init_, dtype=float)
        trees: list[_Tree] = []
        for _ in range(self.params.max_iter):
            residual = raw - y
            g = residual if weights is None else residual * weights
            h = np.ones_like(y) if weights is None else weights.copy()
            tree = self._build_tree(bins, g, h, rng)
            raw += self.params.learning_rate * tree.apply(bins)
            trees.append(tree)
        self.trees = [trees]

    def _fit_classification(
        self,
        bins: np.ndarray,
        y: np.ndarray,
        rng: np.random.Generator,
        weights: np.ndarray | None,
    ) -> None:
        self.classes_, encoded = np.unique(y, return_inverse=True)
        n_classes = int(self.classes_.size)
        if n_classes < 2:
            raise ValueError("classification needs at least two classes")
        if n_classes == 2:
            self._fit_binary(bins, encoded.astype(float), rng, weights)
        else:
            self._fit_multiclass(bins, encoded, n_classes, rng, weights)

    def _fit_binary(
        self,
        bins: np.ndarray,
        y: np.ndarray,
        rng: np.random.Generator,
        weights: np.ndarray | None,
    ) -> None:
        prior = float(np.average(y, weights=weights))
        prior = min(max(prior, EPS), 1.0 - EPS)
        self.init_ = float(np.log(prior / (1.0 - prior)))
        raw = np.full(y.shape[0], self.init_, dtype=float)
        trees: list[_Tree] = []
        for _ in range(self.params.max_iter):
            probability = _sigmoid(raw)
            g = probability - y
            h = probability * (1.0 - probability)
            if weights is not None:
                g = g * weights
                h = h * weights
            tree = self._build_tree(bins, g, h, rng)
            raw += self.params.learning_rate * tree.apply(bins)
            trees.append(tree)
        self.trees = [trees]

    def _fit_multiclass(
        self,
        bins: np.ndarray,
        y: np.ndarray,
        n_classes: int,
        rng: np.random.Generator,
        weights: np.ndarray | None,
    ) -> None:
        counts = np.bincount(y, minlength=n_classes).astype(float)
        prior = np.clip(counts / max(counts.sum(), EPS), EPS, None)
        init = np.log(prior)
        self.init_ = init
        raw = np.tile(init, (y.shape[0], 1))
        self.trees = [[] for _ in range(n_classes)]
        for _ in range(self.params.max_iter):
            probability = _softmax(raw)
            for class_index in range(n_classes):
                one_hot = (y == class_index).astype(float)
                g = probability[:, class_index] - one_hot
                h = probability[:, class_index] * (1.0 - probability[:, class_index])
                if weights is not None:
                    g = g * weights
                    h = h * weights
                tree = self._build_tree(bins, g, h, rng)
                raw[:, class_index] += self.params.learning_rate * tree.apply(bins)
                self.trees[class_index].append(tree)

    def _build_tree(
        self,
        bins: np.ndarray,
        g: np.ndarray,
        h: np.ndarray,
        rng: np.random.Generator,
    ) -> _Tree:
        params = self.params
        n_bins = self.binner.n_bins
        n_rows, n_features = bins.shape
        tree = _Tree()

        def build(indices: np.ndarray, depth: int) -> int:
            node = tree.add_node()
            total_g = float(g[indices].sum())
            total_h = float(h[indices].sum())
            tree.value[node] = -total_g / (total_h + params.l2_regularization)
            count = int(indices.size)
            if (
                depth >= params.max_depth
                or count < 2 * params.min_samples_leaf
                or total_h <= EPS
            ):
                return node

            if params.max_features < 1.0:
                selected = max(1, int(round(params.max_features * n_features)))
                features = rng.choice(n_features, size=min(selected, n_features), replace=False)
            else:
                features = np.arange(n_features)

            g_rows = g[indices]
            h_rows = h[indices]
            parent_score = total_g * total_g / (total_h + params.l2_regularization)
            best_gain = 0.0
            best_feature = -1
            best_threshold = -1

            for feature in features:
                feature = int(feature)
                column = bins[indices, feature]
                bins_here = n_bins[feature]
                grad = np.bincount(column, weights=g_rows, minlength=bins_here)
                hess = np.bincount(column, weights=h_rows, minlength=bins_here)
                cnt = np.bincount(column, minlength=bins_here).astype(float)
                left_g = np.cumsum(grad)[:-1]
                left_h = np.cumsum(hess)[:-1]
                left_n = np.cumsum(cnt)[:-1]
                right_g = total_g - left_g
                right_h = total_h - left_h
                right_n = count - left_n
                valid = (
                    (left_n >= params.min_samples_leaf)
                    & (right_n >= params.min_samples_leaf)
                    & (left_h > EPS)
                    & (right_h > EPS)
                )
                if not bool(valid.any()):
                    continue
                gain = 0.5 * (
                    left_g * left_g / np.maximum(left_h + params.l2_regularization, EPS)
                    + right_g * right_g / np.maximum(right_h + params.l2_regularization, EPS)
                    - parent_score
                ) - params.min_gain_to_split
                gain = np.where(valid, gain, -np.inf)
                index = int(np.argmax(gain))
                if float(gain[index]) > best_gain:
                    best_gain = float(gain[index])
                    best_feature = feature
                    best_threshold = index

            if best_feature < 0:
                return node

            self.feature_gain[best_feature] += best_gain
            tree.leaf[node] = False
            tree.feature[node] = best_feature
            tree.threshold[node] = best_threshold
            go_left = bins[indices, best_feature] <= best_threshold
            tree.left[node] = build(indices[go_left], depth + 1)
            tree.right[node] = build(indices[~go_left], depth + 1)
            return node

        build(np.arange(n_rows), 0)
        return tree


class _HistGBMBase:
    """Constructor/parameter surface shared by both estimators."""

    _task = ""

    def __init__(
        self,
        *,
        max_iter: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        max_bins: int = 255,
        min_samples_leaf: int = 20,
        l2_regularization: float = 0.0,
        min_gain_to_split: float = 0.0,
        max_features: float = 1.0,
        random_state: int | None = None,
    ) -> None:
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.max_bins = max_bins
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.min_gain_to_split = min_gain_to_split
        self.max_features = max_features
        self.random_state = random_state

    def _params(self) -> _Params:
        return _Params(
            max_iter=max(1, int(self.max_iter)),
            learning_rate=float(self.learning_rate),
            max_depth=max(0, int(self.max_depth)),
            max_bins=max(2, int(self.max_bins)),
            min_samples_leaf=max(1, int(self.min_samples_leaf)),
            l2_regularization=max(0.0, float(self.l2_regularization)),
            min_gain_to_split=max(0.0, float(self.min_gain_to_split)),
            max_features=min(1.0, max(EPS, float(self.max_features))),
        )

    def _fit(self, x: Any, y: Any, sample_weight: Any = None) -> _Booster:
        seed = 0 if self.random_state is None else int(self.random_state)
        weights = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
        booster = _Booster(self._task, self._params(), seed)
        booster.fit(np.asarray(x, dtype=float), np.asarray(y), weights)
        self._booster = booster
        self.n_features_in_ = booster.n_features_
        self.feature_importances_ = booster.importances()
        return booster


class HistGradientBoostingClassifier(ClassifierMixin, _HistGBMBase, BaseEstimator):  # type: ignore[misc]
    """Binary/multiclass histogram gradient boosting classifier (from scratch)."""

    _task = "classification"
    _estimator_type = "classifier"

    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> HistGradientBoostingClassifier:
        booster = self._fit(x, y, sample_weight)
        self.classes_ = booster.classes_
        return self

    def predict_proba(self, x: Any) -> np.ndarray:
        return self._booster.predict_proba(np.asarray(x, dtype=float))

    def predict(self, x: Any) -> np.ndarray:
        probabilities = self.predict_proba(x)
        return self.classes_[np.argmax(probabilities, axis=1)]


class HistGradientBoostingRegressor(RegressorMixin, _HistGBMBase, BaseEstimator):  # type: ignore[misc]
    """Squared-error histogram gradient boosting regressor (from scratch)."""

    _task = "regression"
    _estimator_type = "regressor"

    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> HistGradientBoostingRegressor:
        self._fit(x, y, sample_weight)
        return self

    def predict(self, x: Any) -> np.ndarray:
        return self._booster.predict_raw(np.asarray(x, dtype=float))
