"""Benchmark the from-scratch histogram gradient boosting against reference libraries.

Runs on small, built-in sklearn datasets so it is fully offline and reproducible:

    uv run --project apps/engine python scripts/benchmark_hist_gbm.py

XGBoost and LightGBM are included automatically when installed; otherwise they are
skipped. Pass ``--out docs/from-scratch-gbm-results.md`` to write a markdown table.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from leanml_engine.models.hist_gbm import (
    HistGradientBoostingClassifier as ScratchClassifier,
)
from leanml_engine.models.hist_gbm import (
    HistGradientBoostingRegressor as ScratchRegressor,
)
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, load_wine
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split


@dataclass
class Result:
    dataset: str
    task: str
    model: str
    score: float
    fit_seconds: float
    predict_seconds: float


PARAMS: dict[str, Any] = {
    "max_iter": 100,
    "max_depth": 3,
    "learning_rate": 0.1,
    "min_samples_leaf": 10,
    "random_state": 0,
}


def optional_models(task: str) -> list[tuple[str, Callable[[], Any]]]:
    models: list[tuple[str, Callable[[], Any]]] = []
    try:
        import xgboost  # type: ignore[import-not-found]

        if task == "classification":
            models.append(
                (
                    "xgboost",
                    lambda: xgboost.XGBClassifier(
                        n_estimators=100, max_depth=3, learning_rate=0.1, verbosity=0
                    ),
                )
            )
        else:
            models.append(
                (
                    "xgboost",
                    lambda: xgboost.XGBRegressor(
                        n_estimators=100, max_depth=3, learning_rate=0.1, verbosity=0
                    ),
                )
            )
    except ImportError:
        pass
    try:
        import lightgbm  # type: ignore[import-not-found]

        if task == "classification":
            models.append(
                (
                    "lightgbm",
                    lambda: lightgbm.LGBMClassifier(
                        n_estimators=100, max_depth=3, learning_rate=0.1, verbose=-1
                    ),
                )
            )
        else:
            models.append(
                (
                    "lightgbm",
                    lambda: lightgbm.LGBMRegressor(
                        n_estimators=100, max_depth=3, learning_rate=0.1, verbose=-1
                    ),
                )
            )
    except ImportError:
        pass
    return models


def evaluate(
    name: str,
    task: str,
    x_train: Any,
    x_test: Any,
    y_train: Any,
    y_test: Any,
    label: str,
    build: Callable[[], Any],
) -> Result:
    model = build()
    started = time.perf_counter()
    model.fit(x_train, y_train)
    fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    predictions = model.predict(x_test)
    predict_seconds = time.perf_counter() - started
    score = (
        accuracy_score(y_test, predictions)
        if task == "classification"
        else r2_score(y_test, predictions)
    )
    return Result(name, task, label, float(score), fit_seconds, predict_seconds)


def classification_case(name: str, loader: Callable[[], Any]) -> list[Result]:
    data = loader()
    x_train, x_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.3, random_state=0, stratify=data.target
    )
    cases: list[tuple[str, Callable[[], Any]]] = [
        ("scratch", lambda: ScratchClassifier(**PARAMS)),
        ("sklearn", lambda: HistGradientBoostingClassifier(**PARAMS)),
    ]
    cases.extend(optional_models("classification"))
    return [
        evaluate(name, "classification", x_train, x_test, y_train, y_test, label, build)
        for label, build in cases
    ]


def regression_case(name: str, loader: Callable[[], Any]) -> list[Result]:
    data = loader()
    x_train, x_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.3, random_state=0
    )
    cases: list[tuple[str, Callable[[], Any]]] = [
        ("scratch", lambda: ScratchRegressor(**PARAMS)),
        ("sklearn", lambda: HistGradientBoostingRegressor(**PARAMS)),
    ]
    cases.extend(optional_models("regression"))
    return [
        evaluate(name, "regression", x_train, x_test, y_train, y_test, label, build)
        for label, build in cases
    ]


def to_markdown(results: list[Result]) -> str:
    lines = [
        "| dataset | task | model | score | fit (s) | predict (s) |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for result in results:
        lines.append(
            f"| {result.dataset} | {result.task} | {result.model} | "
            f"{result.score:.4f} | {result.fit_seconds:.3f} | {result.predict_seconds:.4f} |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    results: list[Result] = []
    results.extend(classification_case("iris", load_iris))
    results.extend(classification_case("breast_cancer", load_breast_cancer))
    results.extend(classification_case("wine", load_wine))
    results.extend(regression_case("diabetes", load_diabetes))

    table = to_markdown(results)
    print(table)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(table + "\n", encoding="utf-8")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
