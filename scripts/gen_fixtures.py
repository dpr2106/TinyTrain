"""Generate small, license-clean fixture datasets for demos and tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, make_classification, make_regression

OUT = Path(__file__).resolve().parents[1] / "fixtures" / "datasets"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    iris = load_iris(as_frame=True)
    iris_df = iris.frame.drop(columns=["target"]).copy()
    iris_df["species"] = [str(name) for name in iris.target_names[iris.target]]
    iris_df.to_csv(OUT / "iris.csv", index=False)

    feature_cols = [f"f{i}" for i in range(6)]

    x_clf, y_clf = make_classification(
        n_samples=300,
        n_features=6,
        n_informative=4,
        n_redundant=0,
        n_classes=2,
        class_sep=1.2,
        random_state=42,
    )
    clf_df = pd.DataFrame(x_clf, columns=feature_cols)
    rng = np.random.default_rng(7)
    clf_df["region"] = rng.choice(["north", "south", "east", "west"], size=len(clf_df))
    clf_df["label"] = np.where(y_clf == 1, "yes", "no")
    clf_df.to_csv(OUT / "synth_clf.csv", index=False)

    x_reg, y_reg = make_regression(
        n_samples=300,
        n_features=6,
        n_informative=4,
        noise=5.0,
        random_state=42,
    )
    reg_df = pd.DataFrame(x_reg, columns=feature_cols)
    reg_df["target"] = y_reg
    reg_df.to_csv(OUT / "synth_reg.csv", index=False)

    print(f"Wrote fixtures to {OUT}")


if __name__ == "__main__":
    main()
