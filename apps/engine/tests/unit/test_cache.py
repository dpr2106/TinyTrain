from __future__ import annotations

from pathlib import Path

import pandas as pd

from tinytrain_engine.data import cache


def test_load_dataset_writes_parquet_and_reuses_cache(
    tmp_path: Path, monkeypatch
) -> None:
    csv_path = tmp_path / "data.csv"
    pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"], "y": [0, 1, 0]}).to_csv(
        csv_path, index=False
    )
    cache_dir = tmp_path / "cache"

    frame, parquet_path = cache.load_dataset(csv_path, cache_dir=cache_dir)
    assert parquet_path.exists()
    assert len(frame) == 3

    calls = {"count": 0}
    real_loader = cache.load_csv

    def tracking_loader(path: Path) -> pd.DataFrame:
        calls["count"] += 1
        return real_loader(path)

    monkeypatch.setattr(cache, "load_csv", tracking_loader)
    second_frame, second_parquet = cache.load_dataset(csv_path, cache_dir=cache_dir)

    assert second_parquet == parquet_path
    assert calls["count"] == 0
    assert len(second_frame) == 3


def test_cache_invalidates_when_source_changes(tmp_path: Path) -> None:
    csv_path = tmp_path / "data.csv"
    pd.DataFrame({"a": [1, 2, 3], "y": [0, 1, 0]}).to_csv(csv_path, index=False)
    cache_dir = tmp_path / "cache"

    first_frame, first_parquet = cache.load_dataset(csv_path, cache_dir=cache_dir)

    expanded = pd.read_csv(csv_path)
    expanded.loc[len(expanded)] = [4, 1]
    expanded.to_csv(csv_path, index=False)

    second_frame, second_parquet = cache.load_dataset(csv_path, cache_dir=cache_dir)

    assert second_parquet != first_parquet
    assert len(second_frame) == len(first_frame) + 1
