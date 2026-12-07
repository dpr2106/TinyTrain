from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pytest

from tinytrain_engine.data import cache
from tinytrain_engine.data.csv_loader import detect_encoding
from tinytrain_engine.errors import DatasetParseError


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


def test_detect_encoding_handles_multibyte_boundary(tmp_path: Path) -> None:
    csv_path = tmp_path / "boundary.csv"
    prefix = b"text\n" + (b"a" * 65530)
    payload = prefix + "é".encode() + b"\n"
    csv_path.write_bytes(payload)
    assert detect_encoding(csv_path) == "utf-8-sig"


@pytest.mark.parametrize("header", ["a,a,y", "a, ,y"])
def test_rejects_duplicate_or_blank_headers(tmp_path: Path, header: str) -> None:
    csv_path = tmp_path / "bad.csv"
    csv_path.write_text(f"{header}\n1,2,0\n", encoding="utf-8")
    with pytest.raises(DatasetParseError):
        cache.ensure_parquet(csv_path, cache_dir=tmp_path / "cache", stream_threshold=0)


def test_concurrent_cache_builds_are_race_safe(tmp_path: Path) -> None:
    csv_path = tmp_path / "concurrent.csv"
    pd.DataFrame({"a": list(range(100)), "y": [index % 2 for index in range(100)]}).to_csv(
        csv_path, index=False
    )
    cache_dir = tmp_path / "cache"

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(
                lambda _: cache.ensure_parquet(csv_path, cache_dir=cache_dir), range(4)
            )
        )

    assert len(set(results)) == 1
    assert results[0].exists()
    assert results[0].with_suffix(".meta.json").exists()
