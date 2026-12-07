from __future__ import annotations

from pathlib import Path

import pandas as pd

from tinytrain_engine.data import cache
from tinytrain_engine.data.schema import preview_parquet, profile_parquet


def _write_large_csv(path: Path) -> None:
    rows = []
    for value in range(300):
        number = value if value < 150 else float(value) + 0.5
        rows.append({"value": number, "missing": "", "name": f"n{value % 5}"})
    frame = pd.DataFrame(rows)
    frame.loc[200:, "missing"] = None
    frame.loc[200:210, "missing"] = "1"
    frame.to_csv(path, index=False)


def test_streaming_cache_handles_dtype_promotion(
    tmp_path: Path, monkeypatch
) -> None:
    csv_path = tmp_path / "large.csv"
    _write_large_csv(csv_path)
    monkeypatch.setattr(cache, "STREAM_THRESHOLD_BYTES", 0)
    monkeypatch.setattr(cache, "CHUNK_ROWS", 40)

    parquet_path = cache.ensure_parquet(csv_path, cache_dir=tmp_path / "cache")
    assert parquet_path.exists()

    frame, loaded_path = cache.load_dataset(csv_path, cache_dir=tmp_path / "cache")
    assert loaded_path == parquet_path
    assert len(frame) == 300
    assert pd.api.types.is_float_dtype(frame["value"])
    assert frame["missing"].isna().sum() == 289

    profile = profile_parquet(parquet_path)
    assert profile["rows"] == 300
    assert profile["columnCount"] == 3
    assert profile["missingCells"] == 289

    preview = preview_parquet(parquet_path, 5)
    assert len(preview["rows"]) == 5
    assert preview["truncated"] is True
    assert preview["columns"] == ["value", "missing", "name"]
