"""CSV → typed Parquet cache.

CSV is an import format, not a training format. We fingerprint the source file and
write a compressed, typed Parquet copy once, then reuse it on subsequent runs.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from ..errors import DatasetNotFound
from .csv_loader import load_csv

CACHE_ENV = "TINYTRAIN_CACHE_DIR"


def default_cache_dir() -> Path:
    override = os.environ.get(CACHE_ENV)
    if override:
        return Path(override)
    local = os.environ.get("LOCALAPPDATA")
    base = Path(local) if local else Path.home() / ".cache"
    return base / "TinyTrain" / "cache"


def _fingerprint(path: Path) -> str:
    stat = path.stat()
    return f"{path.resolve()}::{stat.st_size}::{stat.st_mtime_ns}"


def _cache_key(path: Path) -> str:
    return hashlib.sha256(_fingerprint(path).encode("utf-8")).hexdigest()[:32]


def load_dataset(
    path: str | Path,
    cache_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, Path]:
    """Return the dataset frame and the Parquet path backing it."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise DatasetNotFound(f"CSV not found: {csv_path}")

    directory = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    directory.mkdir(parents=True, exist_ok=True)
    parquet_path = directory / f"{csv_path.stem}-{_cache_key(csv_path)}.parquet"
    meta_path = parquet_path.with_suffix(".meta.json")

    if parquet_path.exists() and meta_path.exists():
        try:
            return pd.read_parquet(parquet_path), parquet_path
        except Exception:  # noqa: BLE001 - rebuild corrupt/incompatible caches
            parquet_path.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)

    frame = load_csv(csv_path)
    temp_path = parquet_path.with_suffix(".parquet.tmp")
    frame.to_parquet(temp_path, engine="pyarrow", compression="zstd", index=False)
    temp_path.replace(parquet_path)

    stat = csv_path.stat()
    meta = {
        "source": str(csv_path.resolve()),
        "size": stat.st_size,
        "mtimeNs": stat.st_mtime_ns,
        "rows": int(len(frame)),
        "columns": [str(column) for column in frame.columns],
        "createdAt": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return frame, parquet_path
