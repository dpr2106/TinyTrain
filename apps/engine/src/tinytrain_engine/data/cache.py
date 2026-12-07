"""CSV → typed Parquet cache.

CSV is an import format, not a training format. We fingerprint the source file and
write a compressed, typed Parquet copy once, then reuse it on subsequent runs.
Large files are parsed in bounded chunks so peak memory does not scale with CSV
size during ingest.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..errors import DatasetEmpty, DatasetNotFound, DatasetParseError
from .csv_loader import (
    SENTINELS,
    detect_delimiter,
    detect_encoding,
    header_names,
    load_csv,
)

CACHE_ENV = "TINYTRAIN_CACHE_DIR"
STREAM_THRESHOLD_BYTES = 32 * 1024 * 1024
CHUNK_ROWS = 100_000

_READ_OPTIONS: dict[str, Any] = {
    "na_values": SENTINELS,
    "keep_default_na": True,
    "index_col": False,
    "low_memory": False,
}

_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[Path, threading.Lock] = {}


def _thread_lock_for(path: Path) -> threading.Lock:
    resolved = path.resolve()
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _THREAD_LOCKS[resolved] = lock
        return lock


@contextmanager
def _cache_lock(parquet_path: Path, timeout_seconds: float = 60.0) -> Iterator[None]:
    lock_path = parquet_path.with_suffix(".lock")
    thread_lock = _thread_lock_for(lock_path)
    with thread_lock:
        with lock_path.open("a+b") as handle:
            if lock_path.stat().st_size == 0:
                handle.write(b"\0")
                handle.flush()
            if sys.platform == "win32":
                import msvcrt

                deadline = time.monotonic() + timeout_seconds
                while True:
                    handle.seek(0)
                    try:
                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise
                        time.sleep(0.05)
                try:
                    yield
                finally:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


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


def _kind(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "bool"
    if pd.api.types.is_integer_dtype(series):
        return "int"
    if pd.api.types.is_float_dtype(series):
        return "float"
    return "object"


def _promote(current: str | None, incoming: str) -> str:
    if current is None:
        return incoming
    if current == incoming:
        return current
    if current in {"int", "float"} and incoming in {"int", "float"}:
        return "float"
    if {current, incoming} == {"bool", "int"}:
        return "int"
    return "object"


_DTYPES = {"bool": "bool", "int": "int64", "float": "float64", "object": "object"}


def _read_chunks(path: Path, encoding: str, delimiter: str, **kwargs: Any) -> Any:
    try:
        return pd.read_csv(
            path,
            encoding=encoding,
            sep=delimiter,
            chunksize=CHUNK_ROWS,
            **_READ_OPTIONS,
            **kwargs,
        )
    except pd.errors.EmptyDataError as exc:
        raise DatasetEmpty(f"dataset is empty: {path}") from exc
    except pd.errors.ParserError as exc:
        raise DatasetParseError(f"could not parse CSV: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise DatasetParseError(f"could not decode CSV: {exc}") from exc


def _infer_stream(
    path: Path, encoding: str, delimiter: str, columns: list[str]
) -> tuple[list[str], dict[str, str], int]:
    kinds: dict[str, str | None] = {name: None for name in columns}
    rows = 0
    reader = _read_chunks(path, encoding, delimiter, names=columns, header=0)
    try:
        for chunk in reader:
            chunk.columns = columns
            rows += int(len(chunk))
            for name in columns:
                kinds[name] = _promote(kinds[name], _kind(chunk[name]))
    except pd.errors.ParserError as exc:
        raise DatasetParseError(f"could not parse CSV: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise DatasetParseError(f"could not decode CSV: {exc}") from exc
    if rows == 0:
        return [], {}, 0
    return columns, {name: kind or "object" for name, kind in kinds.items()}, rows


def _stream_to_parquet(
    path: Path,
    target: Path,
    columns: list[str],
    kinds: dict[str, str],
    encoding: str,
    delimiter: str,
) -> int:
    reader = _read_chunks(
        path,
        encoding,
        delimiter,
        names=columns,
        header=0,
        dtype={name: _DTYPES[kinds[name]] for name in columns},
    )
    writer: pq.ParquetWriter | None = None
    rows = 0
    try:
        for chunk in reader:
            chunk.columns = columns
            table = pa.Table.from_pandas(chunk, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(target, table.schema, compression="zstd")
            elif table.schema != writer.schema:
                table = table.cast(writer.schema)
            writer.write_table(table)
            rows += int(len(chunk))
    except (pa.ArrowException, ValueError) as exc:
        raise DatasetParseError(f"could not convert CSV to Parquet: {exc}") from exc
    finally:
        if writer is not None:
            writer.close()
    return rows


def _write_frame_parquet(frame: pd.DataFrame, target: Path) -> None:
    frame.to_parquet(target, engine="pyarrow", compression="zstd", index=False)


def _temp_path(target: Path) -> Path:
    descriptor, name = tempfile.mkstemp(
        prefix=f".{target.stem}-", suffix=".tmp", dir=target.parent
    )
    os.close(descriptor)
    return Path(name)


def _write_meta(
    meta_path: Path,
    csv_path: Path,
    rows: int,
    columns: list[str],
) -> None:
    stat = csv_path.stat()
    meta = {
        "source": str(csv_path.resolve()),
        "size": stat.st_size,
        "mtimeNs": stat.st_mtime_ns,
        "rows": rows,
        "columns": columns,
        "createdAt": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    temporary = _temp_path(meta_path)
    try:
        temporary.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        temporary.replace(meta_path)
    finally:
        temporary.unlink(missing_ok=True)


def _build_cache(
    csv_path: Path,
    parquet_path: Path,
    meta_path: Path,
    stream_threshold: int,
) -> None:
    temp_path = _temp_path(parquet_path)
    size = csv_path.stat().st_size
    rows: int
    columns: list[str]

    streamed = False
    if size >= stream_threshold:
        encoding = detect_encoding(csv_path)
        delimiter = detect_delimiter(csv_path, encoding)
        columns = header_names(csv_path, encoding, delimiter)
        columns, kinds, rows = _infer_stream(csv_path, encoding, delimiter, columns)
        if columns and rows > 0:
            try:
                _stream_to_parquet(csv_path, temp_path, columns, kinds, encoding, delimiter)
                streamed = True
            except DatasetParseError:
                temp_path.unlink(missing_ok=True)
        else:
            columns, rows = [], 0

    if not streamed:
        frame = load_csv(csv_path)
        rows = int(len(frame))
        columns = [str(column) for column in frame.columns]
        _write_frame_parquet(frame, temp_path)

    try:
        temp_path.replace(parquet_path)
    finally:
        temp_path.unlink(missing_ok=True)
    _write_meta(meta_path, csv_path, rows, columns)


def _cache_is_valid(parquet_path: Path, meta_path: Path) -> bool:
    if not (parquet_path.exists() and meta_path.exists()):
        return False
    try:
        pq.ParquetFile(parquet_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return isinstance(meta, dict) and "rows" in meta and "columns" in meta
    except Exception:  # noqa: BLE001 - rebuild corrupt/incomplete caches
        return False


def ensure_parquet(
    path: str | Path,
    cache_dir: str | Path | None = None,
    *,
    stream_threshold: int | None = None,
) -> Path:
    """Return a valid Parquet cache path, building it if needed."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise DatasetNotFound(f"CSV not found: {csv_path}")

    directory = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    directory.mkdir(parents=True, exist_ok=True)
    parquet_path = directory / f"{csv_path.stem}-{_cache_key(csv_path)}.parquet"
    meta_path = parquet_path.with_suffix(".meta.json")

    if _cache_is_valid(parquet_path, meta_path):
        return parquet_path

    threshold = (
        STREAM_THRESHOLD_BYTES if stream_threshold is None else int(stream_threshold)
    )
    with _cache_lock(parquet_path):
        if _cache_is_valid(parquet_path, meta_path):
            return parquet_path
        parquet_path.unlink(missing_ok=True)
        meta_path.unlink(missing_ok=True)
        _build_cache(csv_path, parquet_path, meta_path, threshold)
    return parquet_path


def load_dataset(
    path: str | Path,
    cache_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, Path]:
    """Return the dataset frame and the Parquet path backing it."""
    parquet_path = ensure_parquet(path, cache_dir)
    try:
        return pd.read_parquet(parquet_path), parquet_path
    except Exception as exc:  # noqa: BLE001 - rebuild unreadable caches once
        parquet_path.unlink(missing_ok=True)
        parquet_path.with_suffix(".meta.json").unlink(missing_ok=True)
        rebuilt = ensure_parquet(path, cache_dir)
        try:
            return pd.read_parquet(rebuilt), rebuilt
        except Exception as retry_exc:  # noqa: BLE001
            raise DatasetParseError(
                f"could not read cached dataset: {retry_exc}"
            ) from exc
