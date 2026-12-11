"""CSV loading with encoding and delimiter detection."""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from ..errors import DatasetEmpty, DatasetNotFound, DatasetParseError

SENTINELS = ["", "NA", "NULL", "NaN", "nan", "N/A", "-", "?"]
_ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")
_DELIMITERS = ",;\t|"


def detect_encoding(path: Path) -> str:
    chunk_size = 65536
    with path.open("rb") as handle:
        raw = handle.read(chunk_size)
    for encoding in _ENCODINGS:
        try:
            raw.decode(encoding)
            return encoding
        except UnicodeDecodeError as exc:
            if (
                len(raw) == chunk_size
                and exc.reason == "unexpected end of data"
                and exc.start > 0
            ):
                try:
                    raw[: exc.start].decode(encoding)
                    return encoding
                except UnicodeDecodeError:
                    continue
            continue
    return "latin-1"


def detect_delimiter(path: Path, encoding: str) -> str:
    with path.open("r", encoding=encoding, errors="replace") as handle:
        sample = handle.read(65536)
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def clean_columns(columns: Iterable[object]) -> list[str]:
    cleaned = [str(column).strip() for column in columns]
    if any(not name for name in cleaned):
        raise DatasetParseError("blank column name in CSV header")
    duplicates = sorted(name for name, count in Counter(cleaned).items() if count > 1)
    if duplicates:
        raise DatasetParseError(
            f"duplicate column names after trimming: {duplicates}"
        )
    return cleaned


def header_names(path: Path, encoding: str, delimiter: str) -> list[str]:
    with path.open("r", encoding=encoding, newline="") as handle:
        reader = csv.reader(handle, delimiter=delimiter)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise DatasetEmpty(f"dataset is empty: {path}") from exc
    return clean_columns(header)


def load_csv(path: str | Path) -> pd.DataFrame:
    resolved = Path(path)
    if not resolved.exists():
        raise DatasetNotFound(f"CSV not found: {resolved}")
    encoding = detect_encoding(resolved)
    delimiter = detect_delimiter(resolved, encoding)
    names = header_names(resolved, encoding, delimiter)
    try:
        frame = pd.read_csv(
            resolved,
            encoding=encoding,
            sep=delimiter,
            names=names,
            header=0,
            index_col=False,
            na_values=SENTINELS,
            keep_default_na=True,
            low_memory=False,
        )
    except pd.errors.EmptyDataError as exc:
        raise DatasetEmpty(f"dataset is empty: {resolved}") from exc
    except pd.errors.ParserError as exc:
        raise DatasetParseError(f"could not parse CSV: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise DatasetParseError(f"could not decode CSV: {exc}") from exc

    frame.columns = clean_columns(frame.columns)
    return frame
