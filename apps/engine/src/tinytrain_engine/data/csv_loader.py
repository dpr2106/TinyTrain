"""CSV loading with encoding and delimiter detection."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import pandas as pd

from ..errors import DatasetEmpty, DatasetNotFound, DatasetParseError

SENTINELS = ["", "NA", "NULL", "NaN", "nan", "N/A", "-", "?"]
_ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")
_DELIMITERS = ",;\t|"


def detect_encoding(path: Path) -> str:
    raw = path.read_bytes()[:65536]
    for encoding in _ENCODINGS:
        try:
            raw.decode(encoding)
        except UnicodeDecodeError:
            continue
        return encoding
    return "latin-1"


def detect_delimiter(path: Path, encoding: str) -> str:
    sample = path.read_text(encoding=encoding, errors="replace")[:65536]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def load_csv(path: str | Path) -> pd.DataFrame:
    resolved = Path(path)
    if not resolved.exists():
        raise DatasetNotFound(f"CSV not found: {resolved}")
    encoding = detect_encoding(resolved)
    delimiter = detect_delimiter(resolved, encoding)
    try:
        frame = pd.read_csv(
            resolved,
            encoding=encoding,
            sep=delimiter,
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

    cleaned = [str(column).strip() for column in frame.columns]
    duplicates = sorted(
        name for name, count in Counter(cleaned).items() if count > 1
    )
    if duplicates:
        raise DatasetParseError(
            f"duplicate column names after trimming: {duplicates}"
        )
    frame.columns = cleaned
    return frame
