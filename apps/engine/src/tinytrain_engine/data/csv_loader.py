"""CSV loading with encoding and delimiter detection."""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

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
        raise FileNotFoundError(f"CSV not found: {resolved}")
    encoding = detect_encoding(resolved)
    delimiter = detect_delimiter(resolved, encoding)
    frame = pd.read_csv(
        resolved,
        encoding=encoding,
        sep=delimiter,
        na_values=SENTINELS,
        keep_default_na=True,
        low_memory=False,
    )
    frame.columns = [str(column).strip() for column in frame.columns]
    return frame
