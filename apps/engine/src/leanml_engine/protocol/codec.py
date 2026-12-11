"""NDJSON framing helpers. stdout is protocol-only; logs go to stderr."""

from __future__ import annotations

import json
import math
import sys
import threading
from typing import Any, TextIO, cast

_WRITE_LOCK = threading.Lock()


def _sanitize_json(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _sanitize_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize_json(item) for item in value]
    if isinstance(value, tuple):
        return [_sanitize_json(item) for item in value]
    return value


def read_message(stream: TextIO = sys.stdin) -> dict[str, Any] | None:
    line = stream.readline()
    if line == "":
        return None
    stripped = line.strip()
    if not stripped:
        return {}
    return cast(dict[str, Any], json.loads(stripped))


def write_message(message: dict[str, Any], stream: TextIO = sys.stdout) -> None:
    payload = json.dumps(
        _sanitize_json(message), ensure_ascii=False, allow_nan=False
    )
    with _WRITE_LOCK:
        stream.write(payload + "\n")
        stream.flush()
