"""NDJSON framing helpers. stdout is protocol-only; logs go to stderr."""

from __future__ import annotations

import json
import sys
import threading
from typing import Any, TextIO, cast

_WRITE_LOCK = threading.Lock()


def read_message(stream: TextIO = sys.stdin) -> dict[str, Any] | None:
    line = stream.readline()
    if line == "":
        return None
    stripped = line.strip()
    if not stripped:
        return {}
    return cast(dict[str, Any], json.loads(stripped))


def write_message(message: dict[str, Any], stream: TextIO = sys.stdout) -> None:
    payload = json.dumps(message, ensure_ascii=False)
    with _WRITE_LOCK:
        stream.write(payload + "\n")
        stream.flush()
