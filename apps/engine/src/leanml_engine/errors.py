"""Typed engine errors surfaced through the JSON-RPC layer."""

from __future__ import annotations


class EngineError(Exception):
    """Base class for errors that carry a stable machine-readable kind."""

    kind = "internal"

    def __init__(self, message: str, *, kind: str | None = None) -> None:
        super().__init__(message)
        if kind is not None:
            self.kind = kind


class DatasetError(EngineError):
    kind = "dataset.error"


class DatasetNotFound(DatasetError):
    kind = "dataset.not_found"


class DatasetEmpty(DatasetError):
    kind = "dataset.empty"


class DatasetParseError(DatasetError):
    kind = "dataset.parse_error"


class InvalidRequest(EngineError):
    kind = "request.invalid"


class IncompatibleModel(InvalidRequest):
    kind = "model.incompatible"


class TrainingError(EngineError):
    kind = "training.failed"


class InsufficientData(TrainingError):
    kind = "training.insufficient_data"


class TrainingTimeout(TrainingError):
    kind = "training.timeout"


def error_kind(exc: BaseException) -> str:
    """Best-effort mapping from an exception to a stable error kind."""
    if isinstance(exc, EngineError):
        return exc.kind
    if isinstance(exc, FileNotFoundError):
        return "dataset.not_found"
    if isinstance(exc, MemoryError):
        return "resource.memory"
    if isinstance(exc, (ValueError, KeyError, TypeError)):
        return "request.invalid"
    return "internal"
