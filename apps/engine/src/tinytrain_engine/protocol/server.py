"""stdio JSON-RPC 2.0 server with isolated, cancellable training jobs."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .. import __protocol_version__, __version__
from ..data.cache import ensure_parquet
from ..data.schema import preview_parquet, profile_parquet
from ..errors import InvalidRequest, error_kind
from ..models.registry import MODELS
from ..storage.store import (
    count_runs,
    delete_run,
    export_runs,
    list_runs,
)
from .codec import read_message, write_message

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INTERNAL_ERROR = -32000
CANCELLED = -32001
TIMEOUT = -32002

_JOB_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

_JOBS: dict[str, Job] = {}
_JOBS_LOCK = threading.Lock()


def _result(request_id: Any, result: Any) -> None:
    write_message({"jsonrpc": "2.0", "id": request_id, "result": result})


def _error(request_id: Any, code: int, message: str, kind: str, retriable: bool = False) -> None:
    write_message(
        {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {
                "code": code,
                "message": message,
                "data": {"kind": kind, "retriable": retriable},
            },
        }
    )


def _notify(method: str, params: dict[str, Any]) -> None:
    write_message({"jsonrpc": "2.0", "method": method, "params": params})


def _handshake() -> dict[str, Any]:
    return {
        "protocolVersion": __protocol_version__,
        "engineVersion": __version__,
        "capabilities": {
            "tasks": ["classification", "regression"],
            "models": sorted(MODELS),
            "exportFormats": ["bundle", "html"],
            "cancellation": True,
            "crossValidation": True,
            "tuning": True,
            "prediction": True,
            "calibration": True,
            "classWeights": True,
            "columnOverrides": True,
            "history": True,
        },
    }


def _code_for(kind: str) -> int:
    if kind in {
        "request.invalid",
        "model.incompatible",
        "dataset.not_found",
        "dataset.empty",
        "dataset.parse_error",
        "training.insufficient_data",
    }:
        return INVALID_REQUEST
    return INTERNAL_ERROR


def _worker_command(job_file: Path, result_file: Path) -> list[str]:
    args = ["worker", "--job", str(job_file), "--result", str(result_file)]
    if getattr(sys, "frozen", False):
        return [sys.executable, *args]
    return [sys.executable, "-m", "tinytrain_engine", *args]


def _kill_tree(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            capture_output=True,
            check=False,
        )
        return
    proc.terminate()
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill()


def _require_dict(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise InvalidRequest(f"{name} must be an object")
    return value


def _optional_dict(mapping: Mapping[str, Any], key: str) -> dict[str, Any]:
    value = mapping.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise InvalidRequest(f"{key} must be an object")
    return value


def _require_str(mapping: Mapping[str, Any], key: str, parent: str = "params") -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise InvalidRequest(f"{parent}.{key} must be a non-empty string")
    return value


def _optional_str(mapping: Mapping[str, Any], key: str, parent: str = "params") -> str | None:
    value = mapping.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise InvalidRequest(f"{parent}.{key} must be a non-empty string")
    return value


def _optional_int(
    value: Any,
    name: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidRequest(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise InvalidRequest(f"{name} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise InvalidRequest(f"{name} must be <= {maximum}")
    return value


def _validate_job_id(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InvalidRequest("jobId must be a non-empty string")
    if ".." in value or not _JOB_ID_PATTERN.fullmatch(value):
        raise InvalidRequest(
            "jobId may only contain letters, digits, '.', '_', or '-'"
        )
    return value


def _reject_unknown_keys(
    mapping: Mapping[str, Any], allowed: set[str], name: str
) -> None:
    extra = sorted({str(key) for key in mapping} - allowed)
    if extra:
        raise InvalidRequest(f"{name} has unsupported keys: {extra}")


class Job:
    def __init__(
        self,
        job_id: str,
        request_id: Any,
        spec: dict[str, Any],
        work_dir: Path,
        kind: str = "train",
        max_seconds: int | None = None,
    ) -> None:
        self.job_id = job_id
        self.request_id = request_id
        self.spec = spec
        self.work_dir = work_dir
        self.kind = kind
        self.max_seconds = max_seconds
        self.label = "prediction" if kind == "predict" else "training"
        self.progress_method = (
            "prediction.progress" if kind == "predict" else "training.progress"
        )
        self.seq = 0
        self.cancelled = False
        self.timed_out = False
        self.process: subprocess.Popen[str] | None = None
        self.thread = threading.Thread(target=self._run, name=f"job-{job_id}", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def cancel(self) -> bool:
        self.cancelled = True
        proc = self.process
        if proc is not None and proc.poll() is None:
            _kill_tree(proc)
            return True
        return False

    def timeout(self) -> None:
        if self.cancelled:
            return
        self.timed_out = True
        proc = self.process
        if proc is not None and proc.poll() is None:
            _kill_tree(proc)

    def _run(self) -> None:
        timer: threading.Timer | None = None
        try:
            if self.cancelled:
                _error(
                    self.request_id,
                    CANCELLED,
                    f"{self.label} cancelled",
                    f"{self.label}.cancelled",
                )
                return

            job_file = self.work_dir / f"{self.job_id}.job.json"
            result_file = self.work_dir / f"{self.job_id}.result.json"
            job_file.write_text(json.dumps(self.spec), encoding="utf-8")

            proc = subprocess.Popen(
                _worker_command(job_file, result_file),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
            self.process = proc
            if self.cancelled:
                _kill_tree(proc)
            elif self.max_seconds is not None:
                timer = threading.Timer(float(self.max_seconds), self.timeout)
                timer.daemon = True
                timer.start()

            error_lines: list[str] = []

            def drain() -> None:
                if proc.stderr is not None:
                    for line in proc.stderr:
                        error_lines.append(line)

            threading.Thread(target=drain, daemon=True).start()

            assert proc.stdout is not None
            for line in proc.stdout:
                if self.cancelled or self.timed_out:
                    break
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    message = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if message.get("type") == "progress":
                    self.seq += 1
                    _notify(
                        self.progress_method,
                        {
                            "jobId": self.job_id,
                            "seq": self.seq,
                            "phase": message.get("phase"),
                            "progress": float(message.get("progress", 0.0)),
                            "message": message.get("message", ""),
                        },
                    )

            code = proc.wait()
            if self.cancelled:
                _error(
                    self.request_id,
                    CANCELLED,
                    f"{self.label} cancelled",
                    f"{self.label}.cancelled",
                )
                return
            if self.timed_out:
                _error(
                    self.request_id,
                    TIMEOUT,
                    f"{self.label} timed out after {self.max_seconds}s",
                    f"{self.label}.timeout",
                )
                return

            payload: dict[str, Any] | None = None
            if result_file.exists():
                try:
                    payload = json.loads(result_file.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    payload = None

            if payload is None:
                tail = "".join(error_lines)[-2000:]
                _error(
                    self.request_id,
                    INTERNAL_ERROR,
                    f"worker failed ({code}): {tail}",
                    "internal",
                )
            elif payload.get("ok"):
                _result(self.request_id, payload.get("result"))
            else:
                info = payload.get("error") or {}
                kind = str(info.get("kind", "internal"))
                message = str(info.get("message", "training failed"))
                _error(self.request_id, _code_for(kind), message, kind)
        except Exception as exc:  # noqa: BLE001 - surfaced to the client as a typed error
            _error(self.request_id, INTERNAL_ERROR, str(exc), "internal")
        finally:
            if timer is not None:
                timer.cancel()
            with _JOBS_LOCK:
                _JOBS.pop(self.job_id, None)
            shutil.rmtree(self.work_dir, ignore_errors=True)


def _start_job(request_id: Any, params: dict[str, Any], kind: str) -> None:
    job_id = _validate_job_id(params.get("jobId"))
    dataset = _require_dict(params.get("dataset"), "dataset")
    dataset_path = _require_str(dataset, "path", "dataset")
    output = _optional_dict(params, "output")
    columns = _optional_dict(params, "columns")
    cache_dir = _optional_str(params, "cacheDir")

    max_seconds: int | None = None
    if kind == "predict":
        _reject_unknown_keys(
            params,
            {"jobId", "artifactPath", "dataset", "output", "columns", "cacheDir", "previewLimit"},
            "params",
        )
        _reject_unknown_keys(dataset, {"path"}, "dataset")
        _reject_unknown_keys(output, {"path", "dir"}, "output")
        artifact_path = _require_str(params, "artifactPath")
        preview_limit = (
            _optional_int(
                params.get("previewLimit"), "previewLimit", minimum=1, maximum=1000
            )
            or 50
        )
        spec: dict[str, Any] = {
            "kind": "predict",
            "jobId": job_id,
            "artifactPath": artifact_path,
            "dataset": {"path": dataset_path},
            "output": output,
            "columns": columns,
            "cacheDir": cache_dir,
            "previewLimit": preview_limit,
        }
    else:
        _reject_unknown_keys(
            params,
            {
                "jobId",
                "dataset",
                "model",
                "dropColumns",
                "cacheDir",
                "output",
                "split",
                "crossValidation",
                "tuning",
                "columns",
                "classWeight",
                "calibration",
                "options",
            },
            "params",
        )
        _reject_unknown_keys(dataset, {"path", "target", "task"}, "dataset")
        _reject_unknown_keys(output, {"dir"}, "output")
        target = _require_str(dataset, "target", "dataset")
        task = _optional_str(dataset, "task", "dataset") or "auto"
        model = _optional_str(params, "model")
        if model is None:
            raise InvalidRequest("params.model must be a non-empty string")
        split = _optional_dict(params, "split")
        _reject_unknown_keys(split, {"testSize", "seed"}, "split")
        cross_validation = _optional_dict(params, "crossValidation")
        _reject_unknown_keys(cross_validation, {"folds"}, "crossValidation")
        tuning = _optional_dict(params, "tuning")
        _reject_unknown_keys(tuning, {"enabled", "iterations", "folds"}, "tuning")
        calibration = _optional_dict(params, "calibration")
        _reject_unknown_keys(calibration, {"method", "folds"}, "calibration")
        options = _optional_dict(params, "options")
        _reject_unknown_keys(options, {"maxSeconds"}, "options")
        max_seconds = _optional_int(
            options.get("maxSeconds"), "options.maxSeconds", minimum=1
        )
        raw_drop = params.get("dropColumns")
        drop_columns: list[str] = []
        if raw_drop is not None:
            if not isinstance(raw_drop, list) or not all(
                isinstance(item, str) and item for item in raw_drop
            ):
                raise InvalidRequest("dropColumns must be a list of non-empty strings")
            if len(set(raw_drop)) != len(raw_drop):
                raise InvalidRequest("dropColumns must not contain duplicates")
            drop_columns = list(raw_drop)
        class_weight = _optional_str(params, "classWeight") or "none"

        spec = {
            "kind": "train",
            "jobId": job_id,
            "dataset": {
                "path": dataset_path,
                "target": target,
                "task": task,
            },
            "model": model,
            "split": split,
            "crossValidation": cross_validation,
            "tuning": tuning,
            "columns": columns,
            "classWeight": class_weight,
            "calibration": calibration,
            "cacheDir": cache_dir,
            "exportDir": output.get("dir"),
            "dropColumns": drop_columns,
        }

    work_dir = Path(tempfile.mkdtemp(prefix=f"tinytrain-{job_id}-"))
    job = Job(job_id, request_id, spec, work_dir, kind=kind, max_seconds=max_seconds)
    with _JOBS_LOCK:
        if job_id in _JOBS:
            shutil.rmtree(work_dir, ignore_errors=True)
            _error(
                request_id,
                INVALID_REQUEST,
                f"job already running: {job_id}",
                "request.invalid",
            )
            return
        _JOBS[job_id] = job
    job.start()


def _start_training(request_id: Any, params: dict[str, Any]) -> None:
    _start_job(request_id, params, "train")


def _start_prediction(request_id: Any, params: dict[str, Any]) -> None:
    _start_job(request_id, params, "predict")


def _cancel_job(request_id: Any, params: dict[str, Any]) -> None:
    job_id = _validate_job_id(params.get("jobId"))
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if job is None:
        _result(request_id, {"jobId": job_id, "cancelled": False, "reason": "no such job"})
        return
    killed = job.cancel()
    _result(request_id, {"jobId": job_id, "cancelled": True, "killed": killed})


def _stop_all_jobs() -> None:
    with _JOBS_LOCK:
        jobs = list(_JOBS.values())
    for job in jobs:
        job.cancel()
    for job in jobs:
        job.thread.join(timeout=5)


def main() -> int:
    while True:
        try:
            message = read_message()
        except json.JSONDecodeError as exc:
            _error(None, PARSE_ERROR, str(exc), "protocol.parse_error")
            continue

        if message is None:
            break
        if not message:
            continue
        if not isinstance(message, dict):
            _error(None, INVALID_REQUEST, "message must be an object", "protocol.invalid_request")
            continue

        method = message.get("method")
        request_id = message.get("id")
        raw_params = message.get("params")

        try:
            if not isinstance(method, str) or not method:
                raise InvalidRequest("method must be a non-empty string")
            if raw_params is None:
                params: dict[str, Any] = {}
            else:
                params = _require_dict(raw_params, "params")

            if method == "system.handshake":
                _result(request_id, _handshake())
            elif method == "system.shutdown":
                _result(request_id, {"ok": True})
                break
            elif method == "dataset.inspect":
                dataset_path = _require_str(params, "path")
                parquet_path = ensure_parquet(
                    dataset_path, cache_dir=_optional_str(params, "cacheDir")
                )
                profile = profile_parquet(parquet_path, _optional_str(params, "target"))
                profile["parquetPath"] = str(parquet_path)
                _result(request_id, profile)
            elif method == "dataset.preview":
                dataset_path = _require_str(params, "path")
                limit = (
                    _optional_int(
                        params.get("limit"), "limit", minimum=1, maximum=1000
                    )
                    or 10
                )
                parquet_path = ensure_parquet(
                    dataset_path, cache_dir=_optional_str(params, "cacheDir")
                )
                _result(request_id, preview_parquet(parquet_path, limit))
            elif method == "training.start":
                _start_training(request_id, params)
            elif method == "training.cancel":
                _cancel_job(request_id, params)
            elif method == "prediction.start":
                _start_prediction(request_id, params)
            elif method == "prediction.cancel":
                _cancel_job(request_id, params)
            elif method == "history.list":
                raw_limit = _optional_int(params.get("limit"), "limit", minimum=1)
                raw_offset = _optional_int(params.get("offset"), "offset", minimum=0)
                limit = min(raw_limit if raw_limit is not None else 50, 500)
                offset = raw_offset if raw_offset is not None else 0
                filters = {
                    "task": _optional_str(params, "task"),
                    "model": _optional_str(params, "model"),
                    "job_id": _optional_str(params, "jobId")
                    or _optional_str(params, "job_id"),
                    "since": _optional_str(params, "since"),
                    "before": _optional_str(params, "before"),
                }
                _result(
                    request_id,
                    {
                        "runs": list_runs(limit=limit, offset=offset, **filters),
                        "total": count_runs(**filters),
                        "limit": limit,
                        "offset": offset,
                    },
                )
            elif method == "history.delete":
                deleted = delete_run(
                    run_id=_optional_int(params.get("id"), "id", minimum=1),
                    job_id=_optional_str(params, "jobId")
                    or _optional_str(params, "job_id"),
                )
                _result(request_id, {"deleted": deleted})
            elif method == "history.export":
                export_path = _require_str(params, "path")
                raw_limit = _optional_int(params.get("limit"), "limit", minimum=1)
                destination, exported = export_runs(
                    path=export_path,
                    format=_optional_str(params, "format") or "json",
                    limit=min(raw_limit if raw_limit is not None else 500, 500),
                    task=_optional_str(params, "task"),
                    model=_optional_str(params, "model"),
                    job_id=_optional_str(params, "jobId")
                    or _optional_str(params, "job_id"),
                    since=_optional_str(params, "since"),
                    before=_optional_str(params, "before"),
                )
                _result(
                    request_id,
                    {"path": str(destination), "count": exported},
                )
            else:
                _error(
                    request_id,
                    METHOD_NOT_FOUND,
                    f"unknown method: {method}",
                    "protocol.unknown_method",
                )
        except Exception as exc:  # noqa: BLE001 - surfaced to the client as a typed error
            kind = error_kind(exc)
            _error(request_id, _code_for(kind), str(exc), kind)

    _stop_all_jobs()
    return 0
