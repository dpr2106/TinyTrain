"""stdio JSON-RPC 2.0 server with isolated, cancellable training jobs."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

from .. import __protocol_version__, __version__
from ..data.cache import load_dataset
from ..data.schema import preview_frame, profile_frame
from ..errors import error_kind
from ..models.registry import MODELS
from .codec import read_message, write_message

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INTERNAL_ERROR = -32000
CANCELLED = -32001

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


class Job:
    def __init__(
        self,
        job_id: str,
        request_id: Any,
        spec: dict[str, Any],
        work_dir: Path,
    ) -> None:
        self.job_id = job_id
        self.request_id = request_id
        self.spec = spec
        self.work_dir = work_dir
        self.seq = 0
        self.cancelled = False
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

    def _run(self) -> None:
        try:
            if self.cancelled:
                _error(self.request_id, CANCELLED, "training cancelled", "training.cancelled")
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

            error_lines: list[str] = []

            def drain() -> None:
                if proc.stderr is not None:
                    for line in proc.stderr:
                        error_lines.append(line)

            threading.Thread(target=drain, daemon=True).start()

            assert proc.stdout is not None
            for line in proc.stdout:
                if self.cancelled:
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
                        "training.progress",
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
                _error(self.request_id, CANCELLED, "training cancelled", "training.cancelled")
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
            with _JOBS_LOCK:
                _JOBS.pop(self.job_id, None)
            shutil.rmtree(self.work_dir, ignore_errors=True)


def _start_training(request_id: Any, params: dict[str, Any]) -> None:
    job_id = str(params["jobId"])
    with _JOBS_LOCK:
        if job_id in _JOBS:
            _error(
                request_id,
                INVALID_REQUEST,
                f"job already running: {job_id}",
                "request.invalid",
            )
            return

    dataset = params["dataset"]
    output = params.get("output") or {}
    spec = {
        "jobId": job_id,
        "dataset": {
            "path": str(dataset["path"]),
            "target": str(dataset["target"]),
            "task": str(dataset.get("task", "auto")),
        },
        "model": str(params.get("model", "auto")),
        "split": params.get("split") or {},
        "cacheDir": params.get("cacheDir"),
        "exportDir": output.get("dir"),
        "dropColumns": params.get("dropColumns") or [],
    }

    work_dir = Path(tempfile.mkdtemp(prefix=f"tinytrain-{job_id}-"))
    job = Job(job_id, request_id, spec, work_dir)
    with _JOBS_LOCK:
        _JOBS[job_id] = job
    job.start()


def _cancel_training(request_id: Any, params: dict[str, Any]) -> None:
    job_id = str(params["jobId"])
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
        params = message.get("params") or {}

        try:
            if method == "system.handshake":
                _result(request_id, _handshake())
            elif method == "system.shutdown":
                _result(request_id, {"ok": True})
                break
            elif method == "dataset.inspect":
                frame, parquet_path = load_dataset(
                    params["path"], cache_dir=params.get("cacheDir")
                )
                profile = profile_frame(frame, params.get("target"))
                profile["parquetPath"] = str(parquet_path)
                _result(request_id, profile)
            elif method == "dataset.preview":
                frame, _ = load_dataset(params["path"], cache_dir=params.get("cacheDir"))
                _result(request_id, preview_frame(frame, int(params.get("limit", 10))))
            elif method == "training.start":
                _start_training(request_id, params)
            elif method == "training.cancel":
                _cancel_training(request_id, params)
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
