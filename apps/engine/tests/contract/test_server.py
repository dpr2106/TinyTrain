from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[4]
SCHEMAS = ROOT / "packages" / "contracts" / "schemas" / "v1"


def _validator(name: str) -> Draft202012Validator:
    schema = json.loads((SCHEMAS / f"{name}.schema.json").read_text(encoding="utf-8"))
    return Draft202012Validator(schema)


def _reader(stream: Any, sink: queue.Queue[str | None]) -> None:
    for line in stream:
        sink.put(line.rstrip("\n"))
    sink.put(None)


def _next(sink: queue.Queue[str | None], deadline: float) -> dict[str, Any]:
    remaining = deadline - time.time()
    if remaining <= 0:
        raise TimeoutError("timed out waiting for engine output")
    try:
        line = sink.get(timeout=remaining)
    except queue.Empty as exc:
        raise TimeoutError("timed out waiting for engine output") from exc
    if line is None:
        raise RuntimeError("engine closed stdout")
    return json.loads(line)


class Engine:
    def __init__(self, cache_dir: Path) -> None:
        env = os.environ.copy()
        env["TINYTRAIN_CACHE_DIR"] = str(cache_dir)
        env["TINYTRAIN_DATA_DIR"] = str(cache_dir.parent / "data")
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "tinytrain_engine", "serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env,
        )
        assert self.proc.stdin is not None
        assert self.proc.stdout is not None
        self.sink: queue.Queue[str | None] = queue.Queue()
        threading.Thread(target=_reader, args=(self.proc.stdout, self.sink), daemon=True).start()
        self._id = 0

    def send(self, method: str, params: dict[str, Any] | None = None) -> int:
        self._id += 1
        message: dict[str, Any] = {"jsonrpc": "2.0", "id": self._id, "method": method}
        if params is not None:
            message["params"] = params
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()
        return self._id

    def next(self, deadline: float) -> dict[str, Any]:
        return _next(self.sink, deadline)

    def wait_for(
        self,
        request_id: int,
        deadline: float,
        messages: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        while True:
            message = self.next(deadline)
            if messages is not None:
                messages.append(message)
            if message.get("id") == request_id:
                return message

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.send("system.shutdown")
            except Exception:  # noqa: BLE001 - best-effort shutdown
                pass
        try:
            self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=10)


@pytest.fixture()
def engine(tmp_path: Path) -> Iterator[Engine]:
    instance = Engine(tmp_path / "cache")
    try:
        yield instance
    finally:
        instance.close()


def _write_dataset(tmp_path: Path) -> Path:
    csv_path = tmp_path / "data.csv"
    pd.DataFrame(
        {
            "x1": list(range(40)),
            "region": ["a", "b", "c", "a"] * 10,
            "label": ["no", "yes"] * 20,
        }
    ).to_csv(csv_path, index=False)
    return csv_path


def _request(job_id: str, csv_path: Path, model: str = "logistic_regression") -> dict[str, Any]:
    return {
        "jobId": job_id,
        "dataset": {"path": str(csv_path), "target": "label", "task": "auto"},
        "model": model,
        "split": {"testSize": 0.25, "seed": 42},
    }


@pytest.mark.contract
def test_server_handshake_and_training(tmp_path: Path, engine: Engine) -> None:
    handshake = engine.wait_for(engine.send("system.handshake"), time.time() + 30)
    assert "result" in handshake
    _validator("handshake").validate(handshake["result"])

    messages: list[dict[str, Any]] = []
    request_id = engine.send("training.start", _request("job-test", _write_dataset(tmp_path)))
    result = engine.wait_for(request_id, time.time() + 90, messages=messages)

    progress = [m for m in messages if m.get("method") == "training.progress"]
    assert progress
    for message in progress:
        _validator("progress-event").validate(message["params"])

    assert "result" in result
    _validator("training-result").validate(result["result"])
    assert result["result"]["jobId"] == "job-test"


@pytest.mark.contract
def test_server_inspects_dataset(tmp_path: Path, engine: Engine) -> None:
    csv_path = _write_dataset(tmp_path)
    result = engine.wait_for(
        engine.send("dataset.inspect", {"path": str(csv_path)}),
        time.time() + 60,
    )

    assert "result" in result
    profile = result["result"]
    _validator("dataset-profile").validate(profile)
    assert profile["suggestedTarget"] == "label"
    assert profile["rows"] == 40
    assert Path(profile["parquetPath"]).exists()


@pytest.mark.contract
def test_server_previews_dataset(tmp_path: Path, engine: Engine) -> None:
    csv_path = _write_dataset(tmp_path)
    result = engine.wait_for(
        engine.send("dataset.preview", {"path": str(csv_path), "limit": 3}),
        time.time() + 60,
    )

    assert "result" in result
    preview = result["result"]
    _validator("dataset-preview").validate(preview)
    assert preview["columns"] == ["x1", "region", "label"]
    assert len(preview["rows"]) == 3
    assert preview["truncated"] is True


@pytest.mark.contract
def test_server_reports_missing_dataset(tmp_path: Path, engine: Engine) -> None:
    request = _request("job-missing", tmp_path / "does-not-exist.csv")
    result = engine.wait_for(engine.send("training.start", request), time.time() + 60)

    assert "error" in result
    _validator("error").validate(result["error"])
    assert result["error"]["data"]["kind"] == "dataset.not_found"


@pytest.mark.contract
def test_server_excludes_dropped_columns(tmp_path: Path, engine: Engine) -> None:
    request = _request("job-drop", _write_dataset(tmp_path))
    request["dropColumns"] = ["x1"]

    result = engine.wait_for(engine.send("training.start", request), time.time() + 90)
    assert "result" in result
    _validator("training-result").validate(result["result"])
    assert result["result"]["features"]["droppedRequested"] == ["x1"]
    assert "x1" not in result["result"]["features"]["numeric"]


@pytest.mark.contract
def test_server_cross_validates_and_tunes(tmp_path: Path, engine: Engine) -> None:
    request = _request("job-cv", _write_dataset(tmp_path))
    request["crossValidation"] = {"folds": 2}
    request["tuning"] = {"enabled": True, "iterations": 2, "folds": 2}

    result = engine.wait_for(engine.send("training.start", request), time.time() + 90)
    assert "result" in result
    payload = result["result"]
    _validator("training-result").validate(payload)
    assert payload["crossValidation"]["folds"] == 2
    assert payload["tuning"]["iterations"] == 2
    assert "model__C" in payload["tuning"]["bestParams"]

    history = engine.wait_for(engine.send("history.list", {"limit": 5}), time.time() + 30)
    assert "result" in history
    runs = history["result"]["runs"]
    assert runs and runs[0]["jobId"] == "job-cv"
    assert runs[0]["crossValidation"]["folds"] == 2
    assert history["result"]["total"] == 1

    filtered = engine.wait_for(
        engine.send("history.list", {"task": "classification", "limit": 5}),
        time.time() + 30,
    )
    assert "result" in filtered and filtered["result"]["total"] == 1

    export_path = tmp_path / "history.json"
    exported = engine.wait_for(
        engine.send("history.export", {"path": str(export_path), "format": "json"}),
        time.time() + 30,
    )
    assert "result" in exported
    assert export_path.exists()
    assert exported["result"]["count"] == 1

    deleted = engine.wait_for(
        engine.send("history.delete", {"jobId": "job-cv"}), time.time() + 30
    )
    assert "result" in deleted and deleted["result"]["deleted"] == 1


@pytest.mark.contract
def test_server_predicts_with_bundle(tmp_path: Path, engine: Engine) -> None:
    csv_path = _write_dataset(tmp_path)
    bundle_dir = tmp_path / "bundle"
    request = _request("job-train-predict", csv_path)
    request["output"] = {"dir": str(bundle_dir)}
    trained = engine.wait_for(engine.send("training.start", request), time.time() + 90)
    assert "result" in trained

    output_path = tmp_path / "predictions.csv"
    prediction_request = {
        "jobId": "job-predict",
        "artifactPath": str(bundle_dir),
        "dataset": {"path": str(csv_path)},
        "output": {"path": str(output_path)},
        "previewLimit": 3,
    }
    messages: list[dict[str, Any]] = []
    predicted = engine.wait_for(
        engine.send("prediction.start", prediction_request),
        time.time() + 90,
        messages=messages,
    )
    progress = [m for m in messages if m.get("method") == "prediction.progress"]
    assert progress
    for message in progress:
        _validator("progress-event").validate(message["params"])

    assert "result" in predicted
    payload = predicted["result"]
    _validator("prediction-result").validate(payload)
    assert payload["rows"] == 40
    assert payload["featureColumns"] == ["x1", "region"]
    assert len(payload["preview"]) == 3
    assert output_path.exists()
    assert len(pd.read_csv(output_path)) == 40


@pytest.mark.contract
def test_server_exports_bundle(tmp_path: Path, engine: Engine) -> None:
    bundle_dir = tmp_path / "bundle"
    request = _request("job-export", _write_dataset(tmp_path))
    request["output"] = {"dir": str(bundle_dir)}

    result = engine.wait_for(engine.send("training.start", request), time.time() + 90)
    assert "result" in result
    _validator("training-result").validate(result["result"])

    artifacts = result["result"]["artifacts"]
    for key in (
        "bundleDir",
        "modelPath",
        "manifestPath",
        "metricsPath",
        "reportPath",
        "predictScript",
        "requirementsPath",
    ):
        assert Path(artifacts[key]).exists()

    parquet_path = Path(result["result"]["parquetPath"])
    assert parquet_path.exists()
    assert parquet_path.parent == tmp_path / "cache"


@pytest.mark.contract
def test_server_cancel(tmp_path: Path, engine: Engine) -> None:
    request_id = engine.send(
        "training.start",
        _request("job-cancel", _write_dataset(tmp_path), model="random_forest_classifier"),
    )
    cancel_id = engine.send("training.cancel", {"jobId": "job-cancel"})

    deadline = time.time() + 90
    cancelled_error: dict[str, Any] | None = None
    cancel_result: dict[str, Any] | None = None
    while cancelled_error is None or cancel_result is None:
        message = engine.next(deadline)
        if message.get("id") == request_id:
            cancelled_error = message.get("error")
        elif message.get("id") == cancel_id:
            cancel_result = message.get("result")

    assert cancelled_error is not None
    assert cancelled_error["data"]["kind"] == "training.cancelled"
    assert cancel_result is not None
    assert cancel_result["cancelled"] is True


@pytest.mark.contract
@pytest.mark.parametrize(
    "bad_job_id",
    ["", "../escape", "dir/sub", r"dir\sub", "has space"],
)
def test_server_rejects_invalid_job_id(
    tmp_path: Path, engine: Engine, bad_job_id: str
) -> None:
    request = _request(bad_job_id, _write_dataset(tmp_path))
    result = engine.wait_for(engine.send("training.start", request), time.time() + 30)
    assert "error" in result
    _validator("error").validate(result["error"])
    assert result["error"]["data"]["kind"] == "request.invalid"


@pytest.mark.contract
def test_server_rejects_invalid_request_shapes(tmp_path: Path, engine: Engine) -> None:
    bad_params_id = engine.send("history.list", ["not", "an", "object"])  # type: ignore[arg-type]
    bad_params = engine.wait_for(bad_params_id, time.time() + 30)
    assert bad_params["error"]["data"]["kind"] == "request.invalid"

    bad_split = _request("job-bad-split", _write_dataset(tmp_path))
    bad_split["split"] = "fast"
    split_res = engine.wait_for(engine.send("training.start", bad_split), time.time() + 30)
    assert split_res["error"]["data"]["kind"] == "request.invalid"

    bad_timeout = _request("job-bad-timeout", _write_dataset(tmp_path))
    bad_timeout["options"] = {"maxSeconds": 0}
    timeout_res = engine.wait_for(engine.send("training.start", bad_timeout), time.time() + 30)
    assert timeout_res["error"]["data"]["kind"] == "request.invalid"

    unknown_nested = _request("job-bad-nested", _write_dataset(tmp_path))
    unknown_nested["split"] = {"bogus": 1}
    nested_res = engine.wait_for(engine.send("training.start", unknown_nested), time.time() + 30)
    assert nested_res["error"]["data"]["kind"] == "request.invalid"

    dup_drop = _request("job-dup-drop", _write_dataset(tmp_path))
    dup_drop["dropColumns"] = ["x1", "x1"]
    drop_res = engine.wait_for(engine.send("training.start", dup_drop), time.time() + 30)
    assert drop_res["error"]["data"]["kind"] == "request.invalid"


def test_codec_sanitizes_non_finite_floats() -> None:
    import io
    import math

    from tinytrain_engine.protocol.codec import write_message

    buffer = io.StringIO()
    write_message({"r2": math.nan, "nested": [math.inf, -math.inf, 0.5]}, stream=buffer)
    decoded = json.loads(buffer.getvalue())
    assert decoded == {"r2": None, "nested": [None, None, 0.5]}


def test_job_enforces_max_seconds_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tinytrain_engine.protocol import server

    captured: list[dict[str, Any]] = []
    monkeypatch.setattr(server, "_error", lambda req_id, code, msg, kind: captured.append({
        "id": req_id, "code": code, "message": msg, "kind": kind
    }))
    monkeypatch.setattr(
        server,
        "_worker_command",
        lambda _job, _res: [sys.executable, "-c", "import time; time.sleep(10)"],
    )

    work_dir = tmp_path / "work"
    work_dir.mkdir()
    job = server.Job(
        "job-timeout",
        99,
        {"kind": "train"},
        work_dir,
        kind="train",
        max_seconds=1,
    )
    job.start()
    job.thread.join(timeout=10)

    assert not job.thread.is_alive()
    assert captured == [
        {
            "id": 99,
            "code": server.TIMEOUT,
            "message": "training timed out after 1s",
            "kind": "training.timeout",
        }
    ]
