"""Isolated worker process for training and batch prediction jobs.

The server spawns one worker per job. The worker reads a job spec, streams progress
as JSON lines on stdout (never logs), and writes a result envelope JSON file. Killing
this process is a safe hard-cancel.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .data.cache import load_dataset
from .errors import error_kind
from .inference.predict import load_bundle, predict_frame
from .protocol.codec import write_message
from .storage.store import log_event, record_run
from .training.train import train_from_frame


def _progress(phase: str, value: float, message: str) -> None:
    write_message({"type": "progress", "phase": phase, "progress": value, "message": message})


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def _run_prediction(spec: dict[str, Any]) -> dict[str, Any]:
    dataset = spec["dataset"]
    frame, parquet_path = load_dataset(dataset["path"], cache_dir=spec.get("cacheDir"))
    bundle = load_bundle(spec["artifactPath"])
    result = predict_frame(
        bundle,
        frame,
        columns=spec.get("columns") or None,
        output=spec.get("output") or None,
        preview_limit=int(spec.get("previewLimit", 50)),
        progress=_progress,
    )
    result["jobId"] = spec.get("jobId")
    result["parquetPath"] = str(parquet_path)
    log_event(
        {
            "event": "prediction.completed",
            "jobId": spec.get("jobId"),
            "artifactPath": str(spec.get("artifactPath")),
            "rows": result.get("rows"),
            "outputPath": result.get("outputPath"),
        }
    )
    return result


def _run_training(spec: dict[str, Any]) -> dict[str, Any]:
    dataset = spec["dataset"]
    split = spec.get("split") or {}
    cross = spec.get("crossValidation") or {}
    tuning = spec.get("tuning") or {}
    calibration = spec.get("calibration") or {}
    frame, parquet_path = load_dataset(dataset["path"], cache_dir=spec.get("cacheDir"))
    result = train_from_frame(
        frame,
        target=str(dataset["target"]),
        model_id=str(spec.get("model", "auto")),
        task=str(dataset.get("task", "auto")),
        test_size=float(split.get("testSize", 0.2)),
        seed=int(split.get("seed", 42)),
        progress=_progress,
        export_dir=spec.get("exportDir"),
        drop_columns=spec.get("dropColumns") or [],
        columns=spec.get("columns") or None,
        class_weight=str(spec.get("classWeight", "none")),
        calibration=str(calibration.get("method", "none")),
        calibration_folds=int(calibration.get("folds", 3)),
        cv_folds=int(cross.get("folds", 0)),
        tune=bool(tuning.get("enabled", False)),
        tune_iterations=int(tuning.get("iterations", 12)),
        tune_folds=int(tuning.get("folds", 3)),
    )
    result["jobId"] = spec.get("jobId")
    result["parquetPath"] = str(parquet_path)
    record_run(result, spec)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tinytrain-engine worker")
    parser.add_argument("--job", required=True)
    parser.add_argument("--result", required=True)
    args = parser.parse_args(argv)

    spec = json.loads(Path(args.job).read_text(encoding="utf-8"))
    kind = str(spec.get("kind", "train"))

    try:
        if kind == "predict":
            result = _run_prediction(spec)
        else:
            result = _run_training(spec)
        payload: dict[str, Any] = {"ok": True, "result": result}
    except Exception as exc:  # noqa: BLE001 - reported to the server as a typed error
        kind_name = error_kind(exc)
        log_event(
            {
                "event": "run.failed",
                "jobId": spec.get("jobId"),
                "kind": kind_name,
                "message": str(exc),
            }
        )
        payload = {
            "ok": False,
            "error": {"message": str(exc), "kind": kind_name},
        }

    _write_json(Path(args.result), payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
