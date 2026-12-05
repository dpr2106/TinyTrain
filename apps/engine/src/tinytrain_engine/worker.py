"""Isolated training worker process.

The server spawns one worker per job. The worker reads a job spec, streams progress
as JSON lines on stdout (never logs), and writes a result JSON file. Killing this
process is a safe hard-cancel.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from .data.cache import load_dataset
from .protocol.codec import write_message
from .training.train import train_from_frame


def _progress(phase: str, value: float, message: str) -> None:
    write_message({"type": "progress", "phase": phase, "progress": value, "message": message})


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tinytrain-engine worker")
    parser.add_argument("--job", required=True)
    parser.add_argument("--result", required=True)
    args = parser.parse_args(argv)

    spec = json.loads(Path(args.job).read_text(encoding="utf-8"))
    dataset = spec["dataset"]
    split = spec.get("split") or {}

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
    )
    result["jobId"] = spec.get("jobId")
    result["parquetPath"] = str(parquet_path)
    Path(args.result).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
