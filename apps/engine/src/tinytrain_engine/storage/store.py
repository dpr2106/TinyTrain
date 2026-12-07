"""Local SQLite run history plus an append-only JSONL event log.

Storage is best-effort: a failure to persist history must never fail a training
run, so every write is wrapped and reported through a return value rather than an
exception.
"""

from __future__ import annotations

import csv
import json
import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..errors import InvalidRequest

DATA_ENV = "TINYTRAIN_DATA_DIR"
MAX_LIMIT = 500

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT,
    created_at TEXT NOT NULL,
    dataset_path TEXT,
    target TEXT,
    task TEXT,
    model TEXT,
    model_label TEXT,
    seed INTEGER,
    test_size REAL,
    timing_ms INTEGER,
    rows_json TEXT,
    metrics_json TEXT,
    cv_json TEXT,
    tuning_json TEXT,
    artifacts_json TEXT,
    options_json TEXT
)
"""

_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_runs_task ON runs (task)",
    "CREATE INDEX IF NOT EXISTS idx_runs_model ON runs (model)",
    "CREATE INDEX IF NOT EXISTS idx_runs_job_id ON runs (job_id)",
    "CREATE INDEX IF NOT EXISTS idx_runs_created_at ON runs (created_at)",
)

_FILTERS = {
    "task": "task = ?",
    "model": "model = ?",
    "job_id": "job_id = ?",
    "since": "created_at >= ?",
    "before": "created_at <= ?",
}


def default_data_dir() -> Path:
    override = os.environ.get(DATA_ENV)
    if override:
        return Path(override)
    local = os.environ.get("LOCALAPPDATA")
    base = Path(local) if local else Path.home() / ".local" / "share"
    return base / "TinyTrain"


def _data_dir(data_dir: str | Path | None) -> Path:
    return Path(data_dir) if data_dir is not None else default_data_dir()


def _log_path(directory: Path) -> Path:
    return directory / "logs" / "runs.jsonl"


def _connect(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.execute(_SCHEMA)
    columns = {
        str(row[1]) for row in connection.execute("PRAGMA table_info(runs)").fetchall()
    }
    if "options_json" not in columns:
        connection.execute("ALTER TABLE runs ADD COLUMN options_json TEXT")
    for statement in _INDEXES:
        connection.execute(statement)
    return connection


def log_event(event: dict[str, Any], *, data_dir: str | Path | None = None) -> Path | None:
    """Append one JSON event to ``logs/runs.jsonl``. Never raises."""
    try:
        directory = _data_dir(data_dir)
        path = _log_path(directory)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"createdAt": datetime.now(UTC).isoformat(timespec="seconds"), **event}
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return path
    except Exception:  # noqa: BLE001 - logging must never break training
        return None


def record_run(
    result: dict[str, Any],
    spec: dict[str, Any],
    *,
    data_dir: str | Path | None = None,
) -> Path | None:
    """Persist a completed run to SQLite and append a completion event."""
    directory = _data_dir(data_dir)
    dataset = spec.get("dataset") or {}
    split = spec.get("split") or {}
    job_id = result.get("jobId") or spec.get("jobId")

    options = {
        "classWeight": result.get("classWeight"),
        "calibration": result.get("calibration"),
        "columnOverrides": result.get("columnOverrides"),
    }
    event = {
        "event": "run.completed",
        "jobId": job_id,
        "task": result.get("task"),
        "model": result.get("model"),
        "target": result.get("target"),
        "metrics": result.get("metrics"),
        "crossValidation": result.get("crossValidation"),
        "tuning": result.get("tuning"),
    }
    log_event(event, data_dir=directory)

    try:
        db_path = directory / "tinytrain.db"
        directory.mkdir(parents=True, exist_ok=True)
        with _connect(db_path) as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    job_id, created_at, dataset_path, target, task, model,
                    model_label, seed, test_size, timing_ms, rows_json,
                    metrics_json, cv_json, tuning_json, artifacts_json, options_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    datetime.now(UTC).isoformat(timespec="seconds"),
                    dataset.get("path"),
                    result.get("target"),
                    result.get("task"),
                    result.get("model"),
                    result.get("modelLabel"),
                    split.get("seed"),
                    split.get("testSize"),
                    result.get("timingMs"),
                    _dump(result.get("rows")),
                    _dump(result.get("metrics")),
                    _dump(result.get("crossValidation")),
                    _dump(result.get("tuning")),
                    _dump(result.get("artifacts")),
                    _dump(options),
                ),
            )
        return db_path
    except Exception:  # noqa: BLE001 - history must never break training
        return None


def _dump(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False)


def _load(value: str | None) -> Any:
    if value is None:
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return None


def _where(
    *,
    task: str | None,
    model: str | None,
    job_id: str | None,
    since: str | None,
    before: str | None,
) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    values: list[Any] = []
    if before and len(before) == 10 and before[4] == "-" and before[7] == "-":
        before = f"{before}T23:59:59+00:00"
    for key, value in (
        ("task", task),
        ("model", model),
        ("job_id", job_id),
        ("since", since),
        ("before", before),
    ):
        if value:
            clauses.append(_FILTERS[key])
            values.append(value)
    if not clauses:
        return "", values
    return " WHERE " + " AND ".join(clauses), values


def _row_to_run(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "jobId": row["job_id"],
        "createdAt": row["created_at"],
        "datasetPath": row["dataset_path"],
        "target": row["target"],
        "task": row["task"],
        "model": row["model"],
        "modelLabel": row["model_label"],
        "seed": row["seed"],
        "testSize": row["test_size"],
        "timingMs": row["timing_ms"],
        "rows": _load(row["rows_json"]),
        "metrics": _load(row["metrics_json"]),
        "crossValidation": _load(row["cv_json"]),
        "tuning": _load(row["tuning_json"]),
        "artifacts": _load(row["artifacts_json"]),
        "options": _load(row["options_json"]),
    }


def list_runs(
    *,
    data_dir: str | Path | None = None,
    limit: int = 50,
    offset: int = 0,
    task: str | None = None,
    model: str | None = None,
    job_id: str | None = None,
    since: str | None = None,
    before: str | None = None,
) -> list[dict[str, Any]]:
    """Return recent runs, newest first. Returns ``[]`` on any storage error."""
    try:
        db_path = _data_dir(data_dir) / "tinytrain.db"
        if not db_path.exists():
            return []
        where, values = _where(
            task=task, model=model, job_id=job_id, since=since, before=before
        )
        with _connect(db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                f"SELECT * FROM runs{where} ORDER BY id DESC LIMIT ? OFFSET ?",  # noqa: S608
                [*values, max(1, min(int(limit), MAX_LIMIT)), max(0, int(offset))],
            ).fetchall()
        return [_row_to_run(row) for row in rows]
    except Exception:  # noqa: BLE001 - history reads are best-effort
        return []


def count_runs(
    *,
    data_dir: str | Path | None = None,
    task: str | None = None,
    model: str | None = None,
    job_id: str | None = None,
    since: str | None = None,
    before: str | None = None,
) -> int:
    try:
        db_path = _data_dir(data_dir) / "tinytrain.db"
        if not db_path.exists():
            return 0
        where, values = _where(
            task=task, model=model, job_id=job_id, since=since, before=before
        )
        with _connect(db_path) as conn:
            row = conn.execute(
                f"SELECT COUNT(*) FROM runs{where}",  # noqa: S608
                values,
            ).fetchone()
        return int(row[0]) if row else 0
    except Exception:  # noqa: BLE001
        return 0


def delete_run(
    *,
    data_dir: str | Path | None = None,
    run_id: int | None = None,
    job_id: str | None = None,
) -> int:
    if run_id is None and not job_id:
        raise InvalidRequest("history.delete needs an id or jobId")
    try:
        db_path = _data_dir(data_dir) / "tinytrain.db"
        if not db_path.exists():
            return 0
        clauses: list[str] = []
        values: list[Any] = []
        if run_id is not None:
            clauses.append("id = ?")
            values.append(int(run_id))
        if job_id:
            clauses.append("job_id = ?")
            values.append(job_id)
        with _connect(db_path) as conn:
            cursor = conn.execute(
                f"DELETE FROM runs WHERE {' AND '.join(clauses)}",  # noqa: S608
                values,
            )
            deleted = int(cursor.rowcount)
        return max(0, deleted)
    except InvalidRequest:
        raise
    except Exception as exc:  # noqa: BLE001
        raise InvalidRequest(f"could not delete history: {exc}") from exc


_CSV_FIELDS = [
    "id",
    "jobId",
    "createdAt",
    "datasetPath",
    "target",
    "task",
    "model",
    "modelLabel",
    "seed",
    "testSize",
    "timingMs",
    "rows",
    "metrics",
    "crossValidation",
    "tuning",
    "artifacts",
    "options",
]


def export_runs(
    *,
    path: str | Path,
    data_dir: str | Path | None = None,
    format: str = "json",
    limit: int = MAX_LIMIT,
    task: str | None = None,
    model: str | None = None,
    job_id: str | None = None,
    since: str | None = None,
    before: str | None = None,
) -> tuple[Path, int]:
    if format not in {"json", "csv"}:
        raise InvalidRequest("format must be 'json' or 'csv'")
    runs = list_runs(
        data_dir=data_dir,
        limit=limit,
        task=task,
        model=model,
        job_id=job_id,
        since=since,
        before=before,
    )
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if format == "json":
        destination.write_text(
            json.dumps(runs, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    else:
        with destination.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=_CSV_FIELDS)
            writer.writeheader()
            for run in runs:
                writer.writerow(
                    {
                        field: json.dumps(run[field], ensure_ascii=False)
                        if isinstance(run.get(field), (dict, list))
                        else run.get(field)
                        for field in _CSV_FIELDS
                    }
                )
    return destination, len(runs)
