from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from tinytrain_engine.storage.store import (
    count_runs,
    delete_run,
    export_runs,
    list_runs,
    log_event,
    record_run,
)


def _result() -> dict:
    return {
        "jobId": "job-1",
        "task": "classification",
        "model": "logistic_regression",
        "modelLabel": "Logistic Regression",
        "target": "label",
        "rows": {"total": 10, "train": 8, "test": 2},
        "metrics": {"accuracy": 0.9},
        "crossValidation": {"folds": 3, "mean": 0.88, "scores": [0.8, 0.9, 0.94]},
        "tuning": {"strategy": "random", "bestParams": {"model__C": 1.0}},
        "timingMs": 12,
    }


def _spec() -> dict:
    return {
        "jobId": "job-1",
        "dataset": {"path": "fixtures/datasets/iris.csv", "target": "label"},
        "split": {"testSize": 0.2, "seed": 42},
    }


def test_record_and_list_runs(tmp_path: Path) -> None:
    db_path = record_run(_result(), _spec(), data_dir=tmp_path)
    assert db_path is not None
    assert db_path.exists()

    runs = list_runs(data_dir=tmp_path)
    assert len(runs) == 1
    run = runs[0]
    assert run["jobId"] == "job-1"
    assert run["task"] == "classification"
    assert run["metrics"]["accuracy"] == 0.9
    assert run["crossValidation"]["folds"] == 3
    assert run["tuning"]["bestParams"]["model__C"] == 1.0
    assert run["seed"] == 42
    assert run["testSize"] == 0.2


def test_list_runs_empty_when_absent(tmp_path: Path) -> None:
    assert list_runs(data_dir=tmp_path) == []


def test_log_event_appends_jsonl(tmp_path: Path) -> None:
    path = log_event({"event": "run.failed", "kind": "internal"}, data_dir=tmp_path)
    assert path is not None
    assert path.exists()
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert "run.failed" in lines[0]


def _seed_runs(data_dir: Path) -> None:
    for index in range(3):
        result = _result()
        result["jobId"] = f"job-{index}"
        result["task"] = "classification" if index < 2 else "regression"
        result["model"] = "logistic_regression" if index < 2 else "ridge_regression"
        result["classWeight"] = "balanced" if index == 0 else None
        spec = _spec()
        spec["jobId"] = f"job-{index}"
        record_run(result, spec, data_dir=data_dir)


def test_history_filters_pagination_and_total(tmp_path: Path) -> None:
    _seed_runs(tmp_path)
    assert count_runs(data_dir=tmp_path) == 3
    assert len(list_runs(data_dir=tmp_path, limit=2)) == 2
    assert len(list_runs(data_dir=tmp_path, limit=2, offset=2)) == 1
    assert count_runs(data_dir=tmp_path, task="classification") == 2
    assert len(list_runs(data_dir=tmp_path, task="classification")) == 2
    assert len(list_runs(data_dir=tmp_path, model="ridge_regression")) == 1
    assert len(list_runs(data_dir=tmp_path, job_id="job-2")) == 1
    first = list_runs(data_dir=tmp_path, limit=1)[0]
    assert first["jobId"] == "job-2"
    assert first["options"]["classWeight"] is None


def test_history_delete_by_id_and_job(tmp_path: Path) -> None:
    _seed_runs(tmp_path)
    runs = list_runs(data_dir=tmp_path)
    assert delete_run(data_dir=tmp_path, run_id=int(runs[0]["id"])) == 1
    assert delete_run(data_dir=tmp_path, job_id="job-0") == 1
    assert count_runs(data_dir=tmp_path) == 1


def test_history_export_json_and_csv(tmp_path: Path) -> None:
    _seed_runs(tmp_path)
    json_path, json_count = export_runs(
        path=tmp_path / "history.json", data_dir=tmp_path
    )
    assert json_count == 3
    exported = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(exported) == 3

    csv_path, csv_count = export_runs(
        path=tmp_path / "history.csv",
        data_dir=tmp_path,
        format="csv",
        task="classification",
    )
    assert csv_count == 2
    lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("id,jobId,createdAt")


def test_sqlite_creates_filter_indexes(tmp_path: Path) -> None:
    db_path = record_run(_result(), _spec(), data_dir=tmp_path)
    assert db_path is not None
    with sqlite3.connect(db_path) as conn:
        indexes = {str(row[1]) for row in conn.execute("PRAGMA index_list(runs)").fetchall()}
    assert {
        "idx_runs_task",
        "idx_runs_model",
        "idx_runs_job_id",
        "idx_runs_created_at",
    }.issubset(indexes)


def test_history_date_only_before_includes_same_day(tmp_path: Path) -> None:
    record_run(_result(), _spec(), data_dir=tmp_path)
    created_date = list_runs(data_dir=tmp_path)[0]["createdAt"][:10]
    assert count_runs(data_dir=tmp_path, before=created_date) == 1
