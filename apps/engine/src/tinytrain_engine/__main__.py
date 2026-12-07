"""Command-line entrypoint for the TinyTrain engine."""

from __future__ import annotations

import argparse
import json
import uuid
from collections.abc import Sequence
from typing import Any

from .data.cache import ensure_parquet, load_dataset
from .data.schema import preview_parquet, profile_parquet
from .storage.store import count_runs, delete_run, export_runs, list_runs, record_run
from .training.train import train_from_frame


def _print(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def _pairs(values: list[str], flag: str) -> dict[str, str]:
    pairs: dict[str, str] = {}
    for item in values:
        if "=" not in item:
            raise SystemExit(f"{flag} expects NAME=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key or not value:
            raise SystemExit(f"{flag} expects NAME=VALUE, got {item!r}")
        pairs[key] = value
    return pairs


def _columns_from_args(args: argparse.Namespace) -> dict[str, Any] | None:
    raw = getattr(args, "columns_json", None)
    columns: dict[str, Any] = {}
    if raw:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"--columns-json is not valid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise SystemExit("--columns-json must be an object")
        columns.update(parsed)
    for original, rename in _pairs(getattr(args, "rename", []), "--rename").items():
        columns.setdefault(original, {})["rename"] = rename
    for name, kind in _pairs(getattr(args, "type", []), "--type").items():
        columns.setdefault(name, {})["type"] = kind
    for name in getattr(args, "ignore", []):
        columns.setdefault(name, {})["type"] = "ignore"
    return columns or None


def _add_column_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--columns-json",
        default=None,
        help="Column override map as JSON (rename/type/ignore)",
    )
    parser.add_argument(
        "--rename",
        action="append",
        default=[],
        metavar="OLD=NEW",
        help="Rename a column (repeatable)",
    )
    parser.add_argument(
        "--type",
        action="append",
        default=[],
        metavar="NAME=TYPE",
        help="Force a column type: numeric, categorical, or ignore (repeatable)",
    )
    parser.add_argument(
        "--ignore",
        action="append",
        default=[],
        metavar="NAME",
        help="Ignore a feature column (repeatable)",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tinytrain-engine")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train a model on a CSV and print metrics")
    train_parser.add_argument("--csv", required=True)
    train_parser.add_argument("--target", required=True)
    train_parser.add_argument("--model", default="auto")
    train_parser.add_argument(
        "--task", default="auto", choices=["auto", "classification", "regression"]
    )
    train_parser.add_argument("--test-size", type=float, default=0.2)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument(
        "--cv",
        type=int,
        default=0,
        metavar="FOLDS",
        help="Report k-fold cross-validation (0 disables)",
    )
    train_parser.add_argument(
        "--tune",
        action="store_true",
        help="Search hyperparameters with randomized search before fitting",
    )
    train_parser.add_argument("--tune-iterations", type=int, default=12)
    train_parser.add_argument("--tune-folds", type=int, default=3)
    train_parser.add_argument(
        "--class-weight",
        default="none",
        choices=["none", "balanced"],
        help="Balance class weights for classification",
    )
    train_parser.add_argument(
        "--calibrate",
        default="none",
        choices=["none", "sigmoid", "isotonic"],
        help="Calibrate classification probabilities",
    )
    train_parser.add_argument("--calibration-folds", type=int, default=3)
    train_parser.add_argument("--cache-dir", default=None)
    train_parser.add_argument("--data-dir", default=None, help="Run history directory")
    train_parser.add_argument("--output", default=None, help="Write a .tinytrain bundle here")
    train_parser.add_argument(
        "--drop",
        action="append",
        default=[],
        metavar="COLUMN",
        help="Exclude a feature column (repeatable)",
    )
    _add_column_flags(train_parser)

    predict_parser = subparsers.add_parser(
        "predict", help="Run a trained bundle against a CSV"
    )
    predict_parser.add_argument("--bundle", required=True, help="Bundle directory or model path")
    predict_parser.add_argument("--csv", required=True)
    predict_parser.add_argument("--output", default=None, help="Write predictions CSV here")
    predict_parser.add_argument("--limit", type=int, default=20, help="Preview row count")
    predict_parser.add_argument("--cache-dir", default=None)
    _add_column_flags(predict_parser)

    inspect_parser = subparsers.add_parser("inspect", help="Profile a CSV dataset")
    inspect_parser.add_argument("--csv", required=True)
    inspect_parser.add_argument("--target", default=None)
    inspect_parser.add_argument("--cache-dir", default=None)

    preview_parser = subparsers.add_parser("preview", help="Print the first rows of a CSV")
    preview_parser.add_argument("--csv", required=True)
    preview_parser.add_argument("--limit", type=int, default=10)
    preview_parser.add_argument("--cache-dir", default=None)

    history_parser = subparsers.add_parser("history", help="List, delete, or export runs")
    history_parser.add_argument("--limit", type=int, default=20)
    history_parser.add_argument("--offset", type=int, default=0)
    history_parser.add_argument("--data-dir", default=None)
    history_parser.add_argument("--task", default=None)
    history_parser.add_argument("--model", default=None)
    history_parser.add_argument("--job-id", default=None)
    history_parser.add_argument("--since", default=None)
    history_parser.add_argument("--before", default=None)
    history_parser.add_argument("--delete", type=int, default=None, metavar="ID")
    history_parser.add_argument("--delete-job", default=None, metavar="JOB_ID")
    history_parser.add_argument("--export", default=None, metavar="PATH")
    history_parser.add_argument("--format", default="json", choices=["json", "csv"])

    subparsers.add_parser("serve", help="Run the stdio JSON-RPC engine")

    worker_parser = subparsers.add_parser("worker", help=argparse.SUPPRESS)
    worker_parser.add_argument("--job", required=True)
    worker_parser.add_argument("--result", required=True)

    args = parser.parse_args(argv)

    if args.command == "serve":
        from .protocol.server import main as serve_main

        return serve_main()

    if args.command == "worker":
        from .worker import main as worker_main

        return worker_main(["--job", args.job, "--result", args.result])

    if args.command == "inspect":
        parquet_path = ensure_parquet(args.csv, cache_dir=args.cache_dir)
        profile = profile_parquet(parquet_path, args.target)
        profile["parquetPath"] = str(parquet_path)
        _print(profile)
        return 0

    if args.command == "preview":
        parquet_path = ensure_parquet(args.csv, cache_dir=args.cache_dir)
        _print(preview_parquet(parquet_path, args.limit))
        return 0

    if args.command == "history":
        filters = {
            "task": args.task,
            "model": args.model,
            "job_id": args.job_id,
            "since": args.since,
            "before": args.before,
        }
        if args.delete is not None or args.delete_job:
            deleted = delete_run(
                data_dir=args.data_dir,
                run_id=args.delete,
                job_id=args.delete_job,
            )
            _print({"deleted": deleted})
            return 0
        if args.export:
            destination, exported = export_runs(
                path=args.export,
                data_dir=args.data_dir,
                format=args.format,
                limit=args.limit,
                **filters,
            )
            _print({"path": str(destination), "count": exported})
            return 0
        runs = list_runs(
            data_dir=args.data_dir,
            limit=args.limit,
            offset=args.offset,
            **filters,
        )
        _print(
            {
                "runs": runs,
                "total": count_runs(data_dir=args.data_dir, **filters),
                "limit": args.limit,
                "offset": args.offset,
            }
        )
        return 0

    if args.command == "predict":
        from .inference.predict import load_bundle, predict_frame

        frame, parquet_path = load_dataset(args.csv, cache_dir=args.cache_dir)
        bundle = load_bundle(args.bundle)
        output = {"path": args.output} if args.output else None
        result = predict_frame(
            bundle,
            frame,
            columns=_columns_from_args(args),
            output=output,
            preview_limit=args.limit,
        )
        result["jobId"] = f"cli-{uuid.uuid4().hex[:12]}"
        result["parquetPath"] = str(parquet_path)
        _print(result)
        return 0

    frame, _ = load_dataset(args.csv, cache_dir=args.cache_dir)
    result = train_from_frame(
        frame,
        target=args.target,
        model_id=args.model,
        task=args.task,
        test_size=args.test_size,
        seed=args.seed,
        export_dir=args.output,
        drop_columns=args.drop,
        columns=_columns_from_args(args),
        class_weight=args.class_weight,
        calibration=args.calibrate,
        calibration_folds=args.calibration_folds,
        cv_folds=args.cv,
        tune=args.tune,
        tune_iterations=args.tune_iterations,
        tune_folds=args.tune_folds,
    )
    result["jobId"] = f"cli-{uuid.uuid4().hex[:12]}"
    record_run(
        result,
        {
            "dataset": {"path": args.csv, "target": args.target},
            "split": {"testSize": args.test_size, "seed": args.seed},
        },
        data_dir=args.data_dir,
    )
    _print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
