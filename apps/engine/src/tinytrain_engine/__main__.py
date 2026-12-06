"""Command-line entrypoint for the TinyTrain engine."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from typing import Any

from .data.cache import load_dataset
from .data.schema import preview_frame, profile_frame
from .training.train import train_from_frame


def _print(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False))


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
    train_parser.add_argument("--cache-dir", default=None)
    train_parser.add_argument("--output", default=None, help="Write a .tinytrain bundle here")
    train_parser.add_argument(
        "--drop",
        action="append",
        default=[],
        metavar="COLUMN",
        help="Exclude a feature column (repeatable)",
    )

    inspect_parser = subparsers.add_parser("inspect", help="Profile a CSV dataset")
    inspect_parser.add_argument("--csv", required=True)
    inspect_parser.add_argument("--target", default=None)
    inspect_parser.add_argument("--cache-dir", default=None)

    preview_parser = subparsers.add_parser("preview", help="Print the first rows of a CSV")
    preview_parser.add_argument("--csv", required=True)
    preview_parser.add_argument("--limit", type=int, default=10)
    preview_parser.add_argument("--cache-dir", default=None)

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
        frame, parquet_path = load_dataset(args.csv, cache_dir=args.cache_dir)
        profile = profile_frame(frame, args.target)
        profile["parquetPath"] = str(parquet_path)
        _print(profile)
        return 0

    if args.command == "preview":
        frame, _ = load_dataset(args.csv, cache_dir=args.cache_dir)
        _print(preview_frame(frame, args.limit))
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
    )
    _print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
