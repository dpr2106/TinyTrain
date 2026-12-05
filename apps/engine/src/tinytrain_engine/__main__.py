"""Command-line entrypoint for the TinyTrain engine."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from .data.cache import load_dataset
from .training.train import train_from_frame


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

    frame, _ = load_dataset(args.csv, cache_dir=args.cache_dir)
    result = train_from_frame(
        frame,
        target=args.target,
        model_id=args.model,
        task=args.task,
        test_size=args.test_size,
        seed=args.seed,
        export_dir=args.output,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
