#!/usr/bin/env python
"""Low-spec training benchmark for TinyTrain.

Runs every V1 model on synthetic tabular data at several row counts and records
wall-clock fit time and peak process memory. Each measurement runs in a fresh
subprocess so peak working set is not polluted by earlier runs.

Threads are capped via BENCH_THREADS (OpenMP/BLAS) to approximate a low-end,
dual-core CPU. On this project's baseline hardware the intent is: "does a 16 GB
CPU-only laptop train these datasets comfortably?"

Usage:
    uv run --project apps/engine python scripts/benchmark.py
    uv run --project apps/engine python scripts/benchmark.py --rows 2000 10000 --threads 2
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import subprocess
import sys
from ctypes import wintypes
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROWS = [2_000, 10_000, 50_000]
CLASSIFICATION_MODELS = [
    "logistic_regression",
    "random_forest_classifier",
    "hist_gradient_boosting_classifier",
]
REGRESSION_MODELS = [
    "ridge_regression",
    "random_forest_regressor",
    "hist_gradient_boosting_regressor",
]


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _memory_mb() -> tuple[float, float]:
    """Return (current working set MB, peak working set MB). Windows only."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    try:
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        get_memory = psapi.GetProcessMemoryInfo
    except OSError:
        get_memory = kernel32.K32GetProcessMemoryInfo

    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    get_memory.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_ProcessMemoryCounters),
        wintypes.DWORD,
    ]
    get_memory.restype = wintypes.BOOL

    counters = _ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    if not get_memory(
        kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    return (
        counters.WorkingSetSize / (1024 * 1024),
        counters.PeakWorkingSetSize / (1024 * 1024),
    )


def _make_frame(rows: int, task: str, seed: int = 42):
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    numeric = rng.normal(size=(rows, 6))
    frame = pd.DataFrame(numeric, columns=[f"num_{i}" for i in range(6)])
    frame["cat_a"] = rng.choice(["red", "green", "blue"], size=rows)
    frame["cat_b"] = rng.choice(["s", "m", "l", "xl"], size=rows)
    if task == "classification":
        score = numeric[:, 0] * 1.2 + numeric[:, 1] * 0.8 - numeric[:, 2] * 0.5
        score += rng.normal(scale=0.8, size=rows)
        frame["target"] = np.where(score > 0, "yes", "no")
    else:
        value = numeric[:, 0] * 2.0 - numeric[:, 1] * 1.5 + numeric[:, 2] * 0.7
        value += rng.normal(scale=0.5, size=rows)
        frame["target"] = value
    return frame


def run_single(task: str, model: str, rows: int) -> dict:
    import warnings

    warnings.filterwarnings("ignore")

    from tinytrain_engine.training.train import train_from_frame

    frame = _make_frame(rows, task)
    baseline_mb, _ = _memory_mb()
    result = train_from_frame(frame, target="target", model_id=model, task=task)
    _, peak_mb = _memory_mb()
    metrics = result["metrics"]
    metric_name = "accuracy" if task == "classification" else "r2"
    return {
        "task": task,
        "model": result["model"],
        "modelLabel": result["modelLabel"],
        "rows": rows,
        "features": len(frame.columns) - 1,
        "fitSeconds": round(result["timingMs"] / 1000, 3),
        "baselineMb": round(baseline_mb, 1),
        "peakMb": round(peak_mb, 1),
        "metricName": metric_name,
        "metric": round(float(metrics[metric_name]), 4),
    }


def run_driver(rows_list: list[int], threads: int | None, out_path: Path) -> None:
    env = os.environ.copy()
    if threads:
        for key in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            env[key] = str(threads)
    env["BENCH_THREADS"] = str(threads or 0)

    plan = []
    for rows in rows_list:
        for model in CLASSIFICATION_MODELS:
            plan.append(("classification", model, rows))
        for model in REGRESSION_MODELS:
            plan.append(("regression", model, rows))

    results: list[dict] = []
    for index, (task, model, rows) in enumerate(plan, start=1):
        print(f"[{index}/{len(plan)}] {task} {model} rows={rows} ...", flush=True)
        proc = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--single",
                "--task",
                task,
                "--model",
                model,
                "--rows",
                str(rows),
            ],
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
            raise SystemExit(f"benchmark failed for {model} rows={rows}")
        line = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")][-1]
        record = json.loads(line)
        results.append(record)
        print(
            f"    fit={record['fitSeconds']}s peak={record['peakMb']}MB "
            f"{record['metricName']}={record['metric']}",
            flush=True,
        )

    markdown = render_markdown(results, threads)
    out_path.write_text(markdown, encoding="utf-8")
    print(f"\nWrote {out_path}")
    print(markdown)


def render_markdown(results: list[dict], threads: int | None) -> str:
    rows_list = sorted({r["rows"] for r in results})
    lines = [
        "# TinyTrain low-spec training benchmark",
        "",
        (
            "Generated by `scripts/benchmark.py` on synthetic tabular data "
            "(6 numeric + 2 categorical features). Each row is a fresh process; "
            "peak memory is the process peak working set (interpreter + scikit-learn "
            "import overhead included)."
        ),
        "",
        (
            f"- Threads: {'all available' if not threads else threads} "
            "(OpenMP/BLAS capped to approximate a low-end CPU)"
        ),
        f"- Platform: {platform.platform()}",
        f"- Processor: {platform.processor() or 'unknown'}",
        "",
    ]
    for task in ("classification", "regression"):
        subset = [r for r in results if r["task"] == task]
        if not subset:
            continue
        metric_name = subset[0]["metricName"]
        lines += [
            f"## {task.capitalize()}",
            "",
            f"| Rows | Model | Fit time (s) | Peak RAM (MB) | {metric_name} |",
            "|---:|---|---:|---:|---:|",
        ]
        for rows in rows_list:
            for record in [r for r in subset if r["rows"] == rows]:
                lines.append(
                    f"| {rows:,} | {record['modelLabel']} | {record['fitSeconds']} | "
                    f"{record['peakMb']} | {record['metric']} |"
                )
        lines.append("")
    lines += [
        "## Notes",
        "",
        "- All training is single-machine and offline; no GPU or network access is used.",
        "- Random forests use `n_jobs=1` by design for predictable low-spec behaviour.",
        "- Histogram gradient boosting and linear models scale with the thread cap above.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="TinyTrain low-spec benchmark")
    parser.add_argument("--rows", nargs="+", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "docs" / "benchmarks.md",
    )
    parser.add_argument("--single", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--task", default="classification", help=argparse.SUPPRESS)
    parser.add_argument(
        "--model", default="logistic_regression", help=argparse.SUPPRESS
    )
    args = parser.parse_args()

    if args.single:
        print(json.dumps(run_single(args.task, args.model, args.rows[0])))
        return

    run_driver(args.rows, args.threads, args.out)


if __name__ == "__main__":
    main()
