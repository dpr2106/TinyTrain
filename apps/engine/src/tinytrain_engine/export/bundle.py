"""Versioned `.tinytrain` model bundle and self-contained HTML report."""

from __future__ import annotations

import html
import json
import platform
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import joblib

BUNDLE_FORMAT_VERSION = "1"

PREDICT_SCRIPT = '''"""Batch inference for a TinyTrain bundle.

Usage:
    python predict.py INPUT.csv [OUTPUT.csv]
"""

from pathlib import Path
import sys

import joblib
import pandas as pd

bundle = Path(__file__).resolve().parent
artifact = joblib.load(bundle / "pipeline.joblib")
pipeline = artifact["pipeline"]

if len(sys.argv) < 2:
    raise SystemExit("usage: python predict.py INPUT.csv [OUTPUT.csv]")

input_path = sys.argv[1]
output_path = sys.argv[2] if len(sys.argv) > 2 else str(bundle / "predictions.csv")

frame = pd.read_csv(input_path)
overrides = artifact.get("columnSummary") or {}
renamed = overrides.get("renamed") or {}
if renamed:
    frame = frame.rename(columns=renamed)
typed = overrides.get("typed") or {}
for column, kind in typed.items():
    if column in frame.columns and kind == "numeric":
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    elif column in frame.columns and kind == "categorical":
        series = frame[column]
        frame[column] = pd.Series(
            [None if pd.isna(value) else str(value) for value in series],
            index=frame.index,
            dtype=object,
        )

for column in artifact.get("categoricalColumns") or []:
    if column in frame.columns:
        series = frame[column]
        frame[column] = pd.Series(
            [None if pd.isna(value) else str(value) for value in series],
            index=frame.index,
            dtype=object,
        )
for column in artifact.get("numericColumns") or []:
    if column in frame.columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")

missing = [c for c in artifact["featureColumns"] if c not in frame.columns]
if missing:
    raise SystemExit(f"missing required columns: {missing}")

predictions = pipeline.predict(frame[artifact["featureColumns"]])
out = pd.DataFrame({"prediction": predictions})
if artifact.get("task") == "classification":
    out["prediction"] = out["prediction"].astype(str)
    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(frame[artifact["featureColumns"]])
        classes = [str(label) for label in getattr(pipeline, "classes_", [])]
        labels = classes or [str(label) for label in (artifact.get("labels") or [])]
        if len(labels) == probabilities.shape[1]:
            for position, label in enumerate(labels):
                out[f"probability_{label}"] = probabilities[:, position]
out.to_csv(output_path, index=False)
print(f"wrote {len(out)} predictions to {output_path}")
'''


def _version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "unknown"


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _report_html(result: dict[str, Any], created_at: str) -> str:
    metric_rows = []
    for name, value in (result.get("metrics") or {}).items():
        if name == "confusionMatrix" or isinstance(value, bool):
            continue
        if isinstance(value, int | float):
            metric_rows.append((name, f"{value:.4f}"))
    metric_html = "\n".join(
        f"<tr><td>{html.escape(str(name))}</td><td>{html.escape(str(value))}</td></tr>"
        for name, value in metric_rows
    )

    cm_html = ""
    matrix = (result.get("metrics") or {}).get("confusionMatrix")
    if isinstance(matrix, dict) and matrix.get("matrix"):
        labels = matrix.get("labels") or []
        header = "".join(f"<th>{html.escape(str(label))}</th>" for label in labels)
        body = ""
        for label, row in zip(labels, matrix["matrix"], strict=False):
            cells = "".join(f"<td>{int(value)}</td>" for value in row)
            body += f"<tr><th>{html.escape(str(label))}</th>{cells}</tr>"
        cm_html = (
            "<h2>Confusion matrix</h2><table><thead><tr><th></th>"
            f"{header}</tr></thead><tbody>{body}</tbody></table>"
        )

    rows = result.get("rows") or {}
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>TinyTrain report</title>
<style>
body{{font-family:'Segoe UI',system-ui,sans-serif;margin:40px;color:#0f172a}}
h1{{margin-bottom:0}}h2{{margin-top:28px}}
.muted{{color:#64748b}}
table{{border-collapse:collapse;margin-top:12px}}
td,th{{border:1px solid #cbd5e1;padding:6px 10px;text-align:left}}
thead th{{background:#f1f5f9}}
</style></head><body>
<h1>TinyTrain</h1>
<p class="muted">Model report · generated {html.escape(created_at)}</p>
<table><tbody>
<tr><td>Task</td><td>{html.escape(str(result.get("task")))}</td></tr>
<tr><td>Model</td><td>{html.escape(str(result.get("modelLabel") or result.get("model")))}</td></tr>
<tr><td>Target</td><td>{html.escape(str(result.get("target")))}</td></tr>
<tr><td>Rows (total / train / test)</td>
<td>{rows.get("total")} / {rows.get("train")} / {rows.get("test")}</td></tr>
</tbody></table>
<h2>Metrics</h2>
<table><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody>{metric_html}</tbody></table>
{cm_html}
<p class="muted">Self-contained report. No training rows are embedded.</p>
</body></html>"""


def write_bundle(
    *,
    pipeline: Any,
    result: dict[str, Any],
    feature_columns: list[str],
    export_dir: str | Path,
    seed: int,
    column_overrides: dict[str, Any] | None = None,
    column_summary: dict[str, Any] | None = None,
    class_weight: str = "none",
    calibration: dict[str, Any] | None = None,
) -> dict[str, str]:
    bundle_dir = Path(export_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    created_at = datetime.now(UTC).isoformat(timespec="seconds")

    pipeline_classes = [str(label) for label in getattr(pipeline, "classes_", [])]
    bundle_labels = (
        pipeline_classes
        if result.get("task") == "classification" and pipeline_classes
        else result.get("labels")
    )
    features_meta = result.get("features") or {}

    model_path = bundle_dir / "pipeline.joblib"
    joblib.dump(
        {
            "formatVersion": BUNDLE_FORMAT_VERSION,
            "pipeline": pipeline,
            "featureColumns": feature_columns,
            "numericColumns": list(features_meta.get("numeric") or []),
            "categoricalColumns": list(features_meta.get("categorical") or []),
            "target": result.get("target"),
            "task": result.get("task"),
            "labels": bundle_labels,
            "columnOverrides": column_overrides or {},
            "columnSummary": column_summary or {},
            "classWeight": class_weight,
            "calibration": calibration,
        },
        model_path,
        compress=3,
    )

    metrics_path = bundle_dir / "metrics.json"
    _write_json(metrics_path, result.get("metrics") or {})

    manifest = {
        "bundleFormatVersion": BUNDLE_FORMAT_VERSION,
        "engineVersion": _version("tinytrain-engine"),
        "createdAt": created_at,
        "task": result.get("task"),
        "model": result.get("model"),
        "modelLabel": result.get("modelLabel"),
        "target": result.get("target"),
        "seed": seed,
        "rows": result.get("rows"),
        "features": result.get("features"),
        "featureColumns": feature_columns,
        "labels": bundle_labels,
        "metrics": result.get("metrics"),
        "importances": result.get("featureImportance"),
        "columnOverrides": column_overrides or {},
        "columnSummary": column_summary or {},
        "classWeight": class_weight,
        "calibration": calibration,
        "environment": {
            "python": platform.python_version(),
            "scikit-learn": _version("scikit-learn"),
            "pandas": _version("pandas"),
            "numpy": _version("numpy"),
            "joblib": _version("joblib"),
        },
        "security": {
            "serialization": "joblib/pickle; trusted, app-generated bundles only",
        },
    }
    manifest_path = bundle_dir / "manifest.json"
    _write_json(manifest_path, manifest)

    requirements_path = bundle_dir / "requirements.txt"
    requirements_path.write_text(
        "\n".join(
            [
                f"joblib=={_version('joblib')}",
                f"numpy=={_version('numpy')}",
                f"pandas=={_version('pandas')}",
                f"pyarrow=={_version('pyarrow')}",
                f"scikit-learn=={_version('scikit-learn')}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    predict_path = bundle_dir / "predict.py"
    predict_path.write_text(PREDICT_SCRIPT, encoding="utf-8")

    report_path = bundle_dir / "report.html"
    report_path.write_text(_report_html(result, created_at), encoding="utf-8")

    return {
        "bundleDir": str(bundle_dir),
        "modelPath": str(model_path),
        "manifestPath": str(manifest_path),
        "metricsPath": str(metrics_path),
        "reportPath": str(report_path),
        "predictScript": str(predict_path),
        "requirementsPath": str(requirements_path),
    }
