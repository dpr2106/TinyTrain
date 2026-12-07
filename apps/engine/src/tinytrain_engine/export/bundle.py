"""Versioned `.tinytrain` model bundle and self-contained HTML report."""

from __future__ import annotations

import hashlib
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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _importance_svg(entries: list[dict[str, Any]], title: str) -> str:
    top = [entry for entry in entries if isinstance(entry.get("importance"), int | float)][:10]
    if not top:
        return ""
    max_val = max(max(abs(float(entry["importance"])) for entry in top), 1e-9)
    row_h = 28
    label_w = 175
    bar_w = 270
    value_w = 65
    width = label_w + bar_w + value_w
    height = len(top) * row_h + 18
    bars: list[str] = []
    for index, entry in enumerate(top):
        val = float(entry["importance"])
        ratio = max(0.0, min(1.0, abs(val) / max_val))
        w = max(2.0, ratio * bar_w)
        y = 10 + index * row_h
        name = html.escape(str(entry["feature"])[:24])
        fill = "#2563eb" if val >= 0 else "#dc2626"
        bars.append(
            f'<text x="{label_w - 8}" y="{y + 15}" text-anchor="end" '
            f'font-size="12" fill="#334155">{name}</text>'
            f'<rect x="{label_w}" y="{y + 3}" width="{w:.1f}" height="16" '
            f'rx="3" fill="{fill}" opacity="0.88"/>'
            f'<text x="{label_w + bar_w + 8}" y="{y + 15}" font-size="11" '
            f'fill="#475569">{val:.4f}</text>'
        )
    return (
        f"<h2>{html.escape(title)}</h2>"
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="{html.escape(title)}" '
        'style="max-width:100%;height:auto;background:#f8fafc;border:1px solid #e2e8f0;'
        'border-radius:8px;padding:8px">'
        + "".join(bars)
        + "</svg>"
    )


def _roc_svg(roc_curve: dict[str, Any] | None, roc_auc: float | None) -> str:
    if not isinstance(roc_curve, dict):
        return ""
    fprs = roc_curve.get("fpr") or []
    tprs = roc_curve.get("tpr") or []
    if len(fprs) < 2 or len(fprs) != len(tprs):
        return ""
    size = 240
    pad = 28
    plot = size - 2 * pad
    points = " ".join(
        f"{pad + float(x) * plot:.1f},{pad + (1.0 - float(y)) * plot:.1f}"
        for x, y in zip(fprs, tprs, strict=False)
    )
    auc_text = f"AUC = {roc_auc:.4f}" if isinstance(roc_auc, int | float) else "ROC"
    return (
        f"<h2>ROC curve ({html.escape(auc_text)})</h2>"
        f'<svg viewBox="0 0 {size} {size}" width="{size}" height="{size}" '
        'style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px">'
        f'<rect x="{pad}" y="{pad}" width="{plot}" height="{plot}" '
        'fill="#ffffff" stroke="#cbd5e1"/>'
        f'<line x1="{pad}" y1="{pad + plot}" x2="{pad + plot}" y2="{pad}" '
        'stroke="#94a3b8" stroke-dasharray="4 4"/>'
        f'<polyline fill="none" stroke="#2563eb" stroke-width="2.5" points="{points}"/>'
        f'<text x="{size / 2}" y="{size - 6}" text-anchor="middle" font-size="11" '
        'fill="#475569">False Positive Rate</text>'
        "</svg>"
    )


def _report_html(
    result: dict[str, Any], created_at: str, bundle_sha256: str = ""
) -> str:
    metrics = result.get("metrics") or {}
    metric_rows = []
    for name, value in metrics.items():
        if name in {
            "confusionMatrix",
            "perClass",
            "rocCurve",
            "calibrationCurve",
            "residualQuantiles",
        }:
            continue
        if isinstance(value, bool):
            continue
        if isinstance(value, int | float):
            metric_rows.append((name, f"{value:.4f}"))
    metric_html = "\n".join(
        f"<tr><td>{html.escape(str(name))}</td><td>{html.escape(str(value))}</td></tr>"
        for name, value in metric_rows
    )

    per_class_html = ""
    per_class = metrics.get("perClass")
    if isinstance(per_class, dict) and per_class:
        rows_pc = "".join(
            f"<tr><td>{html.escape(str(label))}</td>"
            f"<td>{float(stats['precision']):.4f}</td>"
            f"<td>{float(stats['recall']):.4f}</td>"
            f"<td>{float(stats['f1']):.4f}</td>"
            f"<td>{int(stats['support'])}</td></tr>"
            for label, stats in per_class.items()
        )
        per_class_html = (
            "<h2>Per-class metrics</h2><table><thead><tr>"
            "<th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th>"
            f"</tr></thead><tbody>{rows_pc}</tbody></table>"
        )

    cm_html = ""
    matrix = metrics.get("confusionMatrix")
    if isinstance(matrix, dict) and matrix.get("matrix"):
        labels = matrix.get("labels") or []
        flat = [int(cell) for row in matrix["matrix"] for cell in row]
        max_cell = max(flat) if flat else 1
        header = "".join(f"<th>{html.escape(str(label))}</th>" for label in labels)
        body = ""
        for label, row in zip(labels, matrix["matrix"], strict=False):
            cells = ""
            for value in row:
                alpha = 0.08 + 0.35 * (int(value) / max(1, max_cell))
                cells += (
                    f'<td style="background:rgba(37,99,235,{alpha:.2f});text-align:right">'
                    f"{int(value)}</td>"
                )
            body += f"<tr><th>{html.escape(str(label))}</th>{cells}</tr>"
        cm_html = (
            "<h2>Confusion matrix</h2><table><thead><tr><th></th>"
            f"{header}</tr></thead><tbody>{body}</tbody></table>"
        )

    quantiles_html = ""
    quantiles = metrics.get("residualQuantiles")
    if isinstance(quantiles, dict) and quantiles:
        q_rows = "".join(
            f"<tr><td>{html.escape(str(k))}</td><td>{float(v):.4f}</td></tr>"
            for k, v in quantiles.items()
            if isinstance(v, int | float)
        )
        quantiles_html = (
            "<h2>Residual quantiles (actual - predicted)</h2>"
            "<table><thead><tr><th>Statistic</th><th>Value</th></tr></thead>"
            f"<tbody>{q_rows}</tbody></table>"
        )

    perm_entries = result.get("permutationImportance")
    feat_entries = result.get("featureImportance")
    importance_svg = (
        _importance_svg(perm_entries, "Held-out permutation importance")
        if isinstance(perm_entries, list) and perm_entries
        else (
            _importance_svg(feat_entries, "Model feature importance")
            if isinstance(feat_entries, list)
            else ""
        )
    )
    roc_svg = _roc_svg(metrics.get("rocCurve"), metrics.get("rocAuc"))

    cv = result.get("crossValidation")
    cv_summary = (
        f"{cv.get('folds')}-fold {cv.get('scoring')}: "
        f"{float(cv.get('mean', 0.0)):.4f} ± {float(cv.get('std', 0.0)):.4f}"
        if isinstance(cv, dict)
        else "disabled"
    )
    rows = result.get("rows") or {}
    short_hash = html.escape(bundle_sha256[:16]) if bundle_sha256 else "n/a"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>TinyTrain report</title>
<style>
body{{font-family:'Segoe UI',system-ui,sans-serif;margin:40px;color:#0f172a;max-width:960px}}
h1{{margin-bottom:4px}}h2{{margin-top:28px;font-size:1.1rem}}
.muted{{color:#64748b;font-size:0.9rem}}
.grid{{display:flex;gap:24px;flex-wrap:wrap;align-items:flex-start}}
table{{border-collapse:collapse;margin-top:10px}}
td,th{{border:1px solid #cbd5e1;padding:6px 10px;text-align:left;font-size:0.9rem}}
thead th{{background:#f1f5f9}}
code{{background:#f1f5f9;padding:2px 6px;border-radius:4px}}
</style></head><body>
<h1>TinyTrain Model Report</h1>
<p class="muted">Generated {html.escape(created_at)} · SHA-256 <code>{short_hash}</code></p>
<table><tbody>
<tr><td>Task</td><td>{html.escape(str(result.get("task")))}</td></tr>
<tr><td>Model</td><td>{html.escape(str(result.get("modelLabel") or result.get("model")))}</td></tr>
<tr><td>Target</td><td>{html.escape(str(result.get("target")))}</td></tr>
<tr><td>Rows (total / train / test)</td>
<td>{rows.get("total")} / {rows.get("train")} / {rows.get("test")}</td></tr>
<tr><td>Cross-validation</td><td>{html.escape(cv_summary)}</td></tr>
</tbody></table>
<h2>Metrics</h2>
<table><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody>{metric_html}</tbody></table>
<div class="grid">
<div>{cm_html}{per_class_html}{quantiles_html}</div>
<div>{roc_svg}</div>
</div>
{importance_svg}
<p class="muted">Self-contained offline report. No training rows are embedded.</p>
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
    feature_baseline: dict[str, dict[str, Any]] | None = None,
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
    bundle_sha256 = _sha256(model_path)

    metrics_path = bundle_dir / "metrics.json"
    _write_json(metrics_path, result.get("metrics") or {})

    manifest = {
        "bundleFormatVersion": BUNDLE_FORMAT_VERSION,
        "bundleSha256": bundle_sha256,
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
        "featureBaseline": feature_baseline or {},
        "labels": bundle_labels,
        "metrics": result.get("metrics"),
        "importances": result.get("featureImportance"),
        "permutationImportances": result.get("permutationImportance"),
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
            "integrity": "sha256",
            "bundleSha256": bundle_sha256,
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
    report_path.write_text(
        _report_html(result, created_at, bundle_sha256), encoding="utf-8"
    )

    return {
        "bundleDir": str(bundle_dir),
        "modelPath": str(model_path),
        "manifestPath": str(manifest_path),
        "metricsPath": str(metrics_path),
        "reportPath": str(report_path),
        "predictScript": str(predict_path),
        "requirementsPath": str(requirements_path),
    }
