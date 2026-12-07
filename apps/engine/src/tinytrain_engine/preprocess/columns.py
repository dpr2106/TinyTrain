"""Column rename and type overrides shared by training and prediction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from ..errors import InvalidRequest

ALLOWED_TYPES = {"numeric", "categorical", "ignore"}
ALLOWED_KEYS = {"rename", "type"}


def _parse_entry(name: str, spec: Any) -> dict[str, str]:
    if not isinstance(spec, Mapping):
        raise InvalidRequest(f"column override for {name} must be an object")
    extra = {str(key) for key in spec} - ALLOWED_KEYS
    if extra:
        raise InvalidRequest(f"unsupported column override keys for {name}: {sorted(extra)}")

    entry: dict[str, str] = {}
    if "rename" in spec:
        rename = spec["rename"]
        if not isinstance(rename, str) or not rename.strip():
            raise InvalidRequest(f"column rename for {name} must be a non-empty string")
        entry["rename"] = rename.strip()
    if "type" in spec:
        kind = spec["type"]
        if kind not in ALLOWED_TYPES:
            raise InvalidRequest(
                f"column type for {name} must be one of {sorted(ALLOWED_TYPES)}"
            )
        entry["type"] = str(kind)
    if not entry:
        raise InvalidRequest(f"column override for {name} has no rename or type")
    return entry


def normalize_overrides(
    raw: Mapping[str, Any] | None,
    columns: Sequence[str],
    *,
    strict: bool = True,
) -> dict[str, dict[str, str]]:
    if not raw:
        return {}
    if not isinstance(raw, Mapping):
        raise InvalidRequest("columns must be an object")

    known = {str(column) for column in columns}
    normalized: dict[str, dict[str, str]] = {}
    deferred: list[tuple[str, Any]] = []
    for original, spec in raw.items():
        name = str(original)
        if name not in known:
            deferred.append((name, spec))
            continue
        normalized[name] = _parse_entry(name, spec)

    final_names: dict[str, str] = {}
    for column in known:
        final_names[column] = normalized.get(column, {}).get("rename", column)
    alias_to_original: dict[str, str] = {}
    for original, final in final_names.items():
        if final in alias_to_original:
            raise InvalidRequest(
                "column rename collision: "
                f"{alias_to_original[final]} and {original} both become {final}"
            )
        alias_to_original[final] = original

    for name, spec in deferred:
        resolved = alias_to_original.get(name)
        if resolved is None:
            if not strict:
                continue
            raise InvalidRequest(f"unknown column override: {name}")
        entry = _parse_entry(name, spec)
        if name != resolved and "rename" in entry:
            raise InvalidRequest(
                f"rename for {name} must be specified on its original column name"
            )
        normalized.setdefault(resolved, {}).update(entry)
    return normalized


def apply_overrides(
    frame: pd.DataFrame,
    target: str | None,
    raw: Mapping[str, Any] | None,
    *,
    strict: bool = True,
) -> tuple[pd.DataFrame, str | None, dict[str, Any]]:
    overrides = normalize_overrides(
        raw, [str(column) for column in frame.columns], strict=strict
    )
    summary: dict[str, Any] = {"renamed": {}, "typed": {}, "ignored": []}
    if not overrides:
        return frame, target, summary

    working = frame.copy()
    resolved_target = target

    if target is not None and target in overrides and overrides[target].get("type") == "ignore":
        raise InvalidRequest("target column cannot be ignored")

    rename_map: dict[str, str] = {}
    for original, entry in overrides.items():
        if original not in working.columns:
            continue
        rename = entry.get("rename")
        if rename and rename != original:
            rename_map[original] = rename
    if rename_map:
        working = working.rename(columns=rename_map)
        summary["renamed"] = rename_map
        if resolved_target in rename_map:
            resolved_target = rename_map[resolved_target]

    for original, entry in overrides.items():
        final = rename_map.get(original, original)
        if final not in working.columns:
            continue
        kind = entry.get("type")
        if kind == "ignore":
            working = working.drop(columns=[final])
            summary["ignored"].append(final)
            continue
        if kind == "numeric":
            original_values = working[final]
            converted = pd.to_numeric(original_values, errors="coerce")
            lost = int(original_values.notna().sum() - converted.notna().sum())
            if lost > 0:
                raise InvalidRequest(
                    f"column {final} has {lost} values that cannot be parsed as numeric"
                )
            working[final] = converted
            summary["typed"][final] = "numeric"
        elif kind == "categorical":
            series = working[final]
            working[final] = pd.Series(
                [None if pd.isna(value) else str(value) for value in series],
                index=working.index,
                dtype=object,
            )
            summary["typed"][final] = "categorical"

    if resolved_target is not None and resolved_target not in working.columns:
        raise InvalidRequest(f"target column was removed by overrides: {resolved_target}")
    return working, resolved_target, summary
