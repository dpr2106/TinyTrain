from __future__ import annotations

import pandas as pd

from tinytrain_engine.data.schema import preview_frame


def test_preview_is_json_safe() -> None:
    frame = pd.DataFrame(
        {
            "num": [1, 2, 3],
            "flt": [1.5, float("nan"), 3.0],
            "cat": ["a", None, "c"],
            "flag": [True, False, True],
        }
    )

    preview = preview_frame(frame, limit=2)

    assert preview["columns"] == ["num", "flt", "cat", "flag"]
    assert len(preview["rows"]) == 2
    assert preview["truncated"] is True
    assert preview["rows"][0]["flt"] == 1.5
    assert preview["rows"][1]["flt"] is None
    assert preview["rows"][1]["cat"] is None


def test_preview_limit_is_clamped() -> None:
    frame = pd.DataFrame({"x": range(5)})
    preview = preview_frame(frame, limit=0)
    assert len(preview["rows"]) == 1
