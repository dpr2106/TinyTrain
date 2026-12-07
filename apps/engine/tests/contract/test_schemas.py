import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, ValidationError

ROOT = Path(__file__).resolve().parents[4]
SCHEMAS = ROOT / "packages" / "contracts" / "schemas" / "v1"
EXAMPLES = ROOT / "packages" / "contracts" / "examples" / "v1"

VALID_EXAMPLES = {
    "handshake.json": "handshake",
    "training-request.json": "training-request",
    "training-result-classification.json": "training-result",
    "training-result-regression.json": "training-result",
    "prediction-request.json": "prediction-request",
    "prediction-result.json": "prediction-result",
    "progress-event.json": "progress-event",
    "dataset-profile.json": "dataset-profile",
    "dataset-preview.json": "dataset-preview",
    "error.json": "error",
}


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _validator(schema_name: str) -> Draft202012Validator:
    return Draft202012Validator(_load(SCHEMAS / f"{schema_name}.schema.json"))


@pytest.mark.contract
@pytest.mark.parametrize("example,schema", VALID_EXAMPLES.items())
def test_valid_examples_validate(example: str, schema: str) -> None:
    _validator(schema).validate(_load(EXAMPLES / "valid" / example))


@pytest.mark.contract
def test_training_request_missing_target_is_invalid() -> None:
    with pytest.raises(ValidationError):
        _validator("training-request").validate(
            _load(EXAMPLES / "invalid" / "training-request-missing-target.json")
        )


@pytest.mark.contract
def test_progress_event_bad_phase_is_invalid() -> None:
    with pytest.raises(ValidationError):
        _validator("progress-event").validate(
            _load(EXAMPLES / "invalid" / "progress-event-bad-phase.json")
        )
