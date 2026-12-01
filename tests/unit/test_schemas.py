"""Unit tests for Pydantic request validation schemas."""

import pytest
from pydantic import ValidationError

from app.models.schemas import BatchMeatProductionInput, MeatProductionInput


def test_valid_input_accepted(valid_payload):
    """Valid 8-field payload parses into MeatProductionInput."""
    item = MeatProductionInput(**valid_payload)
    assert item.month == 10
    assert item.pig_meat_thousand_tonnes == 412.5


@pytest.mark.parametrize(
    "field",
    [
        "pig_meat_thousand_tonnes",
        "bovine_meat_thousand_tonnes",
        "poultry_meat_thousand_tonnes",
        "sheep_meat_thousand_tonnes",
        "pigs_slaughtered_thousand_heads",
        "cattle_slaughtered_thousand_heads",
        "poultry_slaughtered_thousand_heads",
    ],
)
def test_negative_values_rejected(valid_payload, field):
    """All tonnage and slaughter fields must be >= 0."""
    payload = valid_payload.copy()
    payload[field] = -0.1
    with pytest.raises(ValidationError):
        MeatProductionInput(**payload)


@pytest.mark.parametrize("bad_month", [0, 13, -1])
def test_invalid_month_rejected(valid_payload, bad_month):
    """Month must be between 1 and 12."""
    payload = valid_payload.copy()
    payload["month"] = bad_month
    with pytest.raises(ValidationError):
        MeatProductionInput(**payload)


def test_extra_fields_forbidden(valid_payload):
    """Unmapped extra fields are strictly rejected (extra='forbid')."""
    payload = valid_payload.copy()
    payload["unexpected_key"] = 123
    with pytest.raises(ValidationError) as exc_info:
        MeatProductionInput(**payload)
    assert "extra_forbidden" in str(exc_info.value)


def test_batch_requires_at_least_one_item():
    """Batch input must reject an empty items list."""
    with pytest.raises(ValidationError):
        BatchMeatProductionInput(items=[])
