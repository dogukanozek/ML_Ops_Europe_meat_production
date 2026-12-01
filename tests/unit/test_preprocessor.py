"""Unit tests for feature engineering and preprocessor alignment."""

import pytest

from app.models.schemas import MeatProductionInput
from app.utils.preprocessor import FEATURE_COLUMNS, FeaturePreprocessor


def test_preprocessor_generates_16_ordered_features(valid_payload):
    """Converts 8 raw fields into the exact 16-column model input."""
    prep = FeaturePreprocessor()
    item = MeatProductionInput(**valid_payload)
    df = prep.to_dataframe(item)

    assert df.shape == (1, 16)
    assert list(df.columns) == FEATURE_COLUMNS

    row = df.iloc[0]
    expected_total = 412.5 + 95.3 + 132.8 + 2.7 + prep.eps
    assert row["total_meat"] == pytest.approx(expected_total)
    assert row["pig_share"] == pytest.approx(412.5 / expected_total)
    assert row["bovine_carcass"] == pytest.approx(95.3 / (285.0 + prep.eps))


def test_preprocessor_handles_zero_slaughter_safely(valid_payload):
    """Zero slaughtered heads must not raise ZeroDivisionError thanks to epsilon."""
    payload = valid_payload.copy()
    payload["pigs_slaughtered_thousand_heads"] = 0.0
    payload["cattle_slaughtered_thousand_heads"] = 0.0
    payload["poultry_slaughtered_thousand_heads"] = 0.0

    prep = FeaturePreprocessor()
    df = prep.to_dataframe(MeatProductionInput(**payload))
    assert df.isna().sum().sum() == 0
