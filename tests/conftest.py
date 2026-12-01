"""Shared pytest fixtures for unit, integration, and API tests."""

import json
import os
import joblib
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from fastapi.testclient import TestClient
from sklearn.preprocessing import LabelEncoder

from app.api.main import app
from app.core.config import settings
from app.utils.preprocessor import FEATURE_COLUMNS


# 37 European country codes matching the production label space
MOCK_COUNTRY_CODES = [
    "AL", "AT", "BA", "BE", "BG", "CH", "CY", "CZ", "DE", "DK",
    "EE", "EL", "ES", "FI", "FR", "HR", "HU", "IE", "IS", "IT",
    "LT", "LU", "LV", "ME", "MK", "MT", "NL", "NO", "PL", "PT",
    "RO", "RS", "SE", "SI", "SK", "TR", "UK",
]


def _create_mock_artifacts(target_dir):
    """Generates a lightweight 37-class XGBoost model and LabelEncoder for CI/cloud testing."""
    rng = np.random.default_rng(42)
    n_classes = len(MOCK_COUNTRY_CODES)
    repeats = 3
    labels = np.repeat(MOCK_COUNTRY_CODES, repeats)
    X_data = rng.uniform(0.1, 10.0, size=(n_classes * repeats, len(FEATURE_COLUMNS)))
    X_data[:, 0] = np.repeat(np.arange(n_classes) * 50.0, repeats)

    X_mock = pd.DataFrame(X_data, columns=FEATURE_COLUMNS)
    encoder = LabelEncoder()
    y_mock = encoder.fit_transform(labels)

    model = xgb.XGBClassifier(
        n_estimators=5,
        max_depth=3,
        learning_rate=0.3,
        random_state=42,
    )
    model.fit(X_mock, y_mock)

    model_path = target_dir / "best_xgboost_country_model.joblib"
    encoder_path = target_dir / "label_encoder.joblib"
    meta_path = target_dir / "best_trial_info.json"

    joblib.dump(model, model_path)
    joblib.dump(encoder, encoder_path)
    meta_path.write_text(
        json.dumps(
            {
                "scoring": "f1_weighted",
                "best_score": 0.99,
                "best_params": {"n_estimators": 5, "max_depth": 3},
            }
        ),
        encoding="utf-8",
    )
    return model_path, encoder_path, meta_path


@pytest.fixture(scope="session")
def resolved_model_paths(tmp_path_factory):
    """
    Ensures valid model artifacts exist in settings.
    Uses real ml/models/ when available locally, and falls back to a lightweight
    mock model when running in CI environments without ml/models/.
    """
    use_mock = (
        os.getenv("USE_MOCK_MODEL") == "1"
        or not settings.model_path.exists()
        or not settings.LABEL_ENCODER_PATH.exists()
    )

    orig_paths = (
        settings.BEST_MODEL_PATH,
        settings.FALLBACK_MODEL_PATH,
        settings.LABEL_ENCODER_PATH,
        settings.METADATA_PATH,
    )

    if use_mock:
        mock_dir = tmp_path_factory.mktemp("mock_models")
        model_path, encoder_path, meta_path = _create_mock_artifacts(mock_dir)
        settings.BEST_MODEL_PATH = model_path
        settings.FALLBACK_MODEL_PATH = model_path
        settings.LABEL_ENCODER_PATH = encoder_path
        settings.METADATA_PATH = meta_path

    try:
        yield settings
    finally:
        (
            settings.BEST_MODEL_PATH,
            settings.FALLBACK_MODEL_PATH,
            settings.LABEL_ENCODER_PATH,
            settings.METADATA_PATH,
        ) = orig_paths


@pytest.fixture(scope="session")
def client(resolved_model_paths):
    """Provides a TestClient within the FastAPI lifespan context."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def valid_payload():
    """Returns a valid monthly meat production sample."""
    return {
        "pig_meat_thousand_tonnes": 412.5,
        "bovine_meat_thousand_tonnes": 95.3,
        "poultry_meat_thousand_tonnes": 132.8,
        "sheep_meat_thousand_tonnes": 2.7,
        "pigs_slaughtered_thousand_heads": 4410.0,
        "cattle_slaughtered_thousand_heads": 285.0,
        "poultry_slaughtered_thousand_heads": 68000.0,
        "month": 10,
    }
