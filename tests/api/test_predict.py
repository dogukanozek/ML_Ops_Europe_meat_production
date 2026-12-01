"""API tests for /predict and /predict/batch endpoints and 422 error formatting."""


def test_predict_success(client, valid_payload):
    """Test valid prediction request returns 200 with country, confidence, and features."""
    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert isinstance(data["predicted_country"], str)
    assert len(data["predicted_country"]) == 2
    assert 0.0 <= data["confidence"] <= 1.0
    assert len(data["top_predictions"]) == 3
    assert data["predicted_country"] in data["top_predictions"]

    features_used = data["features_used"]
    assert len(features_used) == 16
    assert "total_meat" in features_used
    assert "pig_share" in features_used
    assert "bovine_carcass" in features_used


def test_predict_negative_tonnage_rejected(client, valid_payload):
    """Test validation rejection when meat tonnage is negative."""
    invalid = valid_payload.copy()
    invalid["pig_meat_thousand_tonnes"] = -5.0

    response = client.post("/predict", json=invalid)
    assert response.status_code == 422
    data = response.json()
    assert data["status"] == "error"
    assert data["error_code"] == "VALIDATION_ERROR"
    assert any("greater_than_equal" in err["type"] for err in data["details"])


def test_predict_invalid_month_rejected(client, valid_payload):
    """Test validation rejection when month is outside 1..12."""
    invalid_upper = valid_payload.copy()
    invalid_upper["month"] = 13
    resp_upper = client.post("/predict", json=invalid_upper)
    assert resp_upper.status_code == 422
    assert resp_upper.json()["status"] == "error"

    invalid_lower = valid_payload.copy()
    invalid_lower["month"] = 0
    resp_lower = client.post("/predict", json=invalid_lower)
    assert resp_lower.status_code == 422
    assert resp_lower.json()["status"] == "error"


def test_predict_extra_field_forbidden(client, valid_payload):
    """Test validation strictly forbids undefined extra fields (extra = 'forbid')."""
    invalid = valid_payload.copy()
    invalid["unknown_field"] = "malicious_or_accidental_value"

    response = client.post("/predict", json=invalid)
    assert response.status_code == 422
    data = response.json()
    assert data["status"] == "error"
    assert data["error_code"] == "VALIDATION_ERROR"
    assert any("extra_forbidden" in err["type"] for err in data["details"])


def test_predict_missing_required_field(client, valid_payload):
    """Test validation rejection when mandatory fields are omitted."""
    invalid = valid_payload.copy()
    del invalid["poultry_meat_thousand_tonnes"]

    response = client.post("/predict", json=invalid)
    assert response.status_code == 422
    data = response.json()
    assert data["status"] == "error"
    assert any("missing" in err["type"] for err in data["details"])


def test_predict_invalid_data_types(client, valid_payload):
    """Test validation rejection when string is passed for float column."""
    invalid = valid_payload.copy()
    invalid["pig_meat_thousand_tonnes"] = "ten_tonnes"

    response = client.post("/predict", json=invalid)
    assert response.status_code == 422
    data = response.json()
    assert data["status"] == "error"


def test_predict_batch_success(client, valid_payload):
    """Test batch inference with multiple records."""
    second_payload = valid_payload.copy()
    second_payload["month"] = 5
    second_payload["pig_meat_thousand_tonnes"] = 250.0

    batch_request = {"items": [valid_payload, second_payload]}
    response = client.post("/predict/batch", json=batch_request)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["count"] == 2
    assert len(data["predictions"]) == 2
    assert data["predictions"][0]["predicted_country"] is not None
    assert data["predictions"][1]["predicted_country"] is not None


def test_predict_batch_empty_items(client):
    """Test batch inference rejects empty items list."""
    response = client.post("/predict/batch", json={"items": []})
    assert response.status_code == 422
    data = response.json()
    assert data["status"] == "error"
