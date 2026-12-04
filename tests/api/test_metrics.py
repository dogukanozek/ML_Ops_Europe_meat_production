"""API tests for Prometheus /metrics endpoint and custom ML metrics."""


def test_metrics_endpoint_available(client):
    """Test /metrics returns Prometheus text format with model loaded gauge."""
    response = client.get("/metrics")
    assert response.status_code == 200
    body = response.text
    assert "emp_model_loaded 1.0" in body


def test_metrics_recorded_on_single_prediction(client, valid_payload):
    """Test single /predict increments prediction counter, confidence, and latency."""
    pred_response = client.post("/predict", json=valid_payload)
    assert pred_response.status_code == 200
    country = pred_response.json()["predicted_country"]

    metrics_body = client.get("/metrics").text
    assert f'emp_predictions_total{{country="{country}",endpoint="single"}}' in metrics_body
    assert "emp_prediction_confidence_count" in metrics_body
    assert 'emp_inference_duration_seconds_count{endpoint="single"}' in metrics_body


def test_metrics_recorded_on_batch_prediction(client, valid_payload):
    """Test /predict/batch records batch size and batch inference metrics."""
    batch_response = client.post("/predict/batch", json={"items": [valid_payload, valid_payload]})
    assert batch_response.status_code == 200

    metrics_body = client.get("/metrics").text
    assert "emp_batch_size_count" in metrics_body
    assert 'emp_inference_duration_seconds_count{endpoint="batch"}' in metrics_body


def test_metrics_recorded_on_validation_error(client, valid_payload):
    """Test invalid payload increments emp_validation_errors_total."""
    invalid_payload = {**valid_payload, "month": 13}
    resp = client.post("/predict", json=invalid_payload)
    assert resp.status_code == 422

    metrics_body = client.get("/metrics").text
    assert "emp_validation_errors_total" in metrics_body
