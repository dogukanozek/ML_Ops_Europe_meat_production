"""API and integration tests for Evidently AI drift monitoring and MLflow logging."""

import pytest

from app.core.config import settings
from monitoring.evidently.mlflow_logger import log_drift_to_mlflow
from monitoring.evidently.detector import DriftReportResult
from monitoring.evidently.store import prediction_store


@pytest.fixture
def isolated_drift_env(tmp_path):
    """Isolate SQLite prediction store and HTML reports directory per test."""
    orig_db = prediction_store.db_path
    orig_reports_dir = settings.DRIFT_REPORTS_DIR

    test_db = tmp_path / "predictions.db"
    test_reports = tmp_path / "reports"
    prediction_store.configure(test_db)
    settings.DRIFT_REPORTS_DIR = test_reports

    try:
        yield tmp_path
    finally:
        prediction_store.configure(orig_db)
        settings.DRIFT_REPORTS_DIR = orig_reports_dir


def test_drift_status_endpoint(client, isolated_drift_env):
    """Test /monitoring/drift/status returns store counts and readiness flags."""
    response = client.get("/monitoring/drift/status")
    assert response.status_code == 200
    data = response.json()
    assert data["logged_predictions"] == 0
    assert data["reference_data_available"] is True
    assert data["latest_report_available"] is False


def test_drift_run_requires_minimum_samples(client, isolated_drift_env):
    """Test /monitoring/drift/run returns 400 when fewer than DRIFT_MIN_SAMPLES exist."""
    response = client.post("/monitoring/drift/run", params={"log_to_mlflow": False})
    assert response.status_code == 400
    assert "Not enough logged predictions" in response.json()["detail"]


def test_drift_end_to_end_updates_prometheus_and_serves_html(
    client, valid_payload, isolated_drift_env
):
    """Test logging predictions -> running Evidently -> Prometheus gauges -> HTML report."""
    # Log 6 predictions via /predict/batch
    batch_items = [
        {**valid_payload, "month": (i % 12) + 1, "pig_meat_thousand_tonnes": 400.0 + i * 25.0}
        for i in range(6)
    ]
    batch_resp = client.post("/predict/batch", json={"items": batch_items})
    assert batch_resp.status_code == 200
    assert prediction_store.count() == 6

    # Run Evidently drift analysis (skip external MLflow server in API test)
    run_resp = client.post(
        "/monitoring/drift/run",
        params={"window_size": 50, "log_to_mlflow": False},
    )
    assert run_resp.status_code == 200
    summary = run_resp.json()
    assert summary["current_rows"] == 6
    assert summary["reference_rows"] > 0
    assert "drifted_columns_count" in summary
    assert "drifted_columns_share" in summary
    assert summary["mlflow_status"] == "skipped"

    # Verify Prometheus /metrics reflects the Evidently drift gauges
    metrics_body = client.get("/metrics").text
    assert "emp_data_drift_detected" in metrics_body
    assert "emp_drifted_columns_count" in metrics_body
    assert "emp_drifted_columns_share" in metrics_body

    # Verify HTML report endpoint serves the generated Evidently report
    report_resp = client.get("/monitoring/drift/report")
    assert report_resp.status_code == 200
    assert "text/html" in report_resp.headers["content-type"]
    assert "<html" in report_resp.text.lower()


def test_mlflow_drift_logger_logs_metrics_and_artifact(tmp_path):
    """Test log_drift_to_mlflow logs metrics and HTML report artifact to a local MLflow store."""
    html_report = tmp_path / "latest_drift_report.html"
    html_report.write_text("<html><body>Mock Evidently Report</body></html>", encoding="utf-8")

    result = DriftReportResult(
        timestamp="2026-12-04T12:00:00+00:00",
        reference_rows=100,
        current_rows=20,
        dataset_drift_detected=True,
        drifted_columns_count=9,
        drifted_columns_share=0.5625,
        drift_share_threshold=0.5,
        prediction_drift_score=0.012,
        report_path=str(html_report),
        column_drift_scores={"total_meat": 0.001, "predicted_country": 0.012},
    )

    tracking_uri = f"sqlite:///{tmp_path / 'test_mlflow.db'}"
    run_id, status_msg = log_drift_to_mlflow(
        result=result,
        window_size=20,
        tracking_uri=tracking_uri,
        experiment_name="Test_Drift_Monitoring",
    )

    assert status_msg == "logged"
    assert run_id is not None
