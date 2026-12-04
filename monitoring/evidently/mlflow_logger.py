"""
mlflow_logger.py
----------------
Non-blocking MLflow integration for Evidently AI drift monitoring.

Logs drift summary metrics, parameters, and the generated Evidently HTML report
artifact to the configured MLflow Tracking Server under the ``Drift_Monitoring``
experiment. Gracefully degrades if MLflow is unavailable.
"""

import json
import os
from pathlib import Path
from typing import Optional, Tuple

from app.core.config import settings
from monitoring.evidently.detector import DriftReportResult


def log_drift_to_mlflow(
    result: DriftReportResult,
    window_size: int,
    tracking_uri: Optional[str] = None,
    experiment_name: Optional[str] = None,
) -> Tuple[Optional[str], str]:
    """
    Log Evidently drift metrics and HTML report artifact to MLflow.

    Returns
    -------
    tuple[str | None, str]
        ``(run_id, status_message)`` where status is ``"logged"`` on success
        or an error/skipped descriptor if MLflow is unavailable.
    """
    try:
        import mlflow
    except ImportError:
        return None, "mlflow_not_installed"

    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI") or settings.MLFLOW_TRACKING_URI
    exp_name = experiment_name or settings.DRIFT_MLFLOW_EXPERIMENT

    if not uri:
        return None, "tracking_uri_not_configured"

    # Keep HTTP timeouts short so an unreachable MLflow server never stalls the API
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")

    try:
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(exp_name)

        run_name = f"drift_check_{result.timestamp[:19].replace(':', '-')}"
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params(
                {
                    "window_size": window_size,
                    "reference_rows": result.reference_rows,
                    "current_rows": result.current_rows,
                    "drift_share_threshold": result.drift_share_threshold,
                }
            )

            metrics_to_log = {
                "dataset_drift_detected": 1.0 if result.dataset_drift_detected else 0.0,
                "drifted_columns_count": float(result.drifted_columns_count),
                "drifted_columns_share": float(result.drifted_columns_share),
            }
            if result.prediction_drift_score is not None:
                metrics_to_log["prediction_drift_score"] = float(result.prediction_drift_score)

            mlflow.log_metrics(metrics_to_log)

            # Log HTML report and structured JSON summary as artifacts
            report_file = Path(result.report_path)
            if report_file.exists():
                mlflow.log_artifact(str(report_file), artifact_path="evidently_reports")

            mlflow.log_text(
                json.dumps(result.to_dict(), indent=2),
                artifact_file="evidently_reports/drift_summary.json",
            )

            return run.info.run_id, "logged"

    except Exception as exc:
        return None, f"mlflow_error: {exc}"
