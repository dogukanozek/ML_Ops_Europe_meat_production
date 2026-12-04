"""
router.py
---------
FastAPI router exposing Evidently AI drift monitoring endpoints:
  - GET  /monitoring/drift/status  : Logged prediction count & latest drift summary
  - POST /monitoring/drift/run     : Run Evidently drift check, update Prometheus, log to MLflow
  - GET  /monitoring/drift/report  : Serve the latest Evidently interactive HTML report
"""

from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query, status
from fastapi.responses import HTMLResponse

from app.core.config import settings
from monitoring.evidently.detector import DriftReportResult, run_drift_analysis
from monitoring.evidently.mlflow_logger import log_drift_to_mlflow
from monitoring.evidently.reference import ReferenceDataNotFoundError, load_reference_data
from monitoring.evidently.store import prediction_store
from monitoring.instrumentation import record_drift_metrics

router = APIRouter(prefix="/monitoring/drift", tags=["Drift Monitoring"])

_latest_result: Optional[DriftReportResult] = None


@router.get(
    "/status",
    summary="Drift monitoring status",
    description="Returns logged inference sample count, reference dataset readiness, and latest drift result.",
)
def drift_status() -> Dict[str, Any]:
    report_path = settings.DRIFT_REPORTS_DIR / "latest_drift_report.html"
    return {
        "logged_predictions": prediction_store.count(),
        "min_samples_required": settings.DRIFT_MIN_SAMPLES,
        "reference_data_available": settings.REFERENCE_DATA_PATH.exists(),
        "latest_report_available": report_path.exists(),
        "latest_result": _latest_result.to_dict() if _latest_result else None,
    }


@router.post(
    "/run",
    summary="Run Evidently AI drift analysis",
    description=(
        "Compares recent logged predictions against the reference training dataset using "
        "Evidently AI, updates Prometheus drift metrics, generates an HTML report, and "
        "optionally logs metrics & report artifact to MLflow."
    ),
)
def trigger_drift_analysis(
    window_size: int = Query(
        default=200,
        ge=5,
        le=10000,
        description="Number of most recent predictions to evaluate for drift.",
    ),
    drift_share_threshold: float = Query(
        default=0.5,
        gt=0.0,
        le=1.0,
        description="Share of drifted columns required to flag dataset-level drift.",
    ),
    log_to_mlflow: bool = Query(
        default=True,
        description="Whether to log drift metrics and HTML report artifact to MLflow.",
    ),
) -> Dict[str, Any]:
    global _latest_result

    logged_count = prediction_store.count()
    if logged_count < settings.DRIFT_MIN_SAMPLES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Not enough logged predictions ({logged_count}) to run drift analysis. "
                f"At least {settings.DRIFT_MIN_SAMPLES} predictions are required."
            ),
        )

    try:
        reference_df = load_reference_data()
    except ReferenceDataNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        )

    current_df = prediction_store.load_recent_dataframe(limit=window_size)

    try:
        result = run_drift_analysis(
            reference_df=reference_df,
            current_df=current_df,
            drift_share_threshold=drift_share_threshold,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Evidently drift analysis failed: {exc}",
        )

    # Push drift summary into Prometheus gauges for Grafana visualization
    record_drift_metrics(
        dataset_drift_detected=result.dataset_drift_detected,
        drifted_columns_count=result.drifted_columns_count,
        drifted_columns_share=result.drifted_columns_share,
        prediction_drift_score=result.prediction_drift_score,
    )

    # Optionally log metrics & HTML artifact to MLflow
    if log_to_mlflow:
        run_id, mlflow_status = log_drift_to_mlflow(result=result, window_size=window_size)
        result.mlflow_run_id = run_id
        result.mlflow_status = mlflow_status

    _latest_result = result
    return result.to_dict()


@router.get(
    "/report",
    response_class=HTMLResponse,
    summary="View latest Evidently HTML drift report",
    description="Serves the most recently generated Evidently AI interactive HTML report.",
)
def get_drift_report() -> HTMLResponse:
    report_path: Path = settings.DRIFT_REPORTS_DIR / "latest_drift_report.html"
    if not report_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No drift report generated yet. Trigger POST /monitoring/drift/run first.",
        )
    return HTMLResponse(content=report_path.read_text(encoding="utf-8"), status_code=200)
