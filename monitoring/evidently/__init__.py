"""
monitoring.evidently
--------------------
Dedicated modular package for Evidently AI Data & Prediction Drift monitoring,
inference logging, and MLflow artifact reporting.
"""

from monitoring.evidently.detector import DriftReportResult, run_drift_analysis
from monitoring.evidently.mlflow_logger import log_drift_to_mlflow
from monitoring.evidently.reference import load_reference_data
from monitoring.evidently.router import router as drift_router
from monitoring.evidently.store import PredictionStore, prediction_store

__all__ = [
    "PredictionStore",
    "prediction_store",
    "load_reference_data",
    "DriftReportResult",
    "run_drift_analysis",
    "log_drift_to_mlflow",
    "drift_router",
]
