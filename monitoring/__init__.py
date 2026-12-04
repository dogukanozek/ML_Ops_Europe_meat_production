"""
monitoring
----------
Modular observability package for the European Meat Production ML service.

Currently provides Prometheus/Grafana instrumentation for operational and
ML inference metrics, and is structured to host data/prediction drift
monitoring (e.g., Evidently AI) in subsequent phases.
"""

from monitoring.instrumentation import (
    record_drift_metrics,
    record_predictions,
    record_validation_error,
    set_model_loaded,
    setup_metrics,
    track_inference,
)

__all__ = [
    "setup_metrics",
    "track_inference",
    "record_predictions",
    "record_drift_metrics",
    "record_validation_error",
    "set_model_loaded",
]
