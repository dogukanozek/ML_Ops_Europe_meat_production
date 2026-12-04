"""
instrumentation.py
------------------
Clean integration layer between FastAPI routes/lifecycle and Prometheus metrics.

Keeping instrumentation logic here prevents monitoring boilerplate from
polluting API route handlers or core business logic.
"""

from contextlib import contextmanager
import time
from typing import Iterator, Sequence, Any

from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator

from monitoring.metrics import (
    BATCH_SIZE,
    INFERENCE_DURATION_SECONDS,
    MODEL_LOADED,
    PREDICTION_CONFIDENCE,
    PREDICTIONS_TOTAL,
    VALIDATION_ERRORS_TOTAL,
)


def setup_metrics(app: FastAPI, enabled: bool = True) -> None:
    """
    Attach automatic HTTP instrumentation and expose the ``/metrics`` endpoint
    on the given FastAPI application.
    """
    if not enabled:
        return

    instrumentator = Instrumentator(
        should_group_status_codes=False,
        should_ignore_untemplated=True,
        should_respect_env_var=False,
        should_instrument_requests_inprogress=True,
        excluded_handlers=["/metrics"],
        inprogress_name="emp_http_requests_inprogress",
        inprogress_labels=True,
    )
    instrumentator.instrument(app).expose(
        app,
        endpoint="/metrics",
        include_in_schema=True,
        tags=["Monitoring"],
    )


@contextmanager
def track_inference(endpoint: str) -> Iterator[None]:
    """
    Context manager that measures preprocessing + model inference latency
    and records it to ``emp_inference_duration_seconds``.
    """
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        INFERENCE_DURATION_SECONDS.labels(endpoint=endpoint).observe(elapsed)


def record_predictions(predictions: Sequence[Any], endpoint: str) -> None:
    """
    Record per-prediction country counts, confidence scores, and (for batch
    requests) batch size.

    Expects objects with ``predicted_country`` and ``confidence`` attributes
    (e.g., ``PredictionResponse``).
    """
    if endpoint == "batch":
        BATCH_SIZE.observe(len(predictions))

    for pred in predictions:
        PREDICTIONS_TOTAL.labels(
            country=pred.predicted_country,
            endpoint=endpoint,
        ).inc()
        PREDICTION_CONFIDENCE.observe(float(pred.confidence))


def record_validation_error() -> None:
    """Increment the Pydantic validation error counter."""
    VALIDATION_ERRORS_TOTAL.inc()


def set_model_loaded(is_loaded: bool) -> None:
    """Update the model readiness gauge (1.0 when loaded, 0.0 otherwise)."""
    MODEL_LOADED.set(1.0 if is_loaded else 0.0)
