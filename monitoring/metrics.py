"""
metrics.py
----------
Central registry of custom Prometheus metrics for the European Meat Production
Country Classifier API.

All custom metrics use the ``emp_`` (European Meat Production) namespace prefix
to keep them clearly separated from standard HTTP and Python runtime metrics.
"""

from prometheus_client import Counter, Gauge, Histogram

# ---------------------------------------------------------------------------
# Inference & Prediction Metrics
# ---------------------------------------------------------------------------

PREDICTIONS_TOTAL = Counter(
    name="emp_predictions_total",
    documentation="Total number of country predictions served, labeled by predicted country and endpoint.",
    labelnames=["country", "endpoint"],
)

PREDICTION_CONFIDENCE = Histogram(
    name="emp_prediction_confidence",
    documentation="Distribution of top-1 prediction confidence probabilities (0.0 to 1.0).",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0),
)

INFERENCE_DURATION_SECONDS = Histogram(
    name="emp_inference_duration_seconds",
    documentation="Time spent in preprocessing and XGBoost model inference (seconds).",
    labelnames=["endpoint"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)

BATCH_SIZE = Histogram(
    name="emp_batch_size",
    documentation="Number of records processed per /predict/batch request.",
    buckets=(1, 2, 5, 10, 25, 50, 100, 250, 500, 1000),
)

# ---------------------------------------------------------------------------
# Validation & Service Health Metrics
# ---------------------------------------------------------------------------

VALIDATION_ERRORS_TOTAL = Counter(
    name="emp_validation_errors_total",
    documentation="Total number of incoming requests rejected by Pydantic validation (HTTP 422).",
)

MODEL_LOADED = Gauge(
    name="emp_model_loaded",
    documentation="Indicates whether the ML model artifact is currently loaded in memory (1 = loaded, 0 = not loaded).",
)

# ---------------------------------------------------------------------------
# Evidently AI Data & Prediction Drift Metrics
# ---------------------------------------------------------------------------

DATA_DRIFT_DETECTED = Gauge(
    name="emp_data_drift_detected",
    documentation="Whether dataset-level drift was detected by Evidently AI (1 = drift, 0 = ok).",
)

DRIFTED_COLUMNS_COUNT = Gauge(
    name="emp_drifted_columns_count",
    documentation="Number of drifted columns reported by the latest Evidently AI run.",
)

DRIFTED_COLUMNS_SHARE = Gauge(
    name="emp_drifted_columns_share",
    documentation="Share (0.0 to 1.0) of drifted columns reported by the latest Evidently AI run.",
)

PREDICTION_DRIFT_SCORE = Gauge(
    name="emp_prediction_drift_score",
    documentation="Evidently AI drift p-value/score for the predicted_country distribution.",
)
