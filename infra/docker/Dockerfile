# =============================================================================
# Multi-target Dockerfile for European Meat Production MLOps Stack
# Targets:
#   - api     : FastAPI inference service with baked-in model artifacts
#   - mlflow  : MLflow Tracking Server + UI backed by SQLite & MinIO S3
#   - trainer : On-demand training pipeline (extends api layer cache)
# =============================================================================

FROM python:3.10-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

WORKDIR /app

# libgomp1 is required by XGBoost; curl is used for container healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# -----------------------------------------------------------------------------
# Target 1: FastAPI Inference Service (model baked into image)
# -----------------------------------------------------------------------------
FROM base AS api

RUN pip install --no-cache-dir \
    fastapi>=0.100.0 \
    uvicorn>=0.23.0 \
    prometheus-client>=0.20.0 \
    prometheus-fastapi-instrumentator>=7.0.0 \
    evidently>=0.7.0 \
    mlflow>=2.10.0 \
    boto3>=1.28.0 \
    pydantic>=2.0.0 \
    pydantic-settings>=2.0.0 \
    python-dotenv>=1.0.0 \
    pandas>=2.0.0 \
    numpy>=1.24.0 \
    scikit-learn==1.7.2 \
    xgboost==3.2.0 \
    joblib>=1.3.0

COPY app ./app
COPY monitoring ./monitoring
COPY ml/features ./ml/features
COPY ml/models ./ml/models

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

# -----------------------------------------------------------------------------
# Target 2: MLflow Tracking Server (also reused by minio-init bucket creator)
# -----------------------------------------------------------------------------
FROM base AS mlflow

RUN pip install --no-cache-dir \
    mlflow>=2.10.0 \
    boto3>=1.28.0

RUN mkdir -p /mlflow

EXPOSE 7006

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
    CMD curl -fsS http://127.0.0.1:7006/health || exit 1

CMD ["mlflow", "server", \
     "--backend-store-uri", "sqlite:////mlflow/mlflow.db", \
     "--default-artifact-root", "s3://mlflow", \
     "--host", "0.0.0.0", \
     "--port", "7006", \
     "--allowed-hosts", "*"]

# -----------------------------------------------------------------------------
# Target 3: On-demand Training Pipeline (reuses api Python layers)
# -----------------------------------------------------------------------------
FROM api AS trainer

RUN pip install --no-cache-dir \
    mlflow>=2.10.0 \
    boto3>=1.28.0 \
    matplotlib>=3.7.0 \
    seaborn>=0.12.0

COPY ml ./ml

CMD ["python", "-m", "ml.pipelines.training_pipeline"]
