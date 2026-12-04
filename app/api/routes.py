"""
routes.py
---------
FastAPI router defining prediction, health, and model metadata endpoints.
"""

from typing import List
from fastapi import APIRouter, BackgroundTasks, HTTPException, status

from app.core.config import settings
from app.models.schemas import (
    BatchMeatProductionInput,
    BatchPredictionResponse,
    ErrorResponse,
    HealthResponse,
    MeatProductionInput,
    ModelInfoResponse,
    PredictionResponse,
)
from app.utils.model_loader import ModelNotLoadedError, model_service
from app.utils.preprocessor import PreprocessingError, preprocessor
from monitoring import record_predictions, track_inference
from monitoring.evidently import prediction_store

router = APIRouter(tags=["Country Prediction"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Check the operational and readiness status of the API and ML model.",
)
async def health_check() -> HealthResponse:
    """Returns the service health status and loaded model details."""
    return model_service.get_health()


@router.get(
    "/model-info",
    response_model=ModelInfoResponse,
    summary="Model metadata and hyperparameters",
    description="Retrieve details about the loaded model, hyperparameters, and target country classes.",
)
async def model_info() -> ModelInfoResponse:
    """Returns the current model metadata and training configuration."""
    if not model_service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not yet loaded into memory.",
        )
    return model_service.get_model_info()


@router.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    responses={
        200: {"model": PredictionResponse, "description": "Successful inference"},
        400: {"model": ErrorResponse, "description": "Validation or format error"},
        422: {"model": ErrorResponse, "description": "Pydantic validation failure"},
        500: {"model": ErrorResponse, "description": "Internal server/model error"},
    },
    summary="Predict country of origin (Single)",
    description=(
        "Accepts monthly meat production and slaughter counts, performs feature engineering, "
        "and predicts the European country of origin using the trained XGBoost model."
    ),
)
def predict_single(
    payload: MeatProductionInput,
    background_tasks: BackgroundTasks,
) -> PredictionResponse:
    """
    Step 1 & 2: İstek (Request) -> Doğrulama (Pydantic validation: non-negative, extra=forbid).
    Step 3: İşleme & Model (Preprocessing feature engineering + XGBoost inference).
    Step 4: Standart Yanıt (Country, confidence score, top predictions, features).
    """
    if not model_service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model service is currently unavailable. Please check /health.",
        )

    try:
        with track_inference(endpoint="single"):
            # Preprocess single record into 16-feature DataFrame
            feature_df = preprocessor.to_dataframe(payload)

            # Run model inference
            predictions = model_service.predict_dataframe(feature_df, top_k=3)

        record_predictions(predictions, endpoint="single")
        if settings.ENABLE_DRIFT_LOGGING:
            background_tasks.add_task(prediction_store.log_predictions, predictions, "single")
        return predictions[0]

    except PreprocessingError as pe:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Preprocessing error: {str(pe)}",
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal inference failure: {str(exc)}",
        )


@router.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    status_code=status.HTTP_200_OK,
    responses={
        200: {"model": BatchPredictionResponse, "description": "Successful batch inference"},
        400: {"model": ErrorResponse, "description": "Validation error"},
        422: {"model": ErrorResponse, "description": "Pydantic validation failure"},
        500: {"model": ErrorResponse, "description": "Internal server/model error"},
    },
    summary="Predict country of origin (Batch)",
    description="Accepts multiple monthly records and returns country predictions for each record.",
)
def predict_batch(
    payload: BatchMeatProductionInput,
    background_tasks: BackgroundTasks,
) -> BatchPredictionResponse:
    """
    Performs batch inference on multiple meat production records.
    """
    if not model_service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model service is currently unavailable. Please check /health.",
        )

    try:
        with track_inference(endpoint="batch"):
            feature_df = preprocessor.to_dataframe(payload.items)
            predictions = model_service.predict_dataframe(feature_df, top_k=3)

        record_predictions(predictions, endpoint="batch")
        if settings.ENABLE_DRIFT_LOGGING:
            background_tasks.add_task(prediction_store.log_predictions, predictions, "batch")
        return BatchPredictionResponse(
            status="success",
            count=len(predictions),
            predictions=predictions,
        )

    except PreprocessingError as pe:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Batch preprocessing error: {str(pe)}",
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch inference failure: {str(exc)}",
        )
