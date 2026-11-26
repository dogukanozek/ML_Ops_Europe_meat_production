"""
schemas.py
----------
Pydantic v2 data models and validation schemas for request and response payloads.
Strictly implements the validation stage: field presence, data types, value ranges,
and forbidden extra fields (extra = 'forbid').
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class MeatProductionInput(BaseModel):
    """
    Input schema representing raw monthly meat production and slaughter counts.

    Strict validation:
      - Field presence: All 8 features are required.
      - Types: Numbers are strictly enforced.
      - Value ranges: Meat tonnages and slaughter counts must be non-negative (>= 0).
      - Month range: Must be between 1 and 12 inclusive.
      - Extra fields: Forbidden (raises validation error if unmapped fields are sent).
    """

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "pig_meat_thousand_tonnes": 412.5,
                "bovine_meat_thousand_tonnes": 95.3,
                "poultry_meat_thousand_tonnes": 132.8,
                "sheep_meat_thousand_tonnes": 2.7,
                "pigs_slaughtered_thousand_heads": 4410.0,
                "cattle_slaughtered_thousand_heads": 285.0,
                "poultry_slaughtered_thousand_heads": 68000.0,
                "month": 10,
            }
        },
    )

    pig_meat_thousand_tonnes: float = Field(
        ...,
        ge=0.0,
        description="Total pig meat production in thousand tonnes (must be non-negative).",
    )
    bovine_meat_thousand_tonnes: float = Field(
        ...,
        ge=0.0,
        description="Total bovine meat production in thousand tonnes (must be non-negative).",
    )
    poultry_meat_thousand_tonnes: float = Field(
        ...,
        ge=0.0,
        description="Total poultry meat production in thousand tonnes (must be non-negative).",
    )
    sheep_meat_thousand_tonnes: float = Field(
        ...,
        ge=0.0,
        description="Total sheep meat production in thousand tonnes (must be non-negative).",
    )
    pigs_slaughtered_thousand_heads: float = Field(
        ...,
        ge=0.0,
        description="Total number of pigs slaughtered in thousand heads (must be non-negative).",
    )
    cattle_slaughtered_thousand_heads: float = Field(
        ...,
        ge=0.0,
        description="Total number of cattle slaughtered in thousand heads (must be non-negative).",
    )
    poultry_slaughtered_thousand_heads: float = Field(
        ...,
        ge=0.0,
        description="Total number of poultry slaughtered in thousand heads (must be non-negative).",
    )
    month: int = Field(
        ...,
        ge=1,
        le=12,
        description="Calendar month of the production record (1-12).",
    )


class BatchMeatProductionInput(BaseModel):
    """Batch input schema accepting a list of production records."""

    model_config = ConfigDict(extra="forbid")

    items: List[MeatProductionInput] = Field(
        ...,
        min_length=1,
        description="List of monthly meat production records to predict.",
    )


class PredictionResponse(BaseModel):
    """Standardized response schema for single inference requests."""

    status: str = Field(default="success", description="Status of the inference request.")
    predicted_country: str = Field(
        ..., description="Predicted country ISO2 code (e.g., DE, ES, FR)."
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence probability score for the top predicted class.",
    )
    top_predictions: Dict[str, float] = Field(
        ..., description="Top country candidates with their corresponding probabilities."
    )
    features_used: Dict[str, float] = Field(
        ..., description="Full 16-feature vector used by the model after feature engineering."
    )
    message: Optional[str] = Field(
        default="Prediction generated successfully.",
        description="Human-readable informational message.",
    )


class BatchPredictionResponse(BaseModel):
    """Standardized response schema for batch inference requests."""

    status: str = Field(default="success", description="Status of the inference request.")
    count: int = Field(..., description="Total number of items processed.")
    predictions: List[PredictionResponse] = Field(
        ..., description="List of individual prediction responses."
    )


class HealthResponse(BaseModel):
    """Health check response schema."""

    status: str = Field(default="ok", description="Service health status.")
    model_loaded: bool = Field(..., description="Whether the ML model is loaded and ready.")
    model_name: str = Field(..., description="Name or identifier of the loaded model.")
    num_classes: int = Field(..., description="Number of country target classes.")
    api_version: str = Field(..., description="API semantic version.")


class ModelInfoResponse(BaseModel):
    """Detailed model metadata and training parameters response schema."""

    model_name: str = Field(..., description="Model artifact filename.")
    scoring_metric: Optional[str] = Field(default=None, description="Optimization metric.")
    best_score: Optional[float] = Field(default=None, description="Validation score of the best trial.")
    best_params: Optional[Dict[str, Any]] = Field(
        default=None, description="Hyperparameters of the best model."
    )
    feature_names: List[str] = Field(..., description="List of expected feature names (16 total).")
    classes: List[str] = Field(..., description="All distinct country classes known by the model.")


class ErrorResponse(BaseModel):
    """Standardized error response schema matching the validation architecture."""

    status: str = Field(default="error", description="Failure status flag.")
    error_code: str = Field(..., description="Categorical error code (e.g. VALIDATION_ERROR).")
    message: str = Field(..., description="High-level description of the failure.")
    details: Optional[Any] = Field(
        default=None, description="Granular error breakdown (e.g. invalid fields, rejected extra fields)."
    )
