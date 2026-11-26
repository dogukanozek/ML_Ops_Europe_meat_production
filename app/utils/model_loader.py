"""
model_loader.py
---------------
Model lifecycle and inference service.
Loads the trained XGBoost model and LabelEncoder once during application startup
(lifespan) into memory for ultra-fast, zero-overhead REST inference.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd

from app.core.config import settings
from app.models.schemas import HealthResponse, ModelInfoResponse, PredictionResponse
from app.utils.preprocessor import FEATURE_COLUMNS


class ModelNotLoadedError(Exception):
    """Raised when inference is attempted before model loading."""
    pass


class ModelService:
    """Manages loaded ML artifacts and performs probability/class inference."""

    def __init__(self) -> None:
        self.model: Optional[Any] = None
        self.label_encoder: Optional[Any] = None
        self.metadata: Dict[str, Any] = {}
        self._is_loaded: bool = False

    @property
    def is_loaded(self) -> bool:
        """Returns True if both model and label encoder are ready in memory."""
        return self._is_loaded and self.model is not None and self.label_encoder is not None

    def load(self) -> None:
        """
        Loads the trained model, label encoder, and metadata from disk.
        Called once during FastAPI lifespan startup.
        """
        model_path = settings.model_path
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {model_path}. "
                "Ensure training pipeline has completed successfully."
            )

        if not settings.LABEL_ENCODER_PATH.exists():
            raise FileNotFoundError(
                f"Label encoder artifact not found at {settings.LABEL_ENCODER_PATH}."
            )

        print(f"[INFO] Loading model from: {model_path}")
        self.model = joblib.load(model_path)

        print(f"[INFO] Loading label encoder from: {settings.LABEL_ENCODER_PATH}")
        self.label_encoder = joblib.load(settings.LABEL_ENCODER_PATH)

        if settings.METADATA_PATH.exists():
            try:
                self.metadata = json.loads(settings.METADATA_PATH.read_text(encoding="utf-8"))
                print(f"[INFO] Loaded metadata: best_score={self.metadata.get('best_score')}")
            except Exception as e:
                print(f"[WARNING] Failed to load metadata from {settings.METADATA_PATH}: {e}")
                self.metadata = {}
        else:
            self.metadata = {}

        self._is_loaded = True
        print(f"[INFO] ModelService initialized with {len(self.classes)} country classes.")

    @property
    def classes(self) -> List[str]:
        """Returns list of country ISO2 codes supported by the model."""
        if self.label_encoder is not None:
            return list(self.label_encoder.classes_)
        return []

    def predict_dataframe(
        self, df: pd.DataFrame, top_k: int = 3
    ) -> List[PredictionResponse]:
        """
        Generates predictions and confidence scores for a preprocessed feature DataFrame.
        """
        if not self.is_loaded:
            raise ModelNotLoadedError("Model is not loaded. Call load() before predicting.")

        raw_preds = self.model.predict(df)
        decoded_countries = self.label_encoder.inverse_transform(raw_preds)
        probabilities = self.model.predict_proba(df)

        results: List[PredictionResponse] = []
        classes_arr = self.label_encoder.classes_

        for i, row in df.iterrows():
            pred_country = str(decoded_countries[i])
            row_probs = probabilities[i]

            # Top K predictions
            top_indices = np.argsort(row_probs)[::-1][:top_k]
            top_preds = {
                str(classes_arr[idx]): round(float(row_probs[idx]), 4)
                for idx in top_indices
            }
            confidence = round(float(row_probs[top_indices[0]]), 4)

            # Record features used
            features_dict = {col: round(float(row[col]), 6) for col in FEATURE_COLUMNS}

            results.append(
                PredictionResponse(
                    status="success",
                    predicted_country=pred_country,
                    confidence=confidence,
                    top_predictions=top_preds,
                    features_used=features_dict,
                    message="Prediction generated successfully.",
                )
            )

        return results

    def get_health(self) -> HealthResponse:
        """Returns service health status."""
        return HealthResponse(
            status="ok" if self.is_loaded else "degraded",
            model_loaded=self.is_loaded,
            model_name=settings.model_path.name,
            num_classes=len(self.classes),
            api_version=settings.VERSION,
        )

    def get_model_info(self) -> ModelInfoResponse:
        """Returns detailed metadata about the current model and training."""
        return ModelInfoResponse(
            model_name=settings.model_path.name,
            scoring_metric=self.metadata.get("scoring"),
            best_score=self.metadata.get("best_score"),
            best_params=self.metadata.get("best_params"),
            feature_names=FEATURE_COLUMNS,
            classes=self.classes,
        )


model_service = ModelService()
