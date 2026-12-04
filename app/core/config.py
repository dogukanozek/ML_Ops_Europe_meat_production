"""
config.py
---------
Application configuration and settings using Pydantic Settings.
"""

from pathlib import Path
from typing import List, Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with environment variable support."""

    # API Metadata
    PROJECT_NAME: str = "European Meat Production Country Classifier API"
    VERSION: str = "1.0.0"
    DESCRIPTION: str = (
        "Production-ready FastAPI service for predicting country of origin "
        "from European monthly meat production and slaughter statistics."
    )
    API_V1_STR: str = "/api/v1"
    DEBUG: bool = False

    # Server settings
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # CORS settings
    ALLOWED_ORIGINS: List[str] = ["*"]

    # Base Paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent

    # Artifact Paths
    BEST_MODEL_PATH: Path = BASE_DIR / "ml" / "models" / "best_xgboost_country_model.joblib"
    FALLBACK_MODEL_PATH: Path = BASE_DIR / "ml" / "models" / "xgboost_country_model.joblib"
    LABEL_ENCODER_PATH: Path = BASE_DIR / "ml" / "models" / "label_encoder.joblib"
    METADATA_PATH: Path = BASE_DIR / "ml" / "models" / "best_trial_info.json"

    # Preprocessor defaults
    EPSILON: float = 1e-6

    # Monitoring / Observability
    ENABLE_METRICS: bool = True
    ENABLE_DRIFT_LOGGING: bool = True
    REFERENCE_DATA_PATH: Path = (
        BASE_DIR / "ml" / "data" / "processed" / "processed_meat_production.csv"
    )
    DRIFT_DB_PATH: Path = BASE_DIR / "monitoring" / "evidently" / "data" / "predictions.db"
    DRIFT_REPORTS_DIR: Path = BASE_DIR / "monitoring" / "evidently" / "reports"
    DRIFT_MIN_SAMPLES: int = 5
    MLFLOW_TRACKING_URI: Optional[str] = None
    DRIFT_MLFLOW_EXPERIMENT: str = "Drift_Monitoring"

    @property
    def model_path(self) -> Path:
        """Returns the primary best model path if exists, otherwise fallback."""
        if self.BEST_MODEL_PATH.exists():
            return self.BEST_MODEL_PATH
        return self.FALLBACK_MODEL_PATH

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
