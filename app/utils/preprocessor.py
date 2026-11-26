"""
preprocessor.py
---------------
Inference preprocessor adapting incoming Pydantic validation models into
the 16-feature engineered DataFrame required by the trained XGBoost model.
Leverages `ml.features.preprocessing.MeatProductionPreprocessor` to ensure
consistent feature derivation between training and production inference.
"""

from typing import List, Union
import pandas as pd

from app.core.config import settings
from app.models.schemas import MeatProductionInput
from ml.features.preprocessing import MeatProductionPreprocessor


# Expected feature ordering by the trained XGBoost model
FEATURE_COLUMNS: List[str] = [
    "pig_meat_thousand_tonnes",
    "bovine_meat_thousand_tonnes",
    "poultry_meat_thousand_tonnes",
    "sheep_meat_thousand_tonnes",
    "pigs_slaughtered_thousand_heads",
    "cattle_slaughtered_thousand_heads",
    "poultry_slaughtered_thousand_heads",
    "month",
    "total_meat",
    "pig_share",
    "bovine_share",
    "poultry_share",
    "sheep_share",
    "pig_carcass",
    "bovine_carcass",
    "poultry_carcass",
]


class PreprocessingError(Exception):
    """Raised when input feature transformation fails."""
    pass


class FeaturePreprocessor:
    """Transforms raw validated production items into model feature matrix."""

    def __init__(self, eps: float = settings.EPSILON) -> None:
        self.eps = eps
        self._raw_preprocessor = MeatProductionPreprocessor(eps=self.eps, drop_eu27=False)

    def to_dataframe(
        self, items: Union[MeatProductionInput, List[MeatProductionInput]]
    ) -> pd.DataFrame:
        """
        Converts single or multiple validated Pydantic models to a DataFrame,
        computes all derived features (total_meat, shares, carcasses), and
        returns a DataFrame aligned with FEATURE_COLUMNS.
        """
        try:
            if isinstance(items, MeatProductionInput):
                raw_records = [items.model_dump()]
            else:
                raw_records = [item.model_dump() for item in items]

            raw_df = pd.DataFrame(raw_records)
            transformed_df = self._raw_preprocessor.transform(raw_df)

            # Ensure all required columns exist and are strictly ordered
            missing = [c for c in FEATURE_COLUMNS if c not in transformed_df.columns]
            if missing:
                raise PreprocessingError(f"Missing computed features during preprocessing: {missing}")

            return transformed_df[FEATURE_COLUMNS]

        except Exception as exc:
            if isinstance(exc, PreprocessingError):
                raise
            raise PreprocessingError(f"Feature transformation failed: {exc}") from exc


preprocessor = FeaturePreprocessor()
