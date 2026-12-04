"""
reference.py
------------
Reference dataset loader for Evidently AI drift comparison.

Loads the preprocessed historical dataset and extracts the chronological
training split (year < split_year) with the exact 16 model features plus
``predicted_country`` (mapped from ``country_iso2``) so Evidently can evaluate
both feature data drift and target/prediction distribution drift.
"""

from pathlib import Path
from typing import Optional

import pandas as pd

from app.core.config import settings
from app.utils.preprocessor import FEATURE_COLUMNS


class ReferenceDataNotFoundError(FileNotFoundError):
    """Raised when the reference dataset CSV cannot be located."""


def load_reference_data(
    reference_path: Optional[Path] = None,
    split_year: int = 2023,
) -> pd.DataFrame:
    """
    Load the reference dataset used to benchmark live production traffic.

    Parameters
    ----------
    reference_path : Path, optional
        Path to ``processed_meat_production.csv``. Defaults to ``settings.REFERENCE_DATA_PATH``.
    split_year : int
        Chronological cutoff matching ``ModelTrainer(split_year=2023)``.
    """
    csv_path = Path(reference_path) if reference_path else settings.REFERENCE_DATA_PATH
    if not csv_path.exists():
        raise ReferenceDataNotFoundError(
            f"Reference dataset not found at '{csv_path}'. "
            "Ensure processed_meat_production.csv is available."
        )

    df = pd.read_csv(csv_path)

    if "date" in df.columns:
        years = pd.to_datetime(df["date"], errors="coerce").dt.year
        train_df = df[years < split_year].copy()
        if not train_df.empty:
            df = train_df

    available_features = [col for col in FEATURE_COLUMNS if col in df.columns]
    result = df[available_features].copy()

    if "country_iso2" in df.columns:
        result["predicted_country"] = df["country_iso2"].astype(str)
    elif "predicted_country" in df.columns:
        result["predicted_country"] = df["predicted_country"].astype(str)

    return result.reset_index(drop=True)
