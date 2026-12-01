"""
preprocessing.py
----------------
Module containing the data preprocessing and feature engineering class
for the European Meat Production dataset.

Encapsulates all preprocessing steps performed in `notebooks/first_review.ipynb`
into a modular, reusable, and object-oriented (OOP) structure.
"""

import os
from pathlib import Path
from typing import List, Optional, Union
import numpy as np
import pandas as pd
from dotenv import find_dotenv, load_dotenv


class MeatProductionPreprocessor:
    """
    Data preprocessor for European Meat Production dataset.

    Preprocessing Steps:
        1. Impute missing values (country_iso2 -> 'EU27', numerical columns -> median).
        2. Drop redundant columns (country, country_code, year, period).
        3. Filter out aggregated country group ('EU27').
        4. Date-based feature engineering (month extraction).
        5. Total meat production and individual meat shares.
        6. Carcass yields (meat tonnage per slaughtered head).
    """

    DEFAULT_DROP_COLUMNS = ["country", "country_code", "year", "period"]
    DEFAULT_EPSILON = 1e-6

    def __init__(
        self,
        drop_columns: Optional[List[str]] = None,
        drop_eu27: bool = True,
        eps: float = DEFAULT_EPSILON,
    ) -> None:
        """
        Parameters:
            drop_columns (list of str, optional): Column names to drop from the dataset.
            drop_eu27 (bool): Whether to drop 'EU27' aggregate rows. Defaults to True.
            eps (float): Epsilon constant added to prevent ZeroDivisionError. Defaults to 1e-6.
        """
        self.drop_columns = drop_columns if drop_columns is not None else self.DEFAULT_DROP_COLUMNS.copy()
        self.drop_eu27 = drop_eu27
        self.eps = eps
        self.medians_: Optional[pd.Series] = None
        self.is_fitted: bool = False

    def fit(self, df: pd.DataFrame) -> "MeatProductionPreprocessor":
        """
        Calculates and stores the medians of numerical columns from the training set.
        Computing medians here prevents data leakage between train and test/inference sets.

        Parameters:
            df (pd.DataFrame): Input dataframe (raw or training data).

        Returns:
            self: The fitted preprocessor instance.
        """
        num_cols = df.select_dtypes(include="number").columns
        self.medians_ = df[num_cols].median()
        self.is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transforms the dataset using learned medians and predefined preprocessing rules.

        Parameters:
            df (pd.DataFrame): Dataframe to transform.

        Returns:
            pd.DataFrame: Preprocessed dataframe.
        """
        processed_df = df.copy()

        # 1. Missing Value Imputation
        # 1.1 Fill missing country_iso2 with 'EU27'
        if "country_iso2" in processed_df.columns:
            processed_df["country_iso2"] = processed_df["country_iso2"].fillna("EU27")

        # 1.2 Impute missing values in numeric columns using medians
        num_cols = processed_df.select_dtypes(include="number").columns
        if self.is_fitted and self.medians_ is not None:
            common_num_cols = [c for c in num_cols if c in self.medians_.index]
            processed_df[common_num_cols] = processed_df[common_num_cols].fillna(self.medians_[common_num_cols])
        else:
            # Fall back to batch median if fit() was not explicitly called
            processed_df[num_cols] = processed_df[num_cols].fillna(processed_df[num_cols].median())

        # 2. Drop Redundant Columns
        cols_to_drop = [c for c in self.drop_columns if c in processed_df.columns]
        if cols_to_drop:
            processed_df.drop(columns=cols_to_drop, axis=1, inplace=True)

        # 3. Filter Out Aggregated 'EU27' Rows
        if self.drop_eu27 and "country_iso2" in processed_df.columns:
            eu27_mask = processed_df["country_iso2"] == "EU27"
            processed_df = processed_df[~eu27_mask].copy()

        # 4. Feature Engineering
        # 4.1 Date and Month Extraction
        if "date" in processed_df.columns:
            processed_df["date"] = pd.to_datetime(processed_df["date"])
            processed_df["month"] = processed_df["date"].dt.month

        # 4.2 Total Meat Production
        meat_types = [
            "pig_meat_thousand_tonnes",
            "bovine_meat_thousand_tonnes",
            "poultry_meat_thousand_tonnes",
            "sheep_meat_thousand_tonnes",
        ]
        if all(col in processed_df.columns for col in meat_types):
            processed_df["total_meat"] = (
                processed_df["pig_meat_thousand_tonnes"]
                + processed_df["bovine_meat_thousand_tonnes"]
                + processed_df["poultry_meat_thousand_tonnes"]
                + processed_df["sheep_meat_thousand_tonnes"]
            ) + self.eps

            # 4.3 Meat Shares
            processed_df["pig_share"] = processed_df["pig_meat_thousand_tonnes"] / processed_df["total_meat"]
            processed_df["bovine_share"] = processed_df["bovine_meat_thousand_tonnes"] / processed_df["total_meat"]
            processed_df["poultry_share"] = processed_df["poultry_meat_thousand_tonnes"] / processed_df["total_meat"]
            processed_df["sheep_share"] = processed_df["sheep_meat_thousand_tonnes"] / processed_df["total_meat"]

        # 4.4 Carcass Yields (meat tonnage / slaughtered head count)
        carcass_pairs = [
            ("pig_carcass", "pig_meat_thousand_tonnes", "pigs_slaughtered_thousand_heads"),
            ("bovine_carcass", "bovine_meat_thousand_tonnes", "cattle_slaughtered_thousand_heads"),
            ("poultry_carcass", "poultry_meat_thousand_tonnes", "poultry_slaughtered_thousand_heads"),
        ]
        for carcass_col, meat_col, slaughtered_col in carcass_pairs:
            if meat_col in processed_df.columns and slaughtered_col in processed_df.columns:
                processed_df[carcass_col] = processed_df[meat_col] / (processed_df[slaughtered_col] + self.eps)

        processed_df.reset_index(drop=True, inplace=True)
        return processed_df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fits the preprocessor to the data and returns the transformed dataframe.
        """
        return self.fit(df).transform(df)

    @staticmethod
    def load_data(filepath: Union[str, Path]) -> pd.DataFrame:
        """Loads a CSV file into a pandas DataFrame."""
        return pd.read_csv(filepath)

    @staticmethod
    def save_data(df: pd.DataFrame, filepath: Union[str, Path]) -> None:
        """Saves a DataFrame to a CSV file, creating parent directories if needed."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        print(f"[INFO] Processed data saved successfully to: {path}")

    def run_pipeline(
        self,
        raw_path: Optional[Union[str, Path]] = None,
        processed_path: Optional[Union[str, Path]] = None,
    ) -> pd.DataFrame:
        """
        Executes the entire end-to-end preprocessing pipeline.

        If paths are not provided, RAW_DATA_PATH and PROCESSED_DATA_PATH
        are read from the environment variables (.env).
        """
        load_dotenv(find_dotenv(), override=False)

        input_path = raw_path or os.getenv("RAW_DATA_PATH")
        output_path = processed_path or os.getenv("PROCESSED_DATA_PATH")

        if not input_path:
            raise ValueError("Raw data path was not provided and RAW_DATA_PATH not found in environment.")

        print(f"[INFO] Loading raw data from: {input_path}")
        raw_df = self.load_data(input_path)

        print(f"[INFO] Applying preprocessing pipeline (Input rows: {len(raw_df)})...")
        processed_df = self.fit_transform(raw_df)
        print(f"[INFO] Preprocessing complete (Output shape: {processed_df.shape}).")

        if output_path:
            self.save_data(processed_df, output_path)

        return processed_df


# Convenient alias
DataPreprocessor = MeatProductionPreprocessor


if __name__ == "__main__":
    preprocessor = MeatProductionPreprocessor()
    df_processed = preprocessor.run_pipeline()
    print("\n--- First 3 Rows ---")
    print(df_processed.head(3))
