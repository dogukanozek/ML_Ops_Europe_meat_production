"""
train.py
--------
Module containing the model training and evaluation class for the European Meat Production project.

Trains an XGBoost multiclass classifier to predict `country_iso2` based on meat production features,
using chronological train/test splitting and optional MLflow experiment tracking.
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd
from dotenv import find_dotenv, load_dotenv
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb

# Silence MLflow agent hints if MLflow is used
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"

try:
    import mlflow
    import mlflow.xgboost
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False


class ModelTrainer:
    """
    Class responsible for data splitting, target encoding, training an XGBoost classifier,
    evaluating performance on test data, and logging runs to MLflow.
    """

    DEFAULT_DROP_COLS = ["country_iso2", "date"]
    DEFAULT_MODEL_PARAMS = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "objective": "multi:softprob",
        "eval_metric": "mlogloss",
        "random_state": 42,
        "n_jobs": -1,
    }

    def __init__(
        self,
        split_year: int = 2023,
        drop_cols: Optional[List[str]] = None,
        target_col: str = "country_iso2",
        date_col: str = "date",
        model_params: Optional[Dict[str, Any]] = None,
        experiment_name: str = "Meat_Production_Country_Classification",
        tracking_uri: Optional[str] = "sqlite:///mlflow.db",
    ) -> None:
        """
        Parameters:
            split_year (int): Cutoff year for chronological train/test split. Defaults to 2023.
                              (Data with year < split_year is Train, >= split_year is Test).
            drop_cols (list of str, optional): Columns to drop from feature matrix.
            target_col (str): Target column name to predict. Defaults to 'country_iso2'.
            date_col (str): Date column name. Defaults to 'date'.
            model_params (dict, optional): Custom hyperparameters for XGBClassifier.
            experiment_name (str): MLflow experiment name. Defaults to 'Meat_Production_Country_Classification'.
            tracking_uri (str, optional): MLflow tracking URI. Defaults to 'sqlite:///mlflow.db'.
        """
        self.split_year = split_year
        self.drop_cols = drop_cols if drop_cols is not None else self.DEFAULT_DROP_COLS.copy()
        self.target_col = target_col
        self.date_col = date_col
        self.model_params = {**self.DEFAULT_MODEL_PARAMS, **(model_params or {})}
        self.experiment_name = experiment_name
        self.tracking_uri = tracking_uri

        self.model: Optional[xgb.XGBClassifier] = None
        self.label_encoder: LabelEncoder = LabelEncoder()
        self.evaluation_results: Dict[str, Any] = {}

    def load_data(self, data_path: Optional[Union[str, Path]] = None) -> pd.DataFrame:
        """
        Loads the preprocessed dataset. If path is not supplied,
        reads PROCESSED_DATA_PATH from the .env environment.

        Parameters:
            data_path (str or Path, optional): Path to the processed CSV file.

        Returns:
            pd.DataFrame: Loaded dataset with parsed dates.
        """
        load_dotenv(find_dotenv(), override=True)
        file_path = data_path or os.getenv("PROCESSED_DATA_PATH")

        if not file_path:
            raise ValueError("Data path was not provided and PROCESSED_DATA_PATH not found in environment.")

        print(f"[INFO] Loading processed dataset from: {file_path}")
        df = pd.read_csv(file_path)

        # Ensure date column is datetime
        if self.date_col in df.columns:
            df[self.date_col] = pd.to_datetime(df[self.date_col])

        return df

    def split_data(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
        """
        Performs chronological train/test splitting based on the cutoff year,
        encodes the target variable, and removes redundant columns.

        Parameters:
            df (pd.DataFrame): Input dataframe containing features, target, and date column.

        Returns:
            Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
                (X_train, X_test, y_train, y_test)
        """
        print(f"[INFO] Performing chronological split at year {self.split_year}...")
        train_df = df[df[self.date_col].dt.year < self.split_year].copy()
        test_df = df[df[self.date_col].dt.year >= self.split_year].copy()

        # Handle unseen country labels in test set that do not exist in train set
        unseen_classes = set(test_df[self.target_col]) - set(train_df[self.target_col])
        if unseen_classes:
            dropped_rows = len(test_df[test_df[self.target_col].isin(unseen_classes)])
            print(
                f"[WARNING] Unseen classes in test set not present in train set: {unseen_classes}. "
                f"Dropping {dropped_rows} test sample(s) to avoid unhandled target labels."
            )
            test_df = test_df[~test_df[self.target_col].isin(unseen_classes)].copy()

        # Target variable encoding (required for XGBoost classification)
        y_train = self.label_encoder.fit_transform(train_df[self.target_col])
        y_test = self.label_encoder.transform(test_df[self.target_col])

        # Prepare feature matrices
        cols_to_drop = [c for c in self.drop_cols if c in train_df.columns]
        X_train = train_df.drop(columns=cols_to_drop)
        X_test = test_df.drop(columns=cols_to_drop)

        print(
            f"[INFO] Train shape: X={X_train.shape}, y={y_train.shape} | "
            f"Test shape: X={X_test.shape}, y={y_test.shape} | "
            f"Number of classes: {len(self.label_encoder.classes_)}"
        )
        return X_train, X_test, y_train, y_test

    def train(self, X_train: pd.DataFrame, y_train: np.ndarray) -> xgb.XGBClassifier:
        """
        Instantiates and trains the XGBoost Classifier on training data.

        Parameters:
            X_train (pd.DataFrame): Training features.
            y_train (np.ndarray): Encoded training targets.

        Returns:
            xgb.XGBClassifier: Fitted model instance.
        """
        print("[INFO] Initializing and training XGBoost Classifier...")
        self.model = xgb.XGBClassifier(**self.model_params)
        self.model.fit(X_train, y_train)
        print("[INFO] Model training completed successfully.")
        return self.model

    def evaluate(self, X_test: pd.DataFrame, y_test: np.ndarray) -> Dict[str, Any]:
        """
        Evaluates the model on test data, calculates accuracy, and generates
        a classification report with original country labels.

        Parameters:
            X_test (pd.DataFrame): Test features.
            y_test (np.ndarray): Encoded test targets.

        Returns:
            Dict[str, Any]: Dictionary containing accuracy, report dict, and string report.
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet. Call train() first.")

        print("[INFO] Evaluating model on test set...")
        preds = self.model.predict(X_test)
        accuracy = float(accuracy_score(y_test, preds))
        print(f"\n==========================================")
        print(f"Test Accuracy: {accuracy:.4f}")
        print(f"==========================================\n")

        # Convert numeric predictions back to original country labels
        y_test_labels = self.label_encoder.inverse_transform(y_test)
        preds_labels = self.label_encoder.inverse_transform(preds)

        report_str = classification_report(y_test_labels, preds_labels, zero_division=0)
        report_dict = classification_report(
            y_test_labels, preds_labels, output_dict=True, zero_division=0
        )
        print("Classification Report:")
        print(report_str)

        self.evaluation_results = {
            "accuracy": accuracy,
            "macro_f1": report_dict.get("macro avg", {}).get("f1-score", 0.0),
            "weighted_f1": report_dict.get("weighted avg", {}).get("f1-score", 0.0),
            "classification_report": report_str,
            "report_dict": report_dict,
        }
        return self.evaluation_results

    def save_artifacts(
        self,
        output_dir: Union[str, Path] = "ml/models",
        model_name: str = "xgboost_country_model.joblib",
        encoder_name: str = "label_encoder.joblib",
    ) -> Dict[str, Path]:
        """
        Saves the trained model and label encoder to disk.

        Parameters:
            output_dir (str or Path): Destination directory.
            model_name (str): Filename for the model.
            encoder_name (str): Filename for the label encoder.

        Returns:
            Dict[str, Path]: Paths of saved artifacts.
        """
        if self.model is None:
            raise ValueError("No model to save. Please train the model first.")

        save_dir = Path(output_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        model_path = save_dir / model_name
        encoder_path = save_dir / encoder_name

        joblib.dump(self.model, model_path)
        joblib.dump(self.label_encoder, encoder_path)

        print(f"[INFO] Model artifact saved to: {model_path}")
        print(f"[INFO] Label encoder saved to: {encoder_path}")

        return {"model_path": model_path, "encoder_path": encoder_path}

    def run_pipeline(
        self,
        data_path: Optional[Union[str, Path]] = None,
        use_mlflow: bool = True,
        save_model: bool = True,
        output_dir: Union[str, Path] = "ml/models",
    ) -> Dict[str, Any]:
        """
        Executes the entire end-to-end training and evaluation pipeline,
        optionally logging parameters, metrics, and models to MLflow.

        Parameters:
            data_path (str or Path, optional): Path to the processed dataset.
            use_mlflow (bool): Whether to log the run to MLflow. Defaults to True.
            save_model (bool): Whether to save model artifacts locally. Defaults to True.
            output_dir (str or Path): Local directory to save model artifacts.

        Returns:
            Dict[str, Any]: Evaluation metrics and artifact information.
        """
        df = self.load_data(data_path)
        X_train, X_test, y_train, y_test = self.split_data(df)

        # MLflow Tracking block
        if use_mlflow and MLFLOW_AVAILABLE:
            if self.tracking_uri:
                mlflow.set_tracking_uri(self.tracking_uri)
            mlflow.set_experiment(self.experiment_name)

            with mlflow.start_run(run_name="xgboost_country_classification"):
                # Log parameters
                mlflow.log_params(self.model_params)
                mlflow.log_param("split_year", self.split_year)
                mlflow.log_param("n_features", X_train.shape[1])
                mlflow.log_param("n_classes", len(self.label_encoder.classes_))

                # Train and evaluate
                self.train(X_train, y_train)
                results = self.evaluate(X_test, y_test)

                # Log metrics
                mlflow.log_metric("accuracy", results["accuracy"])
                mlflow.log_metric("macro_f1", results["macro_f1"])
                mlflow.log_metric("weighted_f1", results["weighted_f1"])

                # Log model artifact to MLflow
                mlflow.xgboost.log_model(self.model, name="model")
                print("[INFO] Run logged to MLflow successfully.")
        else:
            self.train(X_train, y_train)
            results = self.evaluate(X_test, y_test)

        if save_model:
            artifact_paths = self.save_artifacts(output_dir=output_dir)
            results.update(artifact_paths)

        return results


if __name__ == "__main__":
    trainer = ModelTrainer()
    trainer.run_pipeline()