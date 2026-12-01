"""
train.py
--------
Module containing the model training and evaluation class for the European Meat Production project.

Trains an XGBoost multiclass classifier to predict `country_iso2` based on preprocessed meat production features.
This module strictly handles model training, evaluation, artifact saving, and MLflow experiment tracking;
all preprocessing and feature engineering steps are handled separately in `preprocessing.py`.

Supports command-line arguments (CLI) for configuring all training and split parameters.
"""

import argparse
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from dotenv import find_dotenv, load_dotenv
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb

# Silence MLflow agent hints if MLflow is used
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"

try:
    import mlflow
    import mlflow.data
    import mlflow.xgboost
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False


class ModelTrainer:
    """
    Model training and evaluation class for the European Meat Production project.

    Assumes input data is already preprocessed by `preprocessing.py`.
    Responsibilities:
        - Chronological Train / Test splitting based on cutoff year.
        - Target variable encoding via LabelEncoder.
        - Model initialization and training using configurable XGBoost hyperparameters.
        - Evaluation on test set (Accuracy, Classification Report).
        - Experiment tracking with MLflow (reads tracking_uri from environment).
        - Model and encoder artifact persistence.
    """

    def __init__(
        self,
        # Configurable XGBoost Hyperparameters
        n_estimators: int = 300,
        learning_rate: float = 0.05,
        max_depth: int = 6,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        objective: str = "multi:softprob",
        eval_metric: str = "mlogloss",
        random_state: int = 42,
        n_jobs: int = -1,
        # Chronological Split and Column Parameters
        split_year: int = 2023,
        target_col: str = "country_iso2",
        date_col: str = "date",
        drop_cols: Optional[List[str]] = None,
        # MLflow Tracking Parameters
        experiment_name: str = "Meat_Production_Country_Classification",
        run_name: str = "xgboost_country_classification",
        model_name: str = "xgboost_country_model.joblib",
        tracking_uri: Optional[str] = None,
        **extra_model_params: Any,
    ) -> None:
        """
        Parameters:
            n_estimators (int): Number of gradient boosted trees. Defaults to 300.
            learning_rate (float): Step size shrinkage used in update to prevent overfitting. Defaults to 0.05.
            max_depth (int): Maximum tree depth for base learners. Defaults to 6.
            subsample (float): Subsample ratio of the training instances. Defaults to 0.8.
            colsample_bytree (float): Subsample ratio of columns when constructing each tree. Defaults to 0.8.
            objective (str): Multiclass classification objective function. Defaults to 'multi:softprob'.
            eval_metric (str): Evaluation metric for validation data. Defaults to 'mlogloss'.
            random_state (int): Random number seed for reproducibility. Defaults to 42.
            n_jobs (int): Number of parallel threads used to run XGBoost. Defaults to -1.
            split_year (int): Cutoff year for chronological train/test split. Defaults to 2023.
                              (Data with year < split_year is Train, >= split_year is Test).
            target_col (str): Target column name to predict. Defaults to 'country_iso2'.
            date_col (str): Date column name used for chronological splitting. Defaults to 'date'.
            drop_cols (list of str, optional): Columns to drop from feature matrices. Defaults to ['country_iso2', 'date'].
            experiment_name (str): MLflow experiment name. Defaults to 'Meat_Production_Country_Classification'.
            run_name (str): Name for the MLflow run. Defaults to 'xgboost_country_classification'.
            model_name (str): Filename for the saved model artifact. Defaults to 'xgboost_country_model.joblib'.
            tracking_uri (str, optional): MLflow tracking URI. If None, loaded from MLFLOW_TRACKING_URI env variable.
            **extra_model_params: Additional keyword arguments forwarded to xgb.XGBClassifier.
        """
        load_dotenv(find_dotenv(), override=False)

        # Store model hyperparameters
        self.model_params: Dict[str, Any] = {
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "objective": objective,
            "eval_metric": eval_metric,
            "random_state": random_state,
            "n_jobs": n_jobs,
            **extra_model_params,
        }

        # Data split and target configuration
        self.split_year = split_year
        self.target_col = target_col
        self.date_col = date_col
        self.drop_cols = drop_cols if drop_cols is not None else [self.target_col, self.date_col]

        # MLflow & Artifact configuration
        self.experiment_name = experiment_name
        self.run_name = run_name
        self.model_name = model_name
        self.artifact_location = os.getenv("MLFLOW_DEFAULT_ARTIFACT_ROOT", "s3://mlflow")
        raw_tracking_uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
        if raw_tracking_uri.startswith("sqlite:///") and not raw_tracking_uri.startswith("sqlite:////"):
            rel_db_path = raw_tracking_uri[len("sqlite:///"):]
            self.tracking_uri = f"sqlite:///{PROJECT_ROOT / rel_db_path}"
        else:
            self.tracking_uri = raw_tracking_uri

        # Internal state
        self.model: Optional[xgb.XGBClassifier] = None
        self.label_encoder: LabelEncoder = LabelEncoder()
        self.evaluation_results: Dict[str, Any] = {}
        self.current_data_path: Optional[Path] = None

    def load_data(self, data_path: Optional[Union[str, Path]] = None) -> pd.DataFrame:
        """
        Loads the preprocessed dataset. If path is not supplied,
        reads PROCESSED_DATA_PATH from the .env environment.

        Parameters:
            data_path (str or Path, optional): Path to the processed CSV file.

        Returns:
            pd.DataFrame: Preprocessed dataset.
        """
        file_path = data_path or os.getenv("PROCESSED_DATA_PATH")

        if not file_path:
            raise ValueError("Processed data path was not provided and PROCESSED_DATA_PATH not found in environment.")

        self.current_data_path = Path(file_path).resolve()
        print(f"[INFO] Loading preprocessed dataset from: {self.current_data_path}")
        df = pd.read_csv(self.current_data_path, parse_dates=[self.date_col])
        return df

    def split_data(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
        """
        Performs chronological train/test splitting based on the cutoff year
        and encodes target country labels using LabelEncoder.

        Parameters:
            df (pd.DataFrame): Preprocessed dataframe containing features, target, and date column.

        Returns:
            Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
                (X_train, X_test, y_train, y_test)
        """
        print(f"[INFO] Performing chronological split at year {self.split_year}...")
        train_df = df[df[self.date_col].dt.year < self.split_year].copy()
        test_df = df[df[self.date_col].dt.year >= self.split_year].copy()

        # Keep only test classes that were present during training
        unseen_classes = set(test_df[self.target_col]) - set(train_df[self.target_col])
        if unseen_classes:
            dropped_rows = len(test_df[test_df[self.target_col].isin(unseen_classes)])
            print(
                f"[WARNING] Unseen classes in test set not present in train set: {unseen_classes}. "
                f"Excluding {dropped_rows} test row(s) to avoid unhandled target classes."
            )
            test_df = test_df[~test_df[self.target_col].isin(unseen_classes)].copy()

        # Separate feature matrices and drop non-feature columns
        cols_to_drop = [c for c in self.drop_cols if c in train_df.columns]
        X_train = train_df.drop(columns=cols_to_drop)
        X_test = test_df.drop(columns=cols_to_drop)

        # Target encoding (required for XGBoost classification)
        y_train = self.label_encoder.fit_transform(train_df[self.target_col])
        y_test = self.label_encoder.transform(test_df[self.target_col])

        print(
            f"[INFO] Train set: X={X_train.shape}, y={y_train.shape} | "
            f"Test set: X={X_test.shape}, y={y_test.shape} | "
            f"Classes: {len(self.label_encoder.classes_)}"
        )
        return X_train, X_test, y_train, y_test

    def train(self, X_train: pd.DataFrame, y_train: np.ndarray) -> xgb.XGBClassifier:
        """
        Initializes and trains the XGBoost Classifier on training data.

        Parameters:
            X_train (pd.DataFrame): Training features.
            y_train (np.ndarray): Encoded training target labels.

        Returns:
            xgb.XGBClassifier: Trained model instance.
        """
        print("[INFO] Initializing and training XGBoost Classifier with configured hyperparameters...")
        self.model = xgb.XGBClassifier(**self.model_params)
        self.model.fit(X_train, y_train)
        print("[INFO] Model training finished.")
        return self.model

    def evaluate(self, X_test: pd.DataFrame, y_test: np.ndarray) -> Dict[str, Any]:
        """
        Evaluates the trained model on test data, calculates accuracy,
        and generates a detailed classification report with original country labels.

        Parameters:
            X_test (pd.DataFrame): Test features.
            y_test (np.ndarray): Encoded test target labels.

        Returns:
            Dict[str, Any]: Evaluation metrics and classification report.
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet. Call train() first.")

        print("[INFO] Evaluating model on test set...")
        preds = self.model.predict(X_test)
        accuracy = float(accuracy_score(y_test, preds))

        print(f"\n==========================================")
        print(f"Test Accuracy: {accuracy:.4f}")
        print(f"==========================================\n")

        # Invert encoded numeric predictions back to original country codes (AL, DE, FR...)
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

    def generate_confusion_matrix_plot(
        self,
        y_test: np.ndarray,
        preds: np.ndarray,
        output_path: Union[str, Path] = "ml/models/confusion_matrix.png",
    ) -> Path:
        """
        Generates and saves a high-resolution Confusion Matrix heatmap plot.

        Parameters:
            y_test (np.ndarray): Encoded true labels.
            preds (np.ndarray): Encoded predicted labels.
            output_path (str or Path): Target image filepath.

        Returns:
            Path: Path to the saved confusion matrix image.
        """
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        y_test_labels = self.label_encoder.inverse_transform(y_test)
        preds_labels = self.label_encoder.inverse_transform(preds)
        classes = self.label_encoder.classes_

        cm = confusion_matrix(y_test_labels, preds_labels, labels=classes)

        fig, ax = plt.subplots(figsize=(16, 14))
        sns.heatmap(
            cm,
            annot=False,
            cmap="Blues",
            xticklabels=classes,
            yticklabels=classes,
            cbar=True,
            ax=ax,
        )
        ax.set_title("Confusion Matrix - Meat Production Country Classification", fontsize=14, pad=12)
        ax.set_xlabel("Predicted Country", fontsize=12)
        ax.set_ylabel("True Country", fontsize=12)
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close(fig)

        print(f"[INFO] Confusion matrix plot saved to: {out_path}")
        return out_path

    def save_artifacts(
        self,
        output_dir: Union[str, Path] = "ml/models",
        model_name: Optional[str] = None,
        encoder_name: str = "label_encoder.joblib",
    ) -> Dict[str, Path]:
        """
        Saves the trained model and label encoder to disk for inference.

        Parameters:
            output_dir (str or Path): Output directory path.
            model_name (str, optional): Model artifact filename (defaults to self.model_name).
            encoder_name (str): Label encoder filename.

        Returns:
            Dict[str, Path]: Paths to saved artifacts.
        """
        if self.model is None:
            raise ValueError("No trained model to save.")

        save_dir = Path(output_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        target_model_name = model_name or self.model_name
        model_path = save_dir / target_model_name
        encoder_path = save_dir / encoder_name

        joblib.dump(self.model, model_path)
        joblib.dump(self.label_encoder, encoder_path)

        print(f"[INFO] Model artifact saved to: {model_path}")
        print(f"[INFO] Label encoder saved to: {encoder_path}")

        return {"model_path": model_path, "encoder_path": encoder_path}

    @staticmethod
    def _get_dataset_version(file_path: Union[str, Path]) -> Optional[str]:
        """
        Retrieves the DVC MD5 hash or file MD5 hash for dataset versioning.
        """
        p = Path(file_path)
        dvc_file = p.with_name(p.name + ".dvc")
        if dvc_file.exists():
            try:
                import yaml
                with open(dvc_file, "r") as f:
                    dvc_meta = yaml.safe_load(f)
                    outs = dvc_meta.get("outs", [])
                    if outs and "md5" in outs[0]:
                        return f"dvc:{outs[0]['md5']}"
            except Exception:
                pass

        if p.exists():
            try:
                import hashlib
                hasher = hashlib.md5()
                with open(p, "rb") as f:
                    for chunk in iter(lambda: f.read(65536), b""):
                        hasher.update(chunk)
                return f"md5:{hasher.hexdigest()}"
            except Exception:
                pass
        return None

    def run_pipeline(
        self,
        data_path: Optional[Union[str, Path]] = None,
        use_mlflow: bool = True,
        save_model: bool = True,
        output_dir: Union[str, Path] = "ml/models",
        run_name: Optional[str] = None,
        model_name: Optional[str] = None,
        nested: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Runs the full end-to-end training pipeline:
        Loads preprocessed data -> Splits chronologically -> Trains -> Evaluates -> Logs to MLflow -> Saves artifacts.

        Parameters:
            data_path (str or Path, optional): Path to preprocessed data CSV.
            use_mlflow (bool): Whether to log run to MLflow. Defaults to True.
            save_model (bool): Whether to save model artifacts locally. Defaults to True.
            output_dir (str or Path): Local directory to store model artifacts.
            run_name (str, optional): Name for the MLflow run (defaults to self.run_name).
            model_name (str, optional): Model artifact filename (defaults to self.model_name).
            nested (bool, optional): Whether to create a nested run. If None, auto-detected from active runs.

        Returns:
            Dict[str, Any]: Summary results dictionary.
        """
        df = self.load_data(data_path)
        X_train, X_test, y_train, y_test = self.split_data(df)

        active_run_name = run_name or self.run_name
        active_model_name = model_name or self.model_name

        if use_mlflow and MLFLOW_AVAILABLE:
            if self.tracking_uri:
                mlflow.set_tracking_uri(self.tracking_uri)

            # Ensure experiment exists with MinIO s3:// artifact location
            try:
                exp = mlflow.get_experiment_by_name(self.experiment_name)
                if exp is None:
                    mlflow.create_experiment(
                        self.experiment_name,
                        artifact_location=self.artifact_location,
                    )
            except Exception as exc:
                print(f"[WARNING] Experiment setup notice: {exc}")

            mlflow.set_experiment(self.experiment_name)

            # Auto-detect whether to start as a nested run if a parent run is already active
            is_nested = (mlflow.active_run() is not None) if nested is None else nested

            with mlflow.start_run(run_name=active_run_name, nested=is_nested) as run:
                # 1. First-class Dataset Tracking via mlflow.data
                source_str = str(self.current_data_path) if self.current_data_path else "in-memory"
                try:
                    train_dataset = mlflow.data.from_pandas(
                        df=X_train.assign(**{self.target_col: y_train}),
                        source=source_str,
                        name="meat_production_train",
                        targets=self.target_col,
                    )
                    test_dataset = mlflow.data.from_pandas(
                        df=X_test.assign(**{self.target_col: y_test}),
                        source=source_str,
                        name="meat_production_test",
                        targets=self.target_col,
                    )
                    mlflow.log_input(train_dataset, context="training")
                    mlflow.log_input(test_dataset, context="testing")
                    print(f"[INFO] Logged dataset tracking to MLflow: {source_str}")
                except Exception as exc:
                    print(f"[WARNING] MLflow dataset tracking skipped: {exc}")

                # 2. Log Dataset metadata as params & tags for easy filtering in runs table
                if self.current_data_path:
                    data_version = self._get_dataset_version(self.current_data_path)
                    mlflow.set_tag("dataset_name", self.current_data_path.name)
                    mlflow.set_tag("dataset_path", str(self.current_data_path))
                    mlflow.log_param("dataset_name", self.current_data_path.name)
                    mlflow.log_param("dataset_path", str(self.current_data_path))
                    if data_version:
                        mlflow.set_tag("dataset_version", data_version)
                        mlflow.log_param("dataset_version", data_version)

                mlflow.log_param("n_train_samples", len(X_train))
                mlflow.log_param("n_test_samples", len(X_test))

                # Log parameters to MLflow
                mlflow.log_params(self.model_params)
                mlflow.log_param("split_year", self.split_year)
                mlflow.log_param("n_features", X_train.shape[1])
                mlflow.log_param("n_classes", len(self.label_encoder.classes_))

                # Train and evaluate
                self.train(X_train, y_train)
                results = self.evaluate(X_test, y_test)

                # Log performance metrics
                mlflow.log_metric("accuracy", results["accuracy"])
                mlflow.log_metric("macro_f1", results["macro_f1"])
                mlflow.log_metric("weighted_f1", results["weighted_f1"])

                # Generate and log Confusion Matrix plot to MinIO / MLflow
                preds = self.model.predict(X_test)
                cm_path = self.generate_confusion_matrix_plot(
                    y_test=y_test,
                    preds=preds,
                    output_path=Path(output_dir) / "confusion_matrix.png",
                )
                mlflow.log_artifact(str(cm_path), artifact_path="plots")

                # Log model artifact to MinIO / MLflow
                mlflow.xgboost.log_model(self.model, name="model")
                results["run_id"] = run.info.run_id
                results["run_name"] = active_run_name
                results["confusion_matrix_path"] = cm_path
                print(f"[INFO] Successfully logged metrics and MinIO artifacts to MLflow (URI: {self.tracking_uri}).")
        else:
            self.train(X_train, y_train)
            results = self.evaluate(X_test, y_test)
            preds = self.model.predict(X_test)
            cm_path = self.generate_confusion_matrix_plot(
                y_test=y_test,
                preds=preds,
                output_path=Path(output_dir) / "confusion_matrix.png",
            )
            results["confusion_matrix_path"] = cm_path


        if save_model:
            artifact_paths = self.save_artifacts(output_dir=output_dir, model_name=active_model_name)
            results.update(artifact_paths)

        return results


def parse_args() -> argparse.Namespace:
    """
    Parses command-line arguments for training parameters and MLflow configuration.
    """
    parser = argparse.ArgumentParser(
        description="Train XGBoost multiclass model on European Meat Production data with MLflow tracking."
    )

    # Chronological Split
    parser.add_argument(
        "--split-year",
        "--split_year",
        type=int,
        default=2023,
        help="Cutoff year for chronological train/test split. Year < split_year is Train, >= split_year is Test. (default: 2023)",
    )

    # XGBoost Hyperparameters
    parser.add_argument(
        "--n-estimators",
        "--n_estimators",
        type=int,
        default=300,
        help="Number of gradient boosted trees (default: 300).",
    )
    parser.add_argument(
        "--learning-rate",
        "--learning_rate",
        type=float,
        default=0.05,
        help="Boosting learning rate (default: 0.05).",
    )
    parser.add_argument(
        "--max-depth",
        "--max_depth",
        type=int,
        default=6,
        help="Maximum tree depth for base learners (default: 6).",
    )
    parser.add_argument(
        "--subsample",
        type=float,
        default=0.8,
        help="Subsample ratio of the training instances (default: 0.8).",
    )
    parser.add_argument(
        "--colsample-bytree",
        "--colsample_bytree",
        type=float,
        default=0.8,
        help="Subsample ratio of columns when constructing each tree (default: 0.8).",
    )
    parser.add_argument(
        "--objective",
        type=str,
        default="multi:softprob",
        help="Objective function for multiclass classification (default: multi:softprob).",
    )
    parser.add_argument(
        "--eval-metric",
        "--eval_metric",
        type=str,
        default="mlogloss",
        help="Evaluation metric for validation data (default: mlogloss).",
    )
    parser.add_argument(
        "--random-state",
        "--random_state",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--n-jobs",
        "--n_jobs",
        type=int,
        default=-1,
        help="Number of parallel threads to run XGBoost (default: -1).",
    )

    # Model & Storage Paths
    parser.add_argument(
        "--model-name",
        "--model_name",
        type=str,
        default="xgboost_country_model.joblib",
        help="Filename for the saved model artifact (default: xgboost_country_model.joblib).",
    )
    parser.add_argument(
        "--data-path",
        "--data_path",
        type=str,
        default=None,
        help="Path to preprocessed CSV file (defaults to PROCESSED_DATA_PATH from .env).",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        type=str,
        default="ml/models",
        help="Directory to save model artifacts (default: ml/models).",
    )

    # MLflow Tracking
    parser.add_argument(
        "--experiment-name",
        "--experiment_name",
        type=str,
        default="Meat_Production_Country_Classification",
        help="MLflow experiment name (default: Meat_Production_Country_Classification).",
    )
    parser.add_argument(
        "--run-name",
        "--run_name",
        type=str,
        default="xgboost_country_classification",
        help="MLflow run name (default: xgboost_country_classification).",
    )
    parser.add_argument(
        "--tracking-uri",
        "--tracking_uri",
        type=str,
        default=None,
        help="MLflow tracking URI (defaults to MLFLOW_TRACKING_URI from .env).",
    )
    parser.add_argument(
        "--no-mlflow",
        action="store_false",
        dest="use_mlflow",
        default=True,
        help="Disable logging metrics and model to MLflow.",
    )
    parser.add_argument(
        "--no-save",
        action="store_false",
        dest="save_model",
        default=True,
        help="Disable saving model artifacts to disk.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    trainer = ModelTrainer(
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        max_depth=args.max_depth,
        subsample=args.subsample,
        colsample_bytree=args.colsample_bytree,
        objective=args.objective,
        eval_metric=args.eval_metric,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
        split_year=args.split_year,
        experiment_name=args.experiment_name,
        run_name=args.run_name,
        model_name=args.model_name,
        tracking_uri=args.tracking_uri,
    )

    trainer.run_pipeline(
        data_path=args.data_path,
        use_mlflow=args.use_mlflow,
        save_model=args.save_model,
        output_dir=args.output_dir,
        run_name=args.run_name,
        model_name=args.model_name,
    )