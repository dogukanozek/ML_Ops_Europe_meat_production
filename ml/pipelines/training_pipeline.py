"""
training_pipeline.py
--------------------
Automated hyperparameter tuning and training pipeline for the European Meat Production project.

Iterates over a hyperparameter grid using `ModelTrainer` from `train.py`, performs multiple training runs,
tracks each trial as a nested run under a parent experiment in MLflow, and identifies/saves the best model.
"""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Union

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from dotenv import find_dotenv, load_dotenv
from sklearn.model_selection import ParameterGrid

# Import ModelTrainer from ml.training.train
from ml.training.train import ModelTrainer

# Silence MLflow agent hints if MLflow is used
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"

try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False


class TrainingPipeline:
    """
    Automated training pipeline that performs hyperparameter grid search across multiple
    XGBoost model configurations, leveraging `ModelTrainer` for data splitting, training,
    evaluation, and MLflow logging.
    """

    DEFAULT_PARAM_GRID: Dict[str, List[Any]] = {
        "n_estimators": [100, 200, 300],
        "learning_rate": [0.03, 0.05, 0.1],
        "max_depth": [4, 6, 8],
        "subsample": [0.8],
        "colsample_bytree": [0.8],
    }

    QUICK_PARAM_GRID: Dict[str, List[Any]] = {
        "n_estimators": [50, 100],
        "learning_rate": [0.05],
        "max_depth": [4, 6],
        "subsample": [0.8],
        "colsample_bytree": [0.8],
    }

    def __init__(
        self,
        param_grid: Optional[Dict[str, List[Any]]] = None,
        split_year: int = 2023,
        scoring_metric: str = "accuracy",
        experiment_name: str = "Meat_Production_GridSearch",
        tracking_uri: Optional[str] = None,
        data_path: Optional[Union[str, Path]] = None,
        output_dir: Union[str, Path] = "ml/models",
        save_best_model: bool = True,
    ) -> None:
        """
        Parameters:
            param_grid (dict, optional): Grid of hyperparameters to evaluate.
                                         Defaults to DEFAULT_PARAM_GRID.
            split_year (int): Cutoff year for chronological train/test split. Defaults to 2023.
            scoring_metric (str): Metric to optimize ('accuracy', 'weighted_f1', 'macro_f1'). Defaults to 'accuracy'.
            experiment_name (str): MLflow experiment name for grid search. Defaults to 'Meat_Production_GridSearch'.
            tracking_uri (str, optional): MLflow tracking URI. If None, loaded from MLFLOW_TRACKING_URI env variable.
            data_path (str or Path, optional): Path to preprocessed data CSV.
            output_dir (str or Path): Directory where the best model artifact will be saved. Defaults to 'ml/models'.
            save_best_model (bool): Whether to persist the best model to disk. Defaults to True.
        """
        load_dotenv(find_dotenv(), override=False)

        self.param_grid = param_grid if param_grid is not None else self.DEFAULT_PARAM_GRID.copy()
        self.split_year = split_year
        self.scoring_metric = scoring_metric
        self.experiment_name = experiment_name
        self.artifact_location = os.getenv("MLFLOW_DEFAULT_ARTIFACT_ROOT", "s3://mlflow")
        raw_tracking_uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
        if raw_tracking_uri.startswith("sqlite:///") and not raw_tracking_uri.startswith("sqlite:////"):
            rel_db_path = raw_tracking_uri[len("sqlite:///"):]
            self.tracking_uri = f"sqlite:///{PROJECT_ROOT / rel_db_path}"
        else:
            self.tracking_uri = raw_tracking_uri
        self.data_path = data_path or os.getenv("PROCESSED_DATA_PATH")
        self.output_dir = Path(output_dir)
        self.save_best_model = save_best_model

        self.best_trial: Optional[Dict[str, Any]] = None
        self.trials_summary: List[Dict[str, Any]] = []

    def run(self, quick_run: bool = False) -> Dict[str, Any]:
        """
        Executes the grid search pipeline. Iterates over all hyperparameter combinations,
        trains models via `ModelTrainer`, logs runs to MLflow, and saves the best model.

        Parameters:
            quick_run (bool): If True, uses QUICK_PARAM_GRID for rapid testing.

        Returns:
            Dict[str, Any]: Summary containing the best hyperparameters, best score, and all trial results.
        """
        grid = self.QUICK_PARAM_GRID if quick_run else self.param_grid
        param_combinations = list(ParameterGrid(grid))
        total_trials = len(param_combinations)

        print(f"\n{'='*70}")
        print(f"Starting Hyperparameter Grid Search Pipeline")
        print(f"Total Combinations: {total_trials}")
        print(f"Optimization Metric: {self.scoring_metric}")
        print(f"Chronological Split Year: {self.split_year}")
        print(f"MLflow Experiment: {self.experiment_name}")
        print(f"{'='*70}\n")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        parent_run_name = f"grid_search_parent_{timestamp}"

        best_score = -1.0
        best_trainer: Optional[ModelTrainer] = None
        best_params: Dict[str, Any] = {}
        best_trial_number: Optional[int] = None
        best_trial_run_name: Optional[str] = None
        best_trial_run_id: Optional[str] = None
        best_trial_metrics: Dict[str, Any] = {}
        self.trials_summary.clear()

        # Context manager for MLflow parent run
        if MLFLOW_AVAILABLE:
            if self.tracking_uri:
                mlflow.set_tracking_uri(self.tracking_uri)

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
            parent_run = mlflow.start_run(run_name=parent_run_name)
            mlflow.log_param("total_trials", total_trials)
            mlflow.log_param("split_year", self.split_year)
            mlflow.log_param("scoring_metric", self.scoring_metric)
            mlflow.log_param("param_grid", str(grid))
        else:
            parent_run = None

        best_model_paths: Dict[str, Path] = {}
        try:
            for idx, params in enumerate(param_combinations, start=1):
                params_str = "_".join(f"{k}{v}" for k, v in params.items() if k in ["n_estimators", "max_depth", "learning_rate"])
                trial_run_name = f"trial_{idx}_{params_str}"

                print(f"\n>>> Running Trial [{idx}/{total_trials}] - {trial_run_name}")
                print(f"    Params: {params}")

                # Initialize ModelTrainer with this trial's hyperparameters
                trainer = ModelTrainer(
                    split_year=self.split_year,
                    experiment_name=self.experiment_name,
                    run_name=trial_run_name,
                    tracking_uri=self.tracking_uri,
                    **params,
                )

                # Execute training and evaluation (do not save disk artifacts for every individual trial)
                trial_results = trainer.run_pipeline(
                    data_path=self.data_path,
                    use_mlflow=True,
                    save_model=False,
                )

                score = trial_results.get(self.scoring_metric, 0.0)
                accuracy = trial_results.get("accuracy", 0.0)
                macro_f1 = trial_results.get("macro_f1", 0.0)
                weighted_f1 = trial_results.get("weighted_f1", 0.0)
                run_id = trial_results.get("run_id", "")

                print(f"    Result -> {self.scoring_metric}: {score:.4f} (Accuracy: {accuracy:.4f}, Weighted-F1: {weighted_f1:.4f})")

                trial_record = {
                    "trial": idx,
                    "run_name": trial_run_name,
                    "run_id": run_id,
                    "accuracy": accuracy,
                    "macro_f1": macro_f1,
                    "weighted_f1": weighted_f1,
                    "score": score,
                    **params,
                }
                self.trials_summary.append(trial_record)

                # Check for best model
                if score > best_score:
                    best_score = score
                    best_params = params.copy()
                    best_trainer = trainer
                    best_trial_number = idx
                    best_trial_run_name = trial_run_name
                    best_trial_run_id = run_id
                    best_trial_metrics = {
                        "accuracy": accuracy,
                        "macro_f1": macro_f1,
                        "weighted_f1": weighted_f1,
                        self.scoring_metric: score,
                    }
                    print(f"    [NEW BEST] Trial {idx} achieved new best {self.scoring_metric}: {best_score:.4f}!")

            # 1. Save the best model artifact to disk
            if self.save_best_model and best_trainer is not None:
                best_model_paths = best_trainer.save_artifacts(
                    output_dir=self.output_dir,
                    model_name="best_xgboost_country_model.joblib",
                    encoder_name="label_encoder.joblib",
                )
                print(f"[INFO] Best model successfully saved to: {best_model_paths.get('model_path')}")

            # 2. Save best trial summary JSON file to disk
            best_trial_info = {
                "trial_number": best_trial_number,
                "run_name": best_trial_run_name,
                "run_id": best_trial_run_id,
                "scoring_metric": self.scoring_metric,
                "best_score": best_score,
                "metrics": best_trial_metrics,
                "best_params": best_params,
                "split_year": self.split_year,
                "saved_artifacts": {k: str(v) for k, v in best_model_paths.items()},
                "total_trials": total_trials,
                "timestamp": datetime.now().isoformat(),
            }
            self.output_dir.mkdir(parents=True, exist_ok=True)
            best_trial_json_path = self.output_dir / "best_trial_info.json"
            with open(best_trial_json_path, "w", encoding="utf-8") as f:
                json.dump(best_trial_info, f, indent=4)
            print(f"[INFO] Best trial information saved to: {best_trial_json_path}")

            # 3. Tag the winning child run in MLflow so it stands out in the UI
            if MLFLOW_AVAILABLE and best_trial_run_id:
                try:
                    client = mlflow.tracking.MlflowClient()
                    client.set_tag(best_trial_run_id, "is_best_trial", "true")
                    client.set_tag(best_trial_run_id, "selection_reason", f"Best {self.scoring_metric}: {best_score:.4f}")
                    print(f"[INFO] Tagged winning trial ({best_trial_run_name}) as 'is_best_trial=true' in MLflow.")
                except Exception as exc:
                    print(f"[WARNING] Could not tag winning trial in MLflow: {exc}")

            # 4. Log summary and best metrics/artifacts to MLflow parent run
            if MLFLOW_AVAILABLE and parent_run is not None:
                mlflow.log_metric(f"best_{self.scoring_metric}", best_score)
                for metric_k, metric_v in best_trial_metrics.items():
                    mlflow.log_metric(f"best_{metric_k}", metric_v)

                mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
                if best_trial_number is not None:
                    mlflow.log_param("best_trial_number", best_trial_number)
                if best_trial_run_name:
                    mlflow.log_param("best_trial_run_name", best_trial_run_name)
                    mlflow.set_tag("best_trial_run_name", best_trial_run_name)
                if best_trial_run_id:
                    mlflow.log_param("best_trial_run_id", best_trial_run_id)
                    mlflow.set_tag("best_trial_run_id", best_trial_run_id)

                # Log summary table CSV and best_trial_info.json as artifacts
                summary_df = pd.DataFrame(self.trials_summary)
                summary_csv_path = self.output_dir / "grid_search_summary.csv"
                summary_df.to_csv(summary_csv_path, index=False)
                mlflow.log_artifact(str(summary_csv_path))
                mlflow.log_artifact(str(best_trial_json_path))

                # Log best model artifact files directly into parent run
                for art_path in best_model_paths.values():
                    if Path(art_path).exists():
                        mlflow.log_artifact(str(art_path))

                # Log best model's confusion matrix plot to parent run
                cm_plot_path = self.output_dir / "confusion_matrix.png"
                if cm_plot_path.exists():
                    mlflow.log_artifact(str(cm_plot_path), artifact_path="plots")

                print(f"[INFO] Logged best trial artifacts and summary to MLflow parent run.")

            self.best_trial = best_trial_info

        finally:
            if MLFLOW_AVAILABLE and parent_run is not None:
                mlflow.end_run()

        # Print Final Comparison Table
        print(f"\n{'='*70}")
        print("GRID SEARCH COMPLETE - SUMMARY OF TRIALS")
        print(f"{'='*70}")
        summary_table = pd.DataFrame(self.trials_summary)
        print(summary_table.to_string(index=False))

        print(f"\n{'='*70}")
        print(f"BEST CONFIGURATION:")
        print(f"  Trial: #{best_trial_number} ({best_trial_run_name})")
        print(f"  Run ID: {best_trial_run_id}")
        print(f"  {self.scoring_metric.upper()}: {best_score:.4f}")
        for m_k, m_v in best_trial_metrics.items():
            if m_k != self.scoring_metric:
                print(f"  {m_k.upper()}: {m_v:.4f}")
        print(f"  Best Parameters: {best_params}")
        if best_model_paths:
            print(f"  Saved Model: {best_model_paths.get('model_path')}")
            print(f"  Saved Encoder: {best_model_paths.get('encoder_path')}")
        print(f"  Saved Info: {self.output_dir / 'best_trial_info.json'}")
        print(f"{'='*70}\n")

        return self.best_trial



def parse_args() -> argparse.Namespace:
    """
    Parses CLI arguments for running the training pipeline with grid search.
    """
    parser = argparse.ArgumentParser(
        description="Run automated grid search training pipeline with MLflow experiment tracking."
    )

    parser.add_argument(
        "--quick-run",
        "--quick_run",
        action="store_true",
        help="Run a quick 2-4 trial grid search for fast validation.",
    )
    parser.add_argument(
        "--n-estimators",
        "--n_estimators",
        nargs="+",
        type=int,
        default=None,
        help="List of n_estimators values to search (e.g. --n-estimators 100 200).",
    )
    parser.add_argument(
        "--learning-rate",
        "--learning_rate",
        nargs="+",
        type=float,
        default=None,
        help="List of learning_rate values to search (e.g. --learning-rate 0.03 0.05 0.1).",
    )
    parser.add_argument(
        "--max-depth",
        "--max_depth",
        nargs="+",
        type=int,
        default=None,
        help="List of max_depth values to search (e.g. --max-depth 4 6 8).",
    )
    parser.add_argument(
        "--subsample",
        nargs="+",
        type=float,
        default=None,
        help="List of subsample values to search (e.g. --subsample 0.8 1.0).",
    )
    parser.add_argument(
        "--colsample-bytree",
        "--colsample_bytree",
        nargs="+",
        type=float,
        default=None,
        help="List of colsample_bytree values to search (e.g. --colsample-bytree 0.8 1.0).",
    )
    parser.add_argument(
        "--split-year",
        "--split_year",
        type=int,
        default=2023,
        help="Cutoff year for chronological split (default: 2023).",
    )
    parser.add_argument(
        "--scoring-metric",
        "--scoring_metric",
        type=str,
        default="accuracy",
        choices=["accuracy", "weighted_f1", "macro_f1"],
        help="Metric to optimize for (default: accuracy).",
    )
    parser.add_argument(
        "--experiment-name",
        "--experiment_name",
        type=str,
        default="Meat_Production_GridSearch",
        help="MLflow experiment name (default: Meat_Production_GridSearch).",
    )
    parser.add_argument(
        "--tracking-uri",
        "--tracking_uri",
        type=str,
        default=None,
        help="MLflow tracking URI (defaults to MLFLOW_TRACKING_URI from .env).",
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
        help="Directory to save the best model artifact (default: ml/models).",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Build custom param grid if user specified any list from CLI
    custom_grid: Dict[str, List[Any]] = {}
    if args.n_estimators is not None:
        custom_grid["n_estimators"] = args.n_estimators
    if args.learning_rate is not None:
        custom_grid["learning_rate"] = args.learning_rate
    if args.max_depth is not None:
        custom_grid["max_depth"] = args.max_depth
    if args.subsample is not None:
        custom_grid["subsample"] = args.subsample
    if args.colsample_bytree is not None:
        custom_grid["colsample_bytree"] = args.colsample_bytree

    pipeline = TrainingPipeline(
        param_grid=custom_grid if custom_grid else None,
        split_year=args.split_year,
        scoring_metric=args.scoring_metric,
        experiment_name=args.experiment_name,
        tracking_uri=args.tracking_uri,
        data_path=args.data_path,
        output_dir=args.output_dir,
    )

    pipeline.run(quick_run=args.quick_run)
