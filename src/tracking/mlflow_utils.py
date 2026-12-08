"""
Module: src.tracking.mlflow_utils
Description: MLflow integration for experiment tracking and model lifecycle.
Author: Mangesh Jadhav
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

from src.utils.logger import get_logger

logger = get_logger(__name__)

# MLflow is optional - lazy import to avoid hard dependency
mlflow = None
try:
    import mlflow
    import mlflow.xgboost
except ModuleNotFoundError:
    pass


def initialize_mlflow(
    tracking_uri: str = "http://127.0.0.1:5000",
    experiment_name: str = "churn-prediction",
) -> None:
    """
    Initialize MLflow tracking client.

    Args:
        tracking_uri: MLflow tracking server URI
        experiment_name: Name of the experiment

    Raises:
        RuntimeError: If MLflow is not installed
    """
    if mlflow is None:
        raise ModuleNotFoundError(
            "MLflow is not installed. Install it with 'pip install mlflow' "
            "or activate your environment and run: pip install -r requirements.txt"
        )

    mlflow.set_tracking_uri(tracking_uri)
    logger.info("MLflow tracking URI: %s", tracking_uri)

    # Create experiment if it doesn't exist
    try:
        mlflow.set_experiment(experiment_name)
        logger.info("MLflow experiment set: %s", experiment_name)
    except Exception as e:
        logger.warning("Failed to set MLflow experiment: %s", str(e))
        raise


def log_training_run(
    model: xgb.XGBClassifier,
    hyperparameters: Dict[str, Any],
    train_metrics: Dict[str, float],
    validation_metrics: Dict[str, float],
    test_metrics: Dict[str, float],
    feature_names: list,
    feature_importance_plot_path: Optional[Path] = None,
    confusion_matrix_plot_path: Optional[Path] = None,
    roc_curve_plot_path: Optional[Path] = None,
    pr_curve_plot_path: Optional[Path] = None,
    preprocessor: Optional[Any] = None,
    model_name: str = "churn-xgboost",
    run_description: str = "",
) -> str:
    """
    Log a complete training run to MLflow.

    Args:
        model: Trained XGBoost model
        hyperparameters: Dictionary of hyperparameter values
        train_metrics: Dictionary of training metrics
        validation_metrics: Dictionary of validation metrics
        test_metrics: Dictionary of test metrics
        feature_names: List of feature names
        feature_importance_plot_path: Path to feature importance plot
        confusion_matrix_plot_path: Path to confusion matrix plot
        roc_curve_plot_path: Path to ROC curve plot
        pr_curve_plot_path: Path to PR curve plot
        preprocessor: Optional sklearn preprocessor
        model_name: Name for the registered model
        run_description: Description of the run

    Returns:
        run_id of the logged run

    Raises:
        RuntimeError: If MLflow is not initialized
    """
    if mlflow is None:
        raise ModuleNotFoundError(
            "MLflow is not installed. Install it with 'pip install mlflow'"
        )

    with mlflow.start_run(description=run_description) as run:
        run_id = run.info.run_id
        logger.info("MLflow run started: %s", run_id)

        # Log hyperparameters
        logger.info("Logging %d hyperparameters", len(hyperparameters))
        mlflow.log_params(hyperparameters)

        # Log metrics
        logger.info("Logging training metrics")
        for metric_name, metric_value in train_metrics.items():
            mlflow.log_metric(f"train_{metric_name}", metric_value)

        logger.info("Logging validation metrics")
        for metric_name, metric_value in validation_metrics.items():
            mlflow.log_metric(f"validation_{metric_name}", metric_value)

        logger.info("Logging test metrics")
        for metric_name, metric_value in test_metrics.items():
            mlflow.log_metric(f"test_{metric_name}", metric_value)

        # Log feature importance
        logger.info("Logging feature importance")
        importance = model.feature_importances_
        top_indices = np.argsort(importance)[::-1][:10]

        importance_df = pd.DataFrame(
            {
                "feature": [feature_names[i] for i in top_indices],
                "importance": importance[top_indices],
            }
        )
        mlflow.log_table(importance_df, artifact_file="feature_importance.json")

        # Log plots as artifacts
        if feature_importance_plot_path and Path(feature_importance_plot_path).exists():
            logger.info("Logging feature importance plot")
            mlflow.log_artifact(
                str(feature_importance_plot_path),
                artifact_path="plots",
            )

        if confusion_matrix_plot_path and Path(confusion_matrix_plot_path).exists():
            logger.info("Logging confusion matrix plot")
            mlflow.log_artifact(
                str(confusion_matrix_plot_path),
                artifact_path="plots",
            )

        if roc_curve_plot_path and Path(roc_curve_plot_path).exists():
            logger.info("Logging ROC curve plot")
            mlflow.log_artifact(
                str(roc_curve_plot_path),
                artifact_path="plots",
            )

        if pr_curve_plot_path and Path(pr_curve_plot_path).exists():
            logger.info("Logging PR curve plot")
            mlflow.log_artifact(
                str(pr_curve_plot_path),
                artifact_path="plots",
            )

        # Log model
        logger.info("Logging XGBoost model")
        mlflow.xgboost.log_model(
            model,
            artifact_path="model",
            registered_model_name=model_name,
        )

        # Log preprocessor as artifact if provided
        if preprocessor is not None:
            logger.info("Logging preprocessor artifact")
            import joblib

            preprocessor_path = "/tmp/preprocessor_temp.pkl"
            joblib.dump(preprocessor, preprocessor_path)
            mlflow.log_artifact(preprocessor_path, artifact_path="preprocessing")
            os.remove(preprocessor_path)

        # Log run metadata
        logger.info("Logging run metadata")
        metadata = {
            "run_id": run_id,
            "test_roc_auc": test_metrics.get("roc_auc", None),
            "test_f1": test_metrics.get("f1", None),
            "model_name": model_name,
            "feature_count": len(feature_names),
        }
        mlflow.log_dict(metadata, "metadata.json")

        logger.info("MLflow run complete: %s", run_id)
        return run_id


def register_model(
    run_id: str,
    model_name: str = "churn-xgboost",
    stage: str = "Staging",
) -> str:
    """
    Promote a model to a specific stage in the MLflow model registry.

    Args:
        run_id: Run ID to promote
        model_name: Name of the model in the registry
        stage: Stage to promote to ('Staging', 'Production', 'Archived')

    Returns:
        Version URI of the registered model

    Raises:
        RuntimeError: If MLflow is not initialized
    """
    if mlflow is None:
        raise ModuleNotFoundError("MLflow is not installed")

    try:
        client = mlflow.tracking.MlflowClient()
        registered_model = client.get_registered_model(model_name)
        latest_version = registered_model.latest_versions[0]

        logger.info("Transitioning model %s to %s", model_name, stage)
        client.transition_model_version_stage(
            name=model_name,
            version=latest_version.version,
            stage=stage,
        )

        version_uri = f"models:/{model_name}/{stage}"
        logger.info("Model registered: %s", version_uri)
        return version_uri

    except Exception as e:
        logger.error("Failed to register model: %s", str(e))
        raise


def get_latest_production_model(
    model_name: str = "churn-xgboost",
    tracking_uri: str = "http://127.0.0.1:5000",
) -> Any:
    """
    Load the latest production model from MLflow model registry.

    Args:
        model_name: Name of the model in the registry
        tracking_uri: MLflow tracking server URI

    Returns:
        Loaded XGBoost model

    Raises:
        RuntimeError: If MLflow is not initialized or model not found
    """
    if mlflow is None:
        raise ModuleNotFoundError("MLflow is not installed")

    mlflow.set_tracking_uri(tracking_uri)

    try:
        logger.info("Loading production model: %s", model_name)
        model_uri = f"models:/{model_name}/Production"
        model = mlflow.xgboost.load_model(model_uri)
        logger.info("Model loaded successfully")
        return model
    except Exception as e:
        logger.error("Failed to load production model: %s", str(e))
        raise


def get_experiment_metrics(
    experiment_name: str,
    tracking_uri: str = "http://127.0.0.1:5000",
) -> pd.DataFrame:
    """
    Retrieve all runs from an experiment with their metrics.

    Args:
        experiment_name: Name of the experiment
        tracking_uri: MLflow tracking server URI

    Returns:
        DataFrame of runs and their metrics

    Raises:
        RuntimeError: If experiment not found
    """
    if mlflow is None:
        raise ModuleNotFoundError("MLflow is not installed")

    mlflow.set_tracking_uri(tracking_uri)

    try:
        logger.info("Fetching experiment: %s", experiment_name)
        experiment = mlflow.get_experiment_by_name(experiment_name)

        if experiment is None:
            raise ValueError(f"Experiment '{experiment_name}' not found")

        client = mlflow.tracking.MlflowClient()
        runs = client.search_runs(experiment_ids=[experiment.experiment_id])

        data = []
        for run in runs:
            data.append(
                {
                    "run_id": run.info.run_id,
                    "status": run.info.status,
                    **run.data.metrics,
                }
            )

        df = pd.DataFrame(data)
        logger.info("Retrieved %d runs from experiment", len(df))
        return df

    except Exception as e:
        logger.error("Failed to fetch experiment metrics: %s", str(e))
        raise


def list_experiments(
    tracking_uri: str = "http://127.0.0.1:5000",
) -> pd.DataFrame:
    """
    List all experiments in MLflow.

    Args:
        tracking_uri: MLflow tracking server URI

    Returns:
        DataFrame of experiments
    """
    if mlflow is None:
        raise ModuleNotFoundError("MLflow is not installed")

    mlflow.set_tracking_uri(tracking_uri)

    try:
        logger.info("Fetching all experiments")
        experiments = mlflow.search_experiments()

        data = [
            {
                "experiment_id": exp.experiment_id,
                "name": exp.name,
                "artifact_location": exp.artifact_location,
            }
            for exp in experiments
        ]

        df = pd.DataFrame(data)
        logger.info("Retrieved %d experiments", len(df))
        return df

    except Exception as e:
        logger.error("Failed to list experiments: %s", str(e))
        raise
