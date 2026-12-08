"""
Module: src.config.settings
Description: Pydantic configuration using environment variables.
Author: Mangesh Jadhav
"""

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """
    Application configuration from environment variables and .env file.
    
    Attributes:
        project_name: Project identifier
        random_state: Random seed for reproducibility
        data_dir: Directory containing raw data
        processed_data_dir: Directory for processed data
        model_dir: Directory for saving trained models
        results_dir: Directory for saving results and artifacts
        test_size: Proportion of data for test set (0.0-1.0)
        validation_size: Proportion of data for validation set (0.0-1.0)
        xgb_random_state: Random seed for XGBoost
        xgb_n_jobs: Number of parallel jobs for XGBoost
        optuna_n_trials: Number of Optuna tuning trials
        optuna_timeout: Timeout per trial in seconds
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    """
    
    # Project settings
    project_name: str = "churn-prediction"
    random_state: int = 42
    
    # Data paths
    data_dir: Path = Path("data/raw")
    processed_data_dir: Path = Path("data/processed")
    model_dir: Path = Path("models")
    results_dir: Path = Path("results")
    
    # Data split parameters
    test_size: float = 0.2  # 20% for test
    validation_size: float = 0.2  # 20% of remaining for validation
    
    # XGBoost parameters
    xgb_random_state: int = 42
    xgb_n_jobs: int = -1  # Use all CPUs
    xgb_early_stopping_rounds: int = 10
    xgb_max_depth_default: int = 6
    xgb_learning_rate_default: float = 0.1
    xgb_n_estimators_default: int = 100
    
    # Optuna tuning parameters
    optuna_n_trials: int = 100
    optuna_timeout: float = 300.0  # 5 minutes per trial
    optuna_direction: Literal["maximize", "minimize"] = "maximize"
    optuna_metric: str = "roc_auc"
    
    # Logging
    log_level: str = "INFO"
    log_format: str = "json"  # json or text
    
    # MLflow settings
    mlflow_enabled: bool = True
    mlflow_tracking_uri: str = "http://127.0.0.1:5000"
    mlflow_experiment_name: str = "churn-prediction-xgboost"
    mlflow_registered_model_name: str = "churn_xgboost_model"
    mlflow_model_artifact_path: str = "model"
    mlflow_registry_stage: str = "Production"
    mlflow_run_name_prefix: str = "churn-xgboost"
    
    class Config:
        """Pydantic config for .env file support."""
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        extra = "ignore"  # Ignore extra fields from .env

    def __init__(self, **data):
        """Initialize settings and create required directories."""
        super().__init__(**data)
        # Create necessary directories
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.processed_data_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)


# Global settings instance
settings = Settings()
