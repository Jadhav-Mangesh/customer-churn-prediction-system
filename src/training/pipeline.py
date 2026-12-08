"""
Module: src.training.pipeline
Description: Complete training pipeline orchestration.
Author: Mangesh Jadhav
"""

from typing import Dict, Tuple, Any
from pathlib import Path

import pandas as pd
import numpy as np
import json
from sklearn.model_selection import train_test_split
import xgboost as xgb
import mlflow
import mlflow.xgboost

from src.config.settings import Settings
from src.utils.logger import get_logger
from src.utils.data_io import load_data, save_pickle, save_data
from src.training.preprocessing import (
    create_preprocessor,
    identify_feature_types,
    preprocess_data,
    handle_missing_values,
    remove_outliers,
)
from src.training.modeling import (
    optimize_hyperparameters,
    compare_class_imbalance_handling,
)
from src.training.evaluation import (
    evaluate_model,
    generate_visualizations,
    save_metrics_report,
    find_optimal_threshold,
)
from src.tracking.mlflow_utils import (
    initialize_mlflow,
    log_training_run,
)

logger = get_logger(__name__)


class TrainingPipeline:
    """
    Complete end-to-end training pipeline for churn prediction.
    
    Workflow:
    1. Load raw data
    2. Clean and handle missing values
    3. Split into train/validation/test
    4. Preprocess (fit on train only)
    5. Compare imbalance handling strategies
    6. Optimize hyperparameters with Optuna
    7. Evaluate on test set
    8. Generate visualizations and reports
    9. Save model and preprocessor
    
    Example:
        pipeline = TrainingPipeline(settings)
        pipeline.run()
    """
    
    def __init__(
        self,
        config: Settings = None,
        data_path: Path = None,
        target_column: str = "Churn",
        mlflow_enabled: bool = False,
        mlflow_tracking_uri: str = "http://127.0.0.1:5000",
        mlflow_experiment_name: str = "churn-prediction",
    ):
        """
        Initialize training pipeline.
        
        Args:
            config: Settings instance
            data_path: Path to raw data file
            target_column: Name of target variable
            mlflow_enabled: Enable MLflow experiment tracking
            mlflow_tracking_uri: MLflow tracking server URI
            mlflow_experiment_name: Name of MLflow experiment
        """
        self.config = config or Settings()
        self.data_path = data_path or self.config.data_dir / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
        self.target_column = target_column
        self.mlflow_enabled = mlflow_enabled
        self.mlflow_tracking_uri = mlflow_tracking_uri
        self.mlflow_experiment_name = mlflow_experiment_name
        
        logger.info("TrainingPipeline initialized")
        logger.info("Data path: %s", self.data_path)
        logger.info("Target column: %s", self.target_column)
        logger.info("MLflow enabled: %s", mlflow_enabled)
        
        self.model = None
        self.preprocessor = None
        self.label_encoder = None
        self.metrics = {}
        self.best_params = {}
        self.feature_names = None
        self.X_test_scaled = None
        self.y_test = None
    
    def load_and_clean_data(self) -> pd.DataFrame:
        """Load data and perform basic cleaning."""
        logger.info("=" * 80)
        logger.info("STEP 1: Load and Clean Data")
        logger.info("=" * 80)
        
        # Load
        df = load_data(self.data_path)
        logger.info("Raw data shape: %s", df.shape)
        logger.info("Columns: %s", df.columns.tolist())
        
        # Handle missing values
        df = handle_missing_values(df)
        
        # Remove outliers (optional)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            df = remove_outliers(df, numeric_cols, method="iqr", iqr_multiplier=1.5)
        
        logger.info("Cleaned data shape: %s", df.shape)
        
        return df
    
    def split_data(
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
        """
        Split into train/validation/test.
        
        Strategy:
        - First split: 80% train, 20% test (stratified)
        - Second split: 80% train, 20% validation from the 80% (stratified)
        
        Final distribution: 64% train, 16% validation, 20% test
        """
        logger.info("=" * 80)
        logger.info("STEP 2: Train/Validation/Test Split")
        logger.info("=" * 80)
        
        # First split: train+val vs test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X,
            y,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
            stratify=y,
        )
        
        logger.info("Test set size: %d (%.2f%%)", len(X_test), 100 * len(X_test) / len(X))
        
        # Second split: train vs validation
        val_size_relative = self.config.validation_size
        X_train, X_validation, y_train, y_validation = train_test_split(
            X_temp,
            y_temp,
            test_size=val_size_relative,
            random_state=self.config.random_state,
            stratify=y_temp,
        )
        
        logger.info("Train set size: %d (%.2f%%)", len(X_train), 100 * len(X_train) / len(X))
        logger.info("Validation set size: %d (%.2f%%)", len(X_validation), 100 * len(X_validation) / len(X))
        
        return X_train, y_train, X_validation, y_validation, X_test, y_test
    
    def preprocess(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_validation: pd.DataFrame,
        y_validation: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Preprocess all splits."""
        logger.info("=" * 80)
        logger.info("STEP 3: Preprocessing (Fit on Train, Transform All)")
        logger.info("=" * 80)
        
        # Identify feature types
        numeric_features, categorical_features = identify_feature_types(X_train)
        
        logger.info("Numeric features: %d", len(numeric_features))
        logger.info("Categorical features: %d", len(categorical_features))
        
        # Create preprocessor
        self.preprocessor, self.label_encoder = create_preprocessor(
            numeric_features=numeric_features,
            categorical_features=categorical_features,
        )
        
        # Preprocess (fit on train only)
        X_train_scaled, X_validation_scaled, X_test_scaled, \
        y_train_encoded, y_validation_encoded, y_test_encoded = preprocess_data(
            X_train,
            X_validation,
            X_test,
            y_train,
            y_validation,
            y_test,
            self.preprocessor,
            self.label_encoder,
        )
        
        logger.info("Preprocessing complete")
        logger.info("Final feature count: %d", X_train_scaled.shape[1])
        
        # Store feature names for MLflow logging and explainability
        self.feature_names = list(self.preprocessor.get_feature_names_out())
        logger.info("Stored %d transformed feature names", len(self.feature_names))
        
        return (
            X_train_scaled,
            X_validation_scaled,
            X_test_scaled,
            y_train_encoded,
            y_validation_encoded,
            y_test_encoded,
        )
    
    def compare_imbalance_strategies(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_validation: np.ndarray,
        y_validation: np.ndarray,
    ) -> None:
        """Compare model performance with/without class weight."""
        logger.info("=" * 80)
        logger.info("STEP 4: Compare Class Imbalance Handling")
        logger.info("=" * 80)
        
        comparison = compare_class_imbalance_handling(
            X_train,
            y_train,
            X_validation,
            y_validation,
            random_state=self.config.random_state,
        )
        
        logger.info("Imbalance handling comparison:")
        logger.info("  Without class weight - ROC-AUC: %.4f, F1: %.4f",
                   comparison["without_class_weight"]["roc_auc"],
                   comparison["without_class_weight"]["f1"])
        logger.info("  With scale_pos_weight - ROC-AUC: %.4f, F1: %.4f",
                   comparison["with_scale_pos_weight"]["roc_auc"],
                   comparison["with_scale_pos_weight"]["f1"])
    
    def optimize_and_train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_validation: np.ndarray,
        y_validation: np.ndarray,
    ) -> None:
        """Optimize hyperparameters and train best model."""
        logger.info("=" * 80)
        logger.info("STEP 5: Optimize Hyperparameters with Optuna")
        logger.info("=" * 80)
        
        self.model, study, self.best_params = optimize_hyperparameters(
            X_train,
            y_train,
            X_validation,
            y_validation,
            n_trials=self.config.optuna_n_trials,
            random_state=self.config.random_state,
            timeout=self.config.optuna_timeout,
        )
        
        logger.info("Model training complete")
    
    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> None:
        """Evaluate model on test set."""
        logger.info("=" * 80)
        logger.info("STEP 6: Evaluate Model on Test Set")
        logger.info("=" * 80)
        
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Metrics
        self.metrics = {
            "test": evaluate_model(
                y_test,
                y_pred,
                y_pred_proba,
                dataset_name="Test"
            )
        }
        
        # Find optimal threshold
        optimal_threshold, optimal_f1 = find_optimal_threshold(
            y_test,
            y_pred_proba,
            metric="f1"
        )
        
        self.metrics["test"]["optimal_threshold"] = optimal_threshold
        self.metrics["test"]["optimal_f1"] = optimal_f1
        
        # Store for MLflow logging
        self.X_test_scaled = X_test
        self.y_test = y_test
    
    def visualize_and_report(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> None:
        """Generate visualizations and save reports."""
        logger.info("=" * 80)
        logger.info("STEP 7: Generate Visualizations and Reports")
        logger.info("=" * 80)
        
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Visualizations
        generate_visualizations(
            y_test,
            y_pred,
            y_pred_proba,
            output_dir=self.config.results_dir
        )
        
        # Save metrics
        save_metrics_report(
            self.metrics,
            output_path=self.config.results_dir / "model_metrics.csv"
        )
    
    def save_artifacts(self) -> None:
        """Save trained model and preprocessing pipeline."""
        logger.info("=" * 80)
        logger.info("STEP 8: Save Artifacts")
        logger.info("=" * 80)
        
        # Model
        model_path = self.config.model_dir / "churn_model.pkl"
        save_pickle(self.model, model_path)
        
        # Preprocessor
        preprocessor_path = self.config.model_dir / "preprocessor.pkl"
        save_pickle(self.preprocessor, preprocessor_path)
        
        # Label encoder
        label_encoder_path = self.config.model_dir / "label_encoder.pkl"
        save_pickle(self.label_encoder, label_encoder_path)
        
        # Metadata
        metadata = {
            "model_type": "XGBoost",
            "target_column": self.target_column,
            "hyperparameters": self.best_params,
            "metrics": self.metrics,
            "model_path": str(model_path),
            "preprocessor_path": str(preprocessor_path),
            "label_encoder_path": str(label_encoder_path),
        }
        
        metadata_path = self.config.model_dir / "metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2, default=str)
        
        logger.info("Artifacts saved to: %s", self.config.model_dir)
        logger.info("Model: %s", model_path)
        logger.info("Preprocessor: %s", preprocessor_path)
        logger.info("Metadata: %s", metadata_path)
    
    def run(self) -> Tuple[xgb.XGBClassifier, Dict[str, Any]]:
        """
        Execute complete training pipeline with MLflow tracking.
        
        Returns:
            Tuple of (trained_model, metrics_dict)
        """
        logger.info("\n\n")
        logger.info("╔" + "=" * 78 + "╗")
        logger.info("║" + " " * 20 + "CHURN PREDICTION TRAINING PIPELINE" + " " * 24 + "║")
        logger.info("╚" + "=" * 78 + "╝")
        logger.info("\n")
        
        try:
            # Initialize MLflow experiment
            from src.tracking.mlflow_utils import initialize_mlflow
            initialize_mlflow(
                tracking_uri=self.config.mlflow_tracking_uri,
                experiment_name=self.config.mlflow_experiment_name,
            )
            logger.info("MLflow experiment initialized")
            
            # Start MLflow run
            with mlflow.start_run():
                # Set run tags
                mlflow.set_tag("model_type", "XGBoost")
                mlflow.set_tag("optimization_framework", "Optuna")
                mlflow.set_tag("target_metric", "ROC-AUC")
                mlflow.set_tag("target_roc_auc", 0.87)
                
                # 1. Load and clean
                df = self.load_and_clean_data()
                mlflow.log_param("dataset_size", len(df))
                
                # 2. Separate features and target
                X = df.drop(columns=[self.target_column])
                y = df[self.target_column]
                
                # 3. Split
                X_train, y_train, X_validation, y_validation, X_test, y_test = \
                    self.split_data(X, y)
                
                mlflow.log_param("train_size", len(X_train))
                mlflow.log_param("validation_size", len(X_validation))
                mlflow.log_param("test_size", len(X_test))
                
                # 4. Preprocess
                X_train_scaled, X_validation_scaled, X_test_scaled, \
                y_train_encoded, y_validation_encoded, y_test_encoded = \
                    self.preprocess(X_train, y_train, X_validation, y_validation, X_test, y_test)
                
                # Log churn ratio after target encoding
                mlflow.log_param("churn_ratio_train", float(y_train_encoded.sum() / len(y_train_encoded)))
                mlflow.log_param("n_features", X_train_scaled.shape[1])
                
                # 5. Compare imbalance strategies
                self.compare_imbalance_strategies(
                    X_train_scaled,
                    y_train_encoded,
                    X_validation_scaled,
                    y_validation_encoded,
                )
                
                # 6. Optimize and train
                self.optimize_and_train(
                    X_train_scaled,
                    y_train_encoded,
                    X_validation_scaled,
                    y_validation_encoded,
                )
                
                # Log hyperparameters after optimization
                if self.best_params:
                    mlflow.log_params(self.best_params)
                    logger.info("Logged best hyperparameters to MLflow")
                
                # 7. Evaluate
                self.evaluate(X_test_scaled, y_test_encoded)
                
                # Log test metrics
                if self.metrics and "test" in self.metrics:
                    mlflow.log_metrics(self.metrics["test"])
                    logger.info("Logged test metrics to MLflow")
                
                # 8. Visualize
                self.visualize_and_report(X_test_scaled, y_test_encoded)
                
                # Log visualization artifacts
                if self.config.results_dir.exists():
                    for artifact_file in self.config.results_dir.glob("*.png"):
                        mlflow.log_artifact(str(artifact_file), artifact_path="visualizations")
                    for artifact_file in self.config.results_dir.glob("*.csv"):
                        mlflow.log_artifact(str(artifact_file), artifact_path="reports")
                    logger.info("Logged visualization and report artifacts to MLflow")
                
                # 9. Save
                self.save_artifacts()
                
                # Log model and artifacts
                mlflow.xgboost.log_model(
                    self.model,
                    artifact_path=self.config.mlflow_model_artifact_path,
                    registered_model_name=self.config.mlflow_registered_model_name,
                )
                logger.info("Logged model to MLflow")
                
                # Log model metadata
                if self.config.model_dir.exists():
                    metadata_file = self.config.model_dir / "metadata.json"
                    if metadata_file.exists():
                        mlflow.log_artifact(str(metadata_file), artifact_path="metadata")
                        logger.info("Logged metadata to MLflow")
                
                logger.info("\n")
                logger.info("╔" + "=" * 78 + "╗")
                logger.info("║" + " " * 25 + "TRAINING COMPLETE!" + " " * 35 + "║")
                logger.info("║" + f" ROC-AUC: {self.metrics['test']['roc_auc']:.4f}" + " " * 60 + "║")
                logger.info("║" + " MLflow tracking completed" + " " * 50 + "║")
                logger.info("╚" + "=" * 78 + "╝")
                logger.info("\n")
            
            return self.model, self.metrics
        
        except Exception as e:
            logger.error("Pipeline failed: %s", str(e), exc_info=True)
            raise
