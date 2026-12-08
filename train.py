"""
Script: train.py
Description: Main training script to execute the complete pipeline.
Author: Mangesh Jadhav

Usage:
    python train.py
    
    Or with custom data path:
    python train.py --data-path /path/to/data.csv
"""

import argparse
from pathlib import Path

from src.config.settings import Settings
from src.training.pipeline import TrainingPipeline
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main():
    """Execute training pipeline."""
    parser = argparse.ArgumentParser(
        description="Train churn prediction model using XGBoost"
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Path to training data (CSV or Parquet)"
    )
    parser.add_argument(
        "--target-column",
        type=str,
        default="Churn",
        help="Name of target column"
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=100,
        help="Number of Optuna tuning trials"
    )
    
    args = parser.parse_args()
    
    # Load settings
    config = Settings()
    
    # Override n_trials if provided
    if args.n_trials != 100:
        config.optuna_n_trials = args.n_trials
    
    # Create and run pipeline
    pipeline = TrainingPipeline(
        config=config,
        data_path=Path(args.data_path) if args.data_path else None,
        target_column=args.target_column,
    )
    
    model, metrics = pipeline.run()
    
    logger.info("Training successful!")
    logger.info("Model ROC-AUC: %.4f", metrics["test"]["roc_auc"])


if __name__ == "__main__":
    main()
