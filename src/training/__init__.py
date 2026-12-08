"""
Package: src.training
Description: Model training pipeline modules.
"""

from src.training.preprocessing import (
    create_preprocessor,
    preprocess_data,
)
from src.training.modeling import (
    train_xgboost,
    optimize_hyperparameters,
)
from src.training.evaluation import (
    evaluate_model,
    generate_visualizations,
)
from src.training.pipeline import TrainingPipeline

__all__ = [
    "create_preprocessor",
    "preprocess_data",
    "train_xgboost",
    "optimize_hyperparameters",
    "evaluate_model",
    "generate_visualizations",
    "TrainingPipeline",
]
