"""
Module: src.training.modeling
Description: XGBoost model training with Optuna hyperparameter optimization.
Author: Mangesh Jadhav
"""

from typing import Dict, Tuple, Optional, Any

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_validate
import xgboost as xgb
import optuna
from optuna.study import Study
from optuna.trial import Trial

from src.utils.logger import get_logger

logger = get_logger(__name__)


def calculate_scale_pos_weight(
    y_train: np.ndarray,
) -> float:
    """
    Calculate scale_pos_weight for handling class imbalance in XGBoost.
    
    Formula: scale_pos_weight = (negative_samples) / (positive_samples)
    
    This tells XGBoost to give more weight to minority class during training.
    
    Args:
        y_train: Training target variable (0 for no churn, 1 for churn)
        
    Returns:
        scale_pos_weight value
        
    Example:
        y_train = np.array([0, 0, 0, 1, 0, 1, ...])
        # If 20% churn (1) and 80% no-churn (0):
        # scale_pos_weight = 0.8 / 0.2 = 4.0
    """
    n_negative = (y_train == 0).sum()
    n_positive = (y_train == 1).sum()
    
    scale_pos_weight = n_negative / n_positive if n_positive > 0 else 1.0
    
    logger.info(
        "Class distribution - Negative: %d (%.2f%%), Positive: %d (%.2f%%)",
        n_negative,
        100 * n_negative / len(y_train),
        n_positive,
        100 * n_positive / len(y_train)
    )
    logger.info("Calculated scale_pos_weight: %.4f", scale_pos_weight)
    
    return scale_pos_weight


def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    hyperparameters: Dict[str, Any],
    random_state: int = 42,
) -> Tuple[xgb.XGBClassifier, Dict[str, float]]:
    """
    Train XGBoost classifier with validation set.
    
    Args:
        X_train: Training features (preprocessed)
        y_train: Training target
        X_validation: Validation features
        y_validation: Validation target
        hyperparameters: Dictionary of XGBoost hyperparameters
        random_state: Random seed for reproducibility
        
    Returns:
        Tuple of (trained model, validation metrics dict)
        
    Example:
        hyperparams = {
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 100,
        }
        model, metrics = train_xgboost(X_train, y_train, X_val, y_val, hyperparams)
    """
    logger.info("Training XGBoost with hyperparameters: %s", hyperparameters)
    
    # Calculate class weight
    scale_pos_weight = calculate_scale_pos_weight(y_train)
    
    # Add class weight to hyperparameters
    hyperparameters = hyperparameters.copy()
    hyperparameters["scale_pos_weight"] = scale_pos_weight
    hyperparameters["random_state"] = random_state
    hyperparameters["n_jobs"] = -1
    hyperparameters["verbosity"] = 0
    
    # Create model
    model = xgb.XGBClassifier(**hyperparameters)
    
    # Fit with early stopping using validation set
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_validation, y_validation)],
        verbose=False,
    )
    
    logger.info("Training complete. Best iteration: %d", model.best_iteration)
    
    # Evaluate on validation
    y_pred = model.predict(X_validation)
    y_pred_proba = model.predict_proba(X_validation)[:, 1]
    
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        roc_auc_score,
    )
    
    metrics = {
        "accuracy": accuracy_score(y_validation, y_pred),
        "precision": precision_score(y_validation, y_pred, zero_division=0),
        "recall": recall_score(y_validation, y_pred, zero_division=0),
        "f1": f1_score(y_validation, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_validation, y_pred_proba),
    }
    
    logger.info("Validation metrics: %s", metrics)
    
    return model, metrics


def optimize_hyperparameters(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    n_trials: int = 100,
    random_state: int = 42,
    timeout: Optional[float] = None,
) -> Tuple[xgb.XGBClassifier, Study, Dict[str, Any]]:
    """
    Optimize XGBoost hyperparameters using Optuna with stratified k-fold CV.
    
    **Search space:**
    - max_depth: [3, 12]
    - learning_rate: [0.001, 0.3]
    - n_estimators: [50, 500]
    - subsample: [0.5, 1.0]
    - colsample_bytree: [0.5, 1.0]
    - min_child_weight: [1, 10]
    - gamma: [0.0, 5.0]
    
    Args:
        X_train: Training features
        y_train: Training target
        X_validation: Validation features
        y_validation: Validation target
        n_trials: Number of Optuna trials
        random_state: Random seed
        timeout: Timeout in seconds per trial
        
    Returns:
        Tuple of (best_model, study, best_params)
    """
    logger.info("Starting hyperparameter optimization with %d trials", n_trials)
    
    scale_pos_weight = calculate_scale_pos_weight(y_train)
    
    def objective(trial: Trial) -> float:
        """Optuna objective function to maximize ROC-AUC."""
        
        # Suggest hyperparameters
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "learning_rate": trial.suggest_float("learning_rate", 0.001, 0.3, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 50, 500),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "scale_pos_weight": scale_pos_weight,
            "random_state": random_state,
            "n_jobs": -1,
            "verbosity": 0,
        }
        
        # Create model
        model = xgb.XGBClassifier(**params)
        
        # Stratified k-fold cross-validation
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
        
        # Cross-validation with ROC-AUC metric
        scoring = {
            "roc_auc": "roc_auc",
            "accuracy": "accuracy",
            "f1": "f1",
        }
        
        cv_results = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            verbose=0,
        )
        
        # Return mean ROC-AUC
        roc_auc_mean = cv_results["test_roc_auc"].mean()
        logger.debug(
            "Trial %d: ROC-AUC = %.4f ± %.4f",
            trial.number,
            roc_auc_mean,
            cv_results["test_roc_auc"].std()
        )
        
        return roc_auc_mean
    
    # Create study and optimize
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=random_state),
    )
    
    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=timeout,
        show_progress_bar=True,
    )
    
    # Best parameters
    best_params = study.best_params
    best_roc_auc = study.best_value
    
    logger.info("Optimization complete!")
    logger.info("Best ROC-AUC: %.4f", best_roc_auc)
    logger.info("Best hyperparameters: %s", best_params)
    
    # Train best model on full training + validation data
    logger.info("Training best model on full dataset")
    X_combined = np.vstack([X_train, X_validation])
    y_combined = np.hstack([y_train, y_validation])
    
    best_params["scale_pos_weight"] = scale_pos_weight
    best_params["random_state"] = random_state
    best_params["n_jobs"] = -1
    best_params["verbosity"] = 0
    
    best_model = xgb.XGBClassifier(**best_params)
    best_model.fit(X_combined, y_combined, verbose=False)
    
    logger.info("Best model trained successfully")
    
    return best_model, study, best_params


def compare_class_imbalance_handling(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    random_state: int = 42,
) -> Dict[str, Dict[str, float]]:
    """
    Compare model performance with and without class weight balancing.
    
    Args:
        X_train: Training features
        y_train: Training target
        X_validation: Validation features
        y_validation: Validation target
        random_state: Random seed
        
    Returns:
        Dictionary comparing metrics with/without balancing
    """
    logger.info("Comparing class imbalance handling strategies")
    
    scale_pos_weight = calculate_scale_pos_weight(y_train)
    
    from sklearn.metrics import roc_auc_score, f1_score
    
    # Model without class weight
    logger.info("Training model without class weight")
    model_unbalanced = xgb.XGBClassifier(
        max_depth=6,
        learning_rate=0.1,
        n_estimators=100,
        random_state=random_state,
        n_jobs=-1,
        verbosity=0,
    )
    model_unbalanced.fit(X_train, y_train, verbose=False)
    y_pred_unbalanced = model_unbalanced.predict_proba(X_validation)[:, 1]
    
    # Model with class weight
    logger.info("Training model with scale_pos_weight=%.4f", scale_pos_weight)
    model_balanced = xgb.XGBClassifier(
        max_depth=6,
        learning_rate=0.1,
        n_estimators=100,
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
        n_jobs=-1,
        verbosity=0,
    )
    model_balanced.fit(X_train, y_train, verbose=False)
    y_pred_balanced = model_balanced.predict_proba(X_validation)[:, 1]
    
    comparison = {
        "without_class_weight": {
            "roc_auc": roc_auc_score(y_validation, y_pred_unbalanced),
            "f1": f1_score(y_validation, (y_pred_unbalanced > 0.5).astype(int), zero_division=0),
        },
        "with_scale_pos_weight": {
            "roc_auc": roc_auc_score(y_validation, y_pred_balanced),
            "f1": f1_score(y_validation, (y_pred_balanced > 0.5).astype(int), zero_division=0),
        },
    }
    
    logger.info("Comparison results: %s", comparison)
    
    return comparison
