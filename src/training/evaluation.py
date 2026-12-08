"""
Module: src.training.evaluation
Description: Model evaluation with comprehensive metrics and visualizations.
Author: Mangesh Jadhav
"""

from typing import Dict, Tuple, Optional, Any
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    classification_report,
)

from src.utils.logger import get_logger

logger = get_logger(__name__)


def evaluate_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_pred_proba: np.ndarray,
    dataset_name: str = "Test",
) -> Dict[str, float]:
    """
    Compute comprehensive evaluation metrics.
    
    Metrics:
    - Accuracy: Overall correctness
    - Precision: Of predicted positives, how many are correct
    - Recall: Of actual positives, how many were found
    - F1-score: Harmonic mean of precision and recall
    - ROC-AUC: Area under ROC curve (threshold-independent)
    - PR-AUC: Area under precision-recall curve
    
    Args:
        y_true: True labels
        y_pred: Predicted labels (binary)
        y_pred_proba: Predicted probabilities for positive class
        dataset_name: Name of dataset for logging (e.g., "Test", "Validation")
        
    Returns:
        Dictionary of metrics
    """
    logger.info("Evaluating model on %s set (size: %d)", dataset_name, len(y_true))
    
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_pred_proba),
        "pr_auc": average_precision_score(y_true, y_pred_proba),
    }
    
    logger.info("%s Set Metrics:", dataset_name)
    for metric_name, metric_value in metrics.items():
        logger.info("  %s: %.4f", metric_name, metric_value)
    
    # Classification report
    logger.info("\n%s Classification Report:", dataset_name)
    report = classification_report(y_true, y_pred, zero_division=0)
    logger.info(report)
    
    return metrics


def generate_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Optional[Path] = None,
) -> np.ndarray:
    """
    Generate and optionally save confusion matrix visualization.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        output_path: Path to save figure (optional)
        
    Returns:
        Confusion matrix array
    """
    logger.info("Generating confusion matrix")
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Churn (0)", "Churn (1)"],
        yticklabels=["No Churn (0)", "Churn (1)"],
    )
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info("Confusion matrix saved to: %s", output_path)
    
    plt.close()
    return cm


def generate_roc_curve(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    output_path: Optional[Path] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Generate and optionally save ROC curve.
    
    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities for positive class
        output_path: Path to save figure (optional)
        
    Returns:
        Tuple of (fpr, tpr, roc_auc)
    """
    logger.info("Generating ROC curve")
    
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    roc_auc = roc_auc_score(y_true, y_pred_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(
        fpr,
        tpr,
        color="darkorange",
        lw=2,
        label=f"ROC curve (AUC = {roc_auc:.4f})"
    )
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random Classifier")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info("ROC curve saved to: %s", output_path)
    
    plt.close()
    return fpr, tpr, roc_auc


def generate_precision_recall_curve(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    output_path: Optional[Path] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Generate and optionally save Precision-Recall curve.
    
    Useful for imbalanced datasets where ROC curve can be misleading.
    
    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities for positive class
        output_path: Path to save figure (optional)
        
    Returns:
        Tuple of (precision, recall, pr_auc)
    """
    logger.info("Generating Precision-Recall curve")
    
    precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
    pr_auc = average_precision_score(y_true, y_pred_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(
        recall,
        precision,
        color="green",
        lw=2,
        label=f"PR curve (AUC = {pr_auc:.4f})"
    )
    
    # Baseline: percentage of positive class
    baseline = (y_true == 1).sum() / len(y_true)
    plt.axhline(y=baseline, color="red", linestyle="--", lw=2, label=f"Baseline ({baseline:.4f})")
    
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend(loc="best")
    plt.grid(alpha=0.3)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.tight_layout()
    
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info("PR curve saved to: %s", output_path)
    
    plt.close()
    return precision, recall, pr_auc


def generate_visualizations(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    y_pred_proba: np.ndarray,
    output_dir: Path = Path("results"),
) -> None:
    """
    Generate all evaluation visualizations.
    
    Creates:
    - confusion_matrix.png
    - roc_curve.png
    - precision_recall_curve.png
    
    Args:
        y_test: True test labels
        y_pred: Predicted test labels
        y_pred_proba: Predicted test probabilities
        output_dir: Directory to save visualizations
    """
    logger.info("Generating all evaluation visualizations")
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    generate_confusion_matrix(
        y_test,
        y_pred,
        output_path=output_dir / "confusion_matrix.png"
    )
    
    generate_roc_curve(
        y_test,
        y_pred_proba,
        output_path=output_dir / "roc_curve.png"
    )
    
    generate_precision_recall_curve(
        y_test,
        y_pred_proba,
        output_path=output_dir / "precision_recall_curve.png"
    )
    
    logger.info("All visualizations saved to: %s", output_dir)


def save_metrics_report(
    metrics: Dict[str, Dict[str, float]],
    output_path: Path = Path("results/model_metrics.csv"),
) -> None:
    """
    Save metrics report to CSV.
    
    Args:
        metrics: Dictionary of metrics by dataset (e.g., {"train": {...}, "test": {...}})
        output_path: Path to save CSV
    """
    logger.info("Saving metrics report to: %s", output_path)
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    df = pd.DataFrame(metrics).T
    df.to_csv(output_path)
    logger.info("Metrics report saved successfully")


def find_optimal_threshold(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    metric: str = "f1",
) -> Tuple[float, float]:
    """
    Find optimal classification threshold based on specified metric.
    
    Default decision boundary is 0.5, but optimal may differ based on business needs.
    
    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities
        metric: Metric to optimize ('f1', 'precision', 'recall', 'roc_auc')
        
    Returns:
        Tuple of (optimal_threshold, optimal_metric_value)
    """
    logger.info("Finding optimal classification threshold (metric: %s)", metric)
    
    thresholds = np.arange(0.0, 1.01, 0.01)
    
    if metric == "f1":
        scores = [
            f1_score(y_true, (y_pred_proba > t).astype(int), zero_division=0)
            for t in thresholds
        ]
    elif metric == "precision":
        scores = [
            precision_score(y_true, (y_pred_proba > t).astype(int), zero_division=0)
            for t in thresholds
        ]
    elif metric == "recall":
        scores = [
            recall_score(y_true, (y_pred_proba > t).astype(int), zero_division=0)
            for t in thresholds
        ]
    else:
        logger.warning("Unknown metric '%s', using F1", metric)
        scores = [
            f1_score(y_true, (y_pred_proba > t).astype(int), zero_division=0)
            for t in thresholds
        ]
    
    optimal_idx = np.argmax(scores)
    optimal_threshold = thresholds[optimal_idx]
    optimal_score = scores[optimal_idx]
    
    logger.info("Optimal threshold: %.2f, %s: %.4f", optimal_threshold, metric, optimal_score)
    
    return optimal_threshold, optimal_score
