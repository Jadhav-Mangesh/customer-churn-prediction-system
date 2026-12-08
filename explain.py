"""
Script: explain.py
Description: Run SHAP explainability pipeline for trained churn model.
Author: Mangesh Jadhav

Usage:
    python explain.py
    python explain.py --data-path data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
"""

import argparse
from pathlib import Path

from src.inference.explainer import run_explainability_pipeline
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main() -> None:
    """Execute explainability pipeline and export SHAP artifacts."""
    parser = argparse.ArgumentParser(description="Generate SHAP explainability artifacts")
    parser.add_argument(
        "--data-path",
        type=str,
        default="data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv",
        help="Path to raw data used for explainability",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="models/rf_churn_pipeline_v1.joblib",
        help="Path to trained model artifact",
    )
    parser.add_argument(
        "--preprocessor-path",
        type=str,
        default=None,
        help="Optional preprocessing artifact for a legacy standalone model",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts/shap",
        help="Directory for SHAP exports",
    )

    args = parser.parse_args()

    artifacts = run_explainability_pipeline(
        data_path=Path(args.data_path),
        model_path=Path(args.model_path),
        preprocessor_path=Path(args.preprocessor_path) if args.preprocessor_path else None,
        output_dir=Path(args.output_dir),
    )

    logger.info("Explainability run complete")
    logger.info("Summary plot: %s", artifacts.summary_plot_path)
    logger.info("Bar summary plot: %s", artifacts.bar_summary_plot_path)
    logger.info("Customer contributions CSV: %s", artifacts.customer_contributions_csv_path)
    logger.info("Segments CSV: %s", artifacts.customer_segments_csv_path)
    logger.info("High-Value At-Risk CSV: %s", artifacts.high_value_at_risk_csv_path)


if __name__ == "__main__":
    main()
