"""
Module: src.inference.explainer
Description: Production-grade SHAP explainability pipeline for churn prediction.
Author: Mangesh Jadhav
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib
from scipy import sparse
try:
    import shap
except ModuleNotFoundError:  # pragma: no cover - runtime environment dependent
    shap = None

from src.utils.data_io import load_data, load_pickle
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ExplainabilityArtifacts:
    """Container for explainability outputs and key paths."""

    output_dir: Path
    summary_plot_path: Path
    bar_summary_plot_path: Path
    drivers_csv_path: Path
    customer_contributions_csv_path: Path
    customer_segments_csv_path: Path
    high_value_at_risk_csv_path: Path
    dependence_plot_paths: List[Path]


class ShapExplainabilityService:
    """
    SHAP explainability service compatible with offline batch jobs and future FastAPI inference.

    Notes:
    - SHAP values for tree models are additive and locally accurate, which makes them suitable
      for debugging individual churn decisions and explaining global churn patterns.
    - This service expects the same raw feature schema used at training time and applies the
      persisted preprocessor before scoring/explaining.
    """

    def __init__(
        self,
        model_path: Path = Path("models/rf_churn_pipeline_v1.joblib"),
        preprocessor_path: Optional[Path] = None,
        output_dir: Path = Path("artifacts/shap"),
    ) -> None:
        """Load model artifacts and initialize SHAP TreeExplainer."""
        if shap is None:
            raise ModuleNotFoundError(
                "SHAP is not installed. Install it with 'pip install shap' or add it to your environment."
            )

        self.model_path = Path(model_path)
        self.preprocessor_path = Path(preprocessor_path) if preprocessor_path is not None else None
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if preprocessor_path is None:
            pipeline = joblib.load(self.model_path)
            try:
                self.model = pipeline.named_steps["classifier"]
                self.preprocessor = pipeline.named_steps["preprocessor"]
            except (AttributeError, KeyError) as exc:
                raise ValueError(
                    "Production model artifact must contain 'preprocessor' and 'classifier' pipeline steps."
                ) from exc
        else:
            self.model = load_pickle(self.model_path)
            self.preprocessor = load_pickle(Path(preprocessor_path))

        # TreeExplainer supports the production Random Forest estimator.
        self.explainer = shap.TreeExplainer(self.model)

        if not hasattr(self.preprocessor, "feature_names_in_"):
            raise ValueError("Preprocessor does not expose feature_names_in_.")

        if not hasattr(self.preprocessor, "get_feature_names_out"):
            raise ValueError("Preprocessor does not expose get_feature_names_out().")

        self.raw_feature_names = list(self.preprocessor.feature_names_in_)
        self.transformed_feature_names = list(self.preprocessor.get_feature_names_out())
        logger.info("Loaded explainability service with %d transformed features", len(self.transformed_feature_names))

    def _prepare_input_frame(
        self,
        raw_df: pd.DataFrame,
        target_column: str = "Churn",
    ) -> pd.DataFrame:
        """
        Align incoming data to training feature schema for consistent preprocessing.

        Args:
            raw_df: Raw input dataframe
            target_column: Target column to drop if present

        Returns:
            Feature dataframe aligned to training schema
        """
        df = raw_df.copy()
        if target_column in df.columns:
            df = df.drop(columns=[target_column])

        missing_cols = [c for c in self.raw_feature_names if c not in df.columns]
        for col in missing_cols:
            df[col] = np.nan

        aligned_df = df[self.raw_feature_names]
        return aligned_df

    @staticmethod
    def _extract_customer_id(raw_df: pd.DataFrame) -> pd.Series:
        """Extract a customer id column or synthesize one if not available."""
        candidate_cols = ["customer_id", "customerID", "CustomerID", "id", "ID"]
        for col in candidate_cols:
            if col in raw_df.columns:
                return raw_df[col].astype(str)
        return pd.Series([f"customer_{idx}" for idx in range(len(raw_df))], name="customer_id")

    @staticmethod
    def _compute_customer_value_score(raw_df: pd.DataFrame) -> pd.Series:
        """
        Compute a business value proxy for segmentation.

        Preference order:
        1) TotalCharges
        2) MonthlyCharges * tenure
        3) MonthlyCharges
        4) tenure
        """
        df = raw_df.copy()

        if "TotalCharges" in df.columns:
            value = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
            return value

        if "MonthlyCharges" in df.columns and "tenure" in df.columns:
            monthly = pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(0.0)
            tenure = pd.to_numeric(df["tenure"], errors="coerce").fillna(0.0)
            return monthly * tenure

        if "MonthlyCharges" in df.columns:
            return pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(0.0)

        if "tenure" in df.columns:
            return pd.to_numeric(df["tenure"], errors="coerce").fillna(0.0)

        return pd.Series(np.zeros(len(df)), index=df.index)

    def predict_churn_probability(
        self,
        raw_df: pd.DataFrame,
    ) -> np.ndarray:
        """Predict churn probability on raw features using persisted preprocessor."""
        X = self._prepare_input_frame(raw_df)
        X_transformed = self.preprocessor.transform(X)
        proba = self.model.predict_proba(X_transformed)[:, 1]
        return proba

    def compute_shap_values(
        self,
        raw_df: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """
        Compute transformed features, SHAP values, and churn probabilities.

        Returns:
            transformed_df: DataFrame with transformed feature names
            shap_values: SHAP values matrix aligned with transformed_df
            churn_probability: Predicted probability for positive class
        """
        X_raw = self._prepare_input_frame(raw_df)
        X_transformed = self.preprocessor.transform(X_raw)
        explainer_input = (
            X_transformed.toarray() if sparse.issparse(X_transformed) else np.asarray(X_transformed)
        )
        transformed_df = pd.DataFrame(
            explainer_input,
            columns=self.transformed_feature_names,
            index=raw_df.index,
        )

        # check_additivity=False reduces compute time for large batches while preserving ranking utility.
        shap_values = self.explainer.shap_values(explainer_input, check_additivity=False)
        if isinstance(shap_values, list):
            shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
        elif np.asarray(shap_values).ndim == 3:
            shap_values = np.asarray(shap_values)[:, :, 1]

        churn_probability = self.model.predict_proba(X_transformed)[:, 1]
        return transformed_df, np.asarray(shap_values), churn_probability

    @staticmethod
    def identify_driver_features(
        shap_values: np.ndarray,
        feature_names: List[str],
        top_n: int = 10,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Identify top positive churn drivers and top retention drivers.

        Interpretation:
        - Positive mean SHAP: increases churn risk
        - Negative mean SHAP: decreases churn risk (retention-supporting)
        """
        mean_abs = np.mean(np.abs(shap_values), axis=0)
        mean_signed = np.mean(shap_values, axis=0)

        drivers_df = pd.DataFrame(
            {
                "feature": feature_names,
                "mean_abs_shap": mean_abs,
                "mean_signed_shap": mean_signed,
            }
        ).sort_values("mean_abs_shap", ascending=False)

        positive = drivers_df[drivers_df["mean_signed_shap"] > 0].head(top_n).reset_index(drop=True)
        retention = drivers_df[drivers_df["mean_signed_shap"] < 0].copy()
        retention = retention.sort_values("mean_signed_shap", ascending=True).head(top_n).reset_index(drop=True)

        return drivers_df.reset_index(drop=True), positive, retention

    def generate_shap_plots(
        self,
        transformed_df: pd.DataFrame,
        shap_values: np.ndarray,
        top_features: List[str],
    ) -> Tuple[Path, Path, List[Path]]:
        """Generate styled SHAP summary, bar summary, and dependence plots as PNG files."""
        plt.style.use("seaborn-v0_8-whitegrid")

        summary_path = self.output_dir / "summary_plot.png"
        bar_summary_path = self.output_dir / "summary_bar_plot.png"

        plt.figure(figsize=(14, 8), dpi=160)
        shap.summary_plot(
            shap_values,
            transformed_df,
            feature_names=transformed_df.columns.tolist(),
            max_display=20,
            show=False,
        )
        plt.title("SHAP Summary Plot: Global Churn Drivers", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(summary_path, dpi=220, bbox_inches="tight")
        plt.close()

        plt.figure(figsize=(14, 8), dpi=160)
        shap.summary_plot(
            shap_values,
            transformed_df,
            feature_names=transformed_df.columns.tolist(),
            max_display=20,
            plot_type="bar",
            show=False,
        )
        plt.title("SHAP Bar Summary: Mean Absolute Impact on Churn", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(bar_summary_path, dpi=220, bbox_inches="tight")
        plt.close()

        dependence_paths: List[Path] = []
        for rank, feature_name in enumerate(top_features[:3], start=1):
            dep_path = self.output_dir / f"dependence_{rank}_{feature_name.replace('/', '_')}.png"
            plt.figure(figsize=(11, 7), dpi=160)
            shap.dependence_plot(
                feature_name,
                shap_values,
                transformed_df,
                interaction_index=None,
                show=False,
            )
            plt.title(
                f"SHAP Dependence Plot: {feature_name}",
                fontsize=13,
                fontweight="bold",
            )
            plt.tight_layout()
            plt.savefig(dep_path, dpi=220, bbox_inches="tight")
            plt.close()
            dependence_paths.append(dep_path)

        return summary_path, bar_summary_path, dependence_paths

    @staticmethod
    def build_customer_contributions(
        customer_ids: pd.Series,
        churn_probability: np.ndarray,
        shap_values: np.ndarray,
        feature_names: List[str],
        top_k: int = 3,
    ) -> pd.DataFrame:
        """
        Build per-customer explainability table with top contributing features and SHAP scores.

        Output columns include:
        - customer_id
        - churn_probability
        - top_feature_i
        - top_feature_i_shap
        """
        data: Dict[str, List[Any]] = {
            "customer_id": customer_ids.astype(str).tolist(),
            "churn_probability": churn_probability.tolist(),
        }

        for i in range(1, top_k + 1):
            data[f"top_feature_{i}"] = []
            data[f"top_feature_{i}_shap"] = []

        for row_idx in range(shap_values.shape[0]):
            row = shap_values[row_idx]
            top_idx = np.argsort(np.abs(row))[::-1][:top_k]
            for pos, feat_idx in enumerate(top_idx, start=1):
                data[f"top_feature_{pos}"].append(feature_names[int(feat_idx)])
                data[f"top_feature_{pos}_shap"].append(float(row[int(feat_idx)]))

        return pd.DataFrame(data)

    @staticmethod
    def apply_business_segmentation(
        raw_df: pd.DataFrame,
        customer_contrib_df: pd.DataFrame,
        high_risk_threshold: float = 0.60,
        moderate_risk_threshold: float = 0.35,
        high_value_quantile: float = 0.70,
    ) -> pd.DataFrame:
        """
        Segment customers into business actions:
        - High-Value At-Risk
        - Moderate Risk
        - Safe Customers
        """
        value_score = ShapExplainabilityService._compute_customer_value_score(raw_df)
        value_cutoff = float(value_score.quantile(high_value_quantile)) if len(value_score) else 0.0

        segments = []
        for prob, val in zip(customer_contrib_df["churn_probability"], value_score):
            if prob >= high_risk_threshold and val >= value_cutoff:
                segments.append("High-Value At-Risk")
            elif prob >= moderate_risk_threshold:
                segments.append("Moderate Risk")
            else:
                segments.append("Safe Customers")

        seg_df = customer_contrib_df.copy()
        seg_df["value_score"] = value_score.values
        seg_df["segment"] = segments
        return seg_df

    def explain_dataframe(
        self,
        raw_df: pd.DataFrame,
    ) -> ExplainabilityArtifacts:
        """Run full explainability pipeline and export all requested artifacts."""
        customer_ids = self._extract_customer_id(raw_df)
        transformed_df, shap_values, churn_probability = self.compute_shap_values(raw_df)

        drivers_df, positive_df, retention_df = self.identify_driver_features(
            shap_values=shap_values,
            feature_names=transformed_df.columns.tolist(),
            top_n=10,
        )

        # Use strongest positive churn drivers for dependence plots.
        top_features_for_dependence = positive_df["feature"].head(3).tolist()

        summary_path, bar_summary_path, dependence_paths = self.generate_shap_plots(
            transformed_df=transformed_df,
            shap_values=shap_values,
            top_features=top_features_for_dependence,
        )

        customer_contrib_df = self.build_customer_contributions(
            customer_ids=customer_ids,
            churn_probability=churn_probability,
            shap_values=shap_values,
            feature_names=transformed_df.columns.tolist(),
            top_k=3,
        )

        segmented_df = self.apply_business_segmentation(raw_df, customer_contrib_df)
        high_value_at_risk_df = segmented_df[segmented_df["segment"] == "High-Value At-Risk"].copy()

        drivers_export_df = pd.DataFrame(
            {
                "feature": drivers_df["feature"],
                "mean_abs_shap": drivers_df["mean_abs_shap"],
                "mean_signed_shap": drivers_df["mean_signed_shap"],
            }
        )

        if not positive_df.empty:
            drivers_export_df["top_positive_churn_drivers"] = ""
            drivers_export_df.loc[: len(positive_df) - 1, "top_positive_churn_drivers"] = positive_df["feature"].values

        if not retention_df.empty:
            drivers_export_df["top_retention_drivers"] = ""
            drivers_export_df.loc[: len(retention_df) - 1, "top_retention_drivers"] = retention_df["feature"].values

        drivers_csv_path = self.output_dir / "driver_analysis.csv"
        customer_contributions_csv_path = self.output_dir / "customer_shap_contributions.csv"
        customer_segments_csv_path = self.output_dir / "customer_segments.csv"
        high_value_at_risk_csv_path = self.output_dir / "high_value_at_risk_customers.csv"

        drivers_export_df.to_csv(drivers_csv_path, index=False)
        customer_contrib_df.to_csv(customer_contributions_csv_path, index=False)
        segmented_df.to_csv(customer_segments_csv_path, index=False)
        high_value_at_risk_df.to_csv(high_value_at_risk_csv_path, index=False)

        logger.info("SHAP explainability artifacts exported to: %s", self.output_dir)
        logger.info("Top positive churn drivers: %s", positive_df["feature"].head(5).tolist())
        logger.info("Top retention drivers: %s", retention_df["feature"].head(5).tolist())
        logger.info("High-Value At-Risk customers: %d", len(high_value_at_risk_df))

        return ExplainabilityArtifacts(
            output_dir=self.output_dir,
            summary_plot_path=summary_path,
            bar_summary_plot_path=bar_summary_path,
            drivers_csv_path=drivers_csv_path,
            customer_contributions_csv_path=customer_contributions_csv_path,
            customer_segments_csv_path=customer_segments_csv_path,
            high_value_at_risk_csv_path=high_value_at_risk_csv_path,
            dependence_plot_paths=dependence_paths,
        )

    def explain_records(
        self,
        records: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        FastAPI-ready method for JSON input/output explainability.

        Returns a list of dicts with churn probability and top SHAP contributors per record.
        """
        raw_df = pd.DataFrame(records)
        customer_ids = self._extract_customer_id(raw_df)
        transformed_df, shap_values, churn_probability = self.compute_shap_values(raw_df)
        contrib_df = self.build_customer_contributions(
            customer_ids=customer_ids,
            churn_probability=churn_probability,
            shap_values=shap_values,
            feature_names=transformed_df.columns.tolist(),
            top_k=3,
        )

        output: List[Dict[str, Any]] = []
        for _, row in contrib_df.iterrows():
            output.append(
                {
                    "customer_id": str(row["customer_id"]),
                    "churn_probability": float(row["churn_probability"]),
                    "top_feature_1": str(row["top_feature_1"]),
                    "top_feature_1_shap": float(row["top_feature_1_shap"]),
                    "top_feature_2": str(row["top_feature_2"]),
                    "top_feature_2_shap": float(row["top_feature_2_shap"]),
                    "top_feature_3": str(row["top_feature_3"]),
                    "top_feature_3_shap": float(row["top_feature_3_shap"]),
                }
            )
        return output


def run_explainability_pipeline(
    data_path: Path,
    model_path: Path = Path("models/rf_churn_pipeline_v1.joblib"),
    preprocessor_path: Optional[Path] = None,
    output_dir: Path = Path("artifacts/shap"),
) -> ExplainabilityArtifacts:
    """Load dataset and execute end-to-end SHAP explainability workflow."""
    logger.info("Running explainability pipeline")
    logger.info("Data path: %s", data_path)

    raw_df = load_data(data_path)
    service = ShapExplainabilityService(
        model_path=model_path,
        preprocessor_path=preprocessor_path,
        output_dir=output_dir,
    )
    artifacts = service.explain_dataframe(raw_df)
    return artifacts
