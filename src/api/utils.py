"""
Module: src.api.utils
Description: Cached inference utilities for the churn prediction FastAPI service.
Author: Mangesh Jadhav
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import joblib

from src.config.settings import Settings
from src.inference.explainer import ShapExplainabilityService
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass(slots=True)
class InferenceArtifacts:
    """Container for loaded inference artifacts."""

    model: Any
    preprocessor: Any
    explainer_service: Optional[ShapExplainabilityService]
    feature_names: List[str]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load application settings once per process."""
    return Settings()


@lru_cache(maxsize=1)
def load_inference_artifacts() -> InferenceArtifacts:
    """Load model artifacts lazily and keep them cached for low-latency inference."""
    settings = get_settings()
    model_path = settings.model_dir / "rf_churn_pipeline_v1.joblib"

    pipeline = joblib.load(model_path)
    model = pipeline.named_steps["classifier"]
    preprocessor = pipeline.named_steps["preprocessor"]

    feature_names = list(getattr(pipeline, "feature_names_in_", []))
    if not feature_names:
        feature_names = list(getattr(preprocessor, "feature_names_in_", []))
    if not feature_names:
        logger.warning("Production pipeline is missing feature_names_in_; API will rely on schema alignment only")

    explainer_service: Optional[ShapExplainabilityService] = None
    try:
        explainer_service = ShapExplainabilityService(
            model_path=model_path,
            output_dir=settings.results_dir / "api_explanations",
        )
    except Exception as exc:  # pragma: no cover - optional path
        logger.warning("Explainability service unavailable: %s", str(exc))

    logger.info("Inference artifacts loaded successfully")
    return InferenceArtifacts(
        model=model,
        preprocessor=preprocessor,
        explainer_service=explainer_service,
        feature_names=feature_names,
    )


def _ensure_feature_frame(record: Dict[str, Any], feature_names: List[str]) -> pd.DataFrame:
    """Normalize a single request record to a dataframe that matches training columns."""
    df = pd.DataFrame([record])
    if "Churn" in df.columns:
        df = df.drop(columns=["Churn"])

    for column in feature_names:
        if column not in df.columns:
            df[column] = np.nan

    if feature_names:
        df = df[feature_names]
    return df


def _extract_customer_id(record: Dict[str, Any], fallback_index: int) -> str:
    """Extract customer identifier from a request record."""
    for key in ("customerID", "customer_id", "CustomerID", "id", "ID"):
        value = record.get(key)
        if value not in (None, ""):
            return str(value)
    return f"customer_{fallback_index}"


def _segment_customer(probability: float) -> str:
    """Map churn probability to a business segment."""
    if probability >= 0.60:
        return "High-Value At-Risk"
    if probability >= 0.35:
        return "Moderate Risk"
    return "Safe Customers"


async def score_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Run model inference and optional explainability in a worker thread."""
    artifacts = load_inference_artifacts()

    def _score() -> List[Dict[str, Any]]:
        predictions: List[Dict[str, Any]] = []
        for idx, record in enumerate(records):
            frame = _ensure_feature_frame(record, artifacts.feature_names)
            transformed = artifacts.preprocessor.transform(frame)
            probability = float(artifacts.model.predict_proba(transformed)[:, 1][0])
            predicted_class = int(probability >= 0.5)
            customer_id = _extract_customer_id(record, idx)
            top_risk_drivers: List[Dict[str, float]] = []

            if artifacts.explainer_service is not None:
                try:
                    explanation = artifacts.explainer_service.explain_records([record])[0]
                    top_risk_drivers = [
                        {"feature": explanation["top_feature_1"], "shap_value": explanation["top_feature_1_shap"]},
                        {"feature": explanation["top_feature_2"], "shap_value": explanation["top_feature_2_shap"]},
                        {"feature": explanation["top_feature_3"], "shap_value": explanation["top_feature_3_shap"]},
                    ]
                except Exception as exc:  # pragma: no cover - optional explainability path
                    logger.warning("Explainability fallback for customer %s: %s", customer_id, str(exc))

            predictions.append(
                {
                    "customer_id": customer_id,
                    "churn_probability": probability,
                    "predicted_class": predicted_class,
                    "customer_segment": _segment_customer(probability),
                    "top_risk_drivers": top_risk_drivers,
                }
            )
        return predictions

    return await asyncio.to_thread(_score)
