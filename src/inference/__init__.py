"""
Package: src.inference
Description: Inference and explainability components for churn prediction.
"""

from src.inference.explainer import (
    ShapExplainabilityService,
    run_explainability_pipeline,
)

__all__ = ["ShapExplainabilityService", "run_explainability_pipeline"]
