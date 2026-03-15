"""
Generate full SHAP explanation for a single patient — FR-15, FR-16, FR-17.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.explainability.shap_explainer import compute_shap_values, get_top_features
from src.explainability.explanation_to_text import generate_risk_explanation
from src.utils.logger import get_inference_logger

log = get_inference_logger()


def generate_full_explanation(
    explainer,
    X_processed: pd.DataFrame,
    feature_columns: list[str],
    prediction_result: dict,
    top_n: int = 3,
) -> dict:
    """
    Full explanation pipeline:
    1. Compute SHAP values
    2. Extract top-N features
    3. Generate natural-language report

    Returns merged dict of prediction + explanation.
    """
    pred_class = prediction_result["predicted_class"]
    confidence = prediction_result["confidence"]

    shap_values  = compute_shap_values(explainer, X_processed)
    top_features = get_top_features(shap_values, feature_columns, pred_class, top_n=top_n)
    explanation  = generate_risk_explanation(pred_class, confidence, top_features)

    return {
        **prediction_result,
        "shap_top_features": top_features,
        "explanation":       explanation,
    }
