"""
SHAP explainability — FR-15, FR-16.

Generates SHAP values and initialises the appropriate explainer
(TreeExplainer for XGBoost/RF, LinearExplainer for LR).
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import shap

from src.utils.logger import get_shap_logger
from src.utils.save_artifacts import save_pickle

log = get_shap_logger()


def _infer_explainer_type(model) -> str:
    model_class = type(model).__name__.lower()
    if any(x in model_class for x in ("xgb", "forest", "tree", "boost", "gradient")):
        return "tree"
    if "logistic" in model_class or "linear" in model_class:
        return "linear"
    return "kernel"


def build_shap_explainer(
    model,
    X_background: pd.DataFrame,
    explainer_type: str = "auto",
    save_path: str | Path = "artifacts/shap_explainer.pkl",
) -> shap.Explainer:
    """
    FR-15: Build and save the appropriate SHAP explainer.
    Returns the fitted explainer.
    """
    if explainer_type == "auto":
        explainer_type = _infer_explainer_type(model)

    log.info("Building SHAP %s explainer…", explainer_type)

    if explainer_type == "tree":
        explainer = shap.TreeExplainer(model)
    elif explainer_type == "linear":
        explainer = shap.LinearExplainer(model, X_background)
    else:
        # Fall back to KernelExplainer (slow but universal)
        predict_fn = lambda x: model.predict_proba(x)
        background = shap.sample(X_background, 100)
        explainer = shap.KernelExplainer(predict_fn, background)

    save_pickle(explainer, save_path, "shap_explainer")
    log.info("SHAP explainer saved → '%s'", save_path)
    return explainer


def compute_shap_values(
    explainer,
    X_input: pd.DataFrame,
) -> np.ndarray:
    """Compute SHAP values for given input rows."""
    log.info("Computing SHAP values for %d row(s)...", len(X_input))
    shap_values = explainer.shap_values(X_input)
    return shap_values


def get_top_features(
    shap_values: np.ndarray,
    feature_names: list[str],
    prediction_class: int,
    top_n: int = 3,
) -> list[dict]:
    """
    FR-16: Return top-N contributing features with SHAP values.
    Returns list of {feature, shap_value, direction}.
    """
    # For multiclass, shap_values shape = (n_classes, n_samples, n_features)
    if isinstance(shap_values, list):
        sv = np.array(shap_values[prediction_class])[0, :]
    elif len(shap_values.shape) == 3:
        sv = shap_values[0, :, prediction_class]
    else:
        sv = shap_values[0, :]

    df = pd.DataFrame({
        "feature":    feature_names,
        "shap_value": sv,
    })
    df["abs"] = df["shap_value"].abs()
    df = df.sort_values("abs", ascending=False).head(top_n)
    df["direction"] = df["shap_value"].apply(lambda v: "increases" if v > 0 else "decreases")

    result = df[["feature", "shap_value", "direction"]].to_dict(orient="records")
    log.info("Top %d SHAP features: %s", top_n, [(r["feature"], round(r["shap_value"], 4)) for r in result])
    return result
