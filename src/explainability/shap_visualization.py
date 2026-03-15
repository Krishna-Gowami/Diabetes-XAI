"""
SHAP waterfall / summary visualisation utilities — FR-16.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import shap
from pathlib import Path
from typing import Optional

from src.utils.logger import get_shap_logger

log = get_shap_logger()


def plot_waterfall(
    explainer,
    shap_values,
    X_row: "pd.DataFrame",
    class_idx: int = 0,
    save_path: Optional[str | Path] = None,
    max_display: int = 10,
) -> plt.Figure:
    """Plot SHAP waterfall chart for a single prediction."""
    if isinstance(shap_values, list):
        sv = shap_values[class_idx]
    else:
        sv = shap_values

    if hasattr(explainer, "expected_value"):
        ev = explainer.expected_value
        if isinstance(ev, (list, np.ndarray)):
            ev = ev[class_idx]
    else:
        ev = 0.0

    explanation = shap.Explanation(
        values=sv[0] if sv.ndim > 1 else sv,
        base_values=ev,
        data=X_row.values[0],
        feature_names=X_row.columns.tolist(),
    )

    fig = plt.figure(figsize=(10, 6))
    fig.patch.set_facecolor("#1e293b")
    plt.style.use("dark_background")
    shap.plots.waterfall(explanation, max_display=max_display, show=False)

    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        log.info("Waterfall chart saved -> '%s'", save_path)

    return fig


def plot_summary(
    shap_values,
    X_test: "pd.DataFrame",
    class_idx: int = 0,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot SHAP summary (beeswarm) chart for test set."""
    if isinstance(shap_values, list):
        sv = shap_values[class_idx]
    else:
        sv = shap_values

    fig = plt.figure(figsize=(10, 8))
    fig.patch.set_facecolor("#1e293b")
    plt.style.use("dark_background")
    shap.summary_plot(sv, X_test, show=False)

    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        log.info("Summary chart saved -> '%s'", save_path)

    return fig
