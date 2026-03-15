"""
Prediction module — FR-13, FR-14.
Runs inference using loaded model artifact.
"""

from __future__ import annotations

import time
import numpy as np
import pandas as pd

from src.utils.logger import get_inference_logger

log = get_inference_logger()

LABEL_MAP = {0: "No Diabetes", 1: "Pre-Diabetes", 2: "Diabetes"}


def predict(
    model,
    X: pd.DataFrame,
) -> dict:
    """
    FR-14: Run inference on preprocessed input.

    Returns dict with:
      - predicted_class : int (0/1/2)
      - diagnosis       : human-readable string
      - probabilities   : dict of {class_label: probability}
      - confidence      : float (max probability)
    """
    t_start = time.perf_counter()
    pred_class = int(model.predict(X)[0])

    proba: dict[str, float] = {}
    if hasattr(model, "predict_proba"):
        proba_arr = model.predict_proba(X)[0]
        proba = {LABEL_MAP[i]: round(float(p), 4) for i, p in enumerate(proba_arr)}
        confidence = float(max(proba_arr))
    else:
        confidence = 1.0
        proba = {LABEL_MAP[pred_class]: 1.0}

    elapsed = time.perf_counter() - t_start

    result = {
        "predicted_class": pred_class,
        "diagnosis":       LABEL_MAP[pred_class],
        "probabilities":   proba,
        "confidence":      confidence,
        "inference_time_ms": round(elapsed * 1000, 2),
    }
    log.info(
        "Prediction: %s (conf=%.2f%%) in %.1f ms",
        result["diagnosis"], confidence * 100, elapsed * 1000,
    )
    return result
