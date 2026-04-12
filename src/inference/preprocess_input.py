"""
Inference input preprocessing — FR-14.
Validates and transforms a patient input dict using saved scaler.
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional

from src.utils.logger import get_inference_logger
from src.data_processing.feature_engineering import add_engineered_features

log = get_inference_logger()

def validate_and_preprocess_input(
    patient_data: dict,
    feature_columns: list[str],
    scaler,
    schema_path: str | Path = "config/feature_schema.json",
) -> pd.DataFrame:
    """
    FR-14: Accept raw patient dict, validate against schema, apply scaler.

    Parameters
    ----------
    patient_data    : dict of {feature_name: value}
    feature_columns : ordered list of column names from training
    scaler          : fitted StandardScaler artifact

    Returns
    -------
    pd.DataFrame of shape (1, n_features), scaled
    """
    with open(schema_path, encoding="utf-8") as f:
        schema = json.load(f)

    expected = {f["name"] for f in schema["features"] if not f.get("derived", False)}
    missing = expected - set(patient_data.keys())
    if missing:
        log.warning("Missing patient fields (will default 0): %s", missing)

    # Build base (non-derived) row first.
    base_row = {feat: patient_data.get(feat, 0) for feat in expected}
    df = pd.DataFrame([base_row])
    df = add_engineered_features(df)

    # Ensure final column order exactly matches training.
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0
    df = df[feature_columns]

    # Identify continuous columns
    continuous = [
        f["name"] for f in schema["features"]
        if f["type"] in ("continuous", "ordinal") and f["name"] in feature_columns
    ]

    df[continuous] = scaler.transform(df[continuous])
    log.info("Patient input preprocessed successfully")
    return df
