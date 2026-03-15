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

log = get_inference_logger()

CATEGORICAL_MAPS = {
    "SmokingStatus": {"never": 0, "former": 1, "current": 2}
}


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

    expected = {f["name"] for f in schema["features"]}
    missing  = expected - set(patient_data.keys())
    if missing:
        log.warning("Missing patient fields (will default 0): %s", missing)

    # Build ordered row
    row = {}
    for feat in feature_columns:
        val = patient_data.get(feat, 0)

        # Encode categoricals
        if feat in CATEGORICAL_MAPS:
            if isinstance(val, str):
                val = CATEGORICAL_MAPS[feat].get(val.lower(), 0)

        row[feat] = val

    df = pd.DataFrame([row], columns=feature_columns)

    # Identify continuous columns
    continuous = [
        f["name"] for f in schema["features"]
        if f["type"] in ("continuous", "ordinal") and f["name"] in feature_columns
    ]

    df[continuous] = scaler.transform(df[continuous])
    log.info("Patient input preprocessed successfully")
    return df
