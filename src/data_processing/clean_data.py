"""
FR-02: Missing value imputation (median/mode).
FR-03: Remove deprecated features (SkinThickness).
FR-04: IQR outlier detection and capping.
FR-05: StandardScaler normalisation.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.utils.logger import get_data_logger

log = get_data_logger()
warnings.filterwarnings("ignore")


# ── Helper ──────────────────────────────────────────────────────────────────


def _load_schema(schema_path: str | Path) -> dict:
    with open(schema_path, encoding="utf-8") as f:
        return json.load(f)


# ── Step 1 — Drop deprecated features ────────────────────────────────────────


def drop_deprecated_features(
    df: pd.DataFrame,
    schema_path: str | Path = "config/feature_schema.json",
) -> pd.DataFrame:
    """FR-03: Remove skin thickness and any other deprecated low-signal features."""
    schema = _load_schema(schema_path)
    deprecated = schema.get("deprecated_features", [])
    present = [c for c in deprecated if c in df.columns]
    if present:
        df = df.drop(columns=present)
        log.info("Dropped deprecated features: %s", present)
    return df


# ── Step 2 — Impute missing values ───────────────────────────────────────────


def impute_missing_values(
    df: pd.DataFrame,
    schema_path: str | Path = "config/feature_schema.json",
) -> pd.DataFrame:
    """FR-02: Median for continuous, mode for categorical / binary."""
    schema = _load_schema(schema_path)
    feature_types: dict[str, str] = {f["name"]: f["type"] for f in schema["features"]}

    imputed_cols: list[str] = []
    for col in df.columns:
        if df[col].isnull().sum() == 0:
            continue
        ftype = feature_types.get(col, "continuous")
        if ftype in ("continuous", "ordinal"):
            val = df[col].median()
        else:                           # binary, categorical
            val = df[col].mode()[0]
        df[col] = df[col].fillna(val)
        imputed_cols.append(col)
        log.debug("Imputed '%s' with %s (type=%s)", col, val, ftype)

    if imputed_cols:
        log.info("Imputed missing values in: %s", imputed_cols)
    else:
        log.info("No missing values to impute")
    return df


# ── Step 3 — Outlier capping ─────────────────────────────────────────────────


def cap_outliers_iqr(
    df: pd.DataFrame,
    schema_path: str | Path = "config/feature_schema.json",
    multiplier: float = 1.5,
) -> pd.DataFrame:
    """FR-04: Cap (not remove) outliers in continuous features using IQR."""
    schema = _load_schema(schema_path)
    continuous_cols = [
        f["name"] for f in schema["features"]
        if f["type"] == "continuous" and f["name"] in df.columns
    ]
    capped_summary: list[str] = []
    for col in continuous_cols:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        low, high = q1 - multiplier * iqr, q3 + multiplier * iqr
        n_low = (df[col] < low).sum()
        n_high = (df[col] > high).sum()
        if n_low + n_high > 0:
            df[col] = df[col].clip(lower=low, upper=high)
            capped_summary.append(f"{col}(low={n_low},high={n_high})")

    if capped_summary:
        log.info("Outliers capped: %s", ", ".join(capped_summary))
    else:
        log.info("No outliers detected via IQR")
    return df


# ── Step 4 — Encode categoricals ─────────────────────────────────────────────


def encode_categoricals(
    df: pd.DataFrame,
    schema_path: str | Path = "config/feature_schema.json",
) -> tuple[pd.DataFrame, dict[str, LabelEncoder]]:
    """Encode nominal categorical columns with LabelEncoder."""
    schema = _load_schema(schema_path)
    cat_cols = [
        f["name"] for f in schema["features"]
        if f["type"] == "categorical" and f["name"] in df.columns
    ]
    encoders: dict[str, LabelEncoder] = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
        log.debug("Encoded '%s' -> %s", col, list(le.classes_))

    if cat_cols:
        log.info("Encoded categorical columns: %s", cat_cols)
    return df, encoders


# ── Step 5 — Scale continuous features ───────────────────────────────────────


def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    schema_path: str | Path = "config/feature_schema.json",
) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """FR-05: Fit StandardScaler on train only; transform both splits."""
    schema = _load_schema(schema_path)
    scale_cols = [
        f["name"] for f in schema["features"]
        if f["type"] in ("continuous", "ordinal") and f["name"] in X_train.columns
    ]
    scaler = StandardScaler()
    X_train[scale_cols] = scaler.fit_transform(X_train[scale_cols])
    X_test[scale_cols]  = scaler.transform(X_test[scale_cols])
    log.info("StandardScaler fitted on %d continuous features", len(scale_cols))
    return X_train, X_test, scaler


# ── Master cleaning pipeline ─────────────────────────────────────────────────


def clean_data(
    df: pd.DataFrame,
    schema_path: str | Path = "config/feature_schema.json",
) -> pd.DataFrame:
    """Run all pre-split cleaning steps in sequence."""
    log.info("=== Starting data cleaning pipeline ===")
    df = drop_deprecated_features(df, schema_path)
    df = impute_missing_values(df, schema_path)
    df = cap_outliers_iqr(df, schema_path)
    df, _ = encode_categoricals(df, schema_path)
    log.info("=== Data cleaning complete. Shape: %s ===", df.shape)
    return df
