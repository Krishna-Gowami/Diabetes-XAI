"""
Data loading and schema validation.

FR-01: Load healthcare datasets and validate columns against feature schema.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd
import yaml

from src.utils.logger import get_data_logger

log = get_data_logger()


def load_config(config_path: str | Path = "config/config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_feature_schema(schema_path: str | Path = "config/feature_schema.json") -> dict:
    with open(schema_path, encoding="utf-8") as f:
        return json.load(f)


def load_raw_dataset(
    file_path: Optional[str | Path] = None,
    config_path: str | Path = "config/config.yaml",
) -> pd.DataFrame:
    """
    Load the raw CSV dataset.

    FR-01: Validate columns against schema after loading.
    """
    cfg = load_config(config_path)
    path = Path(file_path or cfg["paths"]["data"]["raw"])

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. "
            "Place your diabetes CSV at data/raw/diabetes.csv."
        )

    log.info("Loading dataset from '%s'", path)
    df = pd.read_csv(path)
    log.info("Loaded dataset shape: %s", df.shape)

    _validate_columns(df, schema_path="config/feature_schema.json")
    _log_basic_stats(df)
    return df


def _validate_columns(df: pd.DataFrame, schema_path: str | Path) -> None:
    """Warn on missing expected features; log extra columns."""
    schema = load_feature_schema(schema_path)
    expected = {f["name"] for f in schema["features"] if not f.get("derived", False)}
    deprecated = set(schema.get("deprecated_features", []))
    actual = set(df.columns)

    missing = (expected - deprecated) - actual
    extra = actual - expected - deprecated - {schema["target"]["name"]}

    if missing:
        log.warning("Columns in schema but MISSING from dataset: %s", missing)
    if extra:
        log.warning("Extra columns in dataset (not in schema): %s", extra)
    if not missing:
        log.info("Schema validation passed — all expected columns present")


def _log_basic_stats(df: pd.DataFrame) -> None:
    # Prefer schema target if present; fall back to last column.
    target_col = "Diabetes_012" if "Diabetes_012" in df.columns else df.columns[-1]
    log.info("Target distribution (%s):\n%s", target_col, df[target_col].value_counts().to_string())
    null_counts = df.isnull().sum()
    nulls = null_counts[null_counts > 0]
    if nulls.empty:
        log.info("No missing values found")
    else:
        log.warning("Missing values:\n%s", nulls.to_string())
