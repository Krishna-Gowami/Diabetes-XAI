"""
Feature engineering utilities.
"""

from __future__ import annotations
import pandas as pd
import numpy as np
from src.utils.logger import get_data_logger

log = get_data_logger()


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features that may improve model signal."""
    if "GlucoseLevel" in df.columns and "BMI" in df.columns:
        df["Glucose_BMI"] = df["GlucoseLevel"] * df["BMI"]
        log.info("Added interaction feature: Glucose_BMI")
    if "Age" in df.columns and "BMI" in df.columns:
        df["Age_BMI"] = df["Age"] * df["BMI"]
        log.info("Added interaction feature: Age_BMI")
    return df


def compute_risk_score(row: dict) -> float:
    """
    Simple heuristic risk score (0–100) for triage.
    Not used in model inference — purely for display.
    """
    score = 0.0
    score += min(row.get("GlucoseLevel", 90) / 300, 1) * 30
    score += min(row.get("HbA1c", 5) / 10, 1) * 25
    score += min(row.get("BMI", 22) / 50, 1) * 20
    score += row.get("FamilyHistoryDiabetes", 0) * 10
    score += row.get("Hypertension", 0) * 8
    score += row.get("HighCholesterol", 0) * 7
    return round(min(score, 100), 1)
