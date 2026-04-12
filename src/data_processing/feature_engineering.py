"""
Feature engineering utilities.
"""

from __future__ import annotations
import pandas as pd
import numpy as np
from src.utils.logger import get_data_logger

log = get_data_logger()


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived features computed strictly from existing columns.

    Notes
    -----
    - Designed for the BRFSS-style dataset columns found in `data/raw/diabetes.csv`.
    - Safe to call in both training and inference: if a required base column is missing,
      that engineered feature is simply not added.
    """
    added: list[str] = []

    # Derived count of major cardiovascular risk/comorbidity flags.
    cardio_cols = ["HighBP", "HighChol", "Stroke", "HeartDiseaseorAttack"]
    if all(c in df.columns for c in cardio_cols):
        df["CardioRiskCount"] = df[cardio_cols].sum(axis=1).astype(float)
        added.append("CardioRiskCount")

    # Total "unhealthy days" in last 30 days (0–60).
    if "MentHlth" in df.columns and "PhysHlth" in df.columns:
        df["UnhealthyDaysTotal"] = (df["MentHlth"] + df["PhysHlth"]).clip(lower=0, upper=60).astype(float)
        added.append("UnhealthyDaysTotal")

    # Simple lifestyle risk count (0–4).
    # - Smoker, heavy alcohol = direct risks
    # - No physical activity = risk
    # - Not eating both fruits and veggies daily = risk
    needed = {"Smoker", "HvyAlcoholConsump", "PhysActivity", "Fruits", "Veggies"}
    if needed.issubset(df.columns):
        not_active = (1 - df["PhysActivity"]).clip(lower=0, upper=1)
        not_fv_daily = (1 - (df["Fruits"] * df["Veggies"])).clip(lower=0, upper=1)
        df["LifestyleRiskCount"] = (
            df["Smoker"] + df["HvyAlcoholConsump"] + not_active + not_fv_daily
        ).astype(float)
        added.append("LifestyleRiskCount")

    # Interaction: BMI * age-category (helps trees split on combined risk).
    if "BMI" in df.columns and "Age" in df.columns:
        df["BMI_Age"] = (df["BMI"].astype(float) * df["Age"].astype(float))
        added.append("BMI_Age")

    # Care access barrier count (0–2).
    if "AnyHealthcare" in df.columns and "NoDocbcCost" in df.columns:
        no_coverage = (1 - df["AnyHealthcare"]).clip(lower=0, upper=1)
        df["CareAccessBarrier"] = (no_coverage + df["NoDocbcCost"]).astype(float)
        added.append("CareAccessBarrier")

    if added:
        log.info("Added engineered features: %s", added)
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
