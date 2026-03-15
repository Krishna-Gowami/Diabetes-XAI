"""
Train all three classifiers on augmented data — FR-09.

Models: Logistic Regression, Random Forest, XGBoost
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.utils.logger import get_training_logger

log = get_training_logger()


def get_models(config_path: str = "config/config.yaml") -> dict:
    """Return dict of unfitted model instances from config."""
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    mc = cfg["models"]
    return {
        "logistic_regression": LogisticRegression(
            **mc["logistic_regression"]
        ),
        "random_forest": RandomForestClassifier(
            **mc["random_forest"]
        ),
        "xgboost": XGBClassifier(
            **mc["xgboost"]
        ),
    }


def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config_path: str = "config/config.yaml",
) -> dict:
    """
    FR-09: Train LR, RF, XGBoost on augmented training set.
    Returns dict of {model_name: fitted_model}.
    """
    models = get_models(config_path)
    fitted: dict = {}

    for name, model in models.items():
        log.info("Training model: %s ...", name)
        model.fit(X_train, y_train)
        fitted[name] = model
        log.info("Finished training: %s", name)

    return fitted
