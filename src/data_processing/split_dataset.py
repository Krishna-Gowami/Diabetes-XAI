"""
Train/test splitting with SMOTE oversampling on training set only.

FR-06: Apply SMOTE only on the training set to handle class imbalance
       without data leakage.
"""

from __future__ import annotations

import yaml
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.logger import get_data_logger

log = get_data_logger()


def split_dataset(
    df: pd.DataFrame,
    target_col: str = "Diabetes_012",
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified 80/20 train-test split."""
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    log.info(
        "Split -> Train: %d rows | Test: %d rows",
        len(X_train), len(X_test),
    )
    log.info("Train class dist:\n%s", y_train.value_counts().to_string())
    log.info("Test  class dist:\n%s", y_test.value_counts().to_string())
    return X_train, X_test, y_train, y_test


def apply_smote(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
    k_neighbors: int = 5,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    FR-06: SMOTE applied only to the training set.
    Logs class distribution before and after.
    """
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError:
        raise ImportError(
            "imbalanced-learn is required for SMOTE. "
            "Run: pip install imbalanced-learn"
        )

    log.info("Class distribution BEFORE SMOTE:\n%s", y_train.value_counts().to_string())

    smote = SMOTE(random_state=random_state, k_neighbors=k_neighbors)
    cols = X_train.columns.tolist()
    X_res, y_res = smote.fit_resample(X_train, y_train)

    X_res = pd.DataFrame(X_res, columns=cols)
    y_res = pd.Series(y_res, name=y_train.name)

    log.info("Class distribution AFTER SMOTE:\n%s", y_res.value_counts().to_string())
    log.info(
        "SMOTE expanded training set: %d -> %d rows",
        len(X_train), len(X_res),
    )
    return X_res, y_res
