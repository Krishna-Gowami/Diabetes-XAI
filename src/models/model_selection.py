"""
Model selection and cross-validation utilities.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.utils.logger import get_training_logger

log = get_training_logger()


def cross_validate_model(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    model_name: str,
    cv: int = 5,
    random_state: int = 42,
) -> dict:
    """Run stratified K-fold CV and return mean ± std metrics."""
    log.info("Running %d-fold CV for %s...", cv, model_name)
    cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    scoring = ["accuracy", "precision_weighted", "recall_weighted", "f1_weighted", "roc_auc_ovr_weighted"]

    results = cross_validate(model, X, y, cv=cv_splitter, scoring=scoring, n_jobs=-1)

    summary = {}
    for key, vals in results.items():
        if key.startswith("test_"):
            metric = key.replace("test_", "")
            summary[metric] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
            log.info("  %-30s %.4f +/- %.4f", metric, summary[metric]["mean"], summary[metric]["std"])

    return summary
