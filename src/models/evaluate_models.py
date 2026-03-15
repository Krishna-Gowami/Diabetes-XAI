"""
Model evaluation and auto-selection — FR-10, FR-11.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
)

from src.utils.logger import get_training_logger

log = get_training_logger()


def evaluate_model(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
) -> dict[str, float]:
    """FR-10: Compute Accuracy, Precision, Recall, F1, ROC-AUC."""
    y_pred = model.predict(X_test)
    y_prob = None
    try:
        y_prob = model.predict_proba(X_test)
    except AttributeError:
        pass

    metrics: dict[str, float] = {
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall":    recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1_score":  f1_score(y_test, y_pred, average="weighted", zero_division=0),
    }
    if y_prob is not None:
        try:
            metrics["roc_auc"] = roc_auc_score(
                y_test, y_prob, multi_class="ovr", average="weighted"
            )
        except Exception as exc:
            log.warning("ROC-AUC computation failed for %s: %s", model_name, exc)

    log.info(
        "%s  ->  Acc=%.4f | P=%.4f | R=%.4f | F1=%.4f | AUC=%s",
        model_name,
        metrics["accuracy"], metrics["precision"],
        metrics["recall"],   metrics["f1_score"],
        f"{metrics.get('roc_auc', float('nan')):.4f}",
    )
    log.debug("Classification report:\n%s", classification_report(y_test, y_pred))
    return metrics


def evaluate_all_models(
    fitted_models: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, dict[str, float]]:
    """FR-10: Evaluate every fitted model."""
    report: dict[str, dict[str, float]] = {}
    for name, model in fitted_models.items():
        report[name] = evaluate_model(model, X_test, y_test, name)
    return report


def select_best_model(
    fitted_models: dict,
    evaluation_report: dict[str, dict[str, float]],
    metric: str = "f1_score",
    min_threshold: float = 0.78,
) -> tuple[str, object]:
    """
    FR-11: Auto-select best model by F1-Score.
    Logs a warning if best F1 < min_threshold.
    """
    scores = {name: report[metric] for name, report in evaluation_report.items()}
    best_name = max(scores, key=scores.get)
    best_score = scores[best_name]

    log.info("=== Model Comparison by %s ===", metric.upper())
    for name, score in sorted(scores.items(), key=lambda x: -x[1]):
        marker = " < BEST" if name == best_name else ""
        log.info("  %-25s %.4f%s", name, score, marker)

    if best_score < min_threshold:
        log.warning(
            "Best %s = %.4f is BELOW the minimum threshold %.2f. "
            "Consider more CTGAN augmentation or hyperparameter tuning.",
            metric, best_score, min_threshold,
        )

    return best_name, fitted_models[best_name]


def save_evaluation_report(
    evaluation_report: dict,
    best_model_name: str,
    save_path: str | Path = "artifacts/evaluation_report.json",
) -> None:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    report_with_meta = {
        "best_model": best_model_name,
        "models": evaluation_report,
    }
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(report_with_meta, f, indent=2)
    log.info("Evaluation report saved -> '%s'", save_path)
