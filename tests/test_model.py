"""
Tests for the model training and evaluation modules.
"""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import MagicMock, patch


# ── Fixtures ────────────────────────────────────────────────────────────────


@pytest.fixture
def sample_X():
    np.random.seed(42)
    return pd.DataFrame(
        np.random.randn(200, 8),
        columns=[
            "GlucoseLevel", "HbA1c", "FastingGlucose", "LipidLevel",
            "BMI", "Age", "DiabetesPedigreeFunction", "Hypertension",
        ],
    )


@pytest.fixture
def sample_y():
    np.random.seed(42)
    return pd.Series(np.random.choice([0, 1, 2], size=200, p=[0.5, 0.3, 0.2]))


# ── Model training tests ────────────────────────────────────────────────────


class TestModelTraining:
    def test_models_fit_without_error(self, sample_X, sample_y):
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier

        models = {
            "lr": LogisticRegression(max_iter=500, random_state=42),
            "rf": RandomForestClassifier(n_estimators=10, random_state=42),
        }
        for name, model in models.items():
            model.fit(sample_X, sample_y)
            preds = model.predict(sample_X)
            assert len(preds) == len(sample_y), f"{name} prediction length mismatch"

    def test_model_predict_classes(self, sample_X, sample_y):
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=5, random_state=42)
        model.fit(sample_X, sample_y)
        preds = model.predict(sample_X)
        assert set(preds).issubset({0, 1, 2}), "Unexpected prediction classes"


# ── Evaluation tests ────────────────────────────────────────────────────────


class TestEvaluation:
    def test_metrics_in_range(self, sample_X, sample_y):
        from sklearn.ensemble import RandomForestClassifier
        from src.models.evaluate_models import evaluate_model

        model = RandomForestClassifier(n_estimators=5, random_state=42)
        model.fit(sample_X, sample_y)
        metrics = evaluate_model(model, sample_X, sample_y, "rf_test")

        for key in ["accuracy", "precision", "recall", "f1_score"]:
            assert 0.0 <= metrics[key] <= 1.0, f"{key} out of range"

    def test_best_model_selection(self, sample_X, sample_y):
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier
        from src.models.evaluate_models import evaluate_all_models, select_best_model

        models = {
            "lr": LogisticRegression(max_iter=300, random_state=42),
            "rf": RandomForestClassifier(n_estimators=5, random_state=42),
        }
        for m in models.values():
            m.fit(sample_X, sample_y)

        report = evaluate_all_models(models, sample_X, sample_y)
        best_name, best_model = select_best_model(models, report)

        assert best_name in models
        assert best_model is not None
