"""
Tests for the inference pipeline.
"""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import MagicMock, patch


@pytest.fixture
def mock_artifacts():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler

    X = pd.DataFrame(np.random.randn(100, 8), columns=[
        "GlucoseLevel", "HbA1c", "FastingGlucose", "LipidLevel",
        "BMI", "Age", "DiabetesPedigreeFunction", "Hypertension",
    ])
    y = np.random.choice([0, 1, 2], 100)
    scaler = StandardScaler().fit(X)
    model = RandomForestClassifier(n_estimators=5, random_state=42).fit(X, y)

    return {
        "model":           model,
        "scaler":          scaler,
        "feature_columns": X.columns.tolist(),
    }


class TestInference:
    def test_predict_returns_valid_class(self, mock_artifacts):
        from src.inference.predict import predict

        X = pd.DataFrame(
            np.random.randn(1, 8),
            columns=mock_artifacts["feature_columns"],
        )
        result = predict(mock_artifacts["model"], X)
        assert result["predicted_class"] in {0, 1, 2}
        assert 0.0 <= result["confidence"] <= 1.0
        assert result["inference_time_ms"] >= 0

    def test_predict_diagnosis_label(self, mock_artifacts):
        from src.inference.predict import predict, LABEL_MAP

        X = pd.DataFrame(
            np.random.randn(1, 8),
            columns=mock_artifacts["feature_columns"],
        )
        result = predict(mock_artifacts["model"], X)
        assert result["diagnosis"] in LABEL_MAP.values()
