"""
Tests for synthetic data generation utilities.
"""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import MagicMock


class TestSyntheticData:
    def test_combine_real_and_synthetic(self):
        from src.synthetic_data.generate_synthetic import combine_real_and_synthetic

        cols = ["GlucoseLevel", "BMI", "Age"]
        X_real = pd.DataFrame(np.random.randn(50, 3), columns=cols)
        y_real = pd.Series(np.random.choice([0, 1, 2], 50), name="Diabetes_012")

        syn_df = pd.DataFrame(np.random.randn(20, 3), columns=cols)
        syn_df["Diabetes_012"] = np.random.choice([0, 1, 2], 20)

        X_aug, y_aug = combine_real_and_synthetic(X_real, y_real, syn_df)

        assert len(X_aug) == 70
        assert len(y_aug) == 70
        assert set(X_aug.columns) == set(cols)
