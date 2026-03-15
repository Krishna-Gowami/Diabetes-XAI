"""
Synthetic data validation — compare statistical properties of
real vs CTGAN-generated data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.utils.logger import get_training_logger

log = get_training_logger()


def validate_synthetic_data(
    real_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
    ks_alpha: float = 0.05,
) -> dict[str, dict]:
    """
    Kolmogorov-Smirnov test for distributional similarity.
    Logs columns that differ significantly from real data.
    """
    results: dict[str, dict] = {}
    numeric_cols = real_df.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        if col not in synthetic_df.columns:
            continue
        ks_stat, p_val = stats.ks_2samp(real_df[col].dropna(), synthetic_df[col].dropna())
        passed = p_val > ks_alpha
        results[col] = {"ks_stat": round(ks_stat, 4), "p_value": round(p_val, 4), "passed": passed}
        level = "INFO" if passed else "WARNING"
        getattr(log, level.lower())(
            "KS Test %-28s  ks=%.4f  p=%.4f  %s",
            col, ks_stat, p_val, "OK" if passed else "DIFFERS"
        )

    n_pass = sum(1 for r in results.values() if r["passed"])
    log.info("Synthetic validation: %d/%d columns passed KS test", n_pass, len(results))
    return results
