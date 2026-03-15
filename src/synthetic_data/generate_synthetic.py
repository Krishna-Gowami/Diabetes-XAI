"""
Synthetic data generation from trained CTGAN — FR-08.
"""

from __future__ import annotations

import pandas as pd
from pathlib import Path

from src.utils.logger import get_training_logger

log = get_training_logger()


def generate_synthetic_data(
    synthesizer,
    n_samples: int,
    target_col: str = "Diabetes_012",
    save_path: str | Path = "data/synthetic/ctgan_generated.csv",
) -> pd.DataFrame:
    """
    FR-08: Generate *n_samples* synthetic rows using fitted CTGAN.
    Saves CSV to disk and returns DataFrame.
    """
    log.info("Generating %d synthetic rows...", n_samples)
    synthetic_df = synthesizer.sample(num_rows=n_samples)
    log.info("Synthetic data class distribution:\n%s",
             synthetic_df[target_col].value_counts().to_string())

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    synthetic_df.to_csv(save_path, index=False)
    log.info("Synthetic data saved -> '%s'", save_path)
    return synthetic_df


def combine_real_and_synthetic(
    X_real: pd.DataFrame,
    y_real: pd.Series,
    synthetic_df: pd.DataFrame,
    target_col: str = "Diabetes_012",
) -> tuple[pd.DataFrame, pd.Series]:
    """
    FR-08: Concatenate real SMOTE-augmented training data with
    CTGAN synthetic rows into the augmented training dataset.
    """
    X_syn = synthetic_df.drop(columns=[target_col], errors="ignore")
    y_syn = synthetic_df[target_col]

    # Align columns
    X_syn = X_syn.reindex(columns=X_real.columns, fill_value=0)

    X_aug = pd.concat([X_real, X_syn], ignore_index=True)
    y_aug = pd.concat([y_real, y_syn], ignore_index=True)

    log.info(
        "Augmented training set: %d real + %d synthetic = %d total rows",
        len(X_real), len(X_syn), len(X_aug),
    )
    log.info("Augmented class dist:\n%s", y_aug.value_counts().to_string())
    return X_aug, y_aug
