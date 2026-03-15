"""
CTGAN training — FR-07.

Trains a Conditional Tabular GAN on real training data
and saves the generator to disk.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd
import yaml

from src.utils.logger import get_training_logger
from src.utils.save_artifacts import save_pickle

log = get_training_logger()


def train_ctgan(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    epochs: int = 300,
    batch_size: int = 500,
    random_state: int = 42,
    verbose: bool = True,
    save_path: str | Path = "artifacts/ctgan_model.pkl",
) -> object:
    """
    FR-07: Train CTGAN on real training data.

    Returns the fitted CTGANSynthesizer instance.
    """
    try:
        from sdv.single_table import CTGANSynthesizer
        from sdv.metadata import SingleTableMetadata
    except ImportError:
        raise ImportError(
            "SDV is required for CTGAN. Run: pip install sdv"
        )

    log.info("=== CTGAN Training Started ===")
    log.info("Training rows: %d | Epochs: %d | Batch: %d", len(X_train), epochs, batch_size)

    # Combine features + target for GAN training
    train_df = X_train.copy()
    train_df["Diabetes_012"] = y_train.values

    # Auto-detect metadata
    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(train_df)

    synthesizer = CTGANSynthesizer(
        metadata,
        epochs=epochs,
        batch_size=batch_size,
        verbose=verbose,
    )
    synthesizer.fit(train_df)
    log.info("CTGAN training complete")

    save_pickle(synthesizer, save_path, label="ctgan_model")
    return synthesizer


def load_ctgan_model(path: str | Path = "artifacts/ctgan_model.pkl") -> object:
    import pickle
    with open(path, "rb") as f:
        model = pickle.load(f)
    log.info("CTGAN model loaded from '%s'", path)
    return model
