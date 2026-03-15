"""
Artifact loading utilities — validate presence before loading.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

from src.utils.logger import get_logger

log = get_logger("artifact_loader")

REQUIRED_ARTIFACTS = [
    "diabetes_model.pkl",
    "scaler.pkl",
    "feature_columns.json",
]

OPTIONAL_ARTIFACTS = [
    "ctgan_model.pkl",
    "shap_explainer.pkl",
    "evaluation_report.json",
]


class ArtifactMissingError(FileNotFoundError):
    """Raised when a required artifact file is not found on disk."""


def validate_artifacts(artifacts_dir: str | Path = "artifacts") -> None:
    """Raise ArtifactMissingError if any REQUIRED artifact is absent."""
    ad = Path(artifacts_dir)
    missing = [a for a in REQUIRED_ARTIFACTS if not (ad / a).exists()]
    if missing:
        raise ArtifactMissingError(
            f"Missing required artifacts in '{ad}': {missing}. "
            "Run the training pipeline first."
        )
    log.info("All required artifacts present in '%s'", ad)


def load_pickle(path: str | Path, label: str = "object") -> Any:
    path = Path(path)
    if not path.exists():
        raise ArtifactMissingError(f"Artifact not found: {path}")
    with open(path, "rb") as f:
        obj = pickle.load(f)
    log.info("Loaded %s <- %s", label, path)
    return obj


def load_json(path: str | Path, label: str = "json") -> Any:
    path = Path(path)
    if not path.exists():
        raise ArtifactMissingError(f"Artifact not found: {path}")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    log.info("Loaded %s <- %s", label, path)
    return data


def load_all_inference_artifacts(
    artifacts_dir: str | Path = "artifacts",
) -> dict[str, Any]:
    """Load all inference artifacts; raise on any missing required file."""
    validate_artifacts(artifacts_dir)
    ad = Path(artifacts_dir)

    bundle: dict[str, Any] = {
        "model":           load_pickle(ad / "diabetes_model.pkl", "best_model"),
        "scaler":          load_pickle(ad / "scaler.pkl",          "scaler"),
        "feature_columns": load_json(ad   / "feature_columns.json","feature_columns"),
    }

    # Optional — don't fail if absent
    shap_path = ad / "shap_explainer.pkl"
    if shap_path.exists():
        bundle["shap_explainer"] = load_pickle(shap_path, "shap_explainer")

    eval_path = ad / "evaluation_report.json"
    if eval_path.exists():
        bundle["evaluation_report"] = load_json(eval_path, "eval_report")

    return bundle
