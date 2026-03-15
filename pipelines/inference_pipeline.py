"""
Inference Pipeline — per-patient prediction + explanation.

Usage:
  python pipelines/inference_pipeline.py --patient '{"GlucoseLevel": 180, ...}'
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.load_artifacts import load_all_inference_artifacts
from src.inference.preprocess_input import validate_and_preprocess_input
from src.inference.predict import predict
from src.inference.generate_explanation import generate_full_explanation
from src.utils.logger import get_inference_logger

log = get_inference_logger()

# Module-level artifact cache (loaded once, reused per request)
_ARTIFACTS: dict | None = None


def get_artifacts(artifacts_dir: str = "artifacts") -> dict:
    global _ARTIFACTS
    if _ARTIFACTS is None:
        log.info("Loading inference artifacts (first call)…")
        _ARTIFACTS = load_all_inference_artifacts(artifacts_dir)
    return _ARTIFACTS


def run_inference(
    patient_data: dict,
    artifacts_dir: str = "artifacts",
    schema_path: str = "config/feature_schema.json",
    top_n_features: int = 3,
) -> dict:
    """
    Full per-patient inference pipeline.

    FR-13: Loads artifacts from disk (no retraining).
    FR-14: Preprocesses and predicts.
    FR-15/16: SHAP explanation.
    FR-17: Natural language report.
    """
    t0 = time.perf_counter()
    artifacts = get_artifacts(artifacts_dir)

    X = validate_and_preprocess_input(
        patient_data,
        artifacts["feature_columns"],
        artifacts["scaler"],
        schema_path=schema_path,
    )

    prediction = predict(artifacts["model"], X)

    result = prediction.copy()
    if "shap_explainer" in artifacts:
        result = generate_full_explanation(
            artifacts["shap_explainer"],
            X,
            artifacts["feature_columns"],
            prediction,
            top_n=top_n_features,
        )
    else:
        log.warning("No shap_explainer artifact found — explanation skipped")

    elapsed_ms = (time.perf_counter() - t0) * 1000
    result["total_inference_ms"] = round(elapsed_ms, 2)
    log.info("Full inference completed in %.1f ms", elapsed_ms)
    return result


if __name__ == "__main__":
    sample = {
        "GlucoseLevel": 180, "HbA1c": 7.2, "FastingGlucose": 126,
        "LipidLevel": 210, "BMI": 32.1, "Age": 55,
        "DiabetesPedigreeFunction": 0.627, "FamilyHistoryDiabetes": 1,
        "Hypertension": 1, "HighCholesterol": 1, "HeartDiseaseHistory": 0,
        "SmokingStatus": "former", "FruitsVeggies": 0, "GenHealth": 3,
        "DiffWalk": 0, "Income": 4,
    }
    if len(sys.argv) > 1:
        sample = json.loads(sys.argv[1])

    result = run_inference(sample)
    print(json.dumps(result, indent=2))
