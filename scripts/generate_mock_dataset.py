"""
Generate a mock BRFSS-style diabetes dataset for development and testing.

Uses the feature_schema.json to ensure generated columns match the
pipeline's expected schema exactly.

Usage:
    python scripts/generate_mock_dataset.py
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


def generate_mock_data(num_samples: int = 10_000, seed: int = 42) -> None:
    np.random.seed(seed)

    with open("config/feature_schema.json", "r", encoding="utf-8") as f:
        schema = json.load(f)

    data: dict = {}

    for feature in schema["features"]:
        name = feature["name"]
        ftype = feature["type"]

        # Skip derived features — they are computed by feature engineering
        if feature.get("derived", False):
            continue

        if ftype == "continuous":
            low, high = feature["min"], feature["max"]
            data[name] = np.random.uniform(low, high, num_samples)
        elif ftype == "binary":
            data[name] = np.random.choice([0, 1], num_samples)
        elif ftype in ("categorical", "ordinal") and "values" in feature:
            data[name] = np.random.choice(feature["values"], num_samples)

    # Add deprecated feature to test removal in the cleaning pipeline
    data["SkinThickness"] = np.random.uniform(0, 99, num_samples)

    # ── Generate target (Diabetes_012) with realistic correlations ──────
    # Use GenHlth (1–5, higher = worse) and BMI to drive class probabilities.
    gen_hlth = data["GenHlth"]
    bmi = data["BMI"]
    target_probs = np.zeros((num_samples, 3))

    for i in range(num_samples):
        # Higher GenHlth + higher BMI → higher diabetes risk
        risk_score = (gen_hlth[i] / 5.0) * 0.5 + (min(bmi[i], 50) / 50.0) * 0.5
        if risk_score < 0.35:
            probs = [0.80, 0.15, 0.05]
        elif risk_score < 0.60:
            probs = [0.25, 0.55, 0.20]
        else:
            probs = [0.05, 0.20, 0.75]
        target_probs[i] = probs

    targets = [np.random.choice([0, 1, 2], p=target_probs[i]) for i in range(num_samples)]
    data["Diabetes_012"] = targets

    df = pd.DataFrame(data)

    out_dir = Path("data/raw")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "diabetes.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated mock dataset with {num_samples} samples at {out_path}")
    print(f"Columns: {list(df.columns)}")
    print(f"Target distribution:\n{df['Diabetes_012'].value_counts().sort_index().to_string()}")


if __name__ == "__main__":
    generate_mock_data()
