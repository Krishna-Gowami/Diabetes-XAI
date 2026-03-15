"""
Convert SHAP values to natural-language risk explanation — FR-17.

Human-readable output: risk score, top contributing factors,
and personalised recommendations.
"""

from __future__ import annotations

import yaml
from pathlib import Path


_LABEL_MAP = {0: "No Diabetes", 1: "Pre-Diabetes", 2: "Diabetes"}
_RISK_LABELS = {0: "Low", 1: "Moderate (Pre-Diabetic)", 2: "High (Diabetic)"}

_RECOMMENDATIONS: dict[str, str] = {
    "GlucoseLevel":              "Monitor blood glucose levels closely; aim for fasting glucose below 100 mg/dL.",
    "HbA1c":                    "Target HbA1c below 5.7% (normal) through diet control and regular check-ups.",
    "FastingGlucose":            "Maintain fasting glucose under 100 mg/dL. Avoid high-glycemic-index foods.",
    "BMI":                       "Aim for BMI 18.5–24.9 through a calorie-controlled diet and regular aerobic exercise.",
    "Age":                       "As age is a non-modifiable risk, focus on modifiable factors like diet, BMI, and activity.",
    "DiabetesPedigreeFunction":  "With a family history risk factor, adopt preventive lifestyle measures proactively.",
    "FamilyHistoryDiabetes":     "Genetic risk identified. Annual screening for glucose and HbA1c is recommended.",
    "Hypertension":              "Manage blood pressure through low-sodium diet, exercise, and prescribed medication.",
    "HighCholesterol":           "Follow a low-fat diet; consult a physician regarding lipid-lowering therapy.",
    "HeartDiseaseHistory":       "Cardiovascular conditions elevate risk. Cardiology follow-up is advised.",
    "SmokingStatus":             "Smoking is a modifiable risk factor. Consider a cessation programme.",
    "LipidLevel":                "Elevated lipids detected. Dietary changes and regular lipid panel tests recommended.",
    "FruitsVeggies":             "Increase daily intake of fruits and vegetables to improve metabolic health.",
    "GenHealth":                 "Overall health score suggests lifestyle improvement. Regular exercise is advised.",
    "DiffWalk":                  "Limited mobility may reduce physical activity. Consider supervised physiotherapy.",
    "Income":                    "Lower income may limit healthcare access. Seek community health programmes.",
}


def generate_risk_explanation(
    prediction_class: int,
    probability: float,
    top_features: list[dict],
    config_path: str | Path = "config/config.yaml",
) -> dict:
    """
    FR-17: Generate human-readable risk report.

    Returns dict with keys:
      - risk_label     : "Low" / "Moderate (Pre-Diabetic)" / "High (Diabetic)"
      - risk_score_pct : 0–100 risk percentage
      - diagnosis      : plain-English diagnosis string
      - top_factors    : list of natural-language factor strings
      - recommendations: personalised recommendations list
      - summary        : one-sentence summary
    """
    risk_label    = _RISK_LABELS.get(prediction_class, "Unknown")
    diagnosis     = _LABEL_MAP.get(prediction_class, "Unknown")
    risk_pct      = round(probability * 100, 1)

    # Build factor descriptions
    factor_lines: list[str] = []
    rec_lines:    list[str] = []

    for f in top_features:
        name  = f["feature"]
        val   = f["shap_value"]
        dirn  = f["direction"]
        human = name.replace("_", " ")
        factor_lines.append(
            f"{human} (SHAP {val:+.3f}) - this factor {dirn} your risk score."
        )
        rec = _RECOMMENDATIONS.get(name)
        if rec:
            rec_lines.append(rec)

    summary = (
        f"Based on your clinical inputs, your predicted diabetes status is "
        f"'{diagnosis}' with a {risk_pct}% model confidence score. "
        f"Risk level: {risk_label}."
    )

    return {
        "risk_label":      risk_label,
        "risk_score_pct":  risk_pct,
        "diagnosis":       diagnosis,
        "prediction_class": prediction_class,
        "top_factors":     factor_lines,
        "recommendations": rec_lines,
        "summary":         summary,
    }
