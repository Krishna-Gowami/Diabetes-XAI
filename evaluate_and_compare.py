"""
Standalone model comparison script.

Run AFTER training pipeline to print a clean comparison table of all 3 models.

Usage:
    python evaluate_and_compare.py

Reads: artifacts/evaluation_report.json
Prints: Accuracy | Precision | Recall | F1-Score | ROC-AUC table + best model
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPORT_PATH = Path("artifacts/evaluation_report.json")
METRICS = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]

COLORS = {
    "RESET":  "\033[0m",
    "TEAL":   "\033[96m",
    "GREEN":  "\033[92m",
    "YELLOW": "\033[93m",
    "BOLD":   "\033[1m",
    "DIM":    "\033[2m",
    "RED":    "\033[91m",
}


def c(text: str, *codes: str) -> str:
    return "".join(COLORS.get(k, "") for k in codes) + str(text) + COLORS["RESET"]


def load_report() -> dict:
    if not REPORT_PATH.exists():
        print(c(f"\n  ✗  Report not found at '{REPORT_PATH}'", "RED"))
        print(c("     Run the training pipeline first:\n", "DIM"))
        print(c("     python pipelines/training_pipeline.py\n", "YELLOW"))
        sys.exit(1)
    with open(REPORT_PATH, encoding="utf-8") as f:
        return json.load(f)


def print_table(report: dict) -> None:
    models = report.get("models", {})
    best   = report.get("best_model", "")

    if not models:
        print(c("  No model data found in report.", "RED"))
        return

    # ── Header ────────────────────────────────────────────────────────────────
    print()
    print(c("  ╔══════════════════════════════════════════════════════════════════════╗", "TEAL"))
    print(c("  ║          DIABETES XAI — MODEL EVALUATION COMPARISON TABLE           ║", "TEAL", "BOLD"))
    print(c("  ╚══════════════════════════════════════════════════════════════════════╝", "TEAL"))
    print()

    header = f"  {'MODEL':<28} {'ACCURACY':>10} {'PRECISION':>10} {'RECALL':>10} {'F1-SCORE':>10} {'ROC-AUC':>10}"
    print(c(header, "BOLD"))
    print(c("  " + "─" * 72, "DIM"))

    # ── Rows ──────────────────────────────────────────────────────────────────
    rows: list[tuple[str, dict]] = sorted(
        models.items(),
        key=lambda x: x[1].get("f1_score", 0),
        reverse=True,
    )

    for i, (name, scores) in enumerate(rows):
        is_best = name == best
        display = name.replace("_", " ").title()
        marker  = " ★ BEST" if is_best else ""

        acc = scores.get("accuracy",  0)
        pre = scores.get("precision", 0)
        rec = scores.get("recall",    0)
        f1  = scores.get("f1_score",  0)
        auc = scores.get("roc_auc",   None)
        auc_str = f"{auc:.4f}" if auc is not None else "N/A   "

        row = f"  {display + marker:<28} {acc:>10.4f} {pre:>10.4f} {rec:>10.4f} {f1:>10.4f} {auc_str:>10}"

        if is_best:
            print(c(row, "GREEN", "BOLD"))
        elif i == len(rows) - 1:
            print(c(row, "DIM"))
        else:
            print(row)

    print(c("  " + "─" * 72, "DIM"))

    # ── Best model summary ────────────────────────────────────────────────────
    best_scores = models.get(best, {})
    f1_best = best_scores.get("f1_score", 0)
    threshold = 0.78

    print()
    print(c(f"  ✓  Best model selected by F1-Score: {best.replace('_',' ').title()}", "GREEN", "BOLD"))
    print()

    status_f1 = c("  ✓  PASS", "GREEN") if f1_best >= threshold else c("  ✗  FAIL", "RED")
    print(f"{status_f1}  |  F1-Score = {f1_best:.4f}  (target ≥ {threshold})")

    if f1_best >= threshold:
        print(c(f"\n  System is ready for inference. Run the API:", "GREEN"))
        print(c("  uvicorn api.prediction_api:app --host 0.0.0.0 --port 8000 --reload\n", "YELLOW"))
    else:
        print(c(f"\n  F1 below target. Consider:", "YELLOW"))
        print("    • Increasing CTGAN synthetic_ratio in config/config.yaml")
        print("    • Tuning XGBoost hyperparameters (n_estimators, max_depth)")
        print("    • Running more SMOTE oversampling\n")


if __name__ == "__main__":
    report = load_report()
    print_table(report)
