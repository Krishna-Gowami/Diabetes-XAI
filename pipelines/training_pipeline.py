"""
Training Pipeline — orchestrates all training steps end-to-end.

Run with: python pipelines/training_pipeline.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_processing.load_data import load_raw_dataset, load_config
from src.data_processing.clean_data import clean_data, scale_features
from src.data_processing.feature_engineering import add_engineered_features
from src.data_processing.split_dataset import split_dataset, apply_smote
from src.synthetic_data.train_ctgan import train_ctgan
from src.synthetic_data.generate_synthetic import generate_synthetic_data, combine_real_and_synthetic
from src.models.train_models import train_all_models
from src.models.evaluate_models import evaluate_all_models, select_best_model, save_evaluation_report
from src.explainability.shap_explainer import build_shap_explainer
from src.utils.save_artifacts import save_all_training_artifacts
from src.utils.logger import get_training_logger

log = get_training_logger()


def run_training_pipeline(config_path: str = "config/config.yaml") -> None:
    t0 = time.time()
    # Avoid Unicode box-drawing characters for Windows console compatibility.
    log.info("============================================")
    log.info(" DIABETES XAI  -  TRAINING PIPELINE  v2.0 ")
    log.info("============================================")

    cfg = load_config(config_path)
    seed = cfg["project"]["seed"]

    # ── Step 1: Load data ──────────────────────────────────────────────────
    log.info("[1/8] Loading raw dataset…")
    df = load_raw_dataset(config_path=config_path)

    # ── Step 2: Clean data (pre-split) ────────────────────────────────────
    log.info("[2/8] Cleaning data…")
    df_clean = clean_data(df)
    df_clean = add_engineered_features(df_clean)
    df_clean.to_csv(cfg["paths"]["data"]["processed"], index=False)

    # ── Step 3: Split 80/20 ────────────────────────────────────────────────
    log.info("[3/8] Splitting dataset…")
    X_train, X_test, y_train, y_test = split_dataset(
        df_clean,
        target_col=cfg["paths"].get("target_col", "Diabetes_012"),
        test_size=cfg["preprocessing"]["test_size"],
        random_state=seed,
    )

    # ── Step 4: Scale features ─────────────────────────────────────────────
    log.info("[4/8] Scaling features…")
    X_train, X_test, scaler = scale_features(X_train, X_test)
    feature_columns = X_train.columns.tolist()

    # ── Step 5: SMOTE ─────────────────────────────────────────────────────
    log.info("[5/8] Applying SMOTE…")
    X_smote, y_smote = apply_smote(X_train, y_train, random_state=seed)

    # ── Step 6: CTGAN Augmentation ─────────────────────────────────────────
    ctgan_cfg = cfg.get("ctgan", {})
    if ctgan_cfg.get("enabled", True):
        log.info("[6/8] Training CTGAN and generating synthetic data…")
        ctgan_model = train_ctgan(
            X_smote, y_smote,
            epochs=ctgan_cfg["epochs"],
            batch_size=ctgan_cfg["batch_size"],
            random_state=seed,
            verbose=ctgan_cfg.get("verbose", False),
            save_path=cfg["paths"]["artifacts"]["ctgan_model"],
        )

        n_synthetic = int(len(X_smote) * ctgan_cfg["synthetic_ratio"])
        synthetic_df = generate_synthetic_data(ctgan_model, n_synthetic)
        X_aug, y_aug = combine_real_and_synthetic(X_smote, y_smote, synthetic_df)
    else:
        log.info("[6/8] CTGAN disabled by config; using SMOTE-balanced training data only")
        ctgan_model = None
        X_aug, y_aug = X_smote, y_smote

    # ── Step 7: Train models ──────────────────────────────────────────────
    log.info("[7/8] Training all models…")
    fitted_models     = train_all_models(X_aug, y_aug, config_path)
    evaluation_report = evaluate_all_models(fitted_models, X_test, y_test)
    best_name, best_model = select_best_model(
        fitted_models, evaluation_report,
        metric=cfg["evaluation"]["metric_for_selection"],
        min_threshold=cfg["evaluation"]["min_f1_threshold"],
    )
    save_evaluation_report(
        evaluation_report, best_name,
        save_path=cfg["paths"]["artifacts"].get("evaluation_report", "artifacts/evaluation_report.json"),
    )

    # ── Step 8: SHAP explainer ────────────────────────────────────────────
    log.info("[8/8] Building SHAP explainer…")
    explainer = build_shap_explainer(
        best_model, X_test,
        explainer_type=cfg["shap"]["explainer_type"],
        save_path=cfg["paths"]["artifacts"]["shap_explainer"],
    )

    # ── Save all artifacts ────────────────────────────────────────────────
    save_all_training_artifacts(
        best_model=best_model,
        scaler=scaler,
        ctgan_model=ctgan_model,
        feature_columns=feature_columns,
        evaluation_report={"best_model": best_name, "models": evaluation_report},
        artifacts_dir=cfg["paths"]["artifacts"]["dir"],
    )

    elapsed = time.time() - t0
    log.info("============================================")
    log.info(" Training pipeline complete in %.1f seconds ", elapsed)
    log.info(" Best model: %-20s", best_name)
    log.info("============================================")


if __name__ == "__main__":
    run_training_pipeline()
