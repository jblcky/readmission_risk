"""
XGBoost Training Pipeline (Preprocessor + Model)

Responsibilities:
- Receive merged dataframe
- Preprocess features
- Train XGBoost model
- Package preprocessor + model into a single pipeline
- Save pipeline locally with auto-incremented version
"""

from datetime import datetime, UTC
from typing import Dict
import os

import pandas as pd

from src.etl_synthea.feature_preprocessor_2 import FeaturePreprocessor
from src.etl_synthea.ml_training import ReadmissionTrainer
from src.etl_synthea.train_xgboost_2 import train_xgboost
from src.etl_synthea.readmission_pipeline import ReadmissionPipeline
from src.etl_synthea.best_threshold import find_best_threshold
from src.etl_synthea.data_save import save_dataframe
from src.etl_synthea.save_feature_list import save_feature_list
from src.etl_synthea.model_calibration_curve import CalibrationEvaluator
from src.etl_synthea.shap_explainer import SHAPExplainability, SHAPConfig
from src.etl_synthea.ml_training import ReadmissionTrainer
from src.etl_synthea.save_metrics import save_metrics, log_confusion_matrix
from src.etl_synthea.best_threshold import find_best_threshold

from src.utils.versioning import get_next_model_version
from src.utils.artifact_naming import build_model_filename
from src.utils.logger import setup_logger
from src.utils.config_loader import load_config

# -----------------------------
# Setup
# -----------------------------
config_path = "config.yaml"
config = load_config(config_path)
logger = setup_logger(
    "XGBPipeline",
    "synthea_logs/xgb_pipeline.log"
)

def run_xgb_pipeline(
    merged_df: pd.DataFrame,
    config: Dict
) -> Dict:
    """
    Train and package an XGBoost readmission model.

    Returns:
        Dict containing pipeline object, artifact path, metadata
    """
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    # ------------------------------------------------------------------
    # STEP 1: Feature preprocessing
    # ------------------------------------------------------------------
    logger.info("STEP 1: Running feature preprocessing")

    preprocessor = FeaturePreprocessor()
    preprocessed_df = preprocessor.run(merged_df)
    feature_names = preprocessor.feature_names_
    target_col = config["ml"]["target_column"]
    X = preprocessed_df.drop(columns=[target_col])
    y = preprocessed_df[target_col]

    logger.info(
        "Preprocessing completed | rows=%d cols=%d",
        preprocessed_df.shape[0],
        preprocessed_df.shape[1],
    )

    # ------------------------------------------------------------------
    # STEP 2: Persist feature schema (lineage artifact)
    # ------------------------------------------------------------------
    logger.info("STEP 2: Saving feature list")
    feature_list_path = save_feature_list(
        feature_names=feature_names,
        save_dir=config["artifacts"]["features_dir"],
        base_filename="readmission_xgb_features"
    )

    logger.info("Feature list saved | path=%s", feature_list_path)

    # ------------------------------------------------------------------
    # STEP 2b: Save preprocessed input example for MLflow
    # ------------------------------------------------------------------
    logger.info("STEP 2b: Saving preprocessed input example")

    input_example_dir = config["synthea_data_paths"]["processed"]
    os.makedirs(input_example_dir, exist_ok=True)

    input_example_path = os.path.join(
        input_example_dir,
        f"xgb_input_example_{timestamp}.csv"
    )

    # Save a small, representative sample
    # X.head(5).to_csv(input_example_path, index=False)
    inference_example = merged_df.drop(columns=[target_col]).head(5)
    inference_example.to_csv(input_example_path, index=False)

    logger.info("Input example saved | path=%s", input_example_path)

    # ------------------------------------------------------------------
    # STEP 3: Model training
    # ------------------------------------------------------------------
    logger.info("STEP 3: Training XGBoost model")
    trainer = ReadmissionTrainer()
    X_train, X_val, y_train, y_val = trainer.split_data(preprocessed_df)
    xgb_model, xgb_model_params = train_xgboost(
        X_train=X_train,
        y_train=y_train
    )

    # -----------------------------
    # STEP 4: Model evaluation
    # -----------------------------
    logger.info("STEP 4: Model evaluation")
    # Metrics
    xgb_metrics = trainer.evaluate(xgb_model, X_val, y_val, "xgboost")

    # Best threshold
    y_proba_xgb = xgb_model.predict_proba(X_val)[:, 1]
    xgb_best_threshold, xgb_thresh_metrics = find_best_threshold(y_val, y_proba_xgb)
    logger.info("Best F1 threshold: %.4f", xgb_best_threshold)

    # Confusion matrix
    cm_path = log_confusion_matrix(
        y_true=y_val,
        y_pred=(y_proba_xgb >= xgb_best_threshold).astype(int),
        model_name="readmission-xgb",
        save_dir=config["artifacts"]["metrics_dir"],
        timestamp=timestamp
    )

    # -----------------------------
    # STEP 5: Calibration evaluation
    # -----------------------------
    logger.info("STEP 5: Calibration evaluation")
    calib_eval = CalibrationEvaluator(y_true=y_val)
    calibration_metrics = calib_eval.evaluate({"xgboost": y_proba_xgb})

    calib_curve_path = os.path.join(
        config["artifacts"]["metrics_dir"],
        f"xgb_calibration_curve_{timestamp}.png"
    )
    calib_eval.plot_curve({"xgboost": y_proba_xgb}, save_path=calib_curve_path)

    # ------------------------------------------------------------------
    # STEP 6: SHAP explainability (training-time only)
    # ------------------------------------------------------------------
    logger.info("STEP 6: Running SHAP explainability")

    shap_config = SHAPConfig(
        output_dir=config["artifacts"]["metrics_dir"],
        explainer_type="tree",
        max_display=25,
        save_plots=True,
        save_values=True
    )

    shap_explainer = SHAPExplainability(
        model=xgb_model,
        feature_names=feature_names,
        config=shap_config
    )

    shap_results = shap_explainer.explain(
        X=X_train,                 # training data for stable global explanations
        local_sample_idx=15          # optional; remove if not needed
    )

    # ------------------------------------------------------------------
    # STEP 7: Package preprocessor + model
    # ------------------------------------------------------------------
    logger.info("STEP 7: Packaging model pipeline")

    pipeline = ReadmissionPipeline(
        preprocessor=preprocessor,
        model=xgb_model
    )
    model_dir = config["artifacts"]["models_dir"]
    os.makedirs(model_dir, exist_ok=True)

    version = get_next_model_version(
        model_dir=model_dir,
        model_name="readmission-xgb-pipeline"
    )

    model_filename = build_model_filename(
        model_name="readmission-xgb-pipeline",
        version=version
    )

    pipeline_path = os.path.join(model_dir, model_filename)
    pipeline.save(pipeline_path)

    logger.info(
        "Pipeline saved | version=v%d | path=%s",
        version,
        pipeline_path
    )

    # -----------------------------
    # STEP 8: Persist metrics
    # -----------------------------
    logger.info("STEP 8: Saving metrics")
    metrics_path = save_metrics(
        metrics=xgb_thresh_metrics,
        model_name="readmission-xgb",
        version=f"v{version}",
        metrics_output_dir=config["artifacts"]["metrics_dir"],
        timestamp=timestamp
    )

    # ------------------------------------------------------------------
    # STEP 8: Return metadata for orchestration layer
    # ------------------------------------------------------------------
    return {
        "pipeline": pipeline,
        "pipeline_path": pipeline_path,
        "model_name": "readmission-xgb-pipeline",
        "model_version": f"v{version}",
        "model_filename": model_filename,
        "feature_list_path": feature_list_path,
        "n_features": len(preprocessor.feature_names_),
        "feature_names": preprocessor.feature_names_,
        "shap_artifacts": shap_results,
        "metrics": {
        "accuracy": xgb_thresh_metrics["accuracy"],
        "f1": xgb_thresh_metrics["f1"],
        "precision": xgb_thresh_metrics["precision"],
        "recall": xgb_thresh_metrics["recall"],
        "roc_auc": xgb_metrics["roc_auc"]
        },
        "xgb_model_params": xgb_model_params,
        "confusion_matrix_path": cm_path,
        "calibration_curve_path": calib_curve_path,
        "calibration_metrics": {
        "brier": calibration_metrics["xgboost"]["brier"],
        "ece": calibration_metrics["xgboost"]["ece"]
        },
        "best_threshold": xgb_best_threshold,
        "input_example_path": input_example_path,
        "trained_at": datetime.now(UTC).isoformat(),
    }
