"""
XGBoost Training Pipeline (Preprocessor + Model)

Responsibilities:
- Receive merged dataframe
- Preprocess features
- Train XGBoost model
- Evaluate, calibrate, SHAP explain
- Package preprocessor + model into a single pipeline
- Save artifacts and metadata safely
"""

import os
from datetime import datetime, UTC
from typing import Dict, Optional

import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from src.etl_synthea.feature_preprocessor_infer_safe import FeaturePreprocessor
from src.etl_synthea.readmission_pipeline import ReadmissionPipeline
from src.etl_synthea.best_threshold import find_best_threshold
from src.etl_synthea.model_calibration_curve import CalibrationEvaluator
from src.etl_synthea.shap_explainer import SHAPExplainability, SHAPConfig
from src.etl_synthea.save_feature_list import save_feature_list
from src.etl_synthea.save_metrics import save_metrics, log_confusion_matrix
from src.etl_synthea.train_xgboost_2 import train_xgboost

from src.utils.versioning import get_next_model_version
from src.utils.artifact_naming import build_model_filename
from src.utils.logger import setup_logger


def run_xgb_pipeline(
    merged_df: pd.DataFrame,
    target_col: str = "READMISSION_30D",
    artifacts_dir: Optional[str] = None,
    test_size: float = 0.2,
    random_state: int = 42,
    save_input_example: bool = True,
    save_feature_list_artifact: bool = True,
    save_pipeline: bool = True
) -> Dict:
    """
    Train and package an XGBoost readmission model.

    Args:
        merged_df: Raw merged input dataframe
        target_col: Target column name
        artifacts_dir: Base directory to save artifacts (metrics, pipeline, features)
        test_size: Fraction for validation split
        random_state: Random seed
        save_input_example: Save example input for inference
        save_feature_list_artifact: Save feature list
        save_pipeline: Save combined preprocessor + model pipeline

    Returns:
        Dictionary of pipeline, artifacts paths, metrics
    """
    logger = setup_logger("XGBPipeline", "synthea_logs/xgb_pipeline.log")
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")

    if merged_df.empty:
        raise ValueError("Input dataframe is empty")
    if target_col not in merged_df.columns:
        raise ValueError(f"Target column {target_col} not found")

    logger.info("STEP 1: Preprocessing features")
    preprocessor = FeaturePreprocessor("synthea_logs/preprocessing.log")
    preprocessed_df = preprocessor.run(merged_df, target_col=target_col)

    # Split preprocessed dataframe
    X = preprocessed_df.drop(columns=[target_col])
    y = preprocessed_df[target_col]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    logger.info("Train/validation split | train rows=%d val rows=%d", len(X_train), len(X_val))

    # ------------------------------------------------------------------
    # STEP 2: Train XGBoost
    # ------------------------------------------------------------------
    logger.info("STEP 2: Training XGBoost model")
    xgb_model, model_params = train_xgboost(X_train, y_train)
    # ------------------------------------------------------------------
    # STEP 3: Evaluation
    # ------------------------------------------------------------------
    logger.info("STEP 3: Evaluating model")
    y_proba_val = xgb_model.predict_proba(X_val)[:, 1]

    # Best F1 threshold
    best_threshold, thresh_metrics = find_best_threshold(y_val, y_proba_val)
    logger.info("Best F1 threshold: %.4f", best_threshold)

    # Confusion matrix (optional saving)
    cm_path = None
    if artifacts_dir:
        cm_path = log_confusion_matrix(
            y_true=y_val,
            y_pred=(y_proba_val >= best_threshold).astype(int),
            model_name="readmission-xgb",
            save_dir=os.path.join(artifacts_dir, "metrics"),
            timestamp=timestamp
        )

    # Calibration evaluation
    calib_metrics = {}
    calib_curve_path = None
    if artifacts_dir:
        calib_eval = CalibrationEvaluator(y_val)
        calib_metrics = calib_eval.evaluate({"xgboost": y_proba_val})
        calib_curve_path = os.path.join(artifacts_dir, "metrics", f"xgb_calibration_curve_{timestamp}.png")
        calib_eval.plot_curve({"xgboost": y_proba_val}, save_path=calib_curve_path)

    # ------------------------------------------------------------------
    # STEP 4: SHAP Explainability
    # ------------------------------------------------------------------
    shap_results = {}
    if artifacts_dir:
        shap_config = SHAPConfig(
            output_dir=os.path.join(artifacts_dir, "metrics"),
            explainer_type="tree",
            max_display=25,
            save_plots=True,
            save_values=True
        )
        shap_explainer = SHAPExplainability(
            model=xgb_model,
            feature_names=preprocessor.feature_names_,
            config=shap_config
        )
        shap_results = shap_explainer.explain(X=X_train, local_sample_idx=15)

    # ------------------------------------------------------------------
    # STEP 5: Package Preprocessor + Model
    # ------------------------------------------------------------------
    pipeline = ReadmissionPipeline(preprocessor=preprocessor, model=xgb_model)

    pipeline_path = None
    if save_pipeline and artifacts_dir:
        model_dir = os.path.join(artifacts_dir, "models")
        os.makedirs(model_dir, exist_ok=True)
        version = get_next_model_version(model_dir, "readmission-xgb-pipeline")
        model_filename = build_model_filename("readmission-xgb-pipeline", version)
        pipeline_path = os.path.join(model_dir, model_filename)
        pipeline.save(pipeline_path)
        logger.info("Pipeline saved | version=v%d | path=%s", version, pipeline_path)

    # ------------------------------------------------------------------
    # STEP 6: Persist feature list
    # ------------------------------------------------------------------
    feature_list_path = None
    if save_feature_list_artifact and artifacts_dir:
        feature_list_path = save_feature_list(
            feature_names=preprocessor.feature_names_,
            save_dir=os.path.join(artifacts_dir, "features"),
            base_filename="readmission_xgb_features"
        )

    # ------------------------------------------------------------------
    # STEP 7: Input example for MLflow
    # ------------------------------------------------------------------
    input_example_path = None
    if save_input_example and artifacts_dir:
        input_example_dir = os.path.join(artifacts_dir, "input_examples")
        os.makedirs(input_example_dir, exist_ok=True)
        input_example_path = os.path.join(input_example_dir, f"xgb_input_example_{timestamp}.csv")
        X.head(5).to_csv(input_example_path, index=False)

    # ------------------------------------------------------------------
    # STEP 8: Return metadata
    # ------------------------------------------------------------------
    return {
        "pipeline": pipeline,
        "pipeline_path": pipeline_path,
        "model_name": "readmission-xgb-pipeline",
        "feature_list_path": feature_list_path,
        "n_features": len(preprocessor.feature_names_),
        "feature_names": preprocessor.feature_names_,
        "shap_artifacts": shap_results,
        "metrics": thresh_metrics,
        "best_threshold": best_threshold,
        "confusion_matrix_path": cm_path,
        "calibration_metrics": calib_metrics,
        "calibration_curve_path": calib_curve_path,
        "input_example_path": input_example_path,
        "trained_at": datetime.now(UTC).isoformat()
    }
