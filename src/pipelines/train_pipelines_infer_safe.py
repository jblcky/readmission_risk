#!/usr/bin/env python3
"""
Container-Safe Synthea Training Pipeline

- Fully inference-safe: no config.yaml needed at runtime
- Uses environment variables with sensible defaults
- Packages preprocessor + model + feature list into MLflow pyfunc model
- Logs artifacts, metrics, calibration, SHAP
- Registers model safely in MLflow Model Registry
"""

import argparse
import os
from datetime import datetime

import pandas as pd
import mlflow
import mlflow.pyfunc
from mlflow.tracking import MlflowClient

from src.etl_synthea.data_loading import DataLoader
from src.etl_synthea.data_cleaning import DataCleaner
from src.etl_synthea.feature_engineering_encounter import EncounterFeatureEngineer
from src.etl_synthea.merge_target_creation import EncounterPatientPreprocessor
from src.etl_synthea.readmission_pipeline_wrapper import ReadmissionPipelineWrapper
from src.etl_synthea.data_save import save_dataframe
from src.etl_synthea.train_xgb_pipeline_infer_safe import run_xgb_pipeline
from src.utils.logger import setup_logger


def get_config_from_env():
    """Load container-safe defaults from environment variables."""
    return {
        "mlflow": {
            "tracking_uri": os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"),
            "experiment_name": os.getenv("MLFLOW_EXPERIMENT_NAME", "Patient_Readmission_Risk")
        },
        "synthea_data_paths": {
            "processed": os.getenv("PROCESSED_DATA_PATH", "./data/processed/")
        },
        "custom_elixhauser_file": {
            "data_path": os.getenv("ELIXHAUSER_MAPPING_PATH", "data/raw/custom_snomed_score.csv")
        },
        "ml": {
            "high_risk_threshold": float(os.getenv("HIGH_RISK_THRESHOLD", 5))
        }
    }


def run_training_pipeline(registry_stage: str = "Staging"):
    config = get_config_from_env()
    logger = setup_logger("TrainingPipeline", "synthea_logs/pipeline.log")

    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    try:
        with mlflow.start_run(run_name=f"synthea_pipeline_{timestamp}") as run:
            run_id = run.info.run_id
            logger.info("MLflow run started | run_id=%s", run_id)

            # --------------------------------------------------
            # STEP 1: Load data
            # --------------------------------------------------
            logger.info("STEP 1: Loading raw data")
            loader = DataLoader()
            encounter_df = loader.load_encounter_data()
            patient_df = loader.load_patient_data()
            logger.info("Loaded data | Encounters: %d, Patients: %d", len(encounter_df), len(patient_df))

            # --------------------------------------------------
            # STEP 2: Clean data
            # --------------------------------------------------
            logger.info("STEP 2: Cleaning data")
            cleaner = DataCleaner()
            cleaned_data = cleaner.clean_all(encounter_df, patient_df)

            # --------------------------------------------------
            # STEP 3: Feature engineering
            # --------------------------------------------------
            logger.info("STEP 3: Feature engineering")
            feature_engineer = EncounterFeatureEngineer()
            engineered_encounter_df = feature_engineer.engineer_features(
                cleaned_data["encounters"],
                mapping_path=config["custom_elixhauser_file"]["data_path"],
                high_risk_threshold=config["ml"]["high_risk_threshold"]
            )

            # --------------------------------------------------
            # STEP 4: Merge datasets & create target
            # --------------------------------------------------
            logger.info("STEP 4: Merge datasets & create target")
            merge_target = EncounterPatientPreprocessor()
            merged_df = merge_target.preprocess_encounter_patient(engineered_encounter_df, cleaned_data["patients"])

            # Save merged dataset safely
            processed_dir = config["synthea_data_paths"]["processed"]
            os.makedirs(processed_dir, exist_ok=True)
            processed_path = os.path.join(processed_dir, f"merged_{timestamp}.csv")
            save_dataframe(merged_df, processed_path, save_format="csv")
            logger.info("Merged dataset saved | Path: %s | Shape: %s", processed_path, merged_df.shape)

            # --------------------------------------------------
            # STEP 5: Train XGBoost pipeline
            # --------------------------------------------------
            logger.info("STEP 5: Training XGBoost pipeline (preprocessor + model)")
            results = run_xgb_pipeline(merged_df)

            # --------------------------------------------------
            # STEP 6: Log artifacts, metrics, calibration, SHAP
            # --------------------------------------------------
            logger.info("STEP 6: Logging MLflow artifacts and metrics")
            _log_mlflow_artifacts(results, logger)

            # --------------------------------------------------
            # STEP 7: Register pipeline in MLflow Model Registry
            # --------------------------------------------------
            logger.info("STEP 7: Registering pipeline in MLflow Model Registry")
            _register_pipeline_mlflow(results, registry_stage, logger)

            logger.info("Training pipeline completed successfully | run_id=%s", run_id)

    except Exception as e:
        logger.exception("Pipeline failed: %s", e)
        raise


def _log_mlflow_artifacts(results: dict, logger) -> None:
    """Helper: Log metrics, artifacts, calibration, SHAP."""
    mlflow.log_artifact(results["pipeline_path"], artifact_path="model")
    mlflow.log_artifact(results["feature_list_path"], artifact_path="features")

    for name, value in results.get("metrics", {}).items():
        mlflow.log_metric(name, value)

    for name, value in results.get("calibration_metrics", {}).items():
        mlflow.log_metric(name, value)

    if "best_threshold" in results:
        mlflow.log_param("decision_threshold", results["best_threshold"])

    if "confusion_matrix_path" in results:
        mlflow.log_artifact(results["confusion_matrix_path"], artifact_path="confusion_matrix")

    if "calibration_curve_path" in results:
        mlflow.log_artifact(results["calibration_curve_path"], artifact_path="calibration")

    for key, value in results.get("shap_artifacts", {}).items():
        if isinstance(value, str):
            mlflow.log_artifact(value, artifact_path=f"shap/{key}")

    mlflow.log_params({
        "model_name": results["model_name"],
        "model_version": results["model_version"],
        "n_features": results["n_features"],
        "xgb_model_parameters": results["xgb_model_params"]
    })

    mlflow.set_tags({
        "pipeline": "synthea_readmission",
        "model_type": "xgboost",
        "stage": "training"
    })
    logger.info("Artifacts, metrics, params, and tags logged to MLflow")


def _register_pipeline_mlflow(results: dict, registry_stage: str, logger) -> None:
    """Helper: Register pipeline in MLflow Model Registry safely."""
    client = MlflowClient()
    pipeline_obj = results["pipeline"]
    wrapped_pipeline = ReadmissionPipelineWrapper(pipeline=pipeline_obj)

    # Load small input example safely
    X_example = pd.read_csv(results["input_example_path"]).head(1)

    model_info = mlflow.pyfunc.log_model(
        python_model=wrapped_pipeline,
        name="model_artifact",
        artifacts={"pipeline_file": results["pipeline_path"]},
        registered_model_name=results["model_name"],
        input_example=X_example,
        code_paths=["src"]
    )

    model_version = model_info.registered_model_version
    logger.info("Registered model version: %s", model_version)

    # Assign alias/stage safely
    alias_name = registry_stage.lower()
    client.set_registered_model_alias(
        name=results["model_name"],
        alias=alias_name,
        version=model_version
    )
    logger.info("Model version %s assigned alias '%s'", model_version, alias_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run container-safe Synthea Training Pipeline")
    parser.add_argument("--registry_stage", type=str, default="Staging", help="MLflow registry stage")
    args = parser.parse_args()

    run_training_pipeline(registry_stage=args.registry_stage)
