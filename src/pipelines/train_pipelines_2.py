"""
End-to-End Synthea Training Pipeline

- Loads raw data
- Cleans and preprocesses
- Feature engineering
- Merge datasets
- Saves preprocessed data
- Calls dedicated XGBoost pipeline trainer (preprocessor + model)
"""

import argparse
import json
from datetime import datetime
import os
import joblib

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient
import mlflow.pyfunc

from src.etl_synthea.data_loading import DataLoader
from src.etl_synthea.data_cleaning import DataCleaner
from src.etl_synthea.feature_engineering_encounter import EncounterFeatureEngineer
from src.etl_synthea.merge_target_creation import EncounterPatientPreprocessor
from src.etl_synthea.readmission_pipeline_wrapper import ReadmissionPipelineWrapper
from src.etl_synthea.data_save import save_dataframe
from src.utils.logger import setup_logger
from src.utils.config_loader import load_config

from src.etl_synthea.train_xgb_pipeline import run_xgb_pipeline

def run_training_pipeline(config_path: str = "config.yaml", registry_stage: str = "Staging"):
    config = load_config(config_path)
    logger = setup_logger("TrainingPipeline", "synthea_logs/pipeline.log")

    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri_non_container"])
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
            loader = DataLoader(config_path)
            encounter_df = loader.load_encounter_data()
            patient_df = loader.load_patient_data()
            logger.info(f"Encounter: {len(encounter_df)} rows, Patient: {len(patient_df)} rows")

            # --------------------------------------------------
            # STEP 2: Clean data
            # --------------------------------------------------
            logger.info("STEP 2: Cleaning data")
            cleaner = DataCleaner()
            cleaned_df = cleaner.clean_all(encounter_df, patient_df)

            # --------------------------------------------------
            # STEP 3: Feature engineering
            # --------------------------------------------------
            logger.info("STEP 3: Feature engineering")
            feature_engineer = EncounterFeatureEngineer()
            engineered_encounter_df = feature_engineer.engineer_features(
                cleaned_df["encounters"],
                mapping_path=config["custom_elixhauser_file"]["data_path"],
                high_risk_threshold=config["ml"]["high_risk_threshold"]
            )

            # --------------------------------------------------
            # STEP 4: Merge & target creation
            # --------------------------------------------------
            logger.info("STEP 4: Merge datasets & create target")
            merge_target = EncounterPatientPreprocessor()
            merged_df = merge_target.preprocess_encounter_patient(engineered_encounter_df, cleaned_df["patients"])
            save_dataframe(merged_df, config["synthea_data_paths"]["processed"], save_format="csv")
            logger.info(f"Merged dataset saved: {merged_df.shape}")

            # --------------------------------------------------
            # STEP 5: Train XGB pipeline
            # --------------------------------------------------
            logger.info("STEP 5: Train XGBoost pipeline (preprocessor + model)")
            results = run_xgb_pipeline(merged_df, config)

            # ==================================================
            # STEP 6: MLflow logging (centralized)
            # ==================================================
            logger.info("STEP 6: Logging artifacts & params to MLflow")

            # ---------- MODEL (DEPLOYABLE) ----------
            mlflow.log_artifact(
                results["pipeline_path"],
                artifact_path="model"
            )

            # ---------- FEATURE SCHEMA ----------
            mlflow.log_artifact(
                results["feature_list_path"],
                artifact_path="features"
            )

            # ---------- METRICS ----------
            for name, value in results["metrics"].items():
                mlflow.log_metric(name, value)

            # ---------- CALIBRATION METRICS ----------
            for metric_name, metric_value in results["calibration_metrics"].items():
                mlflow.log_metric(metric_name, metric_value)

            # --------- THRESHOLD ----------
            if "best_threshold" in results:
                mlflow.log_param("decision_threshold", results["best_threshold"])

            # ---------- CONFUSION MATRIX ----------
            if "confusion_matrix_path" in results:
                mlflow.log_artifact(
                    results["confusion_matrix_path"],
                    artifact_path="confusion_matrix"
                )

            # ---------- CALIBRATION ----------
            if "calibration_curve_path" in results:
                mlflow.log_artifact(
                    results["calibration_curve_path"],
                    artifact_path="calibration"
                )

            # ---------- SHAP ----------
            shap_artifacts = results.get("shap_artifacts", {})
            for key, value in shap_artifacts.items():
                if isinstance(value, str):
                    mlflow.log_artifact(value, artifact_path=f"shap/{key}")

            # ---------- PARAMETERS ----------
            mlflow.log_params({
                "model_name": results["model_name"],
                "model_version": results["model_version"],
                "n_features": results["n_features"],
                "xgb_model_parameters": results["xgb_model_params"]
            })

            # ---------- TAGS (useful for registry / filtering) ----------
            mlflow.set_tags({
                "pipeline": "synthea_readmission",
                "model_type": "xgboost",
                "stage": "training"
            })

            # ==================================================
            # STEP 7: Register pipeline in MLflow Model Registry
            # ==================================================
            logger.info("STEP 7: Registering pipeline in MLflow Model Registry")
            client = MlflowClient()

            # Wrap pipeline in PyFunc
            pipeline_obj = results["pipeline"]
            wrapped_pipeline = ReadmissionPipelineWrapper(pipeline=pipeline_obj)

            # 1️⃣ Log and register the model in one step
            logger.info("Logging and registering model: %s", results["model_name"])

            X_example = pd.read_csv(results["input_example_path"]).head(1)

            model_info = mlflow.pyfunc.log_model(
                python_model=wrapped_pipeline,
                name="model_artifact",
                artifacts={"pipeline_file": results["pipeline_path"]},
                registered_model_name=results["model_name"],  # Auto-registers in MLflow Model Registry
                input_example=X_example,
                code_paths=["src"]
            )

            # model_info.registered_model_version gives the version number
            model_version = model_info.registered_model_version
            logger.info("Registered model version: %s", model_version)

            # 2️⃣ Assign alias for stage (replaces old transition stage)
            alias_name = registry_stage.lower()  # e.g., "staging" or "production"
            logger.info("Assigning alias '%s' to model version %s", alias_name, model_version)
            client.set_registered_model_alias(
                name=results["model_name"],
                alias=alias_name,
                version=model_version
            )
            logger.info("Model version %s set as alias '%s'", model_version, alias_name)

            logger.info("Training pipeline completed successfully | run_id=%s", run_id)

    except Exception as e:
        logger.exception(f"Pipeline failed: {e}")
        raise

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Synthea Readmission Training Pipeline")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--registry_stage", type=str, default="Staging", help="MLflow registry stage")
    args = parser.parse_args()

    run_training_pipeline(config_path=args.config, registry_stage=args.registry_stage)
