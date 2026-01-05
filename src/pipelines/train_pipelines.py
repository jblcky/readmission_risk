import mlflow
from datetime import datetime
from typing import Dict
import argparse
import json
import mlflow


from src.etl_synthea.data_loading import DataLoader
from src.etl_synthea.data_cleaning import DataCleaner
from src.etl_synthea.feature_engineering_encounter import EncounterFeatureEngineer
from src.etl_synthea.merge_target_creation import EncounterPatientPreprocessor
from src.etl_synthea.feature_preprocessor_2 import FeaturePreprocessor
from src.etl_synthea.ml_training import ReadmissionTrainer
from src.etl_synthea.data_save import save_dataframe
from src.etl_synthea.save_preprocessor import save_preprocessor
from src.etl_synthea.save_feature_list import save_feature_list

from src.utils.logger import setup_logger
from src.utils.config_loader import load_config


def run_training_pipeline(config_path: str = "config.yaml") -> Dict[str, dict]:
    """
    End-to-end training pipeline:
    1. Load raw data
    2. Clean and preprocess
    3. Feature engineering
    4. Merge datasets
    5. ML training, evaluation, and save (with MLflow)

    Returns:
        results: Dict with model metrics and thresholds
    """
    # -----------------------------
    # Setup
    # -----------------------------
    config = load_config(config_path)
    logger = setup_logger("TrainingPipeline", "synthea_logs/pipeline.log")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = config["model"]["name"]
    mlflow.set_tracking_uri("http://localhost:5000")
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    try:
        with mlflow.start_run(run_name=f"{model_name}_{timestamp}"):
            logger.info("STEP 1: Loading data")
            loader = DataLoader(config_path)
            encounter_df = loader.load_encounter_data()
            patient_df = loader.load_patient_data()
            logger.info(f"Loaded encounter: {len(encounter_df)} rows, patient: {len(patient_df)} rows")

            logger.info("STEP 2: Cleaning data")
            cleaner = DataCleaner()
            cleaned_df = cleaner.clean_all(encounter_df, patient_df)

            logger.info("STEP 3: Feature engineering")
            feature_engineer = EncounterFeatureEngineer()
            engineered_encounter_df = feature_engineer.engineer_features(
                cleaned_df["encounters"], mapping_path=config["custom_elixhauser_file"]["data_path"],
                high_risk_threshold=config["ml"]["high_risk_threshold"]
            )

            logger.info("STEP 4: Merging datasets & creating target")
            merge_target = EncounterPatientPreprocessor()
            merged_df = merge_target.preprocess_encounter_patient(engineered_encounter_df, cleaned_df["patients"])
            save_dataframe(merged_df, config["synthea_data_paths"]["processed"], save_format="csv")
            logger.info(f"Merged dataset shape: {merged_df.shape}")

            logger.info("STEP 5: Feature preprocessing")
            preprocessor = FeaturePreprocessor()
            preprocessed_df = preprocessor.run(merged_df)
            logger.info(f"Preprocessed dataset shape: {preprocessed_df.shape}")

            logger.info("Logging preprocessing artifacts to MLflow")
            # # -----------------------------
            # # Save preprocessor locally
            # # -----------------------------
            preprocessor_path = save_preprocessor(
                preprocessor=preprocessor,          # FULL FeaturePreprocessor object
                save_dir=config["artifacts"]["preprocessor_dir"],
                base_filename="feature_preprocessor",
                timestamp=True,
            )

            # -----------------------------
            # Save feature list locally
            # -----------------------------
            feature_list_path = save_feature_list(
                feature_names=preprocessor.feature_names_,
                save_dir=config["artifacts"]["features_dir"],
                base_filename="feature_list",
            )

            # -----------------------------
            # Log artifacts to MLflow (PARENT RUN)
            # -----------------------------
            mlflow.log_artifact(preprocessor_path, artifact_path="preprocessor")
            mlflow.log_artifact(feature_list_path, artifact_path="features")

            # -----------------------------
            # Log metadata for governance
            # -----------------------------
            with open(feature_list_path) as f:
                feature_payload = json.load(f)

            mlflow.log_param("n_features", feature_payload["n_features"])
            mlflow.log_param("feature_list_hash", feature_payload["feature_hash"])
            mlflow.set_tag("preprocessor_class", preprocessor.__class__.__name__)
            mlflow.set_tag("feature_ordered", feature_payload["feature_ordered"])

            logger.info("STEP 6: ML Training, Evaluation, and Saving")
            trainer = ReadmissionTrainer(config_path)
            results = trainer.run(preprocessed_df)

            logger.info("Pipeline completed successfully")
            return results

    except Exception as e:
        logger.exception(f"Pipeline failed: {e}")
        raise

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Run Synthea Readmission Training Pipeline")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to config.yaml"
    )

    args = parser.parse_args()

    run_training_pipeline(config_path=args.config)
