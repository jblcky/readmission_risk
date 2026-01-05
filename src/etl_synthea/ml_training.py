"""
Enterprise-Grade ML Training Script for Readmission Prediction (Preprocessed Data)

Features:
- Config-driven
- Modular
- Clean logging
- Train/val split
- Baseline: Logistic Regression
- Advanced: XGBoost
- Versioned models and metrics
- Saves locally and logs to MLflow
"""

import os
import joblib
import json
import pandas as pd
from dataclasses import dataclass
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, f1_score, accuracy_score,
    precision_score, recall_score, confusion_matrix
)
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline

from src.utils.logger import setup_logger
from src.utils.config_loader import load_config
from src.etl_synthea.train_logistic import train_logistic
from src.etl_synthea.train_xgboost import train_xgboost
from src.etl_synthea.save_model import save_model
from src.etl_synthea.save_metrics import save_metrics, log_confusion_matrix
from src.etl_synthea.get_latest_versioned_file import get_latest_file
from src.etl_synthea.best_threshold import find_best_threshold
from src.etl_synthea.shap_explainer import SHAPExplainability
from src.etl_synthea.feature_importance import FeatureImportanceExtractor
from src.etl_synthea.model_calibration_curve import CalibrationEvaluator

# -----------------------------------------
# Training Pipeline
# -----------------------------------------
class ReadmissionTrainer:
    def __init__(self, config_path: str = "config.yaml"):
        self.config = load_config(config_path)
        self.logger = setup_logger("ReadmissionTrainer", "synthea_logs/training.log")

        # Automatically pick the latest preprocessed file
        processed_dir = self.config["synthea_data_paths"]["processed"]
        self.preprocessed_data_file = get_latest_file(processed_dir, "preprocessed_data")

        # Model/metrics paths
        self.model_output_dir = self.config["artifacts"]["models_dir"]
        self.metrics_output_dir = self.config["artifacts"]["metrics_dir"]

        # ML config
        self.save_format = "parquet"
        self.target_col = self.config["ml"]["target_column"]
        self.test_size = self.config["ml"]["test_size"]
        self.random_state = self.config["ml"]["random_state"]

        self.logger.info(f"Initialized trainer using preprocessed file: {self.preprocessed_data_file}")

    # ------------------------------- #
    # STEP 1: Load Data
    # ------------------------------- #
    def load_data(self):
        self.logger.info("Loading preprocessed dataset", extra={"path": self.preprocessed_data_file})

        if self.save_format == "parquet":
            df = pd.read_parquet(self.preprocessed_data_file)
        elif self.save_format == "csv":
            df = pd.read_csv(self.preprocessed_data_file)
        else:
            raise ValueError(f"Unsupported format: {self.save_format}")

        if self.target_col not in df.columns:
            raise ValueError(f"Target column '{self.target_col}' missing in dataset.")

        return df


    # ------------------------------- #
    # STEP 3: Split Train/Val
    # ------------------------------- #
    def split_data(self, df: pd.DataFrame):
        X = df.drop(columns=[self.target_col]).values
        y = df[self.target_col].values

        self.logger.info("Splitting dataset", extra={"test_size": self.test_size})

        X_train, X_val, y_train, y_val = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y
        )
        return X_train, X_val, y_train, y_val

    # ------------------------------- #
    # STEP 3: Train Logistic
    # ------------------------------- #
    def train_logistic(self, X_train, y_train):
        return train_logistic(
            X_train=X_train,
            y_train=y_train
        )

    # ------------------------------- #
    # STEP 3: Train XGBoost
    # ------------------------------- #
    def train_xgboost(self, X_train, y_train):
        return train_xgboost(
            X_train=X_train,
            y_train=y_train
        )

    # ------------------------------- #
    # STEP 4: Evaluation
    # ------------------------------- #
    def evaluate(self, model, X_val, y_val, model_name: str):
        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)[:, 1]

        metrics = {
            "model": model_name,
            "roc_auc": roc_auc_score(y_val, y_proba),
            "f1": f1_score(y_val, y_pred),
            "accuracy": accuracy_score(y_val, y_pred),
            "precision": precision_score(y_val, y_pred, zero_division=0),
            "recall": recall_score(y_val, y_pred, zero_division=0),
            "confusion_matrix": confusion_matrix(y_val, y_pred).tolist()
        }

        self.logger.info(f"Evaluation complete for {model_name}", extra={"metrics": metrics})
        return metrics

    # ------------------------------- #
    # END-TO-END RUN
    # ------------------------------- #
    def run(self, preprocessed_df: pd.DataFrame):
        # df = self.load_data()
        df = preprocessed_df.copy()
        X_train, X_val, y_train, y_val = self.split_data(df)

        results = {}

        feature_names = df.drop(columns=[self.target_col]).columns.tolist()

        # Logistic Regression
        logistic_model = self.train_logistic(X_train, y_train)
        logistic_metrics = self.evaluate(logistic_model, X_val, y_val, "logistic_regression")
        y_proba_logistic = logistic_model.predict_proba(X_val)[:, 1]

        # Find best F1 threshold
        logistic_best_threshold, logistic_thresh_metrics = find_best_threshold(y_val, y_proba_logistic)
        self.logger.info(
            f"Best F1 threshold for logistic regression: {logistic_best_threshold}",
            extra={"threshold_metrics": logistic_thresh_metrics}
)

        # -----------------------------
        # MLflow logging: Logistic Regression
        # -----------------------------
        logistic_input_example = X_train[:5]  # small subset
        logistic_signature = infer_signature(X_train, logistic_model.predict(X_train))

        # -----------------------------
        # 1️⃣ Save Logistic model
        # -----------------------------
        model_path, version = save_model(
            model=logistic_model,
            model_name="logistic_regression",
            model_output_dir=self.model_output_dir,
            X_example=X_train
        )

        # -----------------------------
        # 2️⃣ Save Logistic metrics separately
        # -----------------------------
        save_metrics(
            metrics=logistic_thresh_metrics,
            model_name="logistic_regression",
            version=version,
            metrics_output_dir=self.metrics_output_dir
        )

        results["logistic"] = {
            "default_metrics": logistic_metrics,
            "best_threshold": logistic_best_threshold,
            "threshold_metrics": logistic_thresh_metrics
        }

        with mlflow.start_run(run_name=f"logistic_regression_{version}", nested=True):
            mlflow.log_params({
                "solver": logistic_model.solver,
                "max_iter": logistic_model.max_iter,
                "class_weight": logistic_model.class_weight,
                "random_state": logistic_model.random_state
            })
            log_metrics = {k: v for k, v in logistic_thresh_metrics.items() if k != "confusion_matrix"}
            mlflow.log_metrics(log_metrics)
            # Log confusion matrix as image
            log_confusion_matrix(
                y_true=y_val,
                y_pred=(y_proba_logistic >= logistic_best_threshold).astype(int),
                model_name="logistic_regression",
                save_dir=self.metrics_output_dir
            )
            mlflow.set_tag("decision_threshold", float(logistic_best_threshold))
            mlflow.sklearn.log_model(
                logistic_model,
                name="logistic_model",
                signature=logistic_signature,
                input_example=logistic_input_example
            )

            # Feature importance
            fi_extractor = FeatureImportanceExtractor(
                model=logistic_model,
                feature_names=feature_names
            )

            fi_df, strategy = fi_extractor.extract()
            paths = fi_extractor.save(
                fi_df,
                output_dir=self.metrics_output_dir,
                model_name="logistic_regression"
            )

            for artifact in paths.values():
                mlflow.log_artifact(
                    artifact,
                    artifact_path=f"explainability/{strategy}"
                )

            calibration = CalibrationEvaluator(y_true=y_val, n_bins=10)

            # Evaluate
            logistic_calibration_result = calibration.evaluate({
                "logistic_regression": y_proba_logistic
            })

            # Log scalar metrics
            mlflow.log_metric("logistic_brier", logistic_calibration_result["logistic_regression"]["brier"])
            mlflow.log_metric("logistic_ece", logistic_calibration_result["logistic_regression"]["ece"])

            # Plot + log calibration curve
            calibration_plot_path = (
                f"{self.metrics_output_dir}/logistic_calibration_curve.png"
            )
            calibration.plot_curve(
                {
                    "logistic_regression": y_proba_logistic,
                },
                save_path=calibration_plot_path
            )

            mlflow.log_artifact(
                calibration_plot_path,
                artifact_path="calibration"
            )

        # XGBoost
        xgb_model = self.train_xgboost(X_train, y_train)
        xgb_metrics = self.evaluate(xgb_model, X_val, y_val, "xgboost")
        y_proba_xgb = xgb_model.predict_proba(X_val)[:, 1]

        xgb_best_threshold, xgb_thresh_metrics = find_best_threshold(y_val, y_proba_xgb)
        self.logger.info(
            f"Best F1 threshold for XGBoost: {xgb_best_threshold}",
            extra={"threshold_metrics": xgb_thresh_metrics}
            )
        xgb_input_example = X_train[:5]
        xgb_signature = infer_signature(X_train, xgb_model.predict(X_train))

        # -----------------------------
        # 1️⃣ Save XGBoost model
        # -----------------------------
        model_path, version = save_model(
            model=xgb_model,
            model_name="xgboost",
            model_output_dir=self.model_output_dir,
            X_example=X_train
        )

        # -----------------------------
        # 2️⃣ Save metrics separately
        # -----------------------------
        save_metrics(
            metrics=xgb_thresh_metrics,
            model_name="xgboost",
            version=version,
            metrics_output_dir=self.metrics_output_dir
        )

        results["xgboost"] = {
            "default_metrics": xgb_metrics,
            "best_threshold": xgb_best_threshold,
            "threshold_metrics": xgb_thresh_metrics
        }

        with mlflow.start_run(run_name=f"xgboost_{version}", nested=True):
            mlflow.log_params({
                "n_estimators": xgb_model.n_estimators,
                "max_depth": xgb_model.max_depth,
                "learning_rate": xgb_model.learning_rate,
                "subsample": xgb_model.subsample,
                "colsample_bytree": xgb_model.colsample_bytree,
                "random_state": xgb_model.random_state,
            })
            log_metrics = {k: v for k, v in xgb_thresh_metrics.items() if k != "confusion_matrix"}
            mlflow.log_metrics(log_metrics)
            # Log confusion matrix as image
            log_confusion_matrix(
                y_true=y_val,
                y_pred=(y_proba_xgb >= xgb_best_threshold).astype(int),
                model_name="xgboost",
                save_dir=self.metrics_output_dir
            )
            mlflow.set_tag("decision_threshold", float(xgb_best_threshold))
            mlflow.sklearn.log_model(
                xgb_model,
                name="xgboost_model",
                signature=xgb_signature,
                input_example=xgb_input_example
            )

            shap_explainer = SHAPExplainability(
                model=xgb_model,
                feature_names=feature_names
            )

            shap_results = shap_explainer.explain(X_val, local_sample_idx=10)

            if shap_results.get("global_plot_path"):
                mlflow.log_artifact(
                    shap_results["global_plot_path"],
                    artifact_path="explainability/shap"
                )

            calibration = CalibrationEvaluator(y_true=y_val, n_bins=10)

            # Evaluate
            xgb_calibration_result = calibration.evaluate({
                "xgboost": y_proba_xgb
            })

            # Log scalar metrics
            mlflow.log_metric("xgboost_brier", xgb_calibration_result["xgboost"]["brier"])
            mlflow.log_metric("xgboost_ece", xgb_calibration_result["xgboost"]["ece"])

            # Plot + log calibration curve
            calibration_plot_path = (
                f"{self.metrics_output_dir}/xgb_calibration_curve.png"
            )
            calibration.plot_curve(
                {
                    "xgboost": y_proba_xgb
                },
                save_path=calibration_plot_path
            )

            mlflow.log_artifact(
                calibration_plot_path,
                artifact_path="calibration"
            )

        self.logger.info("Training pipeline completed successfully")
        return results

# -----------------------------------------
# MAIN RUN
# -----------------------------------------
if __name__ == "__main__":
    trainer = ReadmissionTrainer("config.yaml")
    trainer.run()
