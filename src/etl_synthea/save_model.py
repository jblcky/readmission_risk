# src/utils/save_utils.py
import os
import json
import joblib
import pandas as pd
import mlflow
from typing import Tuple, Dict, Any
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from sklearn.metrics import (
    roc_auc_score, f1_score, accuracy_score,
    precision_score, recall_score, confusion_matrix
)
from mlflow.models.signature import infer_signature

from src.utils.logger import setup_logger
from src.utils.config_loader import load_config

config_yaml = load_config("config.yaml")

logger = setup_logger("ModelSaver", "synthea_logs/model_save.log")
MLFLOW_EXPERIMENT = config_yaml["mlflow"]["experiment_name"]

def get_next_version(model_output_dir: str, model_name: str) -> str:
    """
    Automatically get the next semantic version based on existing folders.
    """
    if not os.path.exists(model_output_dir):
        return "v1"

    existing = [d for d in os.listdir(model_output_dir) if d.startswith(model_name)]
    versions = []
    for d in existing:
        parts = d.split("_")
        for p in parts:
            if p.startswith("v") and p[1:].isdigit():
                versions.append(int(p[1:]))
    if versions:
        next_version = max(versions) + 1
    else:
        next_version = 1
    logger.info(f"Next version for {model_name}: v{next_version}")
    return f"v{next_version}"

def save_model(
    model: Any,
    model_name: str,
    model_output_dir: str = None,
    timestamp: str = None,
    X_example=None  # <-- pass representative features for signature/input_example
) -> str:
    """
    Save a model locally and log it to MLflow, including signature and input example.

    Args:
        model: Trained ML model object
        model_name: Name of the model
        model_output_dir: Local folder to save the model
        timestamp: Optional timestamp for versioning
        X_example: Optional input data (pd.DataFrame or np.array) to infer model signature

    Returns:
        model_path: Path to saved local model
    """
    if timestamp is None:
        timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    if model_output_dir is None:
        model_output_dir = config_yaml["artifacts"]["models_dir"]
    os.makedirs(model_output_dir, exist_ok=True)

    version = get_next_version(model_output_dir, model_name)

    # -----------------------------
    # Save model locally
    # -----------------------------
    model_path = os.path.join(model_output_dir, f"{model_name}_{version}_{timestamp}.pkl")
    joblib.dump(model, model_path)
    logger.info(f"Model saved locally at {model_path}")

    # -----------------------------
    # Log model to MLflow with signature/input_example
    # -----------------------------
    # mlflow.set_experiment(MLFLOW_EXPERIMENT)
    # with mlflow.start_run(run_name=f"{model_name}_{version}_{timestamp}"):
    if X_example is not None:
        # Infer signature automatically
        signature = infer_signature(X_example, model.predict(X_example))
        # Use first few rows as input example
        input_example = X_example[:5] if hasattr(X_example, "__getitem__") else X_example
    else:
        signature = None
        input_example = None

    mlflow.sklearn.log_model(
        sk_model=model,
        name=model_name,
        signature=signature,
        input_example=input_example
    )

    # mlflow.log_params({"model_name": model_name, "version": version})
    logger.info(f"Model logged to MLflow under experiment '{MLFLOW_EXPERIMENT}'")

    return model_path, version
