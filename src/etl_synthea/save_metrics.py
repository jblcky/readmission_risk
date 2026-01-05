import os
import json
from datetime import datetime
from typing import Any, Dict

import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
from sklearn.metrics import confusion_matrix
from src.utils.logger import setup_logger
from src.utils.config_loader import load_config

config_yaml = load_config("config.yaml")
logger = setup_logger("MetricsSaver", "synthea_logs/metrics_save.log")
MLFLOW_EXPERIMENT = config_yaml["mlflow"]["experiment_name"]


def log_confusion_matrix(
    y_true,
    y_pred,
    model_name: str,
    save_dir: str = None,
    timestamp: str = None
) -> str:
    """
    Log confusion matrix as an image locally and to MLflow.

    Returns the path of the saved image.
    """
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if save_dir is None:
        save_dir = config_yaml["artifacts"]["metrics_dir"]

    logger.info(f"Logging confusion matrix for {model_name}")

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"{model_name} Confusion Matrix")

    # Generate versioned file path
    base_filename = f"{model_name}_confusion_matrix_{timestamp}"
    version = 1
    while True:
        cm_path = os.path.join(save_dir, f"{base_filename}_v{version}.png")
        if not os.path.exists(cm_path):
            break
        version += 1

    plt.savefig(cm_path)
    plt.close()

    # Log to MLflow
    # mlflow.set_experiment(MLFLOW_EXPERIMENT)
    # with mlflow.start_run(run_name=f"{model_name}_cm_{timestamp}"):
    # mlflow.log_artifact(cm_path, artifact_path="confusion_matrices")

    logger.info(f"Confusion matrix saved at {cm_path}")
    return cm_path


def save_metrics(
    metrics: Dict[str, Any],
    model_name: str,
    version: str,
    metrics_output_dir: str = None,
    timestamp: str = None
) -> str:
    """
    Save metrics locally with semantic versioning in filename
    and optionally log to MLflow.
    """

    if not isinstance(metrics, dict):
        raise TypeError("metrics must be a dictionary")

    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if metrics_output_dir is None:
        metrics_output_dir = config_yaml["artifacts"]["metrics_dir"]

    os.makedirs(metrics_output_dir, exist_ok=True)

    metrics_path = os.path.join(
        metrics_output_dir,
        f"{model_name}_metrics_{version}_{timestamp}.json"
    )

    safe_metrics = {
        k: float(v) if isinstance(v, (int, float, bool)) else str(v)
        for k, v in metrics.items()
    }

    with open(metrics_path, "w") as f:
        json.dump(safe_metrics, f, indent=4)

    logger.info(f"Metrics saved locally: {metrics_path}")

    return metrics_path
