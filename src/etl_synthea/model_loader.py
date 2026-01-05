# src/models/model_loader.py

import os
import joblib
from typing import Any, List

from src.utils.config_loader import load_config
from src.utils.logger import setup_logger

# -----------------------------
# Global config & logger
# -----------------------------
config = load_config("config.yaml")
logger = setup_logger("ModelLoader", "synthea_logs/model_loader.log")
models_dir = config["artifacts"]["models_dir"]


def _find_latest_model(prefix: str) -> str:
    """
    Find the latest model file in models_dir matching prefix.

    Args:
        prefix (str): Filename prefix (e.g. 'logistic', 'xgb')

    Returns:
        str: Full path to latest model file

    Raises:
        FileNotFoundError: If no matching model is found
    """
    logger.info(f"Searching for latest model with prefix: {prefix}")

    matching_files: List[str] = [
        f for f in os.listdir(models_dir)
        if f.startswith(prefix) and f.endswith(".pkl")
    ]

    if not matching_files:
        logger.error(f"No models found with prefix '{prefix}' in {models_dir}")
        raise FileNotFoundError(
            f"No model found with prefix '{prefix}' in {models_dir}"
        )

    matching_files.sort()
    latest_model = matching_files[-1]

    logger.info(f"Latest model found: {latest_model}")
    return os.path.join(models_dir, latest_model)


def load_latest_logistic_model() -> Any:
    """
    Load the latest Logistic Regression model.
    """
    model_path = _find_latest_model(prefix="logistic")
    return _load_model_from_path(model_path)


def load_latest_xgb_model() -> Any:
    """
    Load the latest XGBoost model.
    """
    model_path = _find_latest_model(prefix="xgb")
    return _load_model_from_path(model_path)


def _load_model_from_path(model_path: str) -> Any:
    """
    Load a model safely from a given path.
    """
    try:
        logger.info(f"Loading model from {model_path}")
        model = joblib.load(model_path)
        logger.info("Model loaded successfully")
        return model

    except Exception as e:
        logger.exception(f"Failed to load model at {model_path}")
        raise RuntimeError(f"Error loading model at {model_path}") from e
