import os
from datetime import datetime
import joblib
import logging
import mlflow

from src.utils.logger import setup_logger
from src.utils.config_loader import load_config

# -----------------------------
# Logger Setup
# -----------------------------
logger = setup_logger("SavePreprocessor", "synthea_logs/save_preprocessor.log")
config = load_config("config.yaml")

# -----------------------------
# Function to save preprocessor
# -----------------------------
def save_preprocessor(
    preprocessor,
    save_dir: str = config["artifacts"]["preprocessor_dir"],
    base_filename: str = "feature_preprocessor",
    timestamp: bool = True
) -> str:
    """
    Save a fitted preprocessor (scikit-learn pipeline or custom) to disk using joblib.

    Args:
        preprocessor: Fitted preprocessor object.
        save_dir (str): Directory where to save the preprocessor.
        base_filename (str): Base filename without extension.
        timestamp (bool): If True, append timestamp to filename.

    Returns:
        str: Full path to the saved preprocessor file.
    """
    try:
        # Ensure output directory exists
        os.makedirs(save_dir, exist_ok=True)

        # Append timestamp if required
        ts = datetime.now().strftime("%Y%m%d_%H%M%S") if timestamp else ""
        filename = f"{base_filename}_{ts}.joblib" if ts else f"{base_filename}.joblib"
        save_path = os.path.join(save_dir, filename)

        # Save preprocessor
        joblib.dump(preprocessor, save_path)
        logger.info(f"Preprocessor saved successfully at {save_path}")

        return save_path

    except Exception as e:
        logger.exception(f"Failed to save preprocessor: {e}")
        raise
