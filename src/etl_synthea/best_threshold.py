# src/models/evaluate_best_threshold.py

import numpy as np
from typing import Tuple, Dict, Any

from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    roc_auc_score, confusion_matrix
)

from src.utils.logger import setup_logger

logger = setup_logger("BestThresholdMaxF1", "synthea_logs/best_threshold_f1_max.log")


def find_best_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    step: float = 0.01
) -> Tuple[float, Dict[str, Any]]:
    """
    Identify the optimal decision threshold for binary classification based on F1 score.

    Parameters
    ----------
    y_true : np.ndarray
        Ground truth binary labels.
    y_proba : np.ndarray
        Probability predictions from the model.
    step : float, optional
        Granularity for threshold search, by default 0.01.

    Returns
    -------
    Tuple[float, Dict[str, Any]]
        - Best threshold (float)
        - Associated metrics dictionary (F1, accuracy, recall, precision, ROC-AUC, confusion matrix)
    """
    # -----------------------------
    # Input validation
    # -----------------------------
    if not isinstance(y_true, np.ndarray) or not isinstance(y_proba, np.ndarray):
        logger.error("Inputs y_true and y_proba must be numpy arrays.")
        raise TypeError("y_true and y_proba must be numpy arrays.")

    if len(y_true) != len(y_proba):
        logger.error(f"Length mismatch: y_true({len(y_true)}) vs y_proba({len(y_proba)})")
        raise ValueError("y_true and y_proba must have equal length.")

    if step <= 0 or step > 1:
        logger.error(f"Invalid step size {step}. Must be between 0 < step ≤ 1.")
        raise ValueError("step must be between 0 < step ≤ 1.")

    logger.info(
        f"Starting threshold evaluation: total_samples={len(y_true)}, step={step}"
    )

    # -----------------------------
    # Initialize search space
    # -----------------------------
    thresholds = np.arange(0, 1 + step, step)
    best_f1 = -1.0
    best_threshold = 0.5
    best_metrics: Dict[str, Any] = {}

    roc_auc = roc_auc_score(y_true, y_proba)

    # -----------------------------
    # Threshold scanning loop
    # -----------------------------
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        current_f1 = f1_score(y_true, y_pred, zero_division=0)

        if current_f1 > best_f1:
            best_f1 = current_f1
            best_threshold = float(t)

            best_metrics = {
                "threshold": float(t),
                "f1": float(current_f1),
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "roc_auc": float(roc_auc),
                "confusion_matrix": confusion_matrix(y_true, y_pred).tolist()
            }

            logger.debug(
                f"New best threshold={t:.2f} | "
                f"F1={current_f1:.4f} | Acc={best_metrics['accuracy']:.4f} | "
                f"Prec={best_metrics['precision']:.4f} | Rec={best_metrics['recall']:.4f}"
            )

    # -----------------------------
    # Summary logging
    # -----------------------------
    logger.info(
        f"Best threshold={best_threshold:.2f} | Best F1={best_f1:.4f}"
    )

    logger.info(f"Best metrics summary: {best_metrics}")

    return best_threshold, best_metrics
