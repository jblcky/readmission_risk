import numpy as np
from typing import Dict, Any, Tuple
from statsmodels.stats.contingency_tables import mcnemar
from src.etl_synthea.best_threshold import find_best_threshold


def run_mcnemar_test(
    y_true: np.ndarray,
    y_proba_model_a: np.ndarray,
    y_proba_model_b: np.ndarray,
    model_a_name: str = "model_a",
    model_b_name: str = "model_b",
    threshold_strategy: str = "best"
) -> Dict[str, Any]:
    """
    Run McNemar's test to compare two binary classifiers.
    Is the improvement real or just noise

    Args:
        y_true (np.ndarray): Ground truth labels (0/1)
        y_proba_model_a (np.ndarray): Predicted probabilities for model A
        y_proba_model_b (np.ndarray): Predicted probabilities for model B
        model_a_name (str): Name of model A
        model_b_name (str): Name of model B
        threshold_strategy (str):
            - "best": use best threshold per model (recommended)
            - "fixed": use threshold=0.5 for both models

    Returns:
        Dict[str, Any]: McNemar results including contingency table and thresholds
    """

    # -----------------------------
    # Input validation
    # -----------------------------
    if not isinstance(y_true, np.ndarray):
        raise TypeError("y_true must be a numpy array")

    if len(y_true) == 0:
        raise ValueError("y_true is empty")

    if len(y_true) != len(y_proba_model_a) or len(y_true) != len(y_proba_model_b):
        raise ValueError("Input arrays must have the same length")

    if threshold_strategy not in {"best", "fixed"}:
        raise ValueError("threshold_strategy must be 'best' or 'fixed'")

    # -----------------------------
    # Threshold selection
    # -----------------------------
    if threshold_strategy == "best":
        t_a, metrics_a = find_best_threshold(y_true, y_proba_model_a)
        t_b, metrics_b = find_best_threshold(y_true, y_proba_model_b)
    else:
        t_a = t_b = 0.5
        metrics_a = metrics_b = None

    # -----------------------------
    # Final predictions
    # -----------------------------
    y_pred_a = (y_proba_model_a >= t_a).astype(int)
    y_pred_b = (y_proba_model_b >= t_b).astype(int)

    # -----------------------------
    # McNemar contingency table
    # -----------------------------
    a_correct = (y_pred_a == y_true)
    b_correct = (y_pred_b == y_true)

    table = np.array([
        [np.sum(a_correct & b_correct),
         np.sum(a_correct & ~b_correct)],
        [np.sum(~a_correct & b_correct),
         np.sum(~a_correct & ~b_correct)]
    ])

    # -----------------------------
    # McNemar test
    # -----------------------------
    test_result = mcnemar(table, exact=True)

    # -----------------------------
    # Package results
    # -----------------------------
    return {
        "model_a": model_a_name,
        "model_b": model_b_name,
        "threshold_strategy": threshold_strategy,
        "thresholds": {
            model_a_name: t_a,
            model_b_name: t_b
        },
        "metrics_at_best_threshold": {
            model_a_name: metrics_a,
            model_b_name: metrics_b
        },
        "contingency_table": {
            "both_correct": int(table[0, 0]),
            f"{model_a_name}_correct_{model_b_name}_wrong": int(table[0, 1]),
            f"{model_a_name}_wrong_{model_b_name}_correct": int(table[1, 0]),
            "both_wrong": int(table[1, 1])
        },
        "mcnemar_statistic": test_result.statistic,
        "p_value": test_result.pvalue
    }
