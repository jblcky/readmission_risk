import numpy as np
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
from typing import Dict, Any


class CalibrationEvaluator:
    """
    Evaluate and visualize probability calibration for binary classifiers.
    """

    def __init__(self, y_true: np.ndarray, n_bins: int = 10):
        """
        Args:
            y_true (np.ndarray): True labels (0/1)
            n_bins (int): Number of bins for calibration curve and ECE
        """
        if not isinstance(y_true, np.ndarray):
            raise TypeError("y_true must be a numpy array")
        self.y_true = y_true
        self.n_bins = n_bins

    def plot_curve(
            self,
            y_proba_dict: Dict[str, np.ndarray],
            save_path: str,
            figsize=(8, 8)
        ):
        """
        Plot calibration curves for multiple models.

        Args:
            y_proba_dict (dict): {'model_name': probabilities}
            figsize (tuple): Figure size
        """
        plt.figure(figsize=figsize)
        for label, y_proba in y_proba_dict.items():
            prob_true, prob_pred = calibration_curve(
                self.y_true, y_proba, n_bins=self.n_bins, strategy="uniform"
            )
            plt.plot(prob_pred, prob_true, marker="o", label=label)

        plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect Calibration")
        plt.xlabel("Predicted probability")
        plt.ylabel("Observed frequency")
        plt.title("Calibration Curve")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()

    def brier_score(self, y_proba: np.ndarray) -> float:
        """
        Compute Brier score.

        Args:
            y_proba (np.ndarray): Predicted probabilities

        Returns:
            float: Brier score
        """
        return brier_score_loss(self.y_true, y_proba)

    def expected_calibration_error(self, y_proba: np.ndarray) -> float:
        """
        Compute Expected Calibration Error (ECE).

        Args:
            y_proba (np.ndarray): Predicted probabilities

        Returns:
            float: ECE
        """
        bins = np.linspace(0, 1, self.n_bins + 1)
        bin_ids = np.digitize(y_proba, bins) - 1

        ece = 0.0
        for i in range(self.n_bins):
            mask = bin_ids == i
            if np.any(mask):
                bin_acc = np.mean(self.y_true[mask])
                bin_conf = np.mean(y_proba[mask])
                ece += np.abs(bin_acc - bin_conf) * np.sum(mask) / len(self.y_true)
        return ece

    def evaluate(self, y_proba_dict: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
        """
        Compute Brier score and ECE for multiple models.

        Args:
            y_proba_dict (dict): {'model_name': probabilities}

        Returns:
            dict: {'model_name': {'brier': value, 'ece': value}}
        """
        results = {}
        for label, y_proba in y_proba_dict.items():
            results[label] = {
                "brier": self.brier_score(y_proba),
                "ece": self.expected_calibration_error(y_proba)
            }
        return results
