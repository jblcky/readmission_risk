import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve

def plot_pr_curves_with_best_f1(
    y_true: np.ndarray,
    models: dict
):
    """
    Plot Precision–Recall curves for multiple models on the same plot,
    highlighting each model's best F1 score point.

    Args:
        y_true (np.ndarray): Ground truth binary labels
        models (dict): Dictionary of model configs:
            {
                "Logistic": y_proba_log,
                "XGBoost": y_proba_xgb
            }
    """
    plt.figure(figsize=(12, 7))

    results = {}

    for model_name, y_proba in models.items():
        # -----------------------------
        # Compute PR curve
        # -----------------------------
        precision, recall, thresholds = precision_recall_curve(y_true, y_proba)

        f1_scores = (2 * precision * recall) / (precision + recall + 1e-12)
        best_idx = np.argmax(f1_scores)

        best_f1 = f1_scores[best_idx]
        best_precision = precision[best_idx]
        best_recall = recall[best_idx]
        best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 1.0

        results[model_name] = {
            "best_f1": best_f1,
            "best_precision": best_precision,
            "best_recall": best_recall,
            "best_threshold": best_threshold
        }

        # -----------------------------
        # Plot PR curve
        # -----------------------------
        plt.plot(
            recall,
            precision,
            linewidth=2,
            label=f"{model_name} (Best F1={best_f1:.3f})"
        )

        # Mark best F1 point
        plt.scatter(
            best_recall,
            best_precision,
            s=80,
            zorder=5
        )

        plt.annotate(
            f"F1={best_f1:.3f}\nP={best_precision:.2f}\nR={best_recall:.2f}",
            xy=(best_recall, best_precision),
            xytext=(best_recall + 0.03, best_precision - 0.05),
            arrowprops=dict(arrowstyle="->"),
            fontsize=9
        )

    # -----------------------------
    # Plot formatting
    # -----------------------------
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision–Recall Curve Comparison")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    return results
