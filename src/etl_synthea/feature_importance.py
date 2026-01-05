"""
Enterprise-Grade Feature Importance Utility

Supports:
- Linear models with coef_ (LogisticRegression, LinearSVC, etc.)
- Tree-based models with feature_importances_ (XGBoost, RF, GBM)
- Generic models via permutation importance (optional fallback)

Outputs:
- Ordered dataframe of feature importances
- Metrics saved as: CSV, JSON
- Bar plot in PNG format
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance

from src.utils.logger import setup_logger


class FeatureImportanceExtractor:
    """
    Modular class for extracting feature importance across different model types.
    """

    def __init__(self, model, feature_names, logger_name="FeatureImportance"):
        self.model = model
        self.feature_names = feature_names
        self.logger = setup_logger(logger_name, "synthea_logs/feature_importance.log")

    # -----------------------------------------------------------
    # Strategy 1: Linear models (coef_)
    # -----------------------------------------------------------
    def _extract_linear_importance(self):
        coef = getattr(self.model, "coef_", None)
        if coef is None:
            return None

        if np.any(np.abs(coef) > 10):
            self.logger.warning(
                "Large coefficient magnitudes detected. "
                "Features may be scaled. Interpret odds ratios carefully."
            )

        coef = coef.ravel()
        return pd.DataFrame({
            "feature": self.feature_names,
            "importance": np.abs(coef),
            "raw_coef": coef,
            "odds_ratio": np.exp(coef)
        })

    # -----------------------------------------------------------
    # Strategy 2: Tree-based models (feature_importances_)
    # -----------------------------------------------------------
    def _extract_tree_importance(self):
        fi = getattr(self.model, "feature_importances_", None)
        if fi is None:
            return None

        return pd.DataFrame({
            "feature": self.feature_names,
            "importance": fi
        })

    # -----------------------------------------------------------
    # Strategy 3: Permutation Importance (slowest—optional)
    # -----------------------------------------------------------
    def _extract_permutation_importance(self, X_val, y_val, n_repeats=5):
        self.logger.info("Running permutation importance (CPU-intensive)")
        result = permutation_importance(
            self.model, X_val, y_val, n_repeats=n_repeats, random_state=42
        )

        return pd.DataFrame({
            "feature": self.feature_names,
            "importance": result.importances_mean
        })

    # -----------------------------------------------------------
    # Main API
    # -----------------------------------------------------------
    def extract(self, X_val=None, y_val=None, use_permutation=False):
        """
        Extract feature importance using best available strategy.
        """

        self.logger.info("Extracting feature importance")

        # 1. Try linear coef_
        fi = self._extract_linear_importance()
        if fi is not None:
            strategy = "linear_coef"
        else:
            # 2. Try tree-based
            fi = self._extract_tree_importance()
            if fi is not None:
                strategy = "tree_importance"
            else:
                # 3. Last resort: permutation
                if not use_permutation:
                    raise RuntimeError(
                        "Model has no coef_ or feature_importances_. "
                        "Enable use_permutation=True to compute permutation importance."
                    )
                if X_val is None or y_val is None:
                    raise ValueError("X_val and y_val are required for permutation importance.")

                fi = self._extract_permutation_importance(X_val, y_val)
                strategy = "permutation_importance"

        fi = fi.sort_values("importance", ascending=False).reset_index(drop=True)

        self.logger.info(f"Feature importance extracted using: {strategy}")
        return fi, strategy

    # -----------------------------------------------------------
    # Save outputs
    # -----------------------------------------------------------
    def save(self, fi_df, output_dir, model_name):
        """
        Save:
        - CSV
        - JSON
        - PNG plot
        """

        os.makedirs(output_dir, exist_ok=True)

        csv_path = os.path.join(output_dir, f"{model_name}_feature_importance.csv")
        json_path = os.path.join(output_dir, f"{model_name}_feature_importance.json")
        png_path = os.path.join(output_dir, f"{model_name}_feature_importance.png")

        # CSV
        fi_df.to_csv(csv_path, index=False)

        # JSON
        fi_df.to_json(json_path, orient="records", indent=4)

        top_k = 15
        fi_plot = fi_df.head(top_k)

        # Plot
        plt.figure(figsize=(10, 14))
        plt.barh(fi_plot["feature"], fi_plot["importance"])
        plt.gca().invert_yaxis()
        plt.title(f"Feature Importance – {model_name}")
        plt.xlabel("Importance Score")
        plt.tight_layout()
        plt.savefig(png_path)
        plt.close()

        self.logger.info("Feature importance artifacts saved", extra={
            "csv": csv_path,
            "json": json_path,
            "png": png_path
        })

        return {
            "csv": csv_path,
            "json": json_path,
            "png": png_path
        }
