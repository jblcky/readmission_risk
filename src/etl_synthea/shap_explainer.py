# src/explainability/shap_explainer.py

import os
import json
import shap
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Dict, Any

from src.utils.logger import setup_logger


@dataclass
class SHAPConfig:
    output_dir: str = "./outputs/metrics"
    explainer_type: str = "tree"   # tree | auto | kernel
    max_display: int = 25
    save_plots: bool = True
    save_values: bool = True


class SHAPExplainability:
    """
    Enterprise-grade SHAP module optimized for XGBoost / tree models.

    Features:
    - Fast SHAP computation using TreeExplainer
    - Saves global feature importance plots
    - Optional sample-level local explanations
    - Modular, config-driven, clean logging
    """

    def __init__(
        self,
        model,
        feature_names: list,
        config: Optional[SHAPConfig] = None,
        logger=None
    ):
        self.model = model
        self.feature_names = feature_names
        self.config = config or SHAPConfig()
        self.logger = logger or setup_logger("SHAPExplainability", "synthea_logs/shap.log")

        os.makedirs(self.config.output_dir, exist_ok=True)
        self.logger.info("Initialized SHAP explainability module")

    # -------------------------------------------------------- #
    # 1. Build Explainer (Optimized for Tree Models)
    # -------------------------------------------------------- #
    def _get_explainer(self):
        if self.config.explainer_type == "tree":
            self.logger.info("Initializing TreeExplainer (fast for XGBoost)")
            return shap.TreeExplainer(self.model)

        if self.config.explainer_type == "auto":
            self.logger.info("Initializing AutoExplainer")
            return shap.Explainer(self.model)

        if self.config.explainer_type == "kernel":
            self.logger.info("Initializing KernelExplainer (slow)")
            raise NotImplementedError("KernelExplainer is intentionally disabled for performance reasons")

        raise ValueError(f"Unsupported explainer type: {self.config.explainer_type}")

    # -------------------------------------------------------- #
    # 2. Compute SHAP Values
    # -------------------------------------------------------- #
    def compute_shap_values(self, X: pd.DataFrame):
        self.logger.info("Computing SHAP values")
        explainer = self._get_explainer()
        shap_values = explainer(X)
        self.logger.info("SHAP computation complete")
        return shap_values

    # -------------------------------------------------------- #
    # 3. Save SHAP Values (optional)
    # -------------------------------------------------------- #
    def _save_shap_arrays(self, shap_values, suffix: str):
        if not self.config.save_values:
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_path = os.path.join(self.config.output_dir, f"shap_values_{suffix}_{timestamp}.pkl")

        joblib.dump(shap_values, file_path)
        self.logger.info(f"Saved SHAP values: {file_path}")

    # -------------------------------------------------------- #
    # 4. Global Explainability: Feature Importance
    # -------------------------------------------------------- #
    def plot_global_feature_importance(self, shap_values, save_name="global_feature_importance"):
        self.logger.info("Generating global SHAP feature importance plot")

        plt.figure(figsize=(12, 8))
        shap.summary_plot(
            shap_values.values,
            features=shap_values.data,
            feature_names=self.feature_names,
            show=False,
            max_display=self.config.max_display
        )

        if self.config.save_plots:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            file_path = os.path.join(self.config.output_dir, f"{save_name}_{timestamp}.png")
            plt.savefig(file_path, bbox_inches="tight")
            self.logger.info(f"Saved global feature importance plot: {file_path}")

        plt.close()
        return file_path

    # -------------------------------------------------------- #
    # 5. Local Explainability for 1 sample
    # -------------------------------------------------------- #
    def plot_local_explanation(self, shap_values, sample_idx: int, save_name="local_explanation"):
        self.logger.info(f"Generating local SHAP explanation for sample {sample_idx}")

        plt.figure(figsize=(12, 6))
        shap.plots.waterfall(
            shap_values[sample_idx],
            max_display=self.config.max_display,
            show=False
        )

        if self.config.save_plots:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            file_path = os.path.join(self.config.output_dir, f"{save_name}_{sample_idx}_{timestamp}.png")
            plt.savefig(file_path, bbox_inches="tight")
            self.logger.info(f"Saved local explanation plot: {file_path}")

        plt.close()

    # -------------------------------------------------------- #
    # 6. End-to-End Driver
    # -------------------------------------------------------- #
    def explain(
        self,
        X: pd.DataFrame,
        local_sample_idx: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Computes SHAP values + saves global plot + optional local plot.

        Returns dictionary paths to all created artifacts.
        """
        self.logger.info("Running complete SHAP explainability workflow")

        shap_values = self.compute_shap_values(X)
        self._save_shap_arrays(shap_values, suffix="global")

        # Global importance
        global_plot_path = self.plot_global_feature_importance(shap_values)

        results = {
            "shap_global_saved": True,
            "global_plot_path": global_plot_path,
        }

        # Local explanation (optional)
        if local_sample_idx is not None:
            self.plot_local_explanation(shap_values, sample_idx=local_sample_idx)
            results["local_sample"] = local_sample_idx

        self.logger.info("SHAP explainability workflow completed successfully")
        return results
