# src/etl_synthea/feature_name_extractor.py
import pandas as pd
from typing import List, Dict, Optional
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from src.utils.logger import setup_logger

class FeatureNameExtractor:
    """
    Extracts human-readable feature names from a fitted preprocessing pipeline.
    Supports ColumnTransformer + custom transformers.
    Can map transformed features back to original columns.
    """
    def __init__(self, pipeline: Pipeline):
        self.logger = setup_logger("FeatureNameExtractor", "synthea_logs/feature_name_extractor.log")
        self.pipeline = pipeline
        self._feature_names: Optional[List[str]] = None
        self._feature_map: Optional[Dict[str, str]] = None
        self.logger.info("FeatureNameExtractor initialized")

    def extract_feature_names(self, input_columns: List[str]) -> List[str]:
        """
        Extract transformed feature names from ColumnTransformer.
        Falls back to f_0, f_1, ... if extraction fails.
        """
        try:
            ct: ColumnTransformer = self.pipeline.named_steps["column_transform"]
            feature_names = ct.get_feature_names_out(input_columns)
            self._feature_names = list(feature_names)
            self.logger.info("Feature names extracted successfully", extra={"n_features": len(self._feature_names)})
        except Exception:
            # fallback
            transformed_array = self.pipeline.transform(pd.DataFrame(columns=input_columns))
            self._feature_names = [f"f_{i}" for i in range(transformed_array.shape[1])]
            self.logger.warning("Failed to get feature names from ColumnTransformer; fallback to f_0..f_n")

        return self._feature_names

    def create_feature_map(self) -> Dict[str, str]:
        """
        Maps transformed feature names to original columns.
        For one-hot encoders, the mapping will be to original column names.
        """
        if self._feature_names is None:
            raise RuntimeError("Feature names not extracted yet. Call extract_feature_names() first.")

        feature_map = {}
        for f in self._feature_names:
            if "__" in f:
                # format: transformer__originalcolumn[_value]
                parts = f.split("__", 1)
                if len(parts) == 2:
                    transformer, rest = parts
                    original_col = rest.split("_")[0] if transformer == "onehot" else rest
                    feature_map[f] = original_col
                else:
                    feature_map[f] = f
            else:
                feature_map[f] = f
        self._feature_map = feature_map
        self.logger.info("Feature map created", extra={"n_features": len(feature_map)})
        return self._feature_map

    def get_feature_names(self) -> List[str]:
        if self._feature_names is None:
            raise RuntimeError("Feature names not extracted yet.")
        return self._feature_names

    def get_feature_map(self) -> Dict[str, str]:
        if self._feature_map is None:
            raise RuntimeError("Feature map not created yet. Call create_feature_map() first.")
        return self._feature_map

    def save_feature_map(self, path: str):
        """
        Save feature map to disk as CSV for reference.
        """
        if self._feature_map is None:
            raise RuntimeError("Feature map not created yet.")
        df = pd.DataFrame(list(self._feature_map.items()), columns=["transformed_feature", "original_column"])
        df.to_csv(path, index=False)
        self.logger.info(f"Feature map saved to {path}")
