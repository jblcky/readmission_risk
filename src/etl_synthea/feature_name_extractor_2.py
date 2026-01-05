# src/features/feature_name_exporter.py

import os
import json
import pandas as pd
import joblib
import logging
from typing import Dict, List
from datetime import datetime

from src.utils.logger import setup_logger


class FeatureNameExporter:
    """
    Extracts and exports final feature names from the preprocessing pipeline
    (OneHotEncoder, TargetEncoder, BinaryEncoder, Scalers).
    """

    def __init__(
        self,
        pipeline_path: str,
        raw_feature_config: Dict[str, List[str]],
        output_dir: str = "./synthea_logs",
        logger_name: str = "FeatureNameExporter",
        log_file: str = "feature_name_exporter.log"
    ):
        self.pipeline_path = pipeline_path
        self.raw_config = raw_feature_config
        self.output_dir = output_dir
        self.pipeline = None

        os.makedirs(self.output_dir, exist_ok=True)

        # ------------------------------------------------------------------
        # Logging via setup_logger (same pattern as your training module)
        # ------------------------------------------------------------------
        log_path = os.path.join(self.output_dir, log_file)
        self.logger = setup_logger(logger_name, log_path)
        self.logger.info("FeatureNameExporter initialized")

    # ----------------------------------------------------------------------
    # Load trained encoder+scaler pipeline
    # ----------------------------------------------------------------------
    def load_pipeline(self):
        if not os.path.exists(self.pipeline_path):
            msg = f"Pipeline not found at: {self.pipeline_path}"
            self.logger.error(msg)
            raise FileNotFoundError(msg)

        self.pipeline = joblib.load(self.pipeline_path)
        self.logger.info("Loaded preprocessing pipeline")

    # ----------------------------------------------------------------------
    # Extract final model-ready feature names (in order)
    # ----------------------------------------------------------------------
    def extract_feature_names(self) -> List[str]:
        if self.pipeline is None:
            self.load_pipeline()

        self.logger.info("Extracting feature names from pipeline")

        # Pipeline is assumed to be a ColumnTransformer (saved earlier)
        column_transformer = self.pipeline
        final_feature_names = []

        for name, transformer, cols in column_transformer.transformers_:
            if transformer == "drop":
                continue

            self.logger.info(f"Processing transformer: {name} | cols={cols}")

            # 1. Preferred method: sklearn transformers with get_feature_names_out()
            if hasattr(transformer, "get_feature_names_out"):
                try:
                    feature_names = transformer.get_feature_names_out(cols)
                    final_feature_names.extend(feature_names.tolist())
                except Exception as e:
                    self.logger.warning(
                        f"Transformer {name} failed get_feature_names_out: {e}. "
                        f"Using raw column names."
                    )
                    final_feature_names.extend(cols)

            # 2. Some custom transformers may expose columns_ attribute
            elif hasattr(transformer, "columns_"):
                final_feature_names.extend(list(transformer.columns_))

            # 3. Fallback: return original column names
            else:
                self.logger.warning(
                    f"Transformer {name} has no feature naming capability. Using input cols."
                )
                final_feature_names.extend(cols)

        self.logger.info(f"Extracted {len(final_feature_names)} final features")
        return final_feature_names

    # ----------------------------------------------------------------------
    # Export feature map to JSON + CSV
    # ----------------------------------------------------------------------
    def export_feature_map(self, feature_names: List[str]) -> Dict[str, str]:
        """Returns index -> feature_name mapping."""
        mapping = {idx: name for idx, name in enumerate(feature_names)}

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_path = os.path.join(self.output_dir, f"feature_map_{timestamp}.json")
        csv_path = os.path.join(self.output_dir, f"feature_map_{timestamp}.csv")

        with open(json_path, "w") as f:
            json.dump(mapping, f, indent=4)

        df = pd.DataFrame({
            "index": list(mapping.keys()),
            "feature_name": list(mapping.values())
        })
        df.to_csv(csv_path, index=False)

        self.logger.info(f"Exported feature map to {json_path} and {csv_path}")
        return mapping


# ----------------------------------------------------------------------
# Convenience builder
# ----------------------------------------------------------------------
def build_feature_name_exporter(
    pipeline_path: str,
    output_dir: str = "artifacts/feature_names"
) -> FeatureNameExporter:

    raw_feature_config = {
        "drop_cols": [
            "Id", "PATIENT", "START", "STOP", "BIRTHDATE", "DEATHDATE",
            "CODE", "DESCRIPTION", "HEALTHCARE_COVERAGE", "IS_DEAD"
        ],
        "onehot_cols": [
            "ENCOUNTERCLASS", "REASONCODE", "REASONDESCRIPTION",
            "MARITAL", "RACE", "GENDER"
        ],
        "target_encode_col": ["PAYER_COVERAGE"],
        "binary_encode_col": ["ETHNICITY"],
        "scale_cols": [
            "BASE_ENCOUNTER_COST", "TOTAL_CLAIM_COST",
            "INCOME", "AGE", "ADMISSION_FREQ", "ELIXHAUSER_SCORE"
        ],
        "log_scale_cols": [
            "LENGTH_OF_STAY", "HEALTHCARE_EXPENSES", "TSLA_DAYS"
        ],
    }

    return FeatureNameExporter(
        pipeline_path=pipeline_path,
        raw_feature_config=raw_feature_config,
        output_dir=output_dir,
        logger_name="FeatureNameExporter",
        log_file="feature_name_exporter.log"
    )
