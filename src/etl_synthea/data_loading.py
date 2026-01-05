import os
import pandas as pd
from typing import Optional, List, Dict

from src.utils.logger import setup_logger
from src.utils.config_loader import load_config


class DataLoader:
    """
    Enterprise-grade class for loading Synthea FHIR CSV datasets.

    Provides:
        - Centralized path resolution
        - Required column validation
        - Clean modular design for additional FHIR tables
        - Full logging for audit trail
    """

    def __init__(self, config_path: str = "config.yaml"):
        self.logger = setup_logger("DataLoader", "synthea_logs/data_loader.log")
        self.config = load_config(config_path)

        self.raw_path: str = self.config["synthea_data_paths"]["raw"]
        self.csv_files: Dict[str, str] = self.config["csv_files"]

        self.logger.info("DataLoader initialized successfully")

    # -------------------------------------------------------------------------
    # INTERNAL UTILITIES
    # -------------------------------------------------------------------------

    def _build_path(self, file_key: str) -> str:
        """
        Build full path for a given CSV key from config.
        """
        if file_key not in self.csv_files:
            raise KeyError(f"CSV key '{file_key}' not found in config['csv_files']")

        full_path = os.path.join(self.raw_path, self.csv_files[file_key])
        self.logger.debug(f"Resolved path for '{file_key}': {full_path}")
        return full_path

    def _validate_columns(self, df: pd.DataFrame, expected: List[str], file_path: str):
        """
        Validate that expected columns exist in the DataFrame.
        """
        missing = [col for col in expected if col not in df.columns]
        if missing:
            self.logger.warning(
                f"Missing columns in {file_path}: {missing}"
            )

    # -------------------------------------------------------------------------
    # GENERIC LOADER
    # -------------------------------------------------------------------------

    def _load_table(self, key: str, expected_columns: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Generic CSV loader used by all table-specific loaders.
        """
        file_path = self._build_path(key)

        if not os.path.exists(file_path):
            self.logger.error(f"CSV not found: {file_path}")
            return pd.DataFrame()

        try:
            df = pd.read_csv(file_path)
            self.logger.info(f"Loaded {len(df)} rows from {file_path}")
        except Exception as e:
            self.logger.error(f"Error loading {file_path}: {e}")
            return pd.DataFrame()

        if expected_columns:
            self._validate_columns(df, expected_columns, file_path)

        return df

    # -------------------------------------------------------------------------
    # TABLE-SPECIFIC LOADERS
    # -------------------------------------------------------------------------

    def load_encounter_data(self) -> pd.DataFrame:
        expected_cols = [
            "Id", "START", "STOP", "PATIENT", "ORGANIZATION", "PROVIDER",
            "PAYER", "ENCOUNTERCLASS", "CODE", "DESCRIPTION",
            "BASE_ENCOUNTER_COST", "TOTAL_CLAIM_COST", "PAYER_COVERAGE",
            "REASONCODE", "REASONDESCRIPTION"
        ]
        return self._load_table("encounter", expected_columns=expected_cols)

    def load_patient_data(self) -> pd.DataFrame:
        expected_cols = [
            "Id", "BIRTHDATE", "DEATHDATE", "SSN", "DRIVERS", "PASSPORT",
            "PREFIX", "FIRST", "MIDDLE", "LAST", "SUFFIX", "MAIDEN",
            "MARITAL", "RACE", "ETHNICITY", "GENDER", "BIRTHPLACE",
            "ADDRESS", "CITY", "STATE", "COUNTY", "FIPS", "ZIP", "LAT",
            "LON", "HEALTHCARE_EXPENSES", "HEALTHCARE_COVERAGE", "INCOME"
        ]
        return self._load_table("patient", expected_columns=expected_cols)

    # def load_condition_data(self) -> pd.DataFrame:
    #     expected_cols = [
    #         'START', 'STOP', 'PATIENT', 'ENCOUNTER', 'SYSTEM', 'CODE',
    #         'DESCRIPTION'
    #     ]
    #     return self._load_table("condition", expected_columns=expected_cols)


# -------------------------------------------------------------------------
# COMMAND-LINE ENTRY POINT
# -------------------------------------------------------------------------

if __name__ == "__main__":
    loader = DataLoader("config.yaml")

    encounter_df = loader.load_encounter_data()
    loader.logger.info(f"Encounter rows loaded: {len(encounter_df)}")

    patient_df = loader.load_patient_data()
    loader.logger.info(f"Patient rows loaded: {len(patient_df)}")

    # condition_df = loader.load_condition_data()
    # loader.logger.info(f"Condition rows loaded: {len(condition_df)}")

    if encounter_df.empty or patient_df.empty:
        loader.logger.warning("One or more tables are empty!")
    else:
        loader.logger.info("All dataset tables loaded successfully")
