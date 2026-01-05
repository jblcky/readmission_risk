import pandas as pd
from typing import Optional, List, Dict
from src.utils.logger import setup_logger


class DataCleaner:
    """
    Enterprise-grade cleaning module for Synthea datasets.

    Features:
        - Standardized date parsing
        - Missing value handling (numeric & categorical)
        - Column normalization and selection
        - Derived feature generation
        - Logging & error handling
        - Non-destructive transformations
    """

    def __init__(self, log_path: str = "synthea_logs/data_cleaner.log"):
        self.logger = setup_logger("DataCleaner", log_path)
        self.logger.info("DataCleaner initialized")

    # -------------------------------------------------------------------------
    # ------------------------ GENERIC UTILITIES ------------------------------
    # -------------------------------------------------------------------------

    @staticmethod
    def _parse_dates(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """Safely parse date columns."""
        for col in columns:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")
        return df

    @staticmethod
    def _strip_strings(df: pd.DataFrame) -> pd.DataFrame:
        """Trim whitespace from all string columns."""
        str_cols = df.select_dtypes(include=["object"]).columns
        df[str_cols] = df[str_cols].apply(lambda col: col.str.strip())
        return df

    @staticmethod
    def _fill_missing_numeric(df: pd.DataFrame, fill_value: float = 0) -> pd.DataFrame:
        """Fill missing numeric values with a default value."""
        num_cols = df.select_dtypes(include=["number"]).columns
        df[num_cols] = df[num_cols].fillna(fill_value)
        return df

    @staticmethod
    def _impute_categorical(df: pd.DataFrame, columns_fill_map: Dict[str, str]) -> pd.DataFrame:
        """
        Impute categorical columns with specified fill values.
        :param columns_fill_map: Dict[column_name, fill_value]
        """
        for col, fill_val in columns_fill_map.items():
            if col in df.columns:
                missing_count = df[col].isna().sum()
                if missing_count > 0:
                    df[col] = df[col].fillna(fill_val)
        return df

    @staticmethod
    def _standardize_id(df: pd.DataFrame, id_cols: List[str]) -> pd.DataFrame:
        """Ensure ID columns are lowercase, stripped strings."""
        for col in id_cols:
            if col in df.columns:
                df[col] = df[col].astype(str).str.lower().str.strip()
        return df

    # -------------------------------------------------------------------------
    # ------------------------ ENCOUNTER CLEANING -----------------------------
    # -------------------------------------------------------------------------

    def clean_encounters(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean encounter dataset for readmission risk modeling."""
        if df.empty:
            self.logger.warning("Encounter dataframe is empty. Skipping cleaning.")
            return df

        df = df.copy()
        self.logger.info(f"Starting encounter cleaning ({len(df)} rows)")

        try:
            # Drop unnecessary columns
            drop_cols = ['ORGANIZATION', 'PROVIDER', 'PAYER']
            df = df.drop(columns=[c for c in drop_cols if c in df.columns])

            # Trim strings
            df = self._strip_strings(df)

            # Parse date columns
            df = self._parse_dates(df, ["START", "STOP"])

            # Standardize IDs
            df = self._standardize_id(df, ["Id", "PATIENT"])

            # Impute categorical missing values
            df = self._impute_categorical(df, {
                "REASONCODE": "MISSING",
                "REASONDESCRIPTION": "No Description"
            })

            # Fill numeric missing
            df = self._fill_missing_numeric(df)

            # Derived features
            if "START" in df.columns and "STOP" in df.columns:
                df["LENGTH_OF_STAY"] = (df["STOP"] - df["START"]).dt.total_seconds() / (3600 * 24)
                df["LENGTH_OF_STAY"] = df["LENGTH_OF_STAY"].fillna(0)

            if "START" in df.columns:
                df["ENCOUNTER_YEAR"] = df["START"].dt.year

            self.logger.info("Encounter cleaning completed successfully")

        except Exception as e:
            self.logger.error(f"Error cleaning encounter data: {e}")

        return df

    # -------------------------------------------------------------------------
    # ------------------------ PATIENT CLEANING -------------------------------
    # -------------------------------------------------------------------------

    def clean_patients(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean patient dataset for readmission risk modeling."""
        if df.empty:
            self.logger.warning("Patient dataframe is empty. Skipping cleaning.")
            return df

        df = df.copy()
        self.logger.info(f"Starting patient cleaning ({len(df)} rows)")

        try:
            relevant_cols = [
                'Id', 'BIRTHDATE', 'DEATHDATE', 'MARITAL', 'RACE', 'ETHNICITY',
                'GENDER', 'HEALTHCARE_EXPENSES', 'HEALTHCARE_COVERAGE', 'INCOME'
            ]
            df = df[[c for c in relevant_cols if c in df.columns]]

            # Trim strings
            df = self._strip_strings(df)

            # Parse dates
            df = self._parse_dates(df, ["BIRTHDATE", "DEATHDATE"])

            # Standardize ID
            df = self._standardize_id(df, ["Id"])

            # Impute numeric missing
            df = self._fill_missing_numeric(df)

            # Impute categorical missing
            df = self._impute_categorical(df, {"MARITAL": "UNSPECIFIED"})

            # Standardize categorical text
            if "GENDER" in df.columns:
                df["GENDER"] = df["GENDER"].str.lower()
            if "RACE" in df.columns:
                df["RACE"] = df["RACE"].str.lower()

            # Derived features
            if "BIRTHDATE" in df.columns:
                df["AGE"] = ((pd.Timestamp.today() - df["BIRTHDATE"]).dt.days / 365.25).fillna(0).astype(int)
            df["IS_DEAD"] = df["DEATHDATE"].notna().astype(int)

            self.logger.info("Patient cleaning completed successfully")

        except Exception as e:
            self.logger.error(f"Error cleaning patient data: {e}")

        return df

    # -------------------------------------------------------------------------
    # ------------------------ CONDITION CLEANING -----------------------------
    # -------------------------------------------------------------------------

    # def clean_conditions(self, df: pd.DataFrame) -> pd.DataFrame:
    #     """Clean condition dataset."""
    #     if df.empty:
    #         self.logger.warning("Condition dataframe is empty. Skipping cleaning.")
    #         return df

    #     df = df.copy()
    #     self.logger.info(f"Starting condition cleaning ({len(df)} rows)")

    #     try:
    #         drop_cols = ["SYSTEM"]
    #         df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    #         # Trim strings
    #         df = self._strip_strings(df)

    #         # Parse dates
    #         df = self._parse_dates(df, ["START", "STOP"])

    #         # Standardize IDs
    #         df = self._standardize_id(df, ["PATIENT"])

    #         self.logger.info("Condition cleaning completed successfully")

    #     except Exception as e:
    #         self.logger.error(f"Error cleaning condition data: {e}")

    #     return df

    # -------------------------------------------------------------------------
    # ------------------------ FULL PIPELINE ---------------------------------
    # -------------------------------------------------------------------------

    def clean_all(self, encounter_df: pd.DataFrame, patient_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """
        Clean all datasets in one call.
        Returns dictionary with cleaned DataFrames.
        """
        return {
            "encounters": self.clean_encounters(encounter_df),
            "patients": self.clean_patients(patient_df)
            # "conditions": self.clean_conditions(condition_df)
        }
