# file: src/feature_engineering/encounter_patient_preprocessing.py

import pandas as pd
from pandas.api.types import is_datetime64_any_dtype
from typing import Optional
from src.utils.logger import setup_logger


class EncounterPatientPreprocessor:
    """
    Enterprise-grade preprocessing for encounter and patient datasets:

    Features:
        - Merge datasets
        - Create N-day readmission target
        - Validation and logging built-in
    """

    def __init__(self, log_path: str = "synthea_logs/preprocessing.log"):
        self.logger = setup_logger("EncounterPatientPreprocessor", log_path)
        self.logger.info("EncounterPatientPreprocessor initialized")

    # ----------------------------
    # VALIDATION UTILITIES
    # ----------------------------
    @staticmethod
    def _validate_dataframe(df: pd.DataFrame, required_columns: list[str], df_name: str):
        missing_cols = [col for col in required_columns if col not in df.columns]
        if missing_cols:
            raise ValueError(f"{df_name} is missing required columns: {missing_cols}")

    @staticmethod
    def _validate_datetime(df: pd.DataFrame, columns: list[str]):
        for col in columns:
            if not is_datetime64_any_dtype(df[col]):
                raise TypeError(f"Column '{col}' must be datetime type")

    # ----------------------------
    # MERGE ENCOUNTER + PATIENT
    # ----------------------------
    def merge_encounter_patient(
        self,
        encounter_df: pd.DataFrame,
        patient_df: pd.DataFrame,
        patient_id_col: str = "Id"
    ) -> pd.DataFrame:
        """
        Merge encounter and patient datasets on patient ID.

        Args:
            encounter_df: Encounter dataframe
            patient_df: Patient dataframe
            patient_id_col: Column name in patient_df representing patient ID

        Returns:
            Merged dataframe
        """
        self._validate_dataframe(encounter_df, ["PATIENT"], "Encounter DataFrame")
        self._validate_dataframe(patient_df, [patient_id_col], "Patient DataFrame")

        patient_df = patient_df.rename(columns={patient_id_col: "PATIENT"})

        merged_df = pd.merge(
            encounter_df,
            patient_df,
            on="PATIENT",
            how="left",
            validate="m:1"  # Each encounter should match one patient
        )

        self.logger.info(
            "Merged encounter and patient datasets",
            extra={
                "encounter_rows": len(encounter_df),
                "patient_rows": len(patient_df),
                "merged_rows": len(merged_df)
            }
        )

        return merged_df

    # ----------------------------
    # CREATE READMISSION TARGET
    # ----------------------------
    def create_readmission_target(
        self,
        df: pd.DataFrame,
        patient_col: str = "PATIENT",
        start_col: str = "START",
        stop_col: str = "STOP",
        days_threshold: int = 30
    ) -> pd.DataFrame:
        """
        Create binary target for N-day readmission.

        Args:
            df: Merged encounter-patient dataframe
            patient_col: Column representing patient ID
            start_col: Column representing encounter start datetime
            stop_col: Column representing encounter stop datetime
            days_threshold: Number of days to define readmission window

        Returns:
            DataFrame with 'READMISSION_30D' column
        """
        self._validate_dataframe(df, [patient_col, start_col, stop_col], "Encounter-Patient DataFrame")
        self._validate_datetime(df, [start_col, stop_col])

        df = df.sort_values(by=[patient_col, start_col]).copy()

        # Calculate next admission date per patient
        df["NEXT_ADMISSION"] = df.groupby(patient_col)[start_col].shift(-1)

        # Calculate days to next admission
        df["DAYS_TO_NEXT_ADMISSION"] = (df["NEXT_ADMISSION"] - df[stop_col]).dt.days

        # Create binary target
        df[f"READMISSION_{days_threshold}D"] = (df["DAYS_TO_NEXT_ADMISSION"] <= days_threshold).astype(int)
        df[f"READMISSION_{days_threshold}D"] = df[f"READMISSION_{days_threshold}D"].fillna(0)

        # Drop helper columns
        df = df.drop(columns=["NEXT_ADMISSION", "DAYS_TO_NEXT_ADMISSION"])

        self.logger.info(
            f"Readmission target created with {days_threshold}-day threshold",
            extra={"rows": len(df)}
        )

        return df

    # ----------------------------
    # OPTIONAL: HELPER FOR CUSTOM THRESHOLDS
    # ----------------------------
    def create_multiple_readmission_targets(
        self,
        df: pd.DataFrame,
        thresholds: list[int] = [7, 30, 90],
        patient_col: str = "PATIENT",
        start_col: str = "START",
        stop_col: str = "STOP"
    ) -> pd.DataFrame:
        """
        Generate multiple readmission targets for different thresholds.

        Returns:
            DataFrame with multiple READMISSION_<days>D columns
        """
        for days in thresholds:
            df = self.create_readmission_target(
                df=df,
                patient_col=patient_col,
                start_col=start_col,
                stop_col=stop_col,
                days_threshold=days
            )
        return df

    # ----------------------------
    # PIPELINE: MERGE + CREATE TARGET
    # ----------------------------
    def preprocess_encounter_patient(
        self,
        encounter_df: pd.DataFrame,
        patient_df: pd.DataFrame,
        patient_id_col: str = "Id",
        start_col: str = "START",
        stop_col: str = "STOP",
        readmission_days: int = 30
    ) -> pd.DataFrame:
        """
        Complete preprocessing pipeline:
        1. Merge encounter + patient
        2. Create readmission target

        Returns:
            Preprocessed DataFrame ready for modeling
        """
        self.logger.info("Starting full preprocessing pipeline")

        # Step 1: Merge
        merged_df = self.merge_encounter_patient(
            encounter_df=encounter_df,
            patient_df=patient_df,
            patient_id_col=patient_id_col
        )

        # Step 2: Create target
        preprocessed_df = self.create_readmission_target(
            df=merged_df,
            patient_col="PATIENT",
            start_col=start_col,
            stop_col=stop_col,
            days_threshold=readmission_days
        )

        self.logger.info("Preprocessing pipeline completed")
        return preprocessed_df
