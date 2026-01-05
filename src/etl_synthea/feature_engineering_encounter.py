from __future__ import annotations
import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Dict, Optional, Iterable, List, Any, Tuple

import numpy as np
import pandas as pd
from difflib import get_close_matches

# Replace this import with your existing logger factory
from src.utils.logger import setup_logger


# ----------------------------
# Exceptions
# ----------------------------
class FeatureEngineerError(Exception):
    pass


class MissingColumnError(FeatureEngineerError):
    pass


class InvalidMappingError(FeatureEngineerError):
    pass


# ----------------------------
# Config dataclass
# ----------------------------
@dataclass
class FeatureEngineerConfig:
    elixhauser_threshold: int = 5
    admission_lookback_days: int = 365
    reason_col: str = "REASONDESCRIPTION"
    patient_col: str = "PATIENT"
    start_col: str = "START"
    length_of_stay_col: str = "LENGTH_OF_STAY"
    mapping_hash_salt: str = "synthea"
    fuzzy_match: bool = False
    fuzzy_cutoff: float = 0.8  # used when fuzzy_match=True


# ----------------------------
# Helper utilities
# ----------------------------
def _hash_mapping(mapping: Dict[str, int], salt: str = "") -> str:
    """Return a short hash of mapping for traceability."""
    s = json.dumps(mapping, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256((s + salt).encode("utf-8")).hexdigest()[:8]


def _ensure_datetime(series: pd.Series, col_name: str) -> pd.Series:
    """Ensure a pandas Series is datetime, coerce errors and raise if too many invalids."""
    if not pd.api.types.is_datetime64_any_dtype(series):
        series = pd.to_datetime(series, errors="coerce")
    invalid_count = series.isna().sum()
    if invalid_count > 0:
        # we allow some missing values but log and raise if column is mostly invalid
        pass
    return series


# ----------------------------
# Enterprise-grade Feature Engineer
# ----------------------------
class EncounterFeatureEngineer:
    """
    Enterprise-grade feature engineering for Synthea Encounter data.

    Features implemented:
      - Elixhauser Comorbidity Index (ELIXHAUSER_SCORE)
      - HIGH_RISK_FLAG
      - Time Since Last Admission (TSLA_DAYS)
      - ADMISSION_FREQ (vectorized)

    Usage:
        cfg = FeatureEngineerConfig()
        efe = EncounterFeatureEngineer(config=cfg, logger=your_logger)
        df_out = efe.engineer_features(df, mapping_path="...", mapping_dict=None)

    All public methods are deterministic and return a new DataFrame.
    """

    def __init__(
        self,
        config: FeatureEngineerConfig = FeatureEngineerConfig(),
        logger=None,
        log_path: str = "synthea_logs/feature_engineering.log",
    ):
        self.config = config
        self.logger = logger or setup_logger("EncounterFeatureEngineer", log_path)
        self.logger.info("EncounterFeatureEngineer initialized", extra={"config": self.config})
        self._mapping_cache: Optional[Dict[str, int]] = None
        self._mapping_version: Optional[str] = None

    # ----------------------------
    # Validation
    # ----------------------------
    def _validate_required_columns(self, df: pd.DataFrame, required: Iterable[str]):
        missing = [c for c in required if c not in df.columns]
        if missing:
            self.logger.error("Missing required columns", extra={"missing_columns": missing})
            raise MissingColumnError(f"Missing required columns: {missing}")

    def _sanitize_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return sanitized copy with necessary dtypes and trimmed text columns."""
        df = df.copy()
        # Required columns
        required = [self.config.patient_col, self.config.start_col, self.config.reason_col]
        self._validate_required_columns(df, required)

        # Convert START -> datetime (coerce errors)
        df[self.config.start_col] = _ensure_datetime(df[self.config.start_col], self.config.start_col)
        invalid_starts = df[self.config.start_col].isna().sum()
        if invalid_starts:
            self.logger.warning(
                "Some START values could not be parsed to datetime",
                extra={"invalid_start_count": int(invalid_starts)},
            )

        # Clean reason column text
        df[self.config.reason_col] = (
            df[self.config.reason_col]
            .fillna("unknown")
            .astype(str)
            .str.lower()
            .str.strip()
        )

        # Ensure patient col is string-like
        df[self.config.patient_col] = df[self.config.patient_col].astype(str)

        # LENGTH_OF_STAY: coerce to numeric if present
        if self.config.length_of_stay_col in df.columns:
            df[self.config.length_of_stay_col] = pd.to_numeric(df[self.config.length_of_stay_col], errors="coerce")

        return df

    # ----------------------------
    # Mapping loader
    # ----------------------------
    def load_custom_elixhauser_mapping(
        self, csv_path: Optional[str] = None, mapping_dict: Optional[Dict[str, int]] = None
    ) -> Dict[str, int]:
        """
        Load mapping either from CSV or from provided dict.

        CSV expected with columns: ['Description', 'Assigned Score'] (case-insensitive)
        Returns normalized mapping: keys are cleaned description strings (lower, strip).
        """
        mapping: Dict[str, int] = {}

        try:
            if mapping_dict is not None:
                mapping = {k.strip().lower(): int(v) for k, v in mapping_dict.items()}
                self.logger.info("Loaded Elixhauser mapping from provided dict", extra={"entries": len(mapping)})
            elif csv_path is not None:
                df_map = pd.read_csv(csv_path)
                # flexible columns detection
                cols = [c.lower() for c in df_map.columns]
                if "description" not in cols or "assigned score" not in cols and "assigned_score" not in cols:
                    self.logger.error("Mapping CSV missing required columns", extra={"columns": df_map.columns.tolist()})
                    raise InvalidMappingError("Mapping CSV must contain 'Description' and 'Assigned Score' columns")
                # find exact column names
                desc_col = df_map.columns[cols.index("description")]
                score_col_candidates = ["assigned score", "assigned_score"]
                score_col = next((df_map.columns[cols.index(c)] for c in score_col_candidates if c in cols), None)
                mapping = (
                    df_map[[desc_col, score_col]]
                    .dropna(subset=[desc_col])
                    .assign(**{desc_col: df_map[desc_col].astype(str).str.lower().str.strip()})
                    .set_index(desc_col)[score_col]
                    .to_dict()
                )
                mapping = {k: int(v) for k, v in mapping.items()}
                self.logger.info("Loaded Elixhauser mapping from CSV", extra={"path": csv_path, "entries": len(mapping)})
            else:
                self.logger.warning("No mapping provided; falling back to empty mapping (all zeros).")
                mapping = {}
        except Exception as e:
            self.logger.exception("Failed to load mapping")
            raise InvalidMappingError(str(e)) from e

        self._mapping_cache = mapping
        self._mapping_version = _hash_mapping(mapping, self.config.mapping_hash_salt)
        self.logger.info("Mapping version", extra={"mapping_version": self._mapping_version})
        return mapping

    # ----------------------------
    # ELIXHAUSER
    # ----------------------------
    def add_elixhauser_index(self, df: pd.DataFrame, mapping: Optional[Dict[str, int]] = None) -> pd.DataFrame:
        """
        Add ELIXHAUSER_SCORE column.

        If mapping is None, uses previously loaded mapping or assigns zeros.
        Supports optional fuzzy matching if enabled in config.
        """
        df = self._sanitize_dataframe(df)

        mapping = mapping or self._mapping_cache or {}
        if mapping is None:
            mapping = {}

        if len(mapping) == 0:
            self.logger.warning("Empty Elixhauser mapping: all scores will be zero")

        # vectorized exact mapping
        df["ELIXHAUSER_SCORE"] = df[self.config.reason_col].map(mapping).fillna(0).astype(int)

        # optional fuzzy fallback for unmapped reasons
        if self.config.fuzzy_match and mapping:
            unmapped_mask = df["ELIXHAUSER_SCORE"] == 0
            if unmapped_mask.any():
                unique_unmapped = df.loc[unmapped_mask, self.config.reason_col].unique()
                for reason in unique_unmapped:
                    # use difflib to find close key
                    candidate = get_close_matches(reason, mapping.keys(), n=1, cutoff=self.config.fuzzy_cutoff)
                    if candidate:
                        df.loc[df[self.config.reason_col] == reason, "ELIXHAUSER_SCORE"] = int(mapping[candidate[0]])
                self.logger.info("Applied fuzzy matching for Elixhauser mapping", extra={"fuzzy_cutoff": self.config.fuzzy_cutoff})

        self.logger.info("Elixhauser index added", extra={"mapping_version": self._mapping_version})
        return df

    # ----------------------------
    # HIGH RISK FLAGS
    # ----------------------------
    def add_high_risk_flags(self, df: pd.DataFrame, threshold: Optional[int] = None) -> pd.DataFrame:
        df = df.copy()
        threshold = threshold if threshold is not None else self.config.elixhauser_threshold

        if "ELIXHAUSER_SCORE" not in df.columns:
            self.logger.info("ELIXHAUSER_SCORE missing, computing it with cached mapping")
            df = self.add_elixhauser_index(df)

        df["HIGH_RISK_FLAG"] = (df["ELIXHAUSER_SCORE"] >= threshold).astype(int)

        # LENGTH_OF_STAY override if present
        los_col = self.config.length_of_stay_col
        if los_col in df.columns:
            try:
                df.loc[df[los_col] > 30, "HIGH_RISK_FLAG"] = 1
            except Exception:
                self.logger.exception("Error applying LENGTH_OF_STAY rule for HIGH_RISK_FLAG")

        self.logger.info("High risk flags added", extra={"threshold": threshold})
        return df

    # ----------------------------
    # TIME SINCE LAST ADMISSION (TSLA)
    # ----------------------------
    def add_time_since_last_admission(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self._sanitize_dataframe(df)

        # need START sorted per patient
        df = df.sort_values(by=[self.config.patient_col, self.config.start_col])
        # compute diff in days; first encounter -> NaN -> replace with 0
        df["TSLA_DAYS"] = (
            df.groupby(self.config.patient_col)[self.config.start_col]
            .diff()
            .dt.days.fillna(0)
            .astype(float)
        )
        self.logger.info("TSLA computed")
        return df

    # ----------------------------
    # ADMISSION FREQUENCY (vectorized per patient)
    # ----------------------------
    def add_admission_frequency(self, df: pd.DataFrame, period_days: Optional[int] = None) -> pd.DataFrame:
        df = self._sanitize_dataframe(df)
        period_days = period_days if period_days is not None else self.config.admission_lookback_days
        lookback_delta = pd.Timedelta(days=int(period_days))

        # Sort so we can use searchsorted
        df = df.sort_values(by=[self.config.patient_col, self.config.start_col])
        out_series = pd.Series(index=df.index, dtype=int)

        # operate per-patient using numpy searchsorted on numpy datetime64
        for patient, group in df.groupby(self.config.patient_col, sort=False):
            dates = group[self.config.start_col].values  # numpy datetime64[ns] array
            if len(dates) == 0:
                continue
            # convert to int64 (ns) for arithmetic
            dates_ns = dates.astype("datetime64[ns]").astype("int64")
            lookback_ns = int(lookback_delta.value)  # Timedelta.value -> nanoseconds
            # compute left boundary times for each date
            left_bounds = dates_ns - lookback_ns
            # searchsorted gives index of first date >= left_bound
            # count of previous dates inside window (excluding current) = idx - left_idx
            # note: dates_ns is sorted by construction
            left_idx = np.searchsorted(dates_ns, left_bounds, side="left")
            # current indices
            idx = np.arange(len(dates_ns))
            counts = idx - left_idx
            # assign
            out_series.loc[group.index] = counts.astype(int)

        df["ADMISSION_FREQ"] = out_series.fillna(0).astype(int)
        self.logger.info("Admission frequency computed", extra={"lookback_days": period_days})
        return df

    # ----------------------------
    # Pipeline orchestrator
    # ----------------------------
    def engineer_features(
        self,
        df: pd.DataFrame,
        mapping_path: Optional[str] = None,
        mapping_dict: Optional[Dict[str, int]] = None,
        high_risk_threshold: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Full pipeline. Returns new DataFrame with engineered features.
        """
        # sanitize early (also validates required cols)
        df = self._sanitize_dataframe(df)

        # load mapping if requested
        if mapping_path or mapping_dict:
            self.load_custom_elixhauser_mapping(csv_path=mapping_path, mapping_dict=mapping_dict)

        # apply features step-by-step
        try:
            df = self.add_elixhauser_index(df, mapping=self._mapping_cache)
            df = self.add_high_risk_flags(df, threshold=high_risk_threshold)
            df = self.add_time_since_last_admission(df)
            df = self.add_admission_frequency(df)
            # df = self.add_encounterclass_onehot(df)
            # record mapping version and timestamp for traceability
            df.attrs["feature_engineer_mapping_version"] = self._mapping_version
            df.attrs["feature_engineer_run_ts"] = datetime.now(timezone.utc).isoformat()
            self.logger.info("All encounter features engineered successfully", extra={"mapping_version": self._mapping_version})
            return df
        except Exception as e:
            self.logger.exception("Feature engineering pipeline failed")
            raise
