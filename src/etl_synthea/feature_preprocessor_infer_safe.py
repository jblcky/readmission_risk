import os
from typing import List, Optional
from datetime import datetime

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from src.etl_synthea.data_save import save_dataframe
from src.utils.logger import setup_logger


# ============================================================
# Custom Transformers
# ============================================================

class ColumnDropper(BaseEstimator, TransformerMixin):
    def __init__(self, columns_to_drop: List[str]):
        self.columns_to_drop = columns_to_drop

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = pd.DataFrame(X).copy()
        return df.drop(columns=[c for c in df.columns if c in self.columns_to_drop], errors="ignore")


class BinaryEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, out_name: str):
        self.most_common = None
        self.out_name = out_name

    def fit(self, X, y=None):
        s = pd.Series(X.iloc[:, 0])
        self.most_common = s.mode().iat[0] if not s.empty else None
        return self

    def transform(self, X):
        s = pd.Series(X.iloc[:, 0])
        encoded = s.apply(lambda v: 0 if v == self.most_common else 1)
        return encoded.to_frame(name=self.out_name)


class TargetEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, out_name: str):
        self.mapping = {}
        self.global_mean = 0.0
        self.out_name = out_name

    def fit(self, X, y):
        df = pd.DataFrame({"col": X.iloc[:, 0], "target": y})
        self.mapping = df.groupby("col")["target"].mean().to_dict()
        self.global_mean = float(df["target"].mean()) if not df["target"].empty else 0.0
        return self

    def transform(self, X):
        s = pd.Series(X.iloc[:, 0])
        enc = s.map(self.mapping).fillna(self.global_mean)
        return enc.to_frame(name=self.out_name)


class LogScaler(BaseEstimator, TransformerMixin):
    def __init__(self, output_names: List[str]):
        self.scaler = StandardScaler()
        self.output_names = output_names

    def fit(self, X, y=None):
        X_arr = np.log1p(pd.DataFrame(X).astype(float).values)
        self.scaler.fit(X_arr)
        return self

    def transform(self, X):
        X_arr = np.log1p(pd.DataFrame(X).astype(float).values)
        arr = self.scaler.transform(X_arr)
        return pd.DataFrame(arr, columns=self.output_names)


# ============================================================
# Feature Preprocessing
# ============================================================

class FeaturePreprocessor:
    def __init__(self, log_path: Optional[str] = None):
        # Setup logger (optional file logging)
        if log_path:
            self.logger = setup_logger("FeaturePreprocessor", log_path)
        else:
            self.logger = setup_logger("FeaturePreprocessor")

        self.pipeline: Optional[Pipeline] = None
        self.feature_names_: Optional[List[str]] = None
        self.target_col: Optional[str] = None
        self.drop_cols: Optional[List[str]] = None

        self.logger.info("FeaturePreprocessor initialized")

    # --------------------------------------------------------
    # Build preprocessing pipeline
    # --------------------------------------------------------
    def create_pipeline(self, target_col: str = "READMISSION_30D"):
        self.target_col = target_col

        # Columns to drop (metadata, IDs, etc.)
        drop_cols = [
            "Id", "PATIENT", "START", "STOP", "BIRTHDATE",
            "DEATHDATE", "CODE", "DESCRIPTION",
            "HEALTHCARE_COVERAGE", "IS_DEAD"
        ]

        # Columns for one-hot, binary, standard, log scaling
        onehot_cols = ["ENCOUNTERCLASS", "REASONCODE", "REASONDESCRIPTION", "MARITAL", "RACE", "GENDER"]
        binary_cols = ["ETHNICITY"]
        scale_cols = ["AGE", "ADMISSION_FREQ", "ELIXHAUSER_SCORE", "ENCOUNTER_YEAR"]
        log_scale_cols = ["LENGTH_OF_STAY", "HEALTHCARE_EXPENSES", "TSLA_DAYS",
                          "PAYER_COVERAGE", "BASE_ENCOUNTER_COST", "TOTAL_CLAIM_COST", "INCOME"]
        passthrough_cols = ["HIGH_RISK_FLAG"]

        # Log-scaled feature names
        log_scaled_names = [f"log_{c}" for c in log_scale_cols]

        self.drop_cols = drop_cols

        transformers = [
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), onehot_cols),
            ("binary_enc", BinaryEncoder(out_name="ETHNICITY_bin"), binary_cols),
            ("std_scaler", StandardScaler(), scale_cols),
            ("log_scaler", LogScaler(output_names=log_scaled_names), log_scale_cols),
            ("passthrough", "passthrough", passthrough_cols)
        ]

        self.pipeline = Pipeline([
            ("dropper", ColumnDropper(drop_cols)),
            ("column_transform", ColumnTransformer(
                transformers=transformers,
                remainder="drop",
                verbose_feature_names_out=False
            ))
        ])

        self.logger.info("Pipeline created", extra={
            "drop_cols": drop_cols,
            "onehot": onehot_cols,
            "binary_encode": binary_cols,
            "scale": scale_cols,
            "log_scale": log_scale_cols,
            "passthrough": passthrough_cols
        })

    # --------------------------------------------------------
    # Fit the pipeline
    # --------------------------------------------------------
    def fit(self, df: pd.DataFrame):
        if self.pipeline is None:
            raise RuntimeError("Pipeline not created. Call create_pipeline() first.")

        if self.target_col not in df.columns:
            raise ValueError(f"Target column {self.target_col} missing.")

        y = df[self.target_col].copy()
        X = df.drop(columns=[self.target_col]).copy()

        self.pipeline.fit(X, y)
        self._extract_feature_names(X)
        return self

    # --------------------------------------------------------
    # Transform with training/inference mode
    # --------------------------------------------------------
    def transform(self, df: pd.DataFrame, training: bool = False) -> pd.DataFrame:
        if self.feature_names_ is None:
            raise RuntimeError("Pipeline not fitted. Call fit() first.")

        X = df.copy()

        # Drop target only during inference
        if not training and self.target_col in X.columns:
            X = X.drop(columns=[self.target_col])

        arr = self.pipeline.transform(X)
        df_out = pd.DataFrame(arr, columns=self.feature_names_, index=X.index)

        # Keep target column during training
        if training and self.target_col in df.columns:
            df_out[self.target_col] = df[self.target_col].values

        return df_out

    def transform_for_inference(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.transform(df, training=False)

    def transform_for_training(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.transform(df, training=True)

    def fit_transform_training(self, df: pd.DataFrame) -> pd.DataFrame:
        self.fit(df)
        return self.transform_for_training(df)

    def fit_transform_inference(self, df: pd.DataFrame) -> pd.DataFrame:
        self.fit(df)
        return self.transform_for_inference(df)

    # --------------------------------------------------------
    # Optional: Run + save (training only)
    # --------------------------------------------------------
    def run(self, df: pd.DataFrame, target_col: str = "READMISSION_30D",
            save_dir: Optional[str] = None,
            base_filename: str = "preprocessed_data",
            save_format: str = "parquet",
            versioning: bool = True,
            timestamp: bool = True) -> pd.DataFrame:

        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be pandas DataFrame")
        if df.empty:
            raise ValueError("Input df is empty")
        if target_col not in df.columns:
            raise ValueError(f"Target {target_col} not in dataframe")

        self.create_pipeline(target_col)

        # Enforce consistent types
        df = self._enforce_column_types(df, target_col)

        df_processed = self.fit_transform_training(df)

        # Save only if directory provided
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            base_path = os.path.join(save_dir, base_filename)
            save_dataframe(
                df_processed,
                base_path,
                save_format=save_format,
                versioning=versioning,
                timestamp=timestamp
            )

        self.logger.info("Preprocessing complete | rows=%d cols=%d", df_processed.shape[0], df_processed.shape[1])
        return df_processed

    # --------------------------------------------------------
    # Helper methods
    # --------------------------------------------------------
    def _extract_feature_names(self, X: pd.DataFrame):
        """Extract feature names deterministically after ColumnTransformer."""
        ct: ColumnTransformer = self.pipeline.named_steps["column_transform"]
        output_names = []

        for name, trans, cols in ct.transformers_:
            if name == "remainder":
                continue

            if hasattr(trans, "get_feature_names_out"):
                fn = list(trans.get_feature_names_out(cols))
                output_names.extend(fn)
                continue

            # Custom transformer → DataFrame output
            sample = trans.transform(pd.DataFrame(X[cols]).iloc[:3])
            if isinstance(sample, pd.DataFrame):
                output_names.extend(list(sample.columns))
            else:
                if len(cols) == 1:
                    output_names.append(cols[0])
                else:
                    output_names.extend([f"{cols[0]}_{i}" for i in range(sample.shape[1])])

        self.feature_names_ = output_names

    def _enforce_column_types(self, df: pd.DataFrame, target_col: str) -> pd.DataFrame:
        """Ensure categorical and numeric columns are proper types."""
        df = df.copy()
        categorical_cols = ["ENCOUNTERCLASS", "REASONCODE", "REASONDESCRIPTION",
                            "MARITAL", "RACE", "GENDER", "ETHNICITY"]
        for col in categorical_cols:
            if col in df.columns:
                df[col] = df[col].astype(str).fillna("MISSING")

        numeric_cols = ["BASE_ENCOUNTER_COST","TOTAL_CLAIM_COST","LENGTH_OF_STAY",
                        "ENCOUNTER_YEAR","ELIXHAUSER_SCORE","TSLA_DAYS",
                        "ADMISSION_FREQ","HEALTHCARE_EXPENSES","INCOME","AGE",
                        "PAYER_COVERAGE"]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

        # Ensure target
        df[target_col] = pd.to_numeric(df[target_col], errors="coerce").fillna(0).astype(int)
        return df
