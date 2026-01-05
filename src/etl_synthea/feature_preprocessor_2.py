import pandas as pd
import numpy as np
from typing import List, Optional
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import os
import json

from src.etl_synthea.data_save import save_dataframe
from src.etl_synthea.save_preprocessor import save_preprocessor
from src.etl_synthea.save_feature_list import save_feature_list
from src.utils.logger import setup_logger
from src.utils.config_loader import load_config


# Load config
config = load_config("config.yaml")
processed_path = config["synthea_data_paths"]["processed"]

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
        self.most_common = None if s.empty else s.mode().iat[0]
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
# Feature Preprocessing (Full Pipeline)
# ============================================================

class FeaturePreprocessor:
    def __init__(self, log_path: str = "synthea_logs/preprocessing.log"):
        self.logger = setup_logger("FeaturePreprocessor", log_path)
        self.pipeline: Optional[Pipeline] = None
        self.feature_names_: Optional[List[str]] = None
        self.target_col: Optional[str] = None

        self.drop_cols = None
        self.logger.info("FeaturePreprocessor initialized")

    # --------------------------------------------------------
    # Build pipeline
    # --------------------------------------------------------
    def create_pipeline(self, target_col: str = "READMISSION_30D"):

        self.target_col = target_col

        drop_cols = [
            "Id", "PATIENT", "START", "STOP", "BIRTHDATE",
            "DEATHDATE", "CODE", "DESCRIPTION",
            "HEALTHCARE_COVERAGE", "IS_DEAD"
        ]

        onehot_cols = [
            "ENCOUNTERCLASS", "REASONCODE", "REASONDESCRIPTION",
            "MARITAL", "RACE", "GENDER"
        ]

        binary_col_enc = ["ETHNICITY"]

        scale_cols = [
            "AGE", "ADMISSION_FREQ", "ELIXHAUSER_SCORE",
            "ENCOUNTER_YEAR"
        ]

        log_scale_cols = [
            "LENGTH_OF_STAY", "HEALTHCARE_EXPENSES", "TSLA_DAYS",
            "PAYER_COVERAGE", "BASE_ENCOUNTER_COST", "TOTAL_CLAIM_COST",
            "INCOME"
        ]

        self.drop_cols = drop_cols

        # Naming for deterministic output
        log_scaled_names = [f"log_{c}" for c in log_scale_cols]

        passthrough_cols = ["HIGH_RISK_FLAG"]

        transformers = [
            ("onehot",
             OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             onehot_cols),

            ("binary_enc",
             BinaryEncoder(out_name="ETHNICITY_bin"),
             binary_col_enc),

            ("std_scaler",
             StandardScaler(),
             scale_cols),

            ("log_scaler",
             LogScaler(output_names=log_scaled_names),
             log_scale_cols),

             ("passthrough",
              "passthrough",
              passthrough_cols),
            ]

        self.pipeline = Pipeline([
            ("dropper", ColumnDropper(drop_cols)),
            ("column_transform", ColumnTransformer(
                transformers=transformers,
                remainder="drop",
                verbose_feature_names_out=False
            ))
        ])

        self.logger.info(
            "Full preprocessing pipeline constructed",
            extra={
                "drop_cols": drop_cols,
                "onehot": onehot_cols,
                "binary_encode": binary_col_enc,
                "scale": scale_cols,
                "log_scale": log_scale_cols,
                "passthrough": passthrough_cols
            },
        )

    # --------------------------------------------------------
    # Fit
    # --------------------------------------------------------
    def fit(self, df: pd.DataFrame):
        if self.pipeline is None:
            raise RuntimeError("Pipeline not created. Call create_pipeline() first.")

        if self.target_col not in df.columns:
            raise ValueError(f"Target column {self.target_col} missing.")

        y = df[self.target_col].copy()
        X = df.drop(columns=[self.target_col]).copy()

        self.pipeline.fit(X, y)

        # ----- Deterministic Feature Name Extraction -----
        try:
            ct: ColumnTransformer = self.pipeline.named_steps["column_transform"]

            output_names = []

            for name, trans, cols in ct.transformers_:

                if name == "remainder":
                    continue

                # 1. If encoder exposes get_feature_names_out
                if hasattr(trans, "get_feature_names_out"):
                    fn = list(trans.get_feature_names_out(cols))
                    output_names.extend(fn)
                    continue

                # 2. Custom transformers (return DataFrame)
                sample = trans.transform(pd.DataFrame(X[cols]).iloc[:3])

                if isinstance(sample, pd.DataFrame):
                    output_names.extend(list(sample.columns))
                else:
                    # 3. numpy output → name equals the original input column
                    if len(cols) == 1:
                        output_names.append(cols[0])
                    else:
                        output_names.extend([f"{cols[0]}_{i}" for i in range(sample.shape[1])])

            self.feature_names_ = output_names
            self.logger.info("Pipeline fitted", extra={"n_features": len(self.feature_names_)})

        except Exception as e:
            self.logger.error(f"Error during feature name extraction: {e}")
            print(f"DEBUG: Feature name extraction failed with error: {e}")
            raise e # Re-raise the error so you can see the original traceback

        return self

    # --------------------------------------------------------
    # Transform
    # --------------------------------------------------------
    def transform(self, df: pd.DataFrame, training: bool = False) -> pd.DataFrame:
        if self.feature_names_ is None:
            raise RuntimeError("Pipeline not fitted. Call fit() first.")

        X = df.copy()

        # Only drop target during inference
        if not training and self.target_col in X.columns:
            X = X.drop(columns=[self.target_col])

        arr = self.pipeline.transform(X)
        df_out = pd.DataFrame(arr, columns=self.feature_names_, index=X.index)

        # Include target for training
        if training and self.target_col in df.columns:
            df_out[self.target_col] = df[self.target_col].values

        return df_out

    # --------------------------------------------------------
    # Explicit inference API
    # --------------------------------------------------------
    def transform_for_inference(self, df: pd.DataFrame) -> pd.DataFrame:
        """Use this for MLflow serving / inference. Does NOT drop anything from df."""
        return self.transform(df, training=False)

    # --------------------------------------------------------
    # Training transform
    # --------------------------------------------------------
    def transform_for_training(self, df: pd.DataFrame) -> pd.DataFrame:
        """Use this for training. Keeps target column."""
        return self.transform(df, training=True)

    # --------------------------------------------------------
    # Fit + Transform for training
    # --------------------------------------------------------
    def fit_transform_training(self, df: pd.DataFrame) -> pd.DataFrame:
        self.fit(df)
        return self.transform_for_training(df)

    # --------------------------------------------------------
    # Full run() method for ETL
    # --------------------------------------------------------
    def run(
        self,
        df: pd.DataFrame,
        target_col: str = "READMISSION_30D",
        save_dir: Optional[str] = processed_path,
        base_filename: str = "preprocessed_data",
        save_format: str = "parquet",
        versioning: bool = True,
        timestamp: bool = True
    ) -> pd.DataFrame:

        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be pandas DataFrame")

        if df.empty:
            raise ValueError("Input df is empty")

        if target_col not in df.columns:
            raise ValueError(f"Target {target_col} not in dataframe")

        self.logger.info(
            "Preprocessing run() started",
            extra={"rows": len(df), "cols": list(df.columns)}
        )

        # -----------------------------
        # 1. Enforce consistent types
        # -----------------------------
        # Categorical columns (OneHot, Binary, Target encoding)
        categorical_cols = [
            "ENCOUNTERCLASS", "REASONCODE", "REASONDESCRIPTION",
            "MARITAL", "RACE", "GENDER", "ETHNICITY"
        ]
        for col in categorical_cols:
            if col in df.columns:
                df[col] = df[col].astype(str).fillna("MISSING")

        # Numeric columns (standard / log scaling)
        numeric_cols = [
            "BASE_ENCOUNTER_COST","TOTAL_CLAIM_COST","LENGTH_OF_STAY",
            "ENCOUNTER_YEAR","ELIXHAUSER_SCORE","TSLA_DAYS",
            "ADMISSION_FREQ","HEALTHCARE_EXPENSES","INCOME","AGE",
            "PAYER_COVERAGE"
        ]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

        # Optional: enforce target column as int
        df[target_col] = pd.to_numeric(df[target_col], errors="coerce").fillna(0).astype(int)

        self.create_pipeline(target_col)
        df_processed = self.fit_transform_training(df)

        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, base_filename)

        final_path = save_dataframe(
            df_processed,
            save_path,
            save_format=save_format,
            versioning=versioning,
            timestamp=timestamp
        )

        self.logger.info("Preprocessing complete", extra={"save_path": final_path,
                                                          "rows": len(df_processed),
                                                          "cols": len(df_processed.columns)})
        return df_processed
