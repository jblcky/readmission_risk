import pandas as pd
import numpy as np
from typing import List, Optional
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import os
from src.etl_synthea.data_save import save_dataframe
from src.utils.logger import setup_logger
from src.utils.config_loader import load_config

# Load the YAML config
config = load_config("config.yaml")

# Access the processed data path
processed_path = config["synthea_data_paths"]["processed"]

# ----------------------
# Helpers / Transformers
# ----------------------
class ColumnDropper(BaseEstimator, TransformerMixin):
    def __init__(self, columns_to_drop: List[str]):
        self.columns_to_drop = columns_to_drop

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = pd.DataFrame(X).copy()
        return df.drop(columns=[c for c in self.columns_to_drop if c in df.columns], errors="ignore")


class BinaryEncoder(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.most_common = None

    def fit(self, X, y=None):
        s = pd.Series(X.iloc[:, 0])
        if s.size == 0:
            self.most_common = None
        else:
            self.most_common = s.mode().iat[0]
        return self

    def transform(self, X):
        s = pd.Series(X.iloc[:, 0])
        if self.most_common is None:
            return pd.DataFrame(np.zeros((len(s), 1)))
        return s.apply(lambda v: 0 if v == self.most_common else 1).to_frame()


class TargetEncoder(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.mapping = {}
        self.global_mean = 0.0
        self.col_name = None

    def fit(self, X, y):
        df = pd.DataFrame({"col": X.iloc[:, 0], "target": y})
        self.mapping = df.groupby("col")["target"].mean().to_dict()
        self.global_mean = float(df["target"].mean()) if not df["target"].empty else 0.0
        return self

    def transform(self, X):
        s = pd.Series(X.iloc[:, 0])
        return s.map(self.mapping).fillna(self.global_mean).to_frame(name="PAYER_COVERAGE_enc")


class LogScaler(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.scaler = StandardScaler()
        self.fitted = False

    def fit(self, X, y=None):
        X_arr = np.log1p(pd.DataFrame(X).astype(float).values)
        self.scaler.fit(X_arr)
        self.fitted = True
        return self

    def transform(self, X):
        X_arr = np.log1p(pd.DataFrame(X).astype(float).values)
        return self.scaler.transform(X_arr)


# ----------------------
# FeaturePreprocessor
# ----------------------
class FeaturePreprocessor:
    def __init__(self, log_path: str = "synthea_logs/preprocessing.log"):
        self.logger = setup_logger("FeaturePreprocessor", log_path)
        self.pipeline: Optional[Pipeline] = None
        self._feature_names: Optional[List[str]] = None
        self.target_col: Optional[str] = None
        self._drop_cols: Optional[List[str]] = None
        self._input_cols_at_fit: Optional[List[str]] = None
        self.logger.info("FeaturePreprocessor initialized")

    def create_pipeline(self, target_col: str = "READMISSION_30D"):
        # Save target column name for later use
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
        target_encode_col = ["PAYER_COVERAGE"]
        binary_encode_col = ["ETHNICITY"]
        scale_cols = [
            "BASE_ENCOUNTER_COST", "TOTAL_CLAIM_COST",
            "INCOME", "AGE", "ADMISSION_FREQ", "ELIXHAUSER_SCORE"
        ]
        log_scale_cols = [
            "LENGTH_OF_STAY", "HEALTHCARE_EXPENSES", "TSLA_DAYS"
        ]

        self._drop_cols = drop_cols

        transformers = [
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), onehot_cols),
            ("target_enc", TargetEncoder(), target_encode_col),
            ("binary_enc", BinaryEncoder(), binary_encode_col),
            ("std_scaler", StandardScaler(), scale_cols),
            ("log_scaler", LogScaler(), log_scale_cols)
        ]

        self.pipeline = Pipeline([
            ("dropper", ColumnDropper(drop_cols)),
            ("column_transform", ColumnTransformer(transformers=transformers, remainder="drop"))
        ])

        self.logger.info("Enterprise preprocessing pipeline created",
                         extra={"drop_cols": drop_cols, "onehot": onehot_cols,
                                "target_encode": target_encode_col, "binary": binary_encode_col,
                                "scale": scale_cols, "log_scale": log_scale_cols})

    def fit(self, df: pd.DataFrame):
        if self.pipeline is None:
            raise RuntimeError("Pipeline not created. Call create_pipeline() first.")
        if self.target_col is None:
            raise RuntimeError("target_col not set. Call create_pipeline(target_col=...) first.")

        # Keep X and y separate
        if self.target_col not in df.columns:
            raise ValueError(f"Target column '{self.target_col}' not found in dataframe.")
        y = df[self.target_col].copy()
        X = df.drop(columns=[self.target_col]).copy()

        # Save input columns (needed for get_feature_names_out)
        self._input_cols_at_fit = list(X.columns)

        # Fit pipeline (ColumnTransformer will fit sub-transformers; TargetEncoder needs y)
        # ColumnTransformer doesn't accept y directly; we handle TargetEncoder by fitting the pipeline normally
        # but rely on scikit-learn to pass X,y to transformers that need y via pipeline.fit(X, y).
        # We'll fit using pipeline's fit with both X and y.
        self.pipeline.fit(X, y)
        # Try to compute output feature names for later use
        try:
            ct = self.pipeline.named_steps["column_transform"]
            # ColumnTransformer.get_feature_names_out needs input features list
            feature_names = ct.get_feature_names_out(self._input_cols_at_fit)
            self._feature_names = list(feature_names)
        except Exception:
            # Fallback: create generic names based on output shape
            sample_out = self.pipeline.transform(X.iloc[:1])
            n_cols = sample_out.shape[1]
            self._feature_names = [f"f_{i}" for i in range(n_cols)]

        self.logger.info("Pipeline fitted", extra={"n_output_features": len(self._feature_names)})

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.pipeline is None:
            raise RuntimeError("Pipeline not created. Call create_pipeline() first.")
        if self.target_col is None:
            raise RuntimeError("target_col not set. Call create_pipeline(target_col=...) first.")
        if self._feature_names is None:
            raise RuntimeError("Pipeline not fitted. Call fit() before transform().")

        if self.target_col not in df.columns:
            raise ValueError(f"Target column '{self.target_col}' not found in dataframe.")

        y = df[self.target_col].copy()
        X = df.drop(columns=[self.target_col]).copy()

        arr = self.pipeline.transform(X)

        # Preserve index
        idx = X.index

        # Build DataFrame with feature names
        transformed_df = pd.DataFrame(arr, columns=self._feature_names, index=idx)

        # Append target using stored target_col name
        transformed_df[self.target_col] = y.values

        return transformed_df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        self.fit(df)
        return self.transform(df)

    def run(
        self,
        df: pd.DataFrame,
        target_col: str = "READMISSION_30D",
        save_dir: Optional[str] = processed_path,
        base_filename: Optional[str] = "preprocessed_data",
        save_format: str = "parquet",
        versioning: bool = True,
        timestamp: bool = True
    ) -> pd.DataFrame:
        """
        Single-call end-to-end preprocessing:
            1. Validate inputs
            2. Create pipeline
            3. Fit + Transform
            4. Save preprocessed DataFrame (Parquet/CSV/Feather)

        Returns:
            processed_df: pandas DataFrame
        """

        # -------------------------
        # 1. Validate Inputs
        # -------------------------
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input df must be a pandas DataFrame.")

        if df.empty:
            raise ValueError("Input DataFrame is empty.")

        if target_col not in df.columns:
            raise ValueError(
                f"Target column '{target_col}' not found. Columns present: {list(df.columns)}"
            )

        self.logger.info(
            "Starting run() preprocessing call",
            extra={"rows": len(df), "cols": list(df.columns), "target_col": target_col}
        )

        # -----------------------------------------
        # 2. Create Pipeline (fresh + reproducible)
        # -----------------------------------------
        self.create_pipeline(target_col=target_col)

        # -----------------------------------------
        # 3. Fit + Transform (single-call)
        # -----------------------------------------
        processed_df = self.fit_transform(df)

        # -------------------------
        # 4. Save preprocessed data
        # -------------------------
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, base_filename)

        final_path = save_dataframe(
            processed_df,
            save_path=save_path,
            save_format=save_format,
            versioning=versioning,
            timestamp=timestamp
        )

        self.logger.info(
            f"Preprocessed data saved",
            extra={"path": final_path, "rows": processed_df.shape[0], "cols": processed_df.shape[1]}
        )

        return processed_df
