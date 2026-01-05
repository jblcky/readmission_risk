# src/models/readmission_pipeline.py
import joblib
import pandas as pd

class ReadmissionPipeline:
    def __init__(self, preprocessor, model):
        self.preprocessor = preprocessor
        self.model = model

    # Training-safe prediction (for metrics)
    def predict_training(self, df: pd.DataFrame, target_col: str):
        X = self.preprocessor.transform_for_training(df, target_col).drop(columns=[target_col])
        return self.model.predict_proba(X)[:, 1]

    # Inference-safe prediction (for MLflow serving)
    def predict(self, df):
        X = self.preprocessor.transform_for_inference(df)
        return self.model.predict_proba(X)[:, 1]

    def save(self, path: str):
        joblib.dump(self, path)

    @staticmethod
    def load(path: str):
        return joblib.load(path)
