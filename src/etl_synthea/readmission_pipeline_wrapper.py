from mlflow.pyfunc import PythonModel, PythonModelContext
import os
import pandas as pd
import yaml

class ReadmissionPipelineWrapper(PythonModel):
    def __init__(self, pipeline):
        self.pipeline = pipeline
        # self.config = None

    # def load_context(self, context):
    #     """
    #     Executed automatically when the model is loaded in the serving container.
    #     """
    #     # Resolve the dynamic artifact path provided by MLflow
    #     config_path = context.artifacts["config"]
    #     with open(config_path, "r") as f:
    #         self.config = yaml.safe_load(f)

    def predict(self, context: PythonModelContext, model_input: pd.DataFrame) -> pd.DataFrame:
        # Your custom logic here
        preds = self.pipeline.predict(model_input)
        return pd.DataFrame({"readmission_probability": preds})
