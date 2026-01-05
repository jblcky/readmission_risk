# src/utils/artifact_naming.py
from datetime import datetime, UTC

def build_model_filename(
    model_name: str,
    version: str,
    extension: str = "joblib"
) -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return f"{model_name}_v{version}_{timestamp}.{extension}"
