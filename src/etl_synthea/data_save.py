import pandas as pd
import os
import re
import tempfile
from datetime import datetime
from typing import Literal


def save_dataframe(
    df: pd.DataFrame,
    save_path: str,
    save_format: Literal["parquet", "csv", "feather"] = "parquet",
    versioning: bool = True,
    timestamp: bool = True
) -> str:
    """
    Save a pandas DataFrame with enterprise best practices:
      - Atomic writes (prevent corrupted files)
      - Format validation
      - Auto-extension correction
      - Optional versioning (v1, v2, ...)
      - Optional timestamping (YYYYMMDD_HHMMSS)
      - Safe directory creation

    Args:
        df: DataFrame to save
        save_path: Base path (can omit extension)
        save_format: parquet | csv | feather
        versioning: Whether to auto-increment version numbers
        timestamp: Whether to append timestamp

    Returns:
        Final saved file path (str)
    """

    # ------------------------------
    # Validate DataFrame
    # ------------------------------
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if df.empty:
        raise ValueError("DataFrame is empty and cannot be saved.")

    # ------------------------------
    # Validate format
    # ------------------------------
    valid_formats = {"parquet", "csv", "feather"}
    save_format = save_format.lower()

    if save_format not in valid_formats:
        raise ValueError(f"Unsupported format '{save_format}'. Choose from: {valid_formats}")

    # ------------------------------
    # Prepare directory
    # ------------------------------
    dir_path = os.path.dirname(save_path)
    if dir_path:
        os.makedirs(dir_path, exist_ok=True)

    # ------------------------------
    # Ensure extension
    # ------------------------------
    ext_map = {"parquet": ".parquet", "csv": ".csv", "feather": ".feather"}
    ext = ext_map[save_format]

    base = save_path
    if save_path.endswith(ext):
        base = save_path[: -len(ext)]

    # ------------------------------
    # Add timestamp
    # ------------------------------
    if timestamp:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = f"{base}_{ts}"

    # ------------------------------
    # Add versioning (v1, v2, ...)
    # ------------------------------
    if versioning:
        existing = os.listdir(dir_path or ".")
        pattern = re.compile(rf"^{re.escape(os.path.basename(base))}_v(\d+){re.escape(ext)}$")

        versions = []
        for f in existing:
            match = pattern.match(f)
            if match:
                versions.append(int(match.group(1)))

        next_ver = max(versions) + 1 if versions else 1
        base = f"{base}_v{next_ver}"

    # ------------------------------
    # Final save path
    # ------------------------------
    final_path = base + ext

    # ------------------------------
    # Atomic save: write → replace (cross-device safe)
    # ------------------------------
    tmp_dir = dir_path or "."
    with tempfile.NamedTemporaryFile(delete=False, dir=tmp_dir) as tmp:
        tmp_name = tmp.name

    try:
        if save_format == "parquet":
            df.to_parquet(tmp_name, index=False)
        elif save_format == "csv":
            df.to_csv(tmp_name, index=False)
        elif save_format == "feather":
            df.to_feather(tmp_name)

        os.replace(tmp_name, final_path)  # same filesystem, safe

    except Exception as e:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise RuntimeError(f"Failed to save DataFrame: {e}")

    return final_path
