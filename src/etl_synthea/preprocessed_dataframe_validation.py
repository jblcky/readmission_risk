import pandas as pd
import numpy as np
import logging

from src.utils.logger import setup_logger

# ----------------------------
# Logging configuration
# ----------------------------
logger = setup_logger("PreprocessedValidation","synthea_logs/preprocessed_validation.log")

# ----------------------------
# Expected columns
# ----------------------------
expected_cols = [
    "ETHNICITY_bin",
    "AGE",
    "ADMISSION_FREQ",
    "ELIXHAUSER_SCORE",
    "ENCOUNTER_YEAR",
    "log_LENGTH_OF_STAY",
    "log_HEALTHCARE_EXPENSES",
    "log_TSLA_DAYS",
    "log_PAYER_COVERAGE",
    "log_BASE_ENCOUNTER_COST",
    "log_TOTAL_CLAIM_COST",
    "log_INCOME",
]

binary_cols = ["ETHNICITY_bin"]
scaled_cols = [
    "AGE", "ADMISSION_FREQ", "ELIXHAUSER_SCORE",
    "ENCOUNTER_YEAR"
]
log_cols = ["log_LENGTH_OF_STAY", "log_HEALTHCARE_EXPENSES", "log_TSLA_DAYS",
            "log_PAYER_COVERAGE", "log_BASE_ENCOUNTER_COST", "log_TOTAL_CLAIM_COST",
            "log_INCOME"
            ]

# ----------------------------
# Validation Functions
# ----------------------------
def validate_columns(df: pd.DataFrame, expected_cols: list):
    missing = [col for col in expected_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in DataFrame: {missing}")
    logging.info("All expected columns exist.")

def check_binary(col_data: pd.Series):
    return pd.api.types.is_integer_dtype(col_data) and col_data.nunique() > 1

def check_scaled(col_data: pd.Series, atol=1e-6):
    mean_ok = np.isclose(col_data.mean(), 0, atol=atol)
    std_ok = np.isclose(col_data.std(), 1, atol=atol)
    return mean_ok and std_ok

def check_log(col_data: pd.Series):
    return np.isfinite(col_data).all()

def generate_summary_report(df: pd.DataFrame):
    """Generate report with pass/fail flags for each column."""
    report = []
    for col in expected_cols:
        col_data = df[col]
        dtype = col_data.dtype
        numeric = pd.api.types.is_numeric_dtype(col_data)
        mean = col_data.mean() if numeric else np.nan
        std = col_data.std() if numeric else np.nan
        min_val = col_data.min() if numeric else np.nan
        max_val = col_data.max() if numeric else np.nan
        unique_vals = col_data.nunique()

        # Determine pass/fail based on type of column
        if col in binary_cols:
            status = "PASS" if check_binary(col_data) else "FAIL"
        elif col in scaled_cols:
            status = "PASS" if check_scaled(col_data) else "FAIL"
        elif col in log_cols:
            status = "PASS" if check_log(col_data) else "FAIL"
        else:
            status = "PASS"  # default for other columns

        report.append({
            "column": col,
            "dtype": dtype,
            "mean": mean,
            "std": std,
            "min": min_val,
            "max": max_val,
            "unique_values": unique_vals,
            "status": status
        })

    report_df = pd.DataFrame(report)
    logging.info("Summary report generated with pass/fail flags.")
    return report_df

def validate_transformed_df(df: pd.DataFrame):
    """Run full validation pipeline and generate report."""
    validate_columns(df, expected_cols)
    report_df = generate_summary_report(df)
    logging.info("\n%s", report_df.to_string(index=False))
    logging.info("DataFrame validation completed successfully.")
    return report_df

# ----------------------------
# Example usage
# ----------------------------
if __name__ == "__main__":
    # df_transformed = pd.read_csv("transformed_data.csv")
    # report = validate_transformed_df(df_transformed)
    pass
