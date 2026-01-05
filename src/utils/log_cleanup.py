import os
import re
from datetime import datetime, timedelta
from typing import Optional

from src.utils.logger import setup_logger
from src.utils.config_loader import load_config

logger = setup_logger("LogCleanup", "synthea_logs/log_cleanup.log")


# Log timestamp pattern: 2025-11-26 14:32:01
TIMESTAMP_REGEX = re.compile(r'^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})')


def delete_old_log_entries(log_dir: str, retention_days: int = 1) -> None:
    """
    Remove log entries inside each log file that are older than retention_days.

    This preserves the log file but trims its content.

    Parameters
    ----------
    log_dir : str
        Path to the directory containing log files.
    retention_days : int, optional
        Number of days of log entries to keep. Default = 1.
    """
    if not os.path.exists(log_dir):
        logger.warning(f"Log directory does not exist: {log_dir}")
        return

    cutoff = datetime.now() - timedelta(days=retention_days)

    for filename in os.listdir(log_dir):
        file_path = os.path.join(log_dir, filename)

        if not os.path.isfile(file_path):
            continue  # skip subdirectories

        try:
            with open(file_path, "r") as f:
                lines = f.readlines()
        except Exception as e:
            logger.error(f"Could not read file {file_path}: {e}")
            continue

        new_lines = []
        deleted_count = 0

        for line in lines:
            # Try to extract timestamp from log line
            match = TIMESTAMP_REGEX.match(line)

            if not match:
                # Line does not start with timestamp → keep it safely
                new_lines.append(line)
                continue

            try:
                log_time = datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S")
            except ValueError:
                new_lines.append(line)
                continue

            # Keep only log lines newer than cutoff
            if log_time >= cutoff:
                new_lines.append(line)
            else:
                deleted_count += 1

        # Rewrite file with only recent logs
        try:
            with open(file_path, "w") as f:
                f.writelines(new_lines)

            logger.info(
                f"Trimmed {deleted_count} old entries from {file_path}"
            )
        except Exception as e:
            logger.error(f"Failed to rewrite log file {file_path}: {e}")

    logger.info("Log entry cleanup completed.")


def run_log_cleanup_from_config(config_path: Optional[str] = "config.yaml") -> None:
    """
    Load cleanup settings from config and apply log entry cleanup.
    """
    try:
        config = load_config(config_path)
        log_dir = config.get("logs", {}).get("path", "logs")
        retention_days = config.get("logs", {}).get("retention_days", 1)

        logger.info(
            f"Running log cleanup: keeping entries newer than {retention_days} day(s)"
        )

        delete_old_log_entries(log_dir, retention_days)

    except Exception as e:
        logger.error(f"Failed to run log cleanup: {e}")
