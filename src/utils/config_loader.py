import yaml
import os
from src.utils.logger import setup_logger

logger = setup_logger("ConfigLoader", "synthea_logs/config_loader.log")

REQUIRED_SECTIONS = {
    "fhir_server": ["base_url"],
    "data_paths": ["raw"],
}

def load_config(path: str = "config.yaml"):
    """
    Loads YAML config and validates required fields.
    Automatically resolves config.yaml from project root if no path is given.
    """
    project_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..")
    )

    # Default path points to <project_root>/config.yaml
    if not os.path.isabs(path):
        path = os.path.join(project_root, path)

    if not os.path.exists(path):
        logger.error(f"Config file not found at: {path}")
        raise RuntimeError(f"Missing config file: {path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    logger.info(f"Loaded config: {path}")
    validate_config(config)

    return config


def validate_config(config):
    """
    Validates that required keys exist in YAML.
    Prevents pipeline from running with incomplete configuration.
    """

    errors = []

    for section, keys in REQUIRED_SECTIONS.items():
        if section not in config:
            errors.append(f"Missing section: '{section}'")
            continue

        for key in keys:
            if key not in config[section]:
                errors.append(f"Missing key: '{section}.{key}'")

    # If any required keys are missing, stop the program
    if errors:
        for err in errors:
            logger.error(err)
        raise RuntimeError(
            "Invalid config.yaml — please fix the missing fields above."
        )

    logger.info("Config validation passed successfully.")
