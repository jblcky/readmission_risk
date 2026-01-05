# src/utils/versioning.py
import os
import re

VERSION_PATTERN = re.compile(r"_v(\d+)_")

def get_next_model_version(model_dir: str, model_name: str) -> int:
    """
    Returns the next integer model version (v1, v2, v3, ...)
    """
    if not os.path.exists(model_dir):
        return 1

    versions = []

    for fname in os.listdir(model_dir):
        if not fname.startswith(model_name):
            continue

        match = VERSION_PATTERN.search(fname)
        if match:
            versions.append(int(match.group(1)))

    return max(versions) + 1 if versions else 1
