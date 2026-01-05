import json
import os
import hashlib
import tempfile
from datetime import datetime, timezone
from typing import List

from src.utils.logger import setup_logger
from src.utils.config_loader import load_config

config = load_config("config.yaml")

def _hash_feature_list(features: List[str]) -> str:
    """
    Deterministic hash of ordered feature list.
    """
    payload = json.dumps(features, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

def save_feature_list(
    feature_names: List[str],
    save_dir: str = config["artifacts"]["features_dir"],
    base_filename: str = "feature_list"
) -> str:
    """
    Persist feature list to disk with metadata and timestamp.

    Best practices:
    - Atomic write
    - UTF-8 encoding
    - Ordered feature preservation
    - Hash for lineage and drift detection
    """

    if not feature_names:
        raise ValueError("Feature list is empty")

    if not isinstance(feature_names, list):
        raise TypeError("feature_names must be a list of strings")

    if not all(isinstance(f, str) for f in feature_names):
        raise TypeError("All feature names must be strings")

    os.makedirs(save_dir, exist_ok=True)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = f"{base_filename}_{ts}.json"
    final_path = os.path.join(save_dir, filename)
     # Compute feature hash
    feature_hash = _hash_feature_list(feature_names)
    # Automatic schema versioning: hash + timestamp
    schema_version = f"v{feature_hash[:8]}_{ts}"

    payload = {
        "schema_version": schema_version,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "n_features": len(feature_names),
        "feature_ordered": True,
        "feature_hash": _hash_feature_list(feature_names),
        "features": feature_names,
    }

    # ---- Atomic write ----
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        delete=False,
        dir=save_dir,
        suffix=".tmp",
    ) as tmp_file:
        json.dump(payload, tmp_file, indent=2, ensure_ascii=False)
        tmp_path = tmp_file.name

    os.replace(tmp_path, final_path)

    return final_path
