import os
import re

def get_latest_file(folder: str, base_name: str, extensions=("parquet", "csv", "feather")) -> str:
    """
    Returns the latest versioned/timestamped file in a folder matching base_name.
    """
    pattern = re.compile(rf"^{base_name}.*\.({'|'.join(extensions)})$")
    files = [f for f in os.listdir(folder) if pattern.match(f)]
    if not files:
        raise FileNotFoundError(f"No files found for {base_name} in {folder}")

    def extract_ts(f):
        match = re.search(r"(\d{8}_\d{6})", f)
        return match.group(1) if match else "00000000_000000"

    latest_file = max(files, key=extract_ts)
    return os.path.join(folder, latest_file)
