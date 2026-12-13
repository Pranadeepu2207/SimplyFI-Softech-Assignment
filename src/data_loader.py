"""Dataset loading utilities for CSV and JSON files."""

from pathlib import Path
import pandas as pd


def load_dataset(file_path: str | Path) -> pd.DataFrame:
    """Load a CSV or JSON dataset into a Pandas DataFrame and validate it is non-empty."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix == ".json":
        df = pd.read_json(path)
    else:
        raise ValueError(f"Unsupported dataset format '{suffix}'. Use .csv or .json.")

    df.columns = [str(col).strip().lower() for col in df.columns]

    if df.empty or len(df.columns) == 0:
        raise ValueError("Dataset is empty or contains no columns.")

    return df
