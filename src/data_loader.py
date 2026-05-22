"""Data loading utilities."""

from pathlib import Path
import pandas as pd

from src.config import RAW_DATA_PATH


def load_raw_data(file_path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw advertising dataset from CSV.

    Parameters
    ----------
    file_path:
        Path to the advertising CSV file.

    Returns
    -------
    pd.DataFrame
        Raw dataset.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {file_path}")

    return pd.read_csv(file_path)
