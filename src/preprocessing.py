"""Preprocessing and feature engineering functions."""

from __future__ import annotations

from typing import Dict, List, Tuple

import pandas as pd

from src.config import (
    CATEGORICAL_COLUMNS,
    DROP_COLUMNS,
    NUMERIC_INPUT_COLUMNS,
    TARGET_COLUMN,
)


def get_season(timestamp: pd.Timestamp) -> str:
    """Convert a timestamp to the same seasonal feature used in the notebook."""
    if pd.isna(timestamp):
        return "Unknown"
    if timestamp.month in [12, 1, 2]:
        return "Winter"
    if timestamp.month in [3, 4, 5]:
        return "Spring"
    if timestamp.month in [6, 7, 8]:
        return "Summer"
    return "Autumn"


def get_period(timestamp: pd.Timestamp) -> str:
    """Convert a timestamp into Morning/Evening using the original notebook logic."""
    if pd.isna(timestamp):
        return "Unknown"
    return "Morning" if timestamp.hour in range(13) else "Evening"


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Convert Timestamp and add Season and Period columns."""
    df = df.copy()
    df["Timestamp"] = pd.to_datetime(
        df["Timestamp"], format="%Y-%m-%d %H:%M:%S", errors="coerce"
    )
    df["Season"] = df["Timestamp"].apply(get_season)
    df["Period"] = df["Timestamp"].apply(get_period)
    return df


def preprocess_training_data(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series, List[str], Dict[str, List[str]]]:
    """Prepare model-ready features and target.

    The logic follows the notebook:
    1. Parse Timestamp.
    2. Create Season and Period.
    3. Apply one-hot encoding to City, Country, Season, and Period.
    4. Drop Ad Topic Line, Timestamp, and target from X.
    """
    required_columns = set(NUMERIC_INPUT_COLUMNS + ["Ad Topic Line", "City", "Country", "Timestamp", TARGET_COLUMN])
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    df = add_time_features(df)

    metadata = {
        "cities": sorted(df["City"].dropna().unique().tolist()),
        "countries": sorted(df["Country"].dropna().unique().tolist()),
        "seasons": sorted(df["Season"].dropna().unique().tolist()),
        "periods": sorted(df["Period"].dropna().unique().tolist()),
        "numeric_input_columns": NUMERIC_INPUT_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "target_column": TARGET_COLUMN,
    }

    encoded_df = pd.get_dummies(
        df,
        columns=CATEGORICAL_COLUMNS,
        drop_first=True,
    )

    X = encoded_df.drop(DROP_COLUMNS, axis=1)
    y = encoded_df[TARGET_COLUMN]

    # Ensure all dummy columns are numeric and stable for saving/loading.
    X = X.astype(float)
    feature_names = X.columns.tolist()
    return X, y, feature_names, metadata


def build_single_prediction_frame(
    input_data: Dict[str, object], feature_names: List[str]
) -> pd.DataFrame:
    """Create a one-row feature frame aligned to training feature columns.

    This mirrors the training one-hot encoded layout. If a selected category is
    the dropped reference category, all matching dummy columns remain zero.
    """
    row = {feature: 0.0 for feature in feature_names}

    for col in NUMERIC_INPUT_COLUMNS:
        if col not in input_data:
            raise ValueError(f"Missing input value for: {col}")
        row[col] = float(input_data[col])

    timestamp = pd.to_datetime(input_data.get("Timestamp"), errors="coerce")
    city = str(input_data.get("City", ""))
    country = str(input_data.get("Country", ""))
    season = get_season(timestamp)
    period = get_period(timestamp)

    for candidate in [f"City_{city}", f"Country_{country}", f"Season_{season}", f"Period_{period}"]:
        if candidate in row:
            row[candidate] = 1.0

    return pd.DataFrame([row], columns=feature_names)
