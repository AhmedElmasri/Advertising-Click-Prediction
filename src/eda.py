"""Lightweight exploratory data analysis outputs."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.config import CLICK_DISTRIBUTION_PATH, CORRELATION_HEATMAP_PATH, TARGET_COLUMN


def save_clicked_distribution(df: pd.DataFrame, output_path: Path = CLICK_DISTRIBUTION_PATH) -> None:
    """Save class distribution plot for Clicked on Ad."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts = df[TARGET_COLUMN].value_counts().sort_index()

    plt.figure(figsize=(6, 4))
    counts.plot(kind="bar")
    plt.title("Clicked on Ad Distribution")
    plt.xlabel("Clicked on Ad")
    plt.ylabel("Count")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_numeric_correlation_heatmap(df: pd.DataFrame, output_path: Path = CORRELATION_HEATMAP_PATH) -> None:
    """Save a simple numeric correlation heatmap without changing the dataset."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    numeric_df = df.select_dtypes(include="number")
    corr = numeric_df.corr()

    plt.figure(figsize=(8, 6))
    plt.imshow(corr, aspect="auto")
    plt.colorbar(label="Correlation")
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
    plt.yticks(range(len(corr.index)), corr.index)
    plt.title("Numeric Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def generate_eda_outputs(df: pd.DataFrame) -> None:
    """Generate the project EDA figures."""
    save_clicked_distribution(df)
    save_numeric_correlation_heatmap(df)
