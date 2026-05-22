"""End-to-end ML pipeline runner."""

from pathlib import Path

from src.config import RAW_DATA_PATH
from src.data_loader import load_raw_data
from src.eda import generate_eda_outputs
from src.model_training import save_training_artifacts, train_and_compare_models
from src.preprocessing import preprocess_training_data


def run_training_pipeline(data_path: Path = RAW_DATA_PATH):
    """Run the complete notebook-to-production training workflow."""
    df = load_raw_data(data_path)
    generate_eda_outputs(df)

    X, y, feature_names, metadata = preprocess_training_data(df)
    model, scaler, metrics_df = train_and_compare_models(X, y)

    save_training_artifacts(model, scaler, feature_names, metadata, X, y)
    return metrics_df
