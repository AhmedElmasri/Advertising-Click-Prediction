"""Central configuration for the advertising click prediction project."""

from pathlib import Path

# Folder paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORTS_DIR = OUTPUTS_DIR / "reports"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"

# File paths
RAW_DATA_PATH = RAW_DATA_DIR / "advertising.csv"
PROCESSED_FEATURES_PATH = PROCESSED_DATA_DIR / "features.csv"
PROCESSED_TARGET_PATH = PROCESSED_DATA_DIR / "target.csv"
MODEL_PATH = MODELS_DIR / "random_forest_model.joblib"
SCALER_PATH = MODELS_DIR / "scaler.joblib"
FEATURE_NAMES_PATH = MODELS_DIR / "feature_names.joblib"
METADATA_PATH = MODELS_DIR / "metadata.joblib"
METRICS_CSV_PATH = REPORTS_DIR / "model_comparison_metrics.csv"
METRICS_JSON_PATH = REPORTS_DIR / "model_comparison_metrics.json"
CLASSIFICATION_REPORT_PATH = REPORTS_DIR / "classification_report.txt"
CONFUSION_MATRIX_PATH = FIGURES_DIR / "confusion_matrix_random_forest.png"
CLICK_DISTRIBUTION_PATH = FIGURES_DIR / "clicked_on_ad_distribution.png"
CORRELATION_HEATMAP_PATH = FIGURES_DIR / "numeric_correlation_heatmap.png"

# ML settings
TARGET_COLUMN = "Clicked on Ad"
DROP_COLUMNS = ["Ad Topic Line", "Timestamp", TARGET_COLUMN]
CATEGORICAL_COLUMNS = ["City", "Country", "Season", "Period"]
NUMERIC_INPUT_COLUMNS = [
    "Daily Time Spent on Site",
    "Age",
    "Area Income",
    "Daily Internet Usage",
    "Male",
]
TEST_SIZE = 0.20
RANDOM_STATE = 42
INCLUDE_XGBOOST = False
