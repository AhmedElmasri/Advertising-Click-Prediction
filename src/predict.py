"""Prediction utilities and command-line inference."""

from __future__ import annotations

import argparse
from typing import Dict

import joblib
import pandas as pd

from src.config import FEATURE_NAMES_PATH, METADATA_PATH, MODEL_PATH, SCALER_PATH
from src.preprocessing import build_single_prediction_frame


def load_artifacts():
    """Load trained model, scaler, feature names, and metadata."""
    missing = [
        str(path)
        for path in [MODEL_PATH, SCALER_PATH, FEATURE_NAMES_PATH, METADATA_PATH]
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing model artifacts. Run `python run_pipeline.py` first. Missing: "
            + ", ".join(missing)
        )

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    feature_names = joblib.load(FEATURE_NAMES_PATH)
    metadata = joblib.load(METADATA_PATH)
    return model, scaler, feature_names, metadata


def predict_click(input_data: Dict[str, object]) -> Dict[str, object]:
    """Predict whether a user will click on an advertisement."""
    model, scaler, feature_names, _ = load_artifacts()
    X_input = build_single_prediction_frame(input_data, feature_names)
    X_scaled = scaler.transform(X_input)

    prediction = int(model.predict(X_scaled)[0])
    probability = None
    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(X_scaled)[0][1])

    return {
        "prediction": prediction,
        "label": "Clicked" if prediction == 1 else "Not Clicked",
        "click_probability": probability,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict advertising click probability.")
    parser.add_argument("--daily-time", type=float, required=True, help="Daily time spent on site")
    parser.add_argument("--age", type=int, required=True, help="User age")
    parser.add_argument("--area-income", type=float, required=True, help="Area income")
    parser.add_argument("--daily-internet", type=float, required=True, help="Daily internet usage")
    parser.add_argument("--male", type=int, choices=[0, 1], required=True, help="1 for male, 0 for female")
    parser.add_argument("--city", type=str, required=True, help="City name from training dataset")
    parser.add_argument("--country", type=str, required=True, help="Country name from training dataset")
    parser.add_argument(
        "--timestamp",
        type=str,
        required=True,
        help="Timestamp like '2016-03-27 00:53:11'",
    )
    return parser


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()

    input_data = {
        "Daily Time Spent on Site": args.daily_time,
        "Age": args.age,
        "Area Income": args.area_income,
        "Daily Internet Usage": args.daily_internet,
        "Male": args.male,
        "City": args.city,
        "Country": args.country,
        "Timestamp": args.timestamp,
    }

    result = predict_click(input_data)
    print(pd.Series(result).to_string())


if __name__ == "__main__":
    main()
