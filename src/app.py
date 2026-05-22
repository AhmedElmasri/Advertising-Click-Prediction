"""Streamlit application for advertising click prediction."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

# Allow `streamlit run src/app.py` from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import RAW_DATA_PATH
from src.data_loader import load_raw_data
from src.predict import load_artifacts, predict_click


st.set_page_config(
    page_title="Advertising Click Prediction",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def cached_artifacts():
    return load_artifacts()


@st.cache_data
def cached_raw_data():
    return load_raw_data(RAW_DATA_PATH)


st.title("Advertising Click Prediction")
st.write(
    "This app uses the trained Random Forest model to predict whether a user is likely "
    "to click on an online advertisement."
)

try:
    model, scaler, feature_names, metadata = cached_artifacts()
    df = cached_raw_data()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.info("Run the training pipeline first: `python run_pipeline.py`")
    st.stop()

left_col, right_col = st.columns([1, 1])

with left_col:
    st.subheader("User Profile Inputs")
    daily_time = st.number_input(
        "Daily Time Spent on Site",
        min_value=0.0,
        max_value=200.0,
        value=float(df["Daily Time Spent on Site"].median()),
        step=1.0,
    )
    age = st.number_input(
        "Age",
        min_value=10,
        max_value=100,
        value=int(df["Age"].median()),
        step=1,
    )
    area_income = st.number_input(
        "Area Income",
        min_value=0.0,
        value=float(df["Area Income"].median()),
        step=1000.0,
    )
    daily_internet = st.number_input(
        "Daily Internet Usage",
        min_value=0.0,
        max_value=500.0,
        value=float(df["Daily Internet Usage"].median()),
        step=1.0,
    )
    male = st.radio("Gender Indicator", options=[0, 1], format_func=lambda x: "Male" if x == 1 else "Female")

with right_col:
    st.subheader("Location and Time Inputs")
    city = st.selectbox("City", metadata["cities"])
    country = st.selectbox("Country", metadata["countries"])
    selected_date = st.date_input("Date", value=datetime(2016, 3, 27).date())
    selected_time = st.time_input("Time", value=datetime(2016, 3, 27, 12, 0, 0).time())
    timestamp = datetime.combine(selected_date, selected_time).strftime("%Y-%m-%d %H:%M:%S")

input_data = {
    "Daily Time Spent on Site": daily_time,
    "Age": age,
    "Area Income": area_income,
    "Daily Internet Usage": daily_internet,
    "Male": male,
    "City": city,
    "Country": country,
    "Timestamp": timestamp,
}

st.divider()

if st.button("Predict Click", type="primary"):
    result = predict_click(input_data)

    metric_col_1, metric_col_2 = st.columns(2)
    metric_col_1.metric("Prediction", result["label"])

    if result["click_probability"] is not None:
        metric_col_2.metric("Click Probability", f"{result['click_probability']:.2%}")

    st.write("Input used for prediction:")
    st.dataframe(pd.DataFrame([input_data]), use_container_width=True)

with st.expander("Dataset preview"):
    st.dataframe(df.head(20), use_container_width=True)
    st.write(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")
