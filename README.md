# Advertising Click Prediction Pipeline

## Project Overview

This project converts the original Jupyter Notebook workflow into a clean, modular, production-style machine learning pipeline. The goal is to predict whether a user will click on an online advertisement based on user behavior, demographic, location, and timestamp-related features.

The original notebook logic was preserved as much as possible:

1. Load the advertising dataset.
2. Convert the `Timestamp` column to datetime.
3. Create `Season` and `Period` features from `Timestamp`.
4. One-hot encode `City`, `Country`, `Season`, and `Period`.
5. Drop `Ad Topic Line`, `Timestamp`, and `Clicked on Ad` from the feature matrix.
6. Split the data into training and testing sets.
7. Scale the features using `StandardScaler`.
8. Train and compare multiple classifiers.
9. Save a final `RandomForestClassifier` model.
10. Provide a Streamlit app for interactive prediction.

A fixed `random_state` was added to make the results reproducible.

## Dataset Description

The raw dataset is stored in:

```text
data/raw/advertising.csv
```

Main columns:

| Column | Description |
|---|---|
| `Daily Time Spent on Site` | Average time spent by the user on the website |
| `Age` | User age |
| `Area Income` | Average income of the user area |
| `Daily Internet Usage` | Average daily internet usage |
| `Ad Topic Line` | Text description of the advertisement topic |
| `City` | User city |
| `Male` | Gender indicator: 1 = male, 0 = female |
| `Country` | User country |
| `Timestamp` | Time of user interaction |
| `Clicked on Ad` | Target variable: 1 = clicked, 0 = not clicked |

## Project Structure

```text
advertising_ml_pipeline/
│
├── data/
│   ├── raw/
│   │   └── advertising.csv
│   └── processed/
│       ├── features.csv
│       └── target.csv
│
├── notebooks/
│   └── Train.ipynb
│
├── src/
│   ├── __init__.py
│   ├── app.py
│   ├── config.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── evaluation.py
│   ├── model_training.py
│   ├── pipeline.py
│   ├── predict.py
│   └── preprocessing.py
│
├── models/
│   ├── random_forest_model.joblib
│   ├── scaler.joblib
│   ├── feature_names.joblib
│   └── metadata.joblib
│
├── outputs/
│   ├── figures/
│   │   ├── clicked_on_ad_distribution.png
│   │   ├── confusion_matrix_random_forest.png
│   │   └── numeric_correlation_heatmap.png
│   └── reports/
│       ├── classification_report.txt
│       ├── model_comparison_metrics.csv
│       └── model_comparison_metrics.json
│
├── .gitignore
├── README.md
├── requirements.txt
└── run_pipeline.py
```

## Installation Steps

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows PowerShell:

```bash
.venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## How to Run the Pipeline

From the project root folder, run:

```bash
python run_pipeline.py
```

This command will:

- Load the raw dataset.
- Generate EDA figures.
- Preprocess the dataset.
- Train and compare the machine learning models.
- Save the final Random Forest model.
- Save the scaler, feature names, metadata, processed data, reports, and figures.

## How to Run the Streamlit App

After running the training pipeline, start the app with:

```bash
streamlit run src/app.py
```

The app allows you to enter user behavior, demographic, location, and timestamp inputs, then returns:

- Predicted class: `Clicked` or `Not Clicked`
- Click probability from the Random Forest model

## Command-Line Prediction Example

After running the training pipeline, you can also make a prediction from the terminal:

```bash
python -m src.predict ^
  --daily-time 68.95 ^
  --age 35 ^
  --area-income 61833.90 ^
  --daily-internet 256.09 ^
  --male 0 ^
  --city "Wrightburgh" ^
  --country "Tunisia" ^
  --timestamp "2016-03-27 00:53:11"
```

For macOS/Linux, replace `^` with `\` for line continuation.

## Expected Outputs

After running `python run_pipeline.py`, the following outputs are generated:

```text
models/random_forest_model.joblib
models/scaler.joblib
models/feature_names.joblib
models/metadata.joblib

data/processed/features.csv
data/processed/target.csv

outputs/reports/model_comparison_metrics.csv
outputs/reports/model_comparison_metrics.json
outputs/reports/classification_report.txt

outputs/figures/clicked_on_ad_distribution.png
outputs/figures/numeric_correlation_heatmap.png
outputs/figures/confusion_matrix_random_forest.png
```

## Notes

- The final selected model follows the notebook and uses `RandomForestClassifier`.
- The original notebook compared Logistic Regression, KNN, SVC, Decision Tree, Random Forest, XGBoost, and Naive Bayes.
- XGBoost is supported as an optional model candidate. It is skipped by default in `src/config.py` to keep the command-line pipeline lightweight. Set `INCLUDE_XGBOOST = True` in `src/config.py` if you want to include it in the model comparison.
- The raw notebook is preserved under `notebooks/Train.ipynb` for reference.
