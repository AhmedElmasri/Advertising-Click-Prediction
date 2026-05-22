"""Model training and persistence."""

from __future__ import annotations

from typing import Dict

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    FEATURE_NAMES_PATH,
    METADATA_PATH,
    MODEL_PATH,
    PROCESSED_FEATURES_PATH,
    PROCESSED_TARGET_PATH,
    RANDOM_STATE,
    INCLUDE_XGBOOST,
    SCALER_PATH,
    TEST_SIZE,
)
from src.evaluation import (
    evaluate_classifier,
    save_classification_report,
    save_confusion_matrix_plot,
    save_metrics,
)


def build_model_candidates() -> Dict[str, object]:
    """Create the same model family used in the notebook.

    XGBoost is included only when the package is available, so the project can
    still run in lightweight environments.
    """
    models = {
        "LR": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(),
        "SVC": SVC(),
        "DT": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "RF": RandomForestClassifier(random_state=RANDOM_STATE),
        "Naive Bayes": GaussianNB(),
    }

    if INCLUDE_XGBOOST:
        try:
            from xgboost import XGBClassifier

            models["XGB"] = XGBClassifier(
                random_state=RANDOM_STATE,
                eval_metric="logloss",
                n_estimators=50,
                max_depth=3,
                tree_method="hist",
                n_jobs=1,
            )
        except Exception:
            # Optional dependency. The original notebook imported XGBoost, but the
            # final selected model is Random Forest, so training can continue.
            pass

    return models


def split_and_scale(X: pd.DataFrame, y: pd.Series):
    """Split the dataset and apply StandardScaler as in the notebook."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    scaler = StandardScaler()
    scaler.fit(X_train)

    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def train_and_compare_models(X: pd.DataFrame, y: pd.Series):
    """Train all notebook models and return metrics plus the selected RF model."""
    X_train, X_test, y_train, y_test, scaler = split_and_scale(X, y)
    metrics = {}
    trained_models = {}

    for model_name, model in build_model_candidates().items():
        model.fit(X_train, y_train)
        trained_models[model_name] = model
        metrics[model_name] = evaluate_classifier(model, X_train, X_test, y_train, y_test)

    metrics_df = save_metrics(metrics)
    final_model = trained_models["RF"]
    save_classification_report(final_model, X_test, y_test)
    save_confusion_matrix_plot(final_model, X_test, y_test)

    return final_model, scaler, metrics_df


def save_training_artifacts(
    model,
    scaler,
    feature_names,
    metadata,
    X: pd.DataFrame,
    y: pd.Series,
) -> None:
    """Persist model, scaler, feature names, metadata, and processed data."""
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROCESSED_FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(feature_names, FEATURE_NAMES_PATH)
    joblib.dump(metadata, METADATA_PATH)

    X.to_csv(PROCESSED_FEATURES_PATH, index=False)
    y.to_csv(PROCESSED_TARGET_PATH, index=False)
