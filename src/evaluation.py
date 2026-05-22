"""Model evaluation utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
)

from src.config import (
    CLASSIFICATION_REPORT_PATH,
    CONFUSION_MATRIX_PATH,
    METRICS_CSV_PATH,
    METRICS_JSON_PATH,
)


def evaluate_classifier(model, X_train, X_test, y_train, y_test) -> Dict[str, float]:
    """Return standard classification metrics for a trained model."""
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    return {
        "training_accuracy": accuracy_score(y_train, train_pred),
        "testing_accuracy": accuracy_score(y_test, test_pred),
        "testing_recall": recall_score(y_test, test_pred, zero_division=0),
        "testing_precision": precision_score(y_test, test_pred, zero_division=0),
        "testing_f1": f1_score(y_test, test_pred, zero_division=0),
        "testing_fbeta_0_5": fbeta_score(y_test, test_pred, beta=0.5, zero_division=0),
    }


def save_metrics(metrics: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """Save comparison metrics to CSV and JSON."""
    METRICS_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    metrics_df = pd.DataFrame(metrics).T.reset_index().rename(columns={"index": "model"})
    metrics_df.to_csv(METRICS_CSV_PATH, index=False)
    metrics_df.to_json(METRICS_JSON_PATH, orient="records", indent=2)
    return metrics_df


def save_classification_report(model, X_test, y_test) -> str:
    """Save the final model classification report."""
    CLASSIFICATION_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report = classification_report(y_test, model.predict(X_test), zero_division=0)
    CLASSIFICATION_REPORT_PATH.write_text(report, encoding="utf-8")
    return report


def save_confusion_matrix_plot(model, X_test, y_test, output_path: Path = CONFUSION_MATRIX_PATH) -> None:
    """Save a confusion matrix plot for the final model."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions = model.predict(X_test)
    cm = confusion_matrix(y_test, predictions)

    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=np.array([0, 1]))
    display.plot(values_format="d")
    plt.title("Random Forest Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
