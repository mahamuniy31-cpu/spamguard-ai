"""Model evaluation metrics and comparison helpers for SPAMGUARD AI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Compute real test-set classification metrics for binary spam detection (1=SPAM, 0=HAM)."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Legitimate (Ham)", "Spam"],
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Legitimate (Ham)", "Spam"],
        zero_division=0,
    )

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
        "classification_report_text": report_text,
    }


def load_saved_metrics(metrics_path: Path = DEFAULT_METRICS_PATH) -> Dict[str, Any] | None:
    """Load persisted evaluation metrics from JSON, returning None if unavailable."""
    if not metrics_path.exists():
        return None
    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_comparison_dataframe(metrics_data: Dict[str, Any]) -> pd.DataFrame:
    """Build a side-by-side comparison DataFrame from saved model evaluation metrics."""
    models = metrics_data.get("models", {})
    rows = []
    display_names = {
        "naive_bayes": "Multinomial Naive Bayes",
        "svm": "Linear SVM (LinearSVC)",
    }
    for key, label in display_names.items():
        if key not in models:
            continue
        m = models[key]
        rows.append(
            {
                "Model": label,
                "Accuracy (%)": round(m["accuracy"] * 100, 2),
                "Precision (%)": round(m["precision"] * 100, 2),
                "Recall (%)": round(m["recall"] * 100, 2),
                "F1-Score (%)": round(m["f1_score"] * 100, 2),
            }
        )
    return pd.DataFrame(rows)
