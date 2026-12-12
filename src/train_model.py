"""Model training pipeline for SPAMGUARD AI.

Trains and evaluates both Multinomial Naive Bayes and Linear SVM (LinearSVC)
using TF-IDF features on preprocessed text, then persists the trained models,
vectorizer, and real evaluation metrics via Joblib and JSON.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src.data_loader import DEFAULT_DATASET_PATH, clean_spam_dataframe, load_dataset
from src.evaluation import DEFAULT_METRICS_PATH, evaluate_model
from src.preprocessing import batch_preprocess

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
NB_MODEL_PATH = MODELS_DIR / "naive_bayes_model.pkl"
SVM_MODEL_PATH = MODELS_DIR / "svm_model.pkl"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"


def train_and_save_models(
    df_override: pd.DataFrame | None = None,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    models_dir: Path = MODELS_DIR,
    test_size: float = 0.2,
    random_state: int = 42,
    force_download: bool = False,
) -> Dict[str, Any]:
    """Run end-to-end data loading, preprocessing, training, evaluation, and artifact saving."""
    if df_override is not None:
        df_clean, dataset_stats = clean_spam_dataframe(df_override)
        dataset_stats["source"] = "user_uploaded_csv"
    else:
        df_clean, dataset_stats = load_dataset(
            dataset_path=dataset_path,
            force_download=force_download,
        )

    if len(df_clean) < 20 or df_clean["target"].nunique() < 2:
        raise ValueError(
            "Dataset must contain at least 20 cleaned rows and both 'ham' and 'spam' classes."
        )

    # Consistent preprocessing before vectorization
    cleaned_messages = batch_preprocess(df_clean["message"].tolist())
    df_clean = df_clean.copy()
    df_clean["cleaned_message"] = cleaned_messages

    # Drop records whose text becomes empty after stopword/punctuation removal
    non_empty_mask = df_clean["cleaned_message"].str.len() > 0
    df_clean = df_clean[non_empty_mask].reset_index(drop=True)
    dataset_stats["empty_after_preprocessing_removed"] = int((~non_empty_mask).sum())
    dataset_stats["modeled_rows"] = int(len(df_clean))

    X = df_clean["cleaned_message"].tolist()
    y = df_clean["target"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    # Fit TF-IDF exclusively on training data to avoid data leakage
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # 1. Multinomial Naive Bayes
    nb_model = MultinomialNB(alpha=0.5)
    nb_model.fit(X_train_vec, y_train)
    nb_preds = nb_model.predict(X_test_vec)
    nb_metrics = evaluate_model(y_test, nb_preds)
    nb_metrics["hyperparameters"] = {"alpha": 0.5}
    nb_metrics["supports_probability"] = True

    # 2. Linear SVM
    svm_model = LinearSVC(C=1.0, random_state=random_state)
    svm_model.fit(X_train_vec, y_train)
    svm_preds = svm_model.predict(X_test_vec)
    svm_metrics = evaluate_model(y_test, svm_preds)
    svm_metrics["hyperparameters"] = {"C": 1.0, "random_state": random_state}
    svm_metrics["supports_probability"] = False

    # Save artifacts
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(nb_model, models_dir / "naive_bayes_model.pkl")
    joblib.dump(svm_model, models_dir / "svm_model.pkl")
    joblib.dump(vectorizer, models_dir / "tfidf_vectorizer.pkl")

    metrics_payload: Dict[str, Any] = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_stats": dataset_stats,
        "split_info": {
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "test_size": test_size,
            "random_state": random_state,
            "tfidf_vocab_size": int(len(vectorizer.vocabulary_)),
            "ngram_range": [1, 2],
            "max_features": 5000,
        },
        "models": {
            "naive_bayes": nb_metrics,
            "svm": svm_metrics,
        },
    }

    metrics_path = models_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    return metrics_payload


if __name__ == "__main__":
    print("Training SPAMGUARD AI models...")
    results = train_and_save_models()
    print("Dataset stats:", json.dumps(results["dataset_stats"], indent=2))
    print("Split info:", json.dumps(results["split_info"], indent=2))
    for model_key, m in results["models"].items():
        print(
            f"[{model_key}] Accuracy={m['accuracy']:.4f}, "
            f"Precision={m['precision']:.4f}, Recall={m['recall']:.4f}, F1={m['f1_score']:.4f}"
        )
    print(f"Artifacts saved to {MODELS_DIR} and metrics to {DEFAULT_METRICS_PATH}")
