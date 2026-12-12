"""Prediction and feature explanation utilities for SPAMGUARD AI."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

from src.preprocessing import batch_preprocess, preprocess_text
from src.train_model import NB_MODEL_PATH, SVM_MODEL_PATH, VECTORIZER_PATH

MODEL_ALIASES = {
    "naive bayes": "naive_bayes",
    "multinomial naive bayes": "naive_bayes",
    "naive_bayes": "naive_bayes",
    "nb": "naive_bayes",
    "svm": "svm",
    "linear svm": "svm",
    "linearsvc": "svm",
}


def normalize_model_key(model_name: str) -> str:
    """Normalize UI/API model names to canonical keys ('naive_bayes' or 'svm')."""
    key = MODEL_ALIASES.get(model_name.strip().lower())
    if key is None:
        raise ValueError(f"Unsupported model '{model_name}'. Choose 'Naive Bayes' or 'Linear SVM'.")
    return key


def models_exist(models_dir: Path | None = None) -> bool:
    """Return True if all required trained artifacts exist on disk."""
    if models_dir is None:
        return NB_MODEL_PATH.exists() and SVM_MODEL_PATH.exists() and VECTORIZER_PATH.exists()
    return (
        (models_dir / "naive_bayes_model.pkl").exists()
        and (models_dir / "svm_model.pkl").exists()
        and (models_dir / "tfidf_vectorizer.pkl").exists()
    )


@lru_cache(maxsize=2)
def load_model_artifacts(models_dir_str: str | None = None) -> Tuple[Any, Any, Any]:
    """Load and cache trained Naive Bayes, Linear SVM, and TF-IDF vectorizer."""
    if models_dir_str is None:
        nb_path, svm_path, vec_path = NB_MODEL_PATH, SVM_MODEL_PATH, VECTORIZER_PATH
    else:
        base = Path(models_dir_str)
        nb_path = base / "naive_bayes_model.pkl"
        svm_path = base / "svm_model.pkl"
        vec_path = base / "tfidf_vectorizer.pkl"

    missing = [str(p) for p in (nb_path, svm_path, vec_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Trained model artifacts are missing: "
            + ", ".join(missing)
            + ". Run `python -m src.train_model` first."
        )

    nb_model = joblib.load(nb_path)
    svm_model = joblib.load(svm_path)
    vectorizer = joblib.load(vec_path)
    return nb_model, svm_model, vectorizer


def clear_model_cache() -> None:
    """Clear cached model artifacts (useful after retraining)."""
    load_model_artifacts.cache_clear()


def _extract_top_features(
    model: Any,
    model_key: str,
    vectorizer: Any,
    x_vec: Any,
    top_k: int = 8,
) -> List[Dict[str, Any]]:
    """Compute top contributing n-gram features present in the analyzed message."""
    row = x_vec.getrow(0)
    nonzero_indices = row.indices
    if len(nonzero_indices) == 0:
        return []

    feature_names = vectorizer.get_feature_names_out()

    if model_key == "naive_bayes":
        # Positive log-odds difference favors class 1 (SPAM); negative favors class 0 (HAM)
        weights = model.feature_log_prob_[1] - model.feature_log_prob_[0]
    else:
        # LinearSVC coef_ > 0 pushes toward class 1 (SPAM); < 0 pushes toward class 0 (HAM)
        weights = model.coef_[0]

    contributions = []
    for idx, tfidf_val in zip(nonzero_indices, row.data):
        score = float(weights[idx] * tfidf_val)
        contributions.append(
            {
                "term": str(feature_names[idx]),
                "tfidf": round(float(tfidf_val), 4),
                "impact": round(score, 4),
                "abs_impact": abs(score),
                "direction": "SPAM" if score >= 0 else "LEGITIMATE",
            }
        )

    contributions.sort(key=lambda item: item["abs_impact"], reverse=True)
    return [
        {k: v for k, v in item.items() if k != "abs_impact"}
        for item in contributions[:top_k]
    ]


def predict_email(
    body: str,
    subject: str = "",
    model_name: str = "Naive Bayes",
    models_dir: Path | None = None,
) -> Dict[str, Any]:
    """Classify a single email (subject + body) as SPAM or LEGITIMATE EMAIL."""
    subject_clean = (subject or "").strip()
    body_clean = (body or "").strip()
    combined_raw = f"{subject_clean} {body_clean}".strip()

    if not combined_raw:
        raise ValueError("Please enter an email subject or message body before analyzing.")

    cleaned_text = preprocess_text(combined_raw)
    if not cleaned_text:
        raise ValueError(
            "No analyzable text tokens remained after preprocessing. "
            "Please include readable English words in the email content."
        )

    model_key = normalize_model_key(model_name)
    nb_model, svm_model, vectorizer = load_model_artifacts(
        str(models_dir) if models_dir is not None else None
    )

    x_vec = vectorizer.transform([cleaned_text])
    model = nb_model if model_key == "naive_bayes" else svm_model
    pred = int(model.predict(x_vec)[0])
    is_spam = pred == 1

    supports_confidence = model_key == "naive_bayes"
    confidence: float | None = None
    spam_probability: float | None = None
    decision_score: float | None = None

    if supports_confidence:
        probs = model.predict_proba(x_vec)[0]
        spam_probability = round(float(probs[1] * 100.0), 2)
        confidence = round(float(np.max(probs) * 100.0), 2)
        display_model_name = "Multinomial Naive Bayes"
    else:
        decision_score = round(float(model.decision_function(x_vec)[0]), 4)
        display_model_name = "Linear SVM (LinearSVC)"

    top_features = _extract_top_features(model, model_key, vectorizer, x_vec)

    return {
        "prediction": "SPAM" if is_spam else "HAM",
        "display_label": "SPAM DETECTED" if is_spam else "LEGITIMATE EMAIL",
        "is_spam": is_spam,
        "model_key": model_key,
        "model_name": display_model_name,
        "supports_confidence": supports_confidence,
        "confidence": confidence,
        "spam_probability": spam_probability,
        "decision_score": decision_score,
        "cleaned_text": cleaned_text,
        "token_count": len(cleaned_text.split()),
        "top_features": top_features,
    }


def predict_batch(
    messages: List[str],
    model_name: str = "Naive Bayes",
    models_dir: Path | None = None,
) -> pd.DataFrame:
    """Classify a list of email/message strings in batch and return a results DataFrame."""
    if not messages:
        raise ValueError("No messages provided for bulk classification.")

    model_key = normalize_model_key(model_name)
    nb_model, svm_model, vectorizer = load_model_artifacts(
        str(models_dir) if models_dir is not None else None
    )
    model = nb_model if model_key == "naive_bayes" else svm_model

    raw_series = ["" if m is None or (isinstance(m, float) and np.isnan(m)) else str(m) for m in messages]
    cleaned_list = batch_preprocess(raw_series)
    x_vec = vectorizer.transform(cleaned_list)
    preds = model.predict(x_vec)

    rows = []
    if model_key == "naive_bayes":
        probs = model.predict_proba(x_vec)
        for idx, (raw, cleaned, pred, prob) in enumerate(zip(raw_series, cleaned_list, preds, probs)):
            if not raw.strip() or not cleaned:
                rows.append(
                    {
                        "row_number": idx + 1,
                        "message": raw,
                        "prediction": "UNANALYZED (EMPTY)",
                        "is_spam": False,
                        "confidence_pct": None,
                        "decision_score": None,
                        "score_display": "N/A (No analyzable text)",
                    }
                )
                continue
            is_spam = int(pred) == 1
            conf = round(float(np.max(prob) * 100.0), 2)
            rows.append(
                {
                    "row_number": idx + 1,
                    "message": raw,
                    "prediction": "SPAM" if is_spam else "LEGITIMATE",
                    "is_spam": is_spam,
                    "confidence_pct": conf,
                    "decision_score": None,
                    "score_display": f"{conf:.2f}% confidence",
                }
            )
    else:
        scores = model.decision_function(x_vec)
        for idx, (raw, cleaned, pred, score) in enumerate(zip(raw_series, cleaned_list, preds, scores)):
            if not raw.strip() or not cleaned:
                rows.append(
                    {
                        "row_number": idx + 1,
                        "message": raw,
                        "prediction": "UNANALYZED (EMPTY)",
                        "is_spam": False,
                        "confidence_pct": None,
                        "decision_score": None,
                        "score_display": "N/A (No analyzable text)",
                    }
                )
                continue
            is_spam = int(pred) == 1
            sc = round(float(score), 4)
            rows.append(
                {
                    "row_number": idx + 1,
                    "message": raw,
                    "prediction": "SPAM" if is_spam else "LEGITIMATE",
                    "is_spam": is_spam,
                    "confidence_pct": None,
                    "decision_score": sc,
                    "score_display": f"{sc:+.4f} margin score",
                }
            )

    return pd.DataFrame(rows)
