"""Export trained TF-IDF, Naive Bayes, and Linear SVM weights to JSON for static Vercel deployment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from src.evaluation import load_saved_metrics
from src.predict import load_model_artifacts
from src.preprocessing import _init_nltk_components

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PUBLIC_DIR = PROJECT_ROOT / "public"
OUTPUT_JSON_PATH = PUBLIC_ROOT = PUBLIC_DIR / "vercel_weights.json"


def export_bundle(output_path: Path = OUTPUT_JSON_PATH) -> Path:
    """Serialize trained model parameters and real metrics into a compact JSON file."""
    nb_model, svm_model, vectorizer = load_model_artifacts()
    metrics = load_saved_metrics() or {}
    stop_words, _, _ = _init_nltk_components()

    vocab = {str(term): int(idx) for term, idx in vectorizer.vocabulary_.items()}
    # Sort terms by index so lookup arrays align cleanly
    ordered_terms = [""] * len(vocab)
    for term, idx in vocab.items():
        ordered_terms[idx] = term

    payload: Dict[str, Any] = {
        "terms": ordered_terms,
        "idf": [round(float(v), 6) for v in vectorizer.idf_],
        "stopwords": sorted(stop_words),
        "naive_bayes": {
            "class_log_prior": [round(float(v), 6) for v in nb_model.class_log_prior_],
            "feature_log_prob_ham": [round(float(v), 6) for v in nb_model.feature_log_prob_[0]],
            "feature_log_prob_spam": [round(float(v), 6) for v in nb_model.feature_log_prob_[1]],
        },
        "svm": {
            "intercept": round(float(svm_model.intercept_[0]), 6),
            "coef": [round(float(v), 6) for v in svm_model.coef_[0]],
        },
        "metrics": metrics,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))

    return output_path


if __name__ == "__main__":
    out = export_bundle()
    size_kb = out.stat().st_size / 1024.0
    print(f"Exported Vercel inference bundle to {out} ({size_kb:.1f} KB)")
