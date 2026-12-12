"""Comprehensive automated test suite for SPAMGUARD AI."""

from __future__ import annotations

import py_compile
from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import clean_spam_dataframe
from src.evaluation import load_saved_metrics
from src.predict import (
    clear_model_cache,
    load_model_artifacts,
    models_exist,
    predict_batch,
    predict_email,
)
from src.preprocessing import preprocess_text
from src.train_model import train_and_save_models

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_preprocessing_pipeline() -> None:
    raw = "URGENT!! Win $1000 CASH now at https://spam.example.com! Call 12345..."
    cleaned = preprocess_text(raw)
    assert cleaned == cleaned.lower()
    assert "!" not in cleaned
    assert "12345" not in cleaned
    assert "urgent" in cleaned
    assert "win" in cleaned
    assert preprocess_text(None) == ""
    assert preprocess_text("   ") == ""


def test_data_cleaning_removes_missing_and_duplicates() -> None:
    df = pd.DataFrame(
        {
            "label": ["ham", "spam", "spam", None, "ham"],
            "message": [
                "Meeting at 10am tomorrow",
                "FREE prize win cash now",
                "FREE prize win cash now",  # duplicate
                "Missing label row",
                "   ",  # empty message
            ],
        }
    )
    cleaned, stats = clean_spam_dataframe(df)
    assert stats["raw_rows"] == 5
    assert stats["missing_or_invalid_removed"] == 2
    assert stats["duplicates_removed"] == 1
    assert stats["clean_rows"] == 2
    assert set(cleaned["target"].tolist()) == {0, 1}


def test_training_and_saving_in_temp_dir(tmp_path: Path) -> None:
    # Build a synthetic balanced dataset sufficient for train/test split & TF-IDF
    spam_samples = [
        f"FREE prize winner claim cash reward now call 0906170146{i} urgent voucher"
        for i in range(25)
    ]
    ham_samples = [
        f"Hi team please review the project meeting notes and sprint report number {i}"
        for i in range(25)
    ]
    df = pd.DataFrame(
        {
            "label": ["spam"] * 25 + ["ham"] * 25,
            "message": spam_samples + ham_samples,
        }
    )
    metrics = train_and_save_models(df_override=df, models_dir=tmp_path)
    assert (tmp_path / "naive_bayes_model.pkl").exists()
    assert (tmp_path / "svm_model.pkl").exists()
    assert (tmp_path / "tfidf_vectorizer.pkl").exists()
    assert (tmp_path / "metrics.json").exists()
    assert metrics["models"]["naive_bayes"]["accuracy"] >= 0.8
    assert metrics["models"]["svm"]["accuracy"] >= 0.8


def test_production_models_loaded_and_metrics_exist() -> None:
    assert models_exist(), "Trained production models must exist in models/."
    clear_model_cache()
    nb, svm, vec = load_model_artifacts()
    assert nb is not None and svm is not None and vec is not None

    metrics = load_saved_metrics()
    assert metrics is not None
    assert "naive_bayes" in metrics["models"]
    assert "svm" in metrics["models"]
    assert metrics["models"]["naive_bayes"]["accuracy"] > 0.90
    assert metrics["models"]["svm"]["accuracy"] > 0.90


@pytest.mark.parametrize("model_name", ["Naive Bayes", "Linear SVM"])
def test_spam_and_legitimate_predictions(model_name: str) -> None:
    spam_res = predict_email(
        subject="CONGRATULATIONS! Free $1000 Cash Prize",
        body="URGENT! You are selected as our winner! Text CLAIM to 87121 to claim your free cash reward now!",
        model_name=model_name,
    )
    assert spam_res["is_spam"] is True
    assert spam_res["display_label"] == "SPAM DETECTED"
    assert len(spam_res["top_features"]) > 0

    ham_res = predict_email(
        subject="Weekly project meeting",
        body="Hi, let's meet tomorrow morning at 10am to review the project documentation and schedule.",
        model_name=model_name,
    )
    assert ham_res["is_spam"] is False
    assert ham_res["display_label"] == "LEGITIMATE EMAIL"

    if model_name == "Naive Bayes":
        assert spam_res["supports_confidence"] is True
        assert spam_res["confidence"] is not None
        assert 0.0 <= spam_res["confidence"] <= 100.0
    else:
        assert spam_res["supports_confidence"] is False
        assert spam_res["confidence"] is None
        assert spam_res["decision_score"] is not None


def test_empty_input_validation() -> None:
    with pytest.raises(ValueError):
        predict_email(body="   ", subject="")
    with pytest.raises(ValueError):
        predict_email(body="!!! ??? 12345", subject="")


def test_bulk_csv_classification_and_export(tmp_path: Path) -> None:
    csv_path = tmp_path / "sample.csv"
    pd.DataFrame(
        {
            "email_text": [
                "WINNER!! Claim your free £1000 cash prize now! Text CLAIM to 87121.",
                "Hey, are we still meeting for lunch after class today?",
                "",
            ]
        }
    ).to_csv(csv_path, index=False)

    loaded = pd.read_csv(csv_path)
    results_df = predict_batch(loaded["email_text"].tolist(), model_name="Naive Bayes")
    assert len(results_df) == 3
    assert results_df.loc[0, "prediction"] == "SPAM"
    assert results_df.loc[1, "prediction"] == "LEGITIMATE"
    assert results_df.loc[2, "prediction"] == "UNANALYZED (EMPTY)"

    out_csv = tmp_path / "out.csv"
    results_df.to_csv(out_csv, index=False)
    assert out_csv.exists() and out_csv.stat().st_size > 0


def test_streamlit_pages_compile_cleanly() -> None:
    files_to_check = [
        PROJECT_ROOT / "app.py",
        PROJECT_ROOT / "pages" / "1_Email_Classifier.py",
        PROJECT_ROOT / "pages" / "2_Bulk_Analysis.py",
        PROJECT_ROOT / "pages" / "3_Model_Performance.py",
        PROJECT_ROOT / "pages" / "4_About.py",
    ]
    for path in files_to_check:
        py_compile.compile(str(path), doraise=True)
