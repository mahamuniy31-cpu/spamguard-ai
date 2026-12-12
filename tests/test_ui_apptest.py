"""End-to-end Streamlit UI interaction tests using streamlit.testing.v1.AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_home_dashboard_loads() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception, f"Home dashboard raised exception: {at.exception}"


def test_email_classifier_interactions() -> None:
    at = AppTest.from_file(
        str(PROJECT_ROOT / "pages" / "1_Email_Classifier.py"), default_timeout=15
    )
    at.run()
    assert not at.exception

    # 1. Empty input validation check
    analyze_btn = next(b for b in at.button if "Analyze Email" in b.label)
    analyze_btn.click().run()
    assert not at.exception
    assert len(at.warning) >= 1

    # 2. Load Spam sample via button & analyze
    spam_btn = next(b for b in at.button if "Spam: Prize" in b.label)
    spam_btn.click().run()
    assert not at.exception
    analyze_btn = next(b for b in at.button if "Analyze Email" in b.label)
    analyze_btn.click().run()
    assert not at.exception
    assert at.session_state["last_prediction"]["is_spam"] is True
    assert at.session_state["total_analyzed"] >= 1

    # 3. Switch to Linear SVM and test Legitimate sample
    at.selectbox[0].select("Linear SVM").run()
    ham_btn = next(b for b in at.button if "Legit: Work" in b.label)
    ham_btn.click().run()
    analyze_btn = next(b for b in at.button if "Analyze Email" in b.label)
    analyze_btn.click().run()
    assert not at.exception
    assert at.session_state["last_prediction"]["is_spam"] is False
    assert at.session_state["last_prediction"]["supports_confidence"] is False

    # 4. Clear button resets inputs and last_prediction
    clear_btn = next(b for b in at.button if "Clear" in b.label)
    clear_btn.click().run()
    assert not at.exception
    assert at.session_state["email_body_input"] == ""
    assert at.session_state["last_prediction"] is None


def test_bulk_analysis_sample_classification() -> None:
    at = AppTest.from_file(
        str(PROJECT_ROOT / "pages" / "2_Bulk_Analysis.py"), default_timeout=15
    )
    at.run()
    assert not at.exception

    # Toggle built-in sample CSV checkbox
    at.checkbox[0].check().run()
    assert not at.exception

    classify_btn = next(b for b in at.button if "Classify Messages" in b.label)
    classify_btn.click().run()
    assert not at.exception
    results_df = at.session_state["bulk_results_df"]
    assert results_df is not None
    assert len(results_df) == 6
    assert "SPAMGUARD_Prediction" in results_df.columns
    assert int((results_df["SPAMGUARD_Prediction"] == "SPAM").sum()) >= 2


def test_model_performance_page_loads() -> None:
    at = AppTest.from_file(
        str(PROJECT_ROOT / "pages" / "3_Model_Performance.py"), default_timeout=15
    )
    at.run()
    assert not at.exception
    assert len(at.dataframe) >= 1


def test_about_page_loads() -> None:
    at = AppTest.from_file(
        str(PROJECT_ROOT / "pages" / "4_About.py"), default_timeout=15
    )
    at.run()
    assert not at.exception
