"""SPAMGUARD AI — Page 2: Single Email Classifier."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from src.predict import models_exist, predict_email
from src.ui_theme import (
    apply_custom_theme,
    init_session_state,
    record_prediction_in_history,
    render_sidebar,
)

st.set_page_config(
    page_title="SPAMGUARD AI | Email Classifier",
    page_icon="✉️",
    layout="wide",
)

init_session_state()
apply_custom_theme()
selected_model = render_sidebar()

SAMPLE_EMAILS = {
    "spam_prize": {
        "label": "Spam: Prize Claim",
        "subject": "CONGRATULATIONS! You Won a $1,000 Gift Card",
        "body": (
            "URGENT! Your mobile number has been selected as the grand prize winner of a FREE $1,000 "
            "shopping voucher! Claim your cash reward NOW by replying with your bank details or calling "
            "09061701461 immediately. Offer expires in 15 minutes!"
        ),
    },
    "spam_crypto": {
        "label": "Spam: Urgent Account Alert",
        "subject": "Final Notice: Verify Your Account & Claim Bonus",
        "body": (
            "WINNER!! As a valued customer you have been selected to receive a £900 bonus prize reward! "
            "Text CLAIM to 87121 now to unlock your free ringtone and guaranteed cash transfer. "
            "Standard network charges apply. T&Cs apply 18+."
        ),
    },
    "ham_meeting": {
        "label": "Legit: Project Standup",
        "subject": "Re: Weekly AI Internship Sync Tomorrow at 10 AM",
        "body": (
            "Hi team, just a quick reminder that our sprint review meeting is scheduled for tomorrow "
            "morning at 10:00 AM. Please push your latest evaluation notebook updates before 9:30 AM "
            "so we can review the confusion matrix together. Thanks!"
        ),
    },
    "ham_personal": {
        "label": "Legit: Everyday Note",
        "subject": "Lunch plans after class",
        "body": (
            "Hey, are you free around 1 pm after the lecture? I finished reviewing the notes you "
            "sent yesterday and wanted to grab coffee at the campus cafe before heading home."
        ),
    },
}


def _load_sample(sample_key: str) -> None:
    sample = SAMPLE_EMAILS[sample_key]
    st.session_state["email_subject_input"] = sample["subject"]
    st.session_state["email_body_input"] = sample["body"]
    st.session_state["last_prediction"] = None


def _clear_inputs() -> None:
    st.session_state["email_subject_input"] = ""
    st.session_state["email_body_input"] = ""
    st.session_state["last_prediction"] = None


st.markdown(
    """
    <div class="hero-banner" style="padding: 1.35rem 1.75rem;">
        <h1 class="gradient-title" style="font-size: 1.95rem;">Real-Time Email Classifier</h1>
        <p style="color: #CBD5E1; margin: 0.35rem 0 0 0;">
            Paste an email subject and message body below to classify it using TF-IDF features
            and your chosen machine learning model.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not models_exist():
    st.error(
        "Trained models not found. Please run `python -m src.train_model` first "
        "or train models from the Model Performance page."
    )
    st.stop()

# Model Selector & Sample Email Buttons
model_choice = st.selectbox(
    "Select Classifier Model",
    options=["Naive Bayes", "Linear SVM"],
    index=0 if selected_model == "Naive Bayes" else 1,
    help="Switch between Multinomial Naive Bayes and Linear SVM (LinearSVC).",
)
st.session_state["selected_model"] = model_choice

st.markdown(
    "<div style='font-size:0.85rem; color:#94A3B8; margin-bottom:0.35rem;'>Quick Sample Messages</div>",
    unsafe_allow_html=True,
)
s1, s2, s3, s4 = st.columns(4)
s1.button("Spam: Prize", on_click=_load_sample, args=("spam_prize",), use_container_width=True)
s2.button("Spam: Bonus", on_click=_load_sample, args=("spam_crypto",), use_container_width=True)
s3.button("Legit: Work", on_click=_load_sample, args=("ham_meeting",), use_container_width=True)
s4.button("Legit: Casual", on_click=_load_sample, args=("ham_personal",), use_container_width=True)

# Email Input Form Area
subject_val = st.text_input(
    "Email Subject (Optional)",
    key="email_subject_input",
    placeholder="e.g. Urgent: Claim your free reward now!",
)

body_val = st.text_area(
    "Email Message Body",
    key="email_body_input",
    height=210,
    placeholder="Paste the full email body text here...",
)

btn_col1, btn_col2, _ = st.columns([1.4, 1.0, 2.6])
analyze_clicked = btn_col1.button("Analyze Email", type="primary", use_container_width=True)
btn_col2.button("Clear", on_click=_clear_inputs, use_container_width=True)

if analyze_clicked:
    try:
        result = predict_email(
            body=body_val,
            subject=subject_val,
            model_name=model_choice,
        )
        st.session_state["last_prediction"] = result
        record_prediction_in_history(subject_val, body_val, result, source="Email Classifier")
        st.rerun()
    except ValueError as err:
        st.warning(str(err))
    except Exception as exc:
        st.error(f"Classification failed: {exc}")

# Display Prediction Result
result = st.session_state.get("last_prediction")
if result is not None:
    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
    is_spam = result["is_spam"]

    banner_class = "result-spam" if is_spam else "result-ham"
    title_class = "result-title-spam" if is_spam else "result-title-ham"
    icon = "🚨" if is_spam else "✅"

    res_left, res_right = st.columns([1.35, 1.0], gap="large")

    with res_left:
        if result["supports_confidence"] and result["confidence"] is not None:
            metric_html = (
                f"<div style='margin-top:0.85rem; color:#E2E8F0; font-size:1.05rem;'>"
                f"<strong>Prediction Confidence:</strong> {result['confidence']:.2f}% "
                f"<span style='color:#94A3B8; font-size:0.9rem;'>"
                f"(Spam probability: {result['spam_probability']:.2f}%)</span>"
                f"</div>"
            )
        else:
            score_val = result["decision_score"]
            direction_note = "spam side" if score_val >= 0 else "legitimate side"
            metric_html = (
                f"<div style='margin-top:0.85rem; color:#E2E8F0; font-size:1.0rem;'>"
                f"<strong>Linear SVM Margin Score:</strong> <code>{score_val:+.4f}</code> "
                f"<span style='color:#94A3B8; font-size:0.86rem;'>"
                f"(distance on {direction_note}; LinearSVC does not output native probabilities)</span>"
                f"</div>"
            )

        st.markdown(
            f"""
            <div class="{banner_class}">
                <div style="font-size:0.8rem; font-weight:700; letter-spacing:0.08em; color:#CBD5E1; text-transform:uppercase;">
                    Classification Verdict &bull; {result['model_name']}
                </div>
                <div class="{title_class}" style="margin-top:0.25rem;">
                    {icon} {result['display_label']}
                </div>
                {metric_html}
                <div style="margin-top:0.65rem; font-size:0.84rem; color:#CBD5E1;">
                    Analyzed <strong>{result['token_count']}</strong> normalized text tokens.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if result["supports_confidence"] and result["confidence"] is not None:
            st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
            st.progress(min(max(result["confidence"] / 100.0, 0.0), 1.0))

    with res_right:
        st.markdown("#### Key Influential Terms")
        features = result.get("top_features", [])
        if features:
            badges_html = ""
            for feat in features:
                cls = "token-spam" if feat["direction"] == "SPAM" else "token-ham"
                arrow = "↑ SPAM" if feat["direction"] == "SPAM" else "↓ LEGIT"
                badges_html += (
                    f"<span class='{cls}'>{feat['term']} "
                    f"<small>({arrow}, {feat['impact']:+.3f})</small></span>"
                )
            st.markdown(
                f"<div class='glass-card'>{badges_html}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.info("None of the message tokens matched the trained TF-IDF vocabulary.")

    # Feature Contribution Bar Chart
    features = result.get("top_features", [])
    if features:
        st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)
        terms = [f["term"] for f in reversed(features)]
        impacts = [f["impact"] for f in reversed(features)]
        colors = ["#EF4444" if val >= 0 else "#10B981" for val in impacts]

        fig_imp = go.Figure(
            go.Bar(
                x=impacts,
                y=terms,
                orientation="h",
                marker_color=colors,
                text=[f"{v:+.3f}" for v in impacts],
                textposition="outside",
                textfont=dict(color="#E2E8F0"),
            )
        )
        fig_imp.update_layout(
            title=dict(
                text="Feature Contribution Breakdown (+ pushes toward SPAM, − pushes toward LEGITIMATE)",
                font=dict(color="#E2E8F0", size=14),
            ),
            paper_bgcolor="rgba(15, 23, 42, 0.55)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(
                title="Weighted Model Contribution",
                gridcolor="rgba(148,163,184,0.12)",
                zerolinecolor="rgba(148,163,184,0.4)",
                tickfont=dict(color="#CBD5E1"),
            ),
            yaxis=dict(title="", tickfont=dict(color="#F1F5F9")),
            margin=dict(t=46, b=24, l=20, r=36),
            height=290,
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    with st.expander("View Preprocessed Text Sent to TF-IDF Vectorizer"):
        st.code(result["cleaned_text"], language="text")

st.markdown(
    """
    <div class="scope-note">
        <strong>Note:</strong> Predictions are based purely on email text content.
        SPAMGUARD AI does not verify sender addresses, DNS/SPF/DKIM records, attachments, or external links.
    </div>
    """,
    unsafe_allow_html=True,
)
