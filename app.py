"""SPAMGUARD AI — Page 1: Home Dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.evaluation import load_saved_metrics
from src.predict import models_exist
from src.ui_theme import (
    LOGO_PATH,
    apply_custom_theme,
    init_session_state,
    render_sidebar,
    reset_session_history,
)

st.set_page_config(
    page_title="SPAMGUARD AI | Home Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_session_state()
apply_custom_theme()
selected_model = render_sidebar()

# Load real evaluation metrics from trained models
metrics_data = load_saved_metrics()
model_key = "naive_bayes" if selected_model == "Naive Bayes" else "svm"
active_model_label = "Multinomial Naive Bayes" if model_key == "naive_bayes" else "Linear SVM"

if metrics_data and model_key in metrics_data.get("models", {}):
    actual_accuracy_str = f"{metrics_data['models'][model_key]['accuracy'] * 100:.2f}%"
    actual_f1_str = f"F1-Score: {metrics_data['models'][model_key]['f1_score'] * 100:.2f}%"
else:
    actual_accuracy_str = "Not Trained"
    actual_f1_str = "Run training pipeline"

# Hero Section
hero_col_left, hero_col_right = st.columns([1, 5.5], vertical_alignment="center")
with hero_col_left:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=110)

with hero_col_right:
    st.markdown(
        """
        <div class="hero-banner">
            <div style="margin-bottom: 0.45rem;">
                <span class="pill-badge">CodeC Technologies AI Internship</span>
                <span class="pill-badge">TF-IDF + Naive Bayes &amp; Linear SVM</span>
                <span class="pill-badge">Real-Time &amp; Bulk CSV</span>
            </div>
            <h1 class="gradient-title" style="font-size: 2.3rem;">SPAMGUARD AI</h1>
            <p style="color: #CBD5E1; font-size: 1.0rem; margin: 0.45rem 0 0 0; max-width: 820px;">
                Intelligent email text classification powered by Scikit-learn, NLTK text normalization,
                and TF-IDF feature engineering. Analyze individual messages with explainable token signals
                or process CSV batches at scale.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

if not models_exist():
    st.warning(
        "Trained model files were not found in `models/`. "
        "Please run `python -m src.train_model` or go to **Model Performance** to train the models."
    )

# Top KPI Row
k1, k2, k3, k4 = st.columns(4)

with k1:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-accent"></div>
            <div class="kpi-label">Total Emails Analyzed</div>
            <div class="kpi-value">{st.session_state['total_analyzed']}</div>
            <div class="kpi-sub">Current session activity</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with k2:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-accent" style="background: linear-gradient(90deg, #EF4444, #F97316);"></div>
            <div class="kpi-label">Spam Detected</div>
            <div class="kpi-value" style="color: #FCA5A5;">{st.session_state['spam_detected']}</div>
            <div class="kpi-sub">Flagged by ML classifier</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with k3:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-accent" style="background: linear-gradient(90deg, #10B981, #06B6D4);"></div>
            <div class="kpi-label">Legitimate Emails</div>
            <div class="kpi-value" style="color: #6EE7B7;">{st.session_state['legit_detected']}</div>
            <div class="kpi-sub">Classified as Ham</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with k4:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-accent" style="background: linear-gradient(90deg, #8B5CF6, #3B82F6);"></div>
            <div class="kpi-label">Model Test Accuracy</div>
            <div class="kpi-value" style="color: #C4B5FD;">{actual_accuracy_str}</div>
            <div class="kpi-sub">{active_model_label} &bull; {actual_f1_str}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

# Quick Action Navigation Row
nav1, nav2, nav3, nav4 = st.columns(4)
with nav1:
    st.page_link("pages/1_Email_Classifier.py", label="Analyze Single Email", icon="✉️", use_container_width=True)
with nav2:
    st.page_link("pages/2_Bulk_Analysis.py", label="Bulk CSV Analysis", icon="📂", use_container_width=True)
with nav3:
    st.page_link("pages/3_Model_Performance.py", label="Model Performance", icon="📊", use_container_width=True)
with nav4:
    st.page_link("pages/4_About.py", label="About Project", icon="ℹ️", use_container_width=True)

st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

# Main Dashboard Content: Spam Detection Overview + Recent Predictions
left_col, right_col = st.columns([1.05, 1.35], gap="large")

with left_col:
    st.markdown("#### Spam Detection Overview")
    total_session = st.session_state["total_analyzed"]

    if total_session > 0:
        fig_overview = go.Figure(
            data=[
                go.Pie(
                    labels=["Legitimate (Ham)", "Spam Detected"],
                    values=[st.session_state["legit_detected"], st.session_state["spam_detected"]],
                    hole=0.58,
                    marker=dict(colors=["#10B981", "#EF4444"], line=dict(color="#0F172A", width=3)),
                    textinfo="label+percent",
                    textfont=dict(color="#F8FAFC", size=13),
                )
            ]
        )
        fig_overview.update_layout(
            title=dict(text="Session Classification Distribution", font=dict(color="#E2E8F0", size=15)),
            paper_bgcolor="rgba(15, 23, 42, 0.55)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=True,
            legend=dict(font=dict(color="#CBD5E1"), orientation="h", y=-0.12),
            margin=dict(t=48, b=20, l=16, r=16),
            height=340,
        )
        st.plotly_chart(fig_overview, use_container_width=True)
    elif metrics_data and "dataset_stats" in metrics_data:
        ds = metrics_data["dataset_stats"]
        fig_ds = px.bar(
            x=["Legitimate (Ham)", "Spam"],
            y=[ds.get("ham_count", 0), ds.get("spam_count", 0)],
            color=["Legitimate (Ham)", "Spam"],
            color_discrete_map={"Legitimate (Ham)": "#10B981", "Spam": "#EF4444"},
            text=[ds.get("ham_count", 0), ds.get("spam_count", 0)],
        )
        fig_ds.update_layout(
            title=dict(
                text="Training Dataset Class Distribution (No Session Predictions Yet)",
                font=dict(color="#E2E8F0", size=14),
            ),
            paper_bgcolor="rgba(15, 23, 42, 0.55)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(title="", tickfont=dict(color="#CBD5E1")),
            yaxis=dict(title="Messages", gridcolor="rgba(148,163,184,0.12)", tickfont=dict(color="#CBD5E1")),
            showlegend=False,
            margin=dict(t=48, b=24, l=16, r=16),
            height=340,
        )
        fig_ds.update_traces(textposition="outside", textfont=dict(color="#F8FAFC"))
        st.plotly_chart(fig_ds, use_container_width=True)
    else:
        st.info("Analyze an email or train the models to view classification distribution.")

with right_col:
    hdr_left, hdr_right = st.columns([3, 1])
    with hdr_left:
        st.markdown("#### Recent Predictions")
    with hdr_right:
        if st.session_state["prediction_history"] and st.button("Clear History", key="home_clear_hist"):
            reset_session_history()
            st.rerun()

    history = st.session_state["prediction_history"]
    if not history:
        st.markdown(
            """
            <div class="glass-card" style="text-align: center; padding: 2.5rem 1.5rem;">
                <div style="font-size: 2rem; margin-bottom: 0.5rem;">🛡️</div>
                <div style="font-size: 1.05rem; font-weight: 700; color: #E2E8F0;">No Predictions Yet</div>
                <p style="color: #94A3B8; font-size: 0.9rem; margin-top: 0.35rem;">
                    Head over to <strong>Email Classifier</strong> or <strong>Bulk Analysis</strong>
                    to analyze messages. Your session predictions will appear here in real time.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        hist_df = pd.DataFrame(history)[["timestamp", "source", "model", "prediction", "score", "snippet"]]
        hist_df.columns = ["Time", "Source", "Model", "Result", "Confidence / Score", "Message Preview"]
        st.dataframe(hist_df, use_container_width=True, hide_index=True, height=340)

st.markdown(
    """
    <div class="scope-note">
        <strong>System Scope:</strong> SPAMGUARD AI evaluates textual patterns inside email subject lines
        and message bodies using trained NLP/ML models. It does not perform SPF/DKIM/DMARC header checks,
        sender reputation lookups, attachment malware scanning, or URL sandboxing.
    </div>
    """,
    unsafe_allow_html=True,
)
