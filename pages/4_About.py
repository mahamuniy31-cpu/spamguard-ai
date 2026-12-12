"""SPAMGUARD AI — Page 5: About Project."""

from __future__ import annotations

import streamlit as st

from src.evaluation import load_saved_metrics
from src.ui_theme import apply_custom_theme, init_session_state, render_sidebar

st.set_page_config(
    page_title="SPAMGUARD AI | About Project",
    page_icon="ℹ️",
    layout="wide",
)

init_session_state()
apply_custom_theme()
render_sidebar()

metrics_data = load_saved_metrics()

st.markdown(
    """
    <div class="hero-banner" style="padding: 1.45rem 1.85rem;">
        <div style="margin-bottom: 0.45rem;">
            <span class="pill-badge">CodeC Technologies AI Internship</span>
            <span class="pill-badge">Production NLP &amp; ML Pipeline</span>
        </div>
        <h1 class="gradient-title" style="font-size: 2.05rem;">About SPAMGUARD AI</h1>
        <p style="color: #CBD5E1; margin: 0.4rem 0 0 0; max-width: 850px;">
            An end-to-end AI-powered spam email classification system built to demonstrate applied
            Natural Language Processing, supervised machine learning, and modern SaaS UI engineering.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown(
        """
        <div class="glass-card">
            <h4 style="color:#E2E8F0; margin-top:0;">Project Overview &amp; Objectives</h4>
            <p style="color:#CBD5E1; font-size:0.93rem;">
                Unsolicited spam messages waste productivity and expose users to deceptive solicitations.
                <strong>SPAMGUARD AI</strong> provides a fast, transparent, and reproducible machine learning
                application that classifies email text into <strong>SPAM</strong> or <strong>LEGITIMATE (HAM)</strong>.
            </p>
            <ul style="color:#CBD5E1; font-size:0.9rem; line-height:1.65;">
                <li>Automated dataset ingestion, missing-value handling, and duplicate removal.</li>
                <li>Consistent NLTK-backed preprocessing shared between training and inference.</li>
                <li>TF-IDF unigram and bigram vectorization fitted strictly on training splits.</li>
                <li>Dual-model comparison: Multinomial Naive Bayes vs. Linear SVM (LinearSVC).</li>
                <li>Explainable token contributions and bulk CSV classification with export.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    st.markdown(
        """
        <div class="glass-card">
            <h4 style="color:#E2E8F0; margin-top:0;">Technology Stack</h4>
            <ul style="color:#CBD5E1; font-size:0.9rem; line-height:1.65;">
                <li><strong>Language:</strong> Python 3</li>
                <li><strong>Frontend Dashboard:</strong> Streamlit with custom glassmorphism CSS</li>
                <li><strong>Machine Learning:</strong> Scikit-learn (TF-IDF, MultinomialNB, LinearSVC)</li>
                <li><strong>NLP Preprocessing:</strong> NLTK (stopwords, tokenization, WordNet lemmatization)</li>
                <li><strong>Data &amp; Numerics:</strong> Pandas, NumPy</li>
                <li><strong>Visualizations:</strong> Plotly &amp; Matplotlib</li>
                <li><strong>Serialization:</strong> Joblib</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        """
        <div class="glass-card">
            <h4 style="color:#E2E8F0; margin-top:0;">How the System Works</h4>
            <ol style="color:#CBD5E1; font-size:0.9rem; line-height:1.7;">
                <li><strong>Text Normalization:</strong> Converts text to lowercase, removes HTML markup, normalizes URLs/emails, strips punctuation and digits, filters English stopwords, and applies WordNet lemmatization.</li>
                <li><strong>Feature Extraction:</strong> Converts normalized text into numerical sparse vectors using TF-IDF (<code>ngram_range=(1, 2)</code>, <code>max_features=5000</code>, <code>sublinear_tf=True</code>).</li>
                <li><strong>Classification:</strong>
                    <ul>
                        <li><em>Multinomial Naive Bayes</em> computes posterior class probabilities and outputs a calibrated prediction confidence percentage.</li>
                        <li><em>Linear SVM (LinearSVC)</em> finds a maximum-margin separating hyperplane and reports a signed margin decision score.</li>
                    </ul>
                </li>
                <li><strong>Interpretability:</strong> Extracts the highest-weighted tokens present in the email so users can see which words pushed the verdict toward SPAM or LEGITIMATE.</li>
            </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    ds_summary = "UCI SMS Spam Collection (auto-downloaded and cleaned)"
    if metrics_data and "dataset_stats" in metrics_data:
        ds = metrics_data["dataset_stats"]
        ds_summary = (
            f"UCI SMS Spam Collection — {ds['raw_rows']:,} raw rows, "
            f"{ds['duplicates_removed']:,} duplicates removed ({ds['clean_rows']:,} clean: "
            f"{ds['ham_count']:,} ham / {ds['spam_count']:,} spam), and "
            f"{ds.get('modeled_rows', ds['clean_rows']):,} rows modeled after removing "
            f"{ds.get('empty_after_preprocessing_removed', 0)} empty-token records."
        )

    st.markdown(
        f"""
        <div class="glass-card">
            <h4 style="color:#E2E8F0; margin-top:0;">Dataset &amp; Internship Details</h4>
            <p style="color:#CBD5E1; font-size:0.9rem; line-height:1.6;">
                <strong>Dataset:</strong> {ds_summary}<br/>
                <strong>Program:</strong> CodeC Technologies AI Internship<br/>
                <strong>Project Title:</strong> AI-Powered Spam Email Classifier (SPAMGUARD AI)
            </p>
            <div class="scope-note" style="margin-top:0.5rem;">
                <strong>Honest Scope &amp; Limitations:</strong> This system analyzes email text content only.
                It does not inspect email headers (SPF/DKIM/DMARC), verify sender identity, scan attachments,
                or check external URLs against live threat feeds.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
