"""SPAMGUARD AI — Page 4: Model Performance & Evaluation."""

from __future__ import annotations

import io
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import DATASET_SETUP_INSTRUCTIONS
from src.evaluation import build_comparison_dataframe, load_saved_metrics
from src.predict import clear_model_cache
from src.train_model import train_and_save_models
from src.ui_theme import apply_custom_theme, init_session_state, render_sidebar

st.set_page_config(
    page_title="SPAMGUARD AI | Model Performance",
    page_icon="📊",
    layout="wide",
)

init_session_state()
apply_custom_theme()
render_sidebar()

st.markdown(
    """
    <div class="hero-banner" style="padding: 1.35rem 1.75rem;">
        <h1 class="gradient-title" style="font-size: 1.95rem;">Model Evaluation &amp; Comparison</h1>
        <p style="color: #CBD5E1; margin: 0.35rem 0 0 0;">
            Verified held-out test-set metrics comparing Multinomial Naive Bayes and Linear SVM
            on cleaned, deduplicated data. Zero fabricated scores.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Optional Training / Custom Dataset Upload Section
with st.expander("Dataset Setup & Model Retraining (UCI Default or Custom CSV Upload)", expanded=False):
    st.markdown(
        "By default, SPAMGUARD AI downloads and trains on the **UCI SMS Spam Collection**. "
        "You can re-run training on the UCI dataset or upload a compatible CSV dataset (`label`, `message`)."
    )
    train_col1, train_col2 = st.columns([1.4, 1.0])
    with train_col1:
        custom_csv = st.file_uploader(
            "Optional: Upload Compatible Training CSV",
            type=["csv"],
            key="custom_train_csv",
        )
    with train_col2:
        st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
        if st.button("🚀 Train / Retrain Models", type="primary", use_container_width=True):
            try:
                with st.spinner("Preprocessing dataset and training Naive Bayes & Linear SVM..."):
                    df_custom = None
                    if custom_csv is not None:
                        raw_bytes = custom_csv.getvalue()
                        try:
                            df_custom = pd.read_csv(io.BytesIO(raw_bytes), encoding="utf-8")
                        except UnicodeDecodeError:
                            df_custom = pd.read_csv(io.BytesIO(raw_bytes), encoding="latin-1")
                    train_and_save_models(df_override=df_custom)
                    clear_model_cache()
                st.success("Models trained and saved successfully!")
                st.rerun()
            except Exception as exc:
                st.error(f"Training failed: {exc}")
                st.code(DATASET_SETUP_INSTRUCTIONS, language="text")

metrics_data = load_saved_metrics()
if not metrics_data:
    st.warning(
        "No evaluation metrics file (`models/metrics.json`) found yet. "
        "Click **Train / Retrain Models** above or run `python -m src.train_model`."
    )
    st.stop()

models = metrics_data["models"]
nb = models["naive_bayes"]
svm = models["svm"]
ds = metrics_data["dataset_stats"]
split = metrics_data["split_info"]

# Dataset & Split Metadata Row (concise values so st.metric never truncates)
d1, d2, d3, d4 = st.columns(4)
d1.metric("Raw Rows", f"{ds['raw_rows']:,}", help=f"{ds['duplicates_removed']:,} duplicates removed -> {ds['clean_rows']:,} clean")
d2.metric("Modeled Rows", f"{ds.get('modeled_rows', ds['clean_rows']):,}", help=f"{ds.get('empty_after_preprocessing_removed', 0)} empty-token rows removed")
d3.metric("Test Samples", f"{split['test_samples']:,}", help=f"80/20 split ({split['train_samples']:,} train / {split['test_samples']:,} test)")
d4.metric("TF-IDF Features", f"{split['tfidf_vocab_size']:,}")

st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

# Full-width Model Comparison Summary Table (prevents horizontal column clipping)
comp_df = build_comparison_dataframe(metrics_data)
st.markdown("#### Model Comparison Summary")
st.dataframe(comp_df, use_container_width=True, hide_index=True)

best_f1_model = (
    "Linear SVM (LinearSVC)" if svm["f1_score"] >= nb["f1_score"] else "Multinomial Naive Bayes"
)
st.markdown(
    f"""
    <div class="glass-card" style="margin-bottom: 1rem;">
        <span style="font-size:0.8rem; color:#94A3B8; text-transform:uppercase; font-weight:700;">
            Evaluation Snapshot:
        </span>
        <span style="color:#E2E8F0; font-size:0.92rem; margin-left:0.4rem;">
            Highest F1-Score on the held-out test set ({split['test_samples']:,} samples):
            <strong>{best_f1_model}</strong>
        </span>
        <span style="color:#94A3B8; font-size:0.82rem; margin-left:0.8rem;">
            &bull; Trained UTC: {metrics_data.get('trained_at_utc', 'N/A')}
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)

metric_names = ["Accuracy", "Precision", "Recall", "F1-Score"]
nb_vals = [nb["accuracy"] * 100, nb["precision"] * 100, nb["recall"] * 100, nb["f1_score"] * 100]
svm_vals = [svm["accuracy"] * 100, svm["precision"] * 100, svm["recall"] * 100, svm["f1_score"] * 100]

fig_cmp = go.Figure(
    data=[
        go.Bar(
            name="Multinomial Naive Bayes",
            x=metric_names,
            y=nb_vals,
            marker_color="#7C3AED",
            text=[f"{v:.2f}%" for v in nb_vals],
            textposition="outside",
            textfont=dict(color="#E2E8F0"),
        ),
        go.Bar(
            name="Linear SVM",
            x=metric_names,
            y=svm_vals,
            marker_color="#3B82F6",
            text=[f"{v:.2f}%" for v in svm_vals],
            textposition="outside",
            textfont=dict(color="#E2E8F0"),
        ),
    ]
)
fig_cmp.update_layout(
    barmode="group",
    title=dict(text="Naive Bayes vs. Linear SVM (%)", font=dict(color="#E2E8F0", size=15)),
    paper_bgcolor="rgba(15, 23, 42, 0.55)",
    plot_bgcolor="rgba(0,0,0,0)",
    yaxis=dict(
        title="Score (%)",
        range=[0, 118],
        gridcolor="rgba(148,163,184,0.12)",
        tickfont=dict(color="#CBD5E1"),
    ),
    xaxis=dict(tickfont=dict(color="#F1F5F9")),
    legend=dict(font=dict(color="#CBD5E1"), orientation="h", y=1.08, x=0),
    margin=dict(t=76, b=24, l=24, r=24),
    height=370,
)
st.plotly_chart(fig_cmp, use_container_width=True)

st.markdown("---")
st.markdown("#### Confusion Matrices (Test Set)")

PURPLE_DARK_SCALE = [[0.0, "#1E293B"], [0.35, "#4C1D95"], [1.0, "#7C3AED"]]
BLUE_DARK_SCALE = [[0.0, "#1E293B"], [0.35, "#1E3A8A"], [1.0, "#3B82F6"]]


def _plot_confusion_matrix(cm: list[list[int]], title: str, colorscale: list) -> go.Figure:
    labels = ["Ham", "Spam"]
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=[f"Pred {l}" for l in labels],
            y=[f"Actual {l}" for l in labels],
            text=[[str(val) for val in row] for row in cm],
            texttemplate="%{text}",
            textfont={"size": 20, "color": "#F8FAFC"},
            colorscale=colorscale,
            showscale=False,
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(color="#E2E8F0", size=14)),
        paper_bgcolor="rgba(15, 23, 42, 0.55)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(tickfont=dict(color="#CBD5E1")),
        yaxis=dict(autorange="reversed", tickfont=dict(color="#CBD5E1")),
        margin=dict(t=48, b=36, l=40, r=24),
        height=310,
    )
    return fig


cm_left, cm_right = st.columns(2, gap="large")
with cm_left:
    st.plotly_chart(
        _plot_confusion_matrix(nb["confusion_matrix"], "Multinomial Naive Bayes", PURPLE_DARK_SCALE),
        use_container_width=True,
    )
with cm_right:
    st.plotly_chart(
        _plot_confusion_matrix(svm["confusion_matrix"], "Linear SVM (LinearSVC)", BLUE_DARK_SCALE),
        use_container_width=True,
    )

st.markdown("#### Detailed Classification Reports")
st.markdown("**Multinomial Naive Bayes**")
st.code(nb["classification_report_text"], language="text")
st.markdown("**Linear SVM (LinearSVC)**")
st.code(svm["classification_report_text"], language="text")
