"""SPAMGUARD AI — Page 3: Bulk Email CSV Analysis."""

from __future__ import annotations

import io
import pandas as pd
import plotly.express as px
import streamlit as st

from src.predict import models_exist, predict_batch
from src.ui_theme import (
    apply_custom_theme,
    init_session_state,
    record_bulk_predictions_in_history,
    render_sidebar,
)

st.set_page_config(
    page_title="SPAMGUARD AI | Bulk Email Analysis",
    page_icon="📂",
    layout="wide",
)

init_session_state()
apply_custom_theme()
selected_model = render_sidebar()

SAMPLE_BULK_CSV = pd.DataFrame(
    {
        "sender_note": [
            "Marketing Promo",
            "Team Lead",
            "Unknown Sweepstakes",
            "HR Department",
            "Banking Alert",
            "Friend",
        ],
        "email_text": [
            "URGENT! You have won a FREE $500 gift voucher! Click now and reply CLAIM to 80082.",
            "Hi everyone, please review the updated sprint deliverables before Thursday's standup.",
            "CONGRATULATIONS! Selected for £1000 cash reward. Call 09050000327 now to claim!",
            "Your timesheet for this week has been approved. Let us know if you need any adjustments.",
            "Free entry in 2 a wkly comp to win FA Cup final tkts! Text FA to 87121 to receive entry.",
            "Hey, are we still meeting at 6pm for dinner near the station?",
        ],
    }
)

st.markdown(
    """
    <div class="hero-banner" style="padding: 1.35rem 1.75rem;">
        <h1 class="gradient-title" style="font-size: 1.95rem;">Bulk CSV Email Analysis</h1>
        <p style="color: #CBD5E1; margin: 0.35rem 0 0 0;">
            Upload a CSV file containing email messages, choose the text column, classify every record
            in batch, and export the annotated results.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not models_exist():
    st.error("Trained models not found. Please run `python -m src.train_model` first.")
    st.stop()

ctrl_1, ctrl_2 = st.columns([1.2, 2.2], gap="large")
with ctrl_1:
    model_choice = st.selectbox(
        "Model for Bulk Classification",
        options=["Naive Bayes", "Linear SVM"],
        index=0 if selected_model == "Naive Bayes" else 1,
    )
    st.session_state["selected_model"] = model_choice

with ctrl_2:
    uploaded_file = st.file_uploader(
        "Upload CSV File",
        type=["csv"],
        help="Upload any UTF-8 or Latin-1 CSV file containing an email/message text column.",
    )

use_sample = st.checkbox(
    "Use built-in sample CSV (6 test messages) instead of uploading a file",
    value=uploaded_file is None and st.session_state.get("use_sample_bulk", False),
)
st.session_state["use_sample_bulk"] = use_sample

df_input: pd.DataFrame | None = None
if uploaded_file is not None:
    try:
        raw_bytes = uploaded_file.getvalue()
        try:
            df_input = pd.read_csv(io.BytesIO(raw_bytes), encoding="utf-8")
        except UnicodeDecodeError:
            df_input = pd.read_csv(io.BytesIO(raw_bytes), encoding="latin-1")
    except Exception as exc:
        st.error(f"Could not read uploaded CSV file: {exc}")
        st.stop()
elif use_sample:
    df_input = SAMPLE_BULK_CSV.copy()

if df_input is not None:
    if df_input.empty or len(df_input.columns) == 0:
        st.warning("The uploaded CSV file is empty or has no columns.")
        st.stop()

    st.markdown(f"**Loaded Dataset Preview** ({len(df_input):,} rows, {len(df_input.columns)} columns)")
    st.dataframe(df_input.head(5), use_container_width=True, hide_index=True)

    # Smart default column detection
    preferred_names = ["message", "email_text", "text", "body", "email", "v2", "content"]
    cols = list(df_input.columns)
    default_col_idx = 0
    for idx, col in enumerate(cols):
        if str(col).strip().lower() in preferred_names:
            default_col_idx = idx
            break

    col_sel, btn_sel = st.columns([1.65, 1.15], vertical_alignment="bottom")
    with col_sel:
        message_col = st.selectbox(
            "Select Message / Email Text Column",
            options=cols,
            index=default_col_idx,
        )
    with btn_sel:
        classify_btn = st.button("Classify Messages", type="primary", use_container_width=True)

    if classify_btn:
        try:
            with st.spinner("Running preprocessing, TF-IDF transformation, and classification..."):
                batch_df = predict_batch(df_input[message_col].tolist(), model_name=model_choice)

            combined_df = df_input.reset_index(drop=True).copy()
            combined_df["SPAMGUARD_Prediction"] = batch_df["prediction"]
            combined_df["SPAMGUARD_Score"] = batch_df["score_display"]

            st.session_state["bulk_results_df"] = combined_df
            st.session_state["bulk_model_used"] = model_choice
            record_bulk_predictions_in_history(batch_df, model_choice)
            st.rerun()
        except Exception as exc:
            st.error(f"Bulk classification failed: {exc}")

# Display Results if Available
results_df = st.session_state.get("bulk_results_df")
if results_df is not None:
    st.markdown("---")
    st.markdown(f"#### Classification Results ({st.session_state.get('bulk_model_used', model_choice)})")

    total_rows = len(results_df)
    spam_count = int((results_df["SPAMGUARD_Prediction"] == "SPAM").sum())
    legit_count = int((results_df["SPAMGUARD_Prediction"] == "LEGITIMATE").sum())
    empty_count = int((results_df["SPAMGUARD_Prediction"] == "UNANALYZED (EMPTY)").sum())
    spam_rate = (spam_count / total_rows * 100.0) if total_rows else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(
        f"<div class='kpi-card'><div class='kpi-accent'></div><div class='kpi-label'>Total Records</div>"
        f"<div class='kpi-value'>{total_rows:,}</div></div>",
        unsafe_allow_html=True,
    )
    m2.markdown(
        f"<div class='kpi-card'><div class='kpi-accent' style='background:#EF4444;'></div>"
        f"<div class='kpi-label'>Spam Detected</div>"
        f"<div class='kpi-value' style='color:#FCA5A5;'>{spam_count:,}</div></div>",
        unsafe_allow_html=True,
    )
    m3.markdown(
        f"<div class='kpi-card'><div class='kpi-accent' style='background:#10B981;'></div>"
        f"<div class='kpi-label'>Legitimate Emails</div>"
        f"<div class='kpi-value' style='color:#6EE7B7;'>{legit_count:,}</div></div>",
        unsafe_allow_html=True,
    )
    m4.markdown(
        f"<div class='kpi-card'><div class='kpi-accent' style='background:#8B5CF6;'></div>"
        f"<div class='kpi-label'>Spam Rate</div>"
        f"<div class='kpi-value' style='color:#C4B5FD;'>{spam_rate:.1f}%</div></div>",
        unsafe_allow_html=True,
    )

    if empty_count > 0:
        st.info(f"{empty_count} row(s) had empty or non-analyzable text and were marked as UNANALYZED (EMPTY).")

    chart_col, table_col = st.columns([1, 2], gap="large")
    with chart_col:
        counts_df = pd.DataFrame(
            {
                "Category": ["Legitimate", "Spam"],
                "Count": [legit_count, spam_count],
            }
        )
        fig = px.pie(
            counts_df,
            names="Category",
            values="Count",
            hole=0.55,
            color="Category",
            color_discrete_map={"Legitimate": "#10B981", "Spam": "#EF4444"},
        )
        fig.update_layout(
            title=dict(text="Batch Breakdown", font=dict(color="#E2E8F0", size=14)),
            paper_bgcolor="rgba(15, 23, 42, 0.55)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(font=dict(color="#CBD5E1"), orientation="h", y=-0.1),
            margin=dict(t=46, b=20, l=12, r=12),
            height=330,
        )
        st.plotly_chart(fig, use_container_width=True)

    with table_col:
        filter_opt = st.radio(
            "Filter Table",
            options=["All", "SPAM", "LEGITIMATE"],
            horizontal=True,
        )
        display_df = results_df
        if filter_opt != "All":
            display_df = results_df[results_df["SPAMGUARD_Prediction"] == filter_opt]

        st.dataframe(display_df, use_container_width=True, hide_index=True, height=295)

    csv_bytes = results_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Classified Results as CSV",
        data=csv_bytes,
        file_name="spamguard_classified_results.csv",
        mime="text/csv",
        type="primary",
    )
