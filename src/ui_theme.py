"""Shared UI styling, session state management, and branding for SPAMGUARD AI."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGO_PATH = PROJECT_ROOT / "assets" / "logo.png"


def init_session_state() -> None:
    """Initialize Streamlit session state keys used across SPAMGUARD AI pages."""
    defaults: Dict[str, Any] = {
        "prediction_history": [],
        "total_analyzed": 0,
        "spam_detected": 0,
        "legit_detected": 0,
        "selected_model": "Naive Bayes",
        "email_subject_input": "",
        "email_body_input": "",
        "last_prediction": None,
        "bulk_results_df": None,
        "bulk_model_used": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def record_prediction_in_history(
    subject: str,
    body: str,
    result: Dict[str, Any],
    source: str = "Single Classifier",
) -> None:
    """Append a single prediction result to session history and update counters."""
    init_session_state()
    snippet_source = f"{subject.strip()} — {body.strip()}" if subject.strip() else body.strip()
    snippet = snippet_source[:95] + ("..." if len(snippet_source) > 95 else "")

    if result["supports_confidence"] and result["confidence"] is not None:
        score_text = f"{result['confidence']:.2f}% confidence"
    elif result["decision_score"] is not None:
        score_text = f"{result['decision_score']:+.4f} margin score"
    else:
        score_text = "N/A"

    entry = {
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "source": source,
        "model": result["model_name"],
        "prediction": result["display_label"],
        "is_spam": result["is_spam"],
        "score": score_text,
        "snippet": snippet,
    }
    st.session_state["prediction_history"].insert(0, entry)
    st.session_state["total_analyzed"] += 1
    if result["is_spam"]:
        st.session_state["spam_detected"] += 1
    else:
        st.session_state["legit_detected"] += 1


def record_bulk_predictions_in_history(results_df: Any, model_label: str) -> None:
    """Update session counters and add a summary batch entry from bulk CSV analysis."""
    init_session_state()
    valid_df = results_df[results_df["prediction"].isin(["SPAM", "LEGITIMATE"])]
    total = int(len(valid_df))
    if total == 0:
        return
    spam_count = int((valid_df["prediction"] == "SPAM").sum())
    legit_count = int((valid_df["prediction"] == "LEGITIMATE").sum())

    st.session_state["total_analyzed"] += total
    st.session_state["spam_detected"] += spam_count
    st.session_state["legit_detected"] += legit_count

    st.session_state["prediction_history"].insert(
        0,
        {
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "source": "Bulk CSV",
            "model": model_label,
            "prediction": f"{spam_count} SPAM / {legit_count} LEGITIMATE",
            "is_spam": spam_count > 0,
            "score": f"{total} messages classified",
            "snippet": f"Batch CSV run ({total} valid messages analyzed)",
        },
    )


def reset_session_history() -> None:
    """Clear current session prediction history and reset counters."""
    st.session_state["prediction_history"] = []
    st.session_state["total_analyzed"] = 0
    st.session_state["spam_detected"] = 0
    st.session_state["legit_detected"] = 0
    st.session_state["last_prediction"] = None


def apply_custom_theme() -> None:
    """Inject modern dark-navy AI SaaS glassmorphism CSS styling."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        /* Dark Navy Radial Background */
        .stApp {
            background:
                radial-gradient(circle at 15% 10%, rgba(124, 58, 237, 0.16), transparent 38%),
                radial-gradient(circle at 85% 18%, rgba(59, 130, 246, 0.15), transparent 40%),
                linear-gradient(180deg, #060916 0%, #0B1120 60%, #070B19 100%);
            color: #F1F5F9;
        }

        /* Sidebar Styling */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(11, 17, 32, 0.96) 0%, rgba(7, 11, 25, 0.98) 100%);
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }

        /* Glassmorphism Cards */
        .glass-card {
            background: rgba(15, 23, 42, 0.62);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 16px;
            padding: 1.25rem 1.4rem;
            box-shadow: 0 12px 32px rgba(2, 6, 23, 0.45);
            transition: transform 0.2s ease, border-color 0.2s ease;
        }
        .glass-card:hover {
            border-color: rgba(139, 92, 246, 0.45);
        }

        /* Hero Banner */
        .hero-banner {
            background: linear-gradient(135deg, rgba(124, 58, 237, 0.22) 0%, rgba(37, 99, 235, 0.18) 55%, rgba(15, 23, 42, 0.8) 100%);
            border: 1px solid rgba(139, 92, 246, 0.32);
            border-radius: 20px;
            padding: 1.75rem 2rem;
            margin-bottom: 1.5rem;
            box-shadow: 0 18px 40px rgba(2, 6, 23, 0.55);
        }

        .gradient-title {
            background: linear-gradient(90deg, #E2E8F0 0%, #A78BFA 50%, #60A5FA 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: 800;
            letter-spacing: -0.02em;
            margin: 0;
        }

        /* KPI Cards */
        .kpi-card {
            background: rgba(15, 23, 42, 0.68);
            backdrop-filter: blur(12px);
            border: 1px solid rgba(148, 163, 184, 0.15);
            border-radius: 16px;
            padding: 1.15rem 1.25rem;
            position: relative;
            overflow: hidden;
            transition: transform 0.2s ease, border-color 0.2s ease;
        }
        .kpi-card:hover {
            transform: translateY(-2px);
            border-color: rgba(96, 165, 250, 0.45);
        }
        .kpi-accent {
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 3px;
            background: linear-gradient(90deg, #7C3AED, #3B82F6);
        }
        .kpi-label {
            font-size: 0.8rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94A3B8;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: clamp(1.35rem, 2.0vw, 1.85rem);
            font-weight: 800;
            color: #F8FAFC;
            font-variant-numeric: tabular-nums;
            line-height: 1.15;
            white-space: nowrap;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #94A3B8;
            margin-top: 0.35rem;
        }

        /* Prediction Result Banners */
        .result-spam {
            background: linear-gradient(135deg, rgba(220, 38, 38, 0.22), rgba(127, 29, 29, 0.32));
            border: 1px solid rgba(248, 113, 113, 0.55);
            border-radius: 18px;
            padding: 1.4rem 1.6rem;
            box-shadow: 0 12px 30px rgba(220, 38, 38, 0.16);
        }
        .result-ham {
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.20), rgba(6, 78, 59, 0.32));
            border: 1px solid rgba(52, 211, 153, 0.52);
            border-radius: 18px;
            padding: 1.4rem 1.6rem;
            box-shadow: 0 12px 30px rgba(16, 185, 129, 0.15);
        }
        .result-title-spam {
            color: #FCA5A5;
            font-size: 1.65rem;
            font-weight: 800;
            letter-spacing: 0.02em;
            margin: 0;
        }
        .result-title-ham {
            color: #6EE7B7;
            font-size: 1.65rem;
            font-weight: 800;
            letter-spacing: 0.02em;
            margin: 0;
        }

        /* Pill Badges */
        .pill-badge {
            display: inline-block;
            padding: 0.24rem 0.68rem;
            border-radius: 9999px;
            font-size: 0.75rem;
            font-weight: 600;
            border: 1px solid rgba(139, 92, 246, 0.4);
            background: rgba(124, 58, 237, 0.18);
            color: #DDD6FE;
            margin-right: 0.4rem;
        }
        .token-spam {
            display: inline-block;
            padding: 0.28rem 0.65rem;
            margin: 0.2rem;
            border-radius: 9999px;
            font-size: 0.8rem;
            font-weight: 600;
            background: rgba(239, 68, 68, 0.18);
            border: 1px solid rgba(248, 113, 113, 0.45);
            color: #FECACA;
        }
        .token-ham {
            display: inline-block;
            padding: 0.28rem 0.65rem;
            margin: 0.2rem;
            border-radius: 9999px;
            font-size: 0.8rem;
            font-weight: 600;
            background: rgba(16, 185, 129, 0.18);
            border: 1px solid rgba(52, 211, 153, 0.45);
            color: #A7F3D0;
        }

        /* Primary Buttons */
        div.stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #7C3AED 0%, #3B82F6 100%);
            border: none;
            color: #FFFFFF;
            font-weight: 600;
            border-radius: 10px;
            transition: all 0.2s ease;
        }
        div.stButton > button[kind="primary"]:hover {
            filter: brightness(1.08);
            transform: translateY(-1px);
        }
        div.stButton > button {
            border-radius: 10px;
            border: 1px solid rgba(148, 163, 184, 0.25);
        }

        /* Text inputs */
        .stTextInput input, .stTextArea textarea {
            background-color: rgba(15, 23, 42, 0.85) !important;
            border: 1px solid rgba(148, 163, 184, 0.22) !important;
            border-radius: 12px !important;
            color: #F1F5F9 !important;
        }
        .stTextInput input:focus, .stTextArea textarea:focus {
            border-color: #7C3AED !important;
            box-shadow: 0 0 0 1px #7C3AED !important;
        }

        /* Scope disclaimer footer */
        .scope-note {
            font-size: 0.78rem;
            color: #94A3B8;
            background: rgba(15, 23, 42, 0.55);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 10px;
            padding: 0.65rem 0.9rem;
            margin-top: 0.75rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> str:
    """Render the SPAMGUARD AI sidebar branding, model selector, and session controls."""
    init_session_state()

    with st.sidebar:
        col_logo, col_brand = st.columns([1, 2.6])
        with col_logo:
            if LOGO_PATH.exists():
                st.image(str(LOGO_PATH), width=52)
        with col_brand:
            st.markdown(
                """
                <div style="padding-top: 2px;">
                    <div style="font-size: 1.08rem; font-weight: 800; color: #F8FAFC; letter-spacing: 0.03em;">
                        SPAMGUARD AI
                    </div>
                    <div style="font-size: 0.72rem; color: #A78BFA; font-weight: 600;">
                        CodeC Technologies Internship
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.markdown("##### Classification Model")
        model_options = ["Naive Bayes", "Linear SVM"]
        current_idx = model_options.index(st.session_state["selected_model"])
        chosen = st.radio(
            "Active ML Model",
            options=model_options,
            index=current_idx,
            help=(
                "Naive Bayes outputs calibrated probability confidence. "
                "Linear SVM outputs a geometric margin decision score."
            ),
        )
        st.session_state["selected_model"] = chosen

        st.markdown("---")
        st.markdown("##### Session Telemetry")
        c1, c2 = st.columns(2)
        c1.metric("Analyzed", st.session_state["total_analyzed"])
        c2.metric("Spam", st.session_state["spam_detected"])

        if st.button("Reset Session History", use_container_width=True):
            reset_session_history()
            st.rerun()

        st.markdown(
            """
            <div class="scope-note">
                <strong>Scope Notice:</strong> Analyzes email text content only.
                Does not verify sender identity, headers, URLs, or attachments.
            </div>
            """,
            unsafe_allow_html=True,
        )

    return st.session_state["selected_model"]
