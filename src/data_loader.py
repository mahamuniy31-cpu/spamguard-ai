"""Dataset loading, automatic download, and cleaning utilities for SPAMGUARD AI."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DATASET_PATH = DATA_DIR / "dataset.csv"

UCI_SMS_URLS = [
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip",
    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
]

DATASET_SETUP_INSTRUCTIONS = """
Automatic dataset download failed (no internet access or UCI mirror unavailable).
To set up the dataset manually:
1. Download the UCI SMS Spam Collection dataset from:
   https://archive.ics.uci.edu/dataset/228/sms+spam+collection
2. Extract `SMSSpamCollection` or convert it to a CSV with columns `label,message`
   where `label` contains `ham` or `spam`.
3. Save it to `data/dataset.csv` or upload a compatible CSV directly in the application.
""".strip()


def download_uci_sms_dataset(target_csv_path: Path = DEFAULT_DATASET_PATH, timeout: int = 25) -> Path:
    """Download the UCI SMS Spam Collection dataset and save it as a clean CSV."""
    target_csv_path.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None

    for url in UCI_SMS_URLS:
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()

            with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
                member_name = next(
                    (
                        name
                        for name in zf.namelist()
                        if name.lower().endswith("smsspamcollection")
                    ),
                    None,
                )
                if member_name is None:
                    raise ValueError("SMSSpamCollection file not found inside downloaded archive.")

                with zf.open(member_name) as raw_file:
                    df = pd.read_csv(
                        raw_file,
                        sep="\t",
                        header=None,
                        names=["label", "message"],
                        encoding="utf-8",
                        on_bad_lines="skip",
                    )

            df.to_csv(target_csv_path, index=False, encoding="utf-8")
            return target_csv_path
        except Exception as exc:
            last_error = exc

    raise RuntimeError(f"{DATASET_SETUP_INSTRUCTIONS}\n\nUnderlying error: {last_error}")


def _normalize_dataframe_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize common spam dataset column names (e.g., v1/v2, Category/Message) to label/message."""
    col_map: Dict[str, str] = {}
    lower_cols = {c.strip().lower(): c for c in df.columns}

    label_candidates = ["label", "v1", "category", "class", "target", "spam"]
    msg_candidates = ["message", "v2", "text", "email", "body", "content", "sms"]

    found_label = next((lower_cols[c] for c in label_candidates if c in lower_cols), None)
    found_msg = next((lower_cols[c] for c in msg_candidates if c in lower_cols), None)

    if found_label is None or found_msg is None:
        raise ValueError(
            "Dataset must contain a label column (e.g. 'label', 'category', 'v1') "
            "and a message column (e.g. 'message', 'text', 'v2'). "
            f"Found columns: {list(df.columns)}"
        )

    col_map[found_label] = "label"
    col_map[found_msg] = "message"
    normalized = df[[found_label, found_msg]].rename(columns=col_map).copy()
    return normalized


def clean_spam_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Handle missing values, normalize labels, and remove duplicate records."""
    df_norm = _normalize_dataframe_columns(df)
    raw_rows = int(len(df_norm))

    # Drop missing labels or messages
    df_clean = df_norm.dropna(subset=["label", "message"]).copy()
    df_clean["label"] = df_clean["label"].astype(str).str.strip().str.lower()
    df_clean["message"] = df_clean["message"].astype(str).str.strip()

    # Map numeric or variant labels if user supplies 0/1 or legitimate/not spam
    label_aliases = {
        "0": "ham",
        "legitimate": "ham",
        "not spam": "ham",
        "ham": "ham",
        "1": "spam",
        "spam": "spam",
    }
    df_clean["label"] = df_clean["label"].map(label_aliases)
    df_clean = df_clean.dropna(subset=["label"])
    df_clean = df_clean[df_clean["message"].str.len() > 0]

    after_missing_rows = int(len(df_clean))
    missing_removed = raw_rows - after_missing_rows

    # Remove duplicate messages
    df_clean = df_clean.drop_duplicates(subset=["label", "message"]).reset_index(drop=True)
    clean_rows = int(len(df_clean))
    duplicates_removed = after_missing_rows - clean_rows

    # Encode binary target: spam=1, ham=0
    df_clean["target"] = (df_clean["label"] == "spam").astype(int)

    spam_count = int((df_clean["target"] == 1).sum())
    ham_count = int((df_clean["target"] == 0).sum())

    stats: Dict[str, Any] = {
        "raw_rows": raw_rows,
        "missing_or_invalid_removed": missing_removed,
        "duplicates_removed": duplicates_removed,
        "clean_rows": clean_rows,
        "spam_count": spam_count,
        "ham_count": ham_count,
        "spam_ratio": round(spam_count / clean_rows, 4) if clean_rows else 0.0,
    }
    return df_clean, stats


def load_dataset(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    force_download: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load and clean the spam dataset, downloading UCI SMS Spam Collection if missing."""
    source = "local_csv"
    if force_download or not dataset_path.exists():
        download_uci_sms_dataset(dataset_path)
        source = "uci_sms_spam_collection_downloaded"

    try:
        df_raw = pd.read_csv(dataset_path, encoding="utf-8")
    except UnicodeDecodeError:
        df_raw = pd.read_csv(dataset_path, encoding="latin-1")

    df_clean, stats = clean_spam_dataframe(df_raw)
    stats["source"] = source
    stats["dataset_path"] = str(dataset_path)
    return df_clean, stats
