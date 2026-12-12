"""Text preprocessing utilities for SPAMGUARD AI.

Implements a consistent preprocessing pipeline shared across model training
and real-time / bulk inference:
- Lowercase conversion
- HTML tag and unnecessary punctuation removal
- Tokenization (NLTK with regex fallback)
- Stopword removal (NLTK English stopwords with fallback set)
- Text normalization (lemmatization and whitespace normalization)
"""

from __future__ import annotations

import re
import string
from functools import lru_cache
from pathlib import Path
from typing import List

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCAL_NLTK_DIR = PROJECT_ROOT / "nltk_data"
if LOCAL_NLTK_DIR.exists() and str(LOCAL_NLTK_DIR) not in nltk.data.path:
    nltk.data.path.insert(0, str(LOCAL_NLTK_DIR))

# Compact fallback stopword set used only if NLTK corpora cannot be loaded offline
_FALLBACK_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
        "he", "in", "is", "it", "its", "of", "on", "that", "the", "to", "was",
        "were", "will", "with", "i", "you", "your", "we", "they", "this",
        "have", "had", "not", "but", "or", "if", "so", "do", "does", "did",
        "my", "me", "our", "us", "their", "them", "his", "her", "she",
    }
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_RE = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b")
_NON_ALNUM_RE = re.compile(rf"[{re.escape(string.punctuation)}0-9_]+")
_MULTISPACE_RE = re.compile(r"\s+")


def _has_nltk_resource(resource_path: str) -> bool:
    """Check whether an NLTK resource exists (either unzipped or as a .zip archive)."""
    for candidate in (resource_path, f"{resource_path}.zip"):
        try:
            nltk.data.find(candidate)
            return True
        except LookupError:
            continue
    return False


@lru_cache(maxsize=1)
def _init_nltk_components() -> tuple[frozenset[str], WordNetLemmatizer | None, bool]:
    """Ensure required NLTK corpora are available and return (stopwords, lemmatizer, has_punkt)."""
    resources = [
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
    ]
    for resource_path, download_name in resources:
        if not _has_nltk_resource(resource_path):
            try:
                nltk.download(download_name, quiet=True)
            except Exception:
                pass

    try:
        sw = frozenset(stopwords.words("english"))
    except LookupError:
        sw = _FALLBACK_STOPWORDS

    try:
        lemmatizer = WordNetLemmatizer()
        # Verify wordnet corpus actually loads
        lemmatizer.lemmatize("running")
    except LookupError:
        lemmatizer = None

    has_punkt = _has_nltk_resource("tokenizers/punkt_tab") or _has_nltk_resource("tokenizers/punkt")

    return sw, lemmatizer, has_punkt


def tokenize_text(text: str) -> List[str]:
    """Tokenize cleaned text using NLTK word_tokenize with regex fallback."""
    _, _, has_punkt = _init_nltk_components()
    if has_punkt:
        try:
            return word_tokenize(text)
        except Exception:
            pass
    return re.findall(r"[a-z]+", text)


def preprocess_text(text: object) -> str:
    """Clean and normalize raw email text into space-separated normalized tokens.

    Parameters
    ----------
    text : object
        Raw email subject/body text. Non-string or missing values return an empty string.

    Returns
    -------
    str
        Normalized, stopword-filtered text ready for TF-IDF vectorization.
    """
    if text is None or not isinstance(text, str):
        if text is None:
            return ""
        text = str(text)
        if text.lower() == "nan":
            return ""

    stop_words, lemmatizer, _ = _init_nltk_components()

    # 1. Lowercase conversion
    normalized = text.lower()

    # 2. Strip HTML markup, URLs, and email addresses into clean placeholders or spaces
    normalized = _HTML_TAG_RE.sub(" ", normalized)
    normalized = _URL_RE.sub(" url ", normalized)
    normalized = _EMAIL_RE.sub(" emailaddr ", normalized)

    # 3. Remove punctuation and standalone digits, then collapse whitespace
    normalized = _NON_ALNUM_RE.sub(" ", normalized)
    normalized = _MULTISPACE_RE.sub(" ", normalized).strip()

    if not normalized:
        return ""

    # 4. Tokenize, filter stopwords & single-character noise, and lemmatize
    tokens = tokenize_text(normalized)
    cleaned_tokens: List[str] = []
    for token in tokens:
        if len(token) <= 1 or not token.isalpha():
            continue
        if token in stop_words:
            continue
        if lemmatizer is not None:
            token = lemmatizer.lemmatize(token)
            if token in stop_words or len(token) <= 1:
                continue
        cleaned_tokens.append(token)

    return " ".join(cleaned_tokens)


def batch_preprocess(texts: List[str]) -> List[str]:
    """Preprocess an iterable of raw messages consistently."""
    return [preprocess_text(item) for item in texts]
