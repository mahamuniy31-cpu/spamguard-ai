# 🛡️ SPAMGUARD AI — AI-Powered Spam Email Classifier

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML%20Pipeline-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-NLP%20Preprocessing-154F3C?style=for-the-badge)
![CodeC Technologies](https://img.shields.io/badge/CodeC%20Technologies-AI%20Internship-7C3AED?style=for-the-badge)

**SPAMGUARD AI** is a full-stack Machine Learning and NLP web application built for the **CodeC Technologies AI Internship**. It classifies email messages as **SPAM** or **LEGITIMATE (HAM)** using TF-IDF feature extraction and two trained supervised classifiers (**Multinomial Naive Bayes** and **Linear SVM**), presented inside a modern dark-navy SaaS dashboard.

---

## 🎯 Objectives

- Build an end-to-end, working spam text classification pipeline (not a static UI mockup).
- Clean and deduplicate real-world labeled message data automatically.
- Apply consistent NLTK + regex text preprocessing across training and inference.
- Train, evaluate, and compare **Multinomial Naive Bayes** and **Linear SVM (`LinearSVC`)** on held-out test data.
- Provide real-time single email analysis with explainable influential terms, bulk CSV batch classification with downloadable results, and live session telemetry.

---

## ✨ Key Features

- **Home Dashboard (`app.py`)**: Live session KPIs (total analyzed, spam detected, legitimate emails), active model test accuracy, classification overview chart, and recent prediction history with one-click reset.
- **Real-Time Email Classifier**: Subject + body input, quick sample spam/legitimate buttons, model switcher (`Naive Bayes` / `Linear SVM`), color-coded verdict cards, calibrated confidence (Naive Bayes) or margin decision score (Linear SVM), and top contributing feature visualization.
- **Bulk Email CSV Analysis**: Upload any CSV file (or test with the built-in sample batch), select the message column, classify all rows in batch, filter results, inspect summary counts, and download classified results as CSV.
- **Model Performance Analytics**: Real held-out test metrics (Accuracy, Precision, Recall, F1-Score), side-by-side Naive Bayes vs. Linear SVM comparison chart, confusion matrices, classification reports, and optional custom CSV retraining.
- **Input Validation & Honest Scope**: Handles empty or non-analyzable text gracefully and clearly notes that classification is based strictly on email text content (does not verify sender identity, headers, URLs, or attachments).

---

## 🧰 Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend & Dashboard** | Streamlit, Custom Glassmorphism CSS, Plotly, Matplotlib |
| **Machine Learning** | Scikit-learn (`TfidfVectorizer`, `MultinomialNB`, `LinearSVC`) |
| **NLP Preprocessing** | NLTK (`stopwords`, `wordnet`, `punkt_tab`), Regular Expressions |
| **Data Processing** | Pandas, NumPy |
| **Model Persistence** | Joblib (`.pkl`), JSON (`metrics.json`) |
| **Testing** | Pytest, Streamlit `AppTest` |

---

## 🔬 Machine Learning Workflow

1. **Automated Data Ingestion (`src/data_loader.py`)**: Downloads the **UCI SMS Spam Collection** dataset (or loads `data/dataset.csv`), normalizes columns, removes missing/invalid records, and drops exact duplicates.
2. **Text Preprocessing (`src/preprocessing.py`)**:
   - Lowercase conversion
   - HTML tag removal and URL/email token normalization
   - Punctuation and digit stripping
   - Tokenization + English stopword removal
   - WordNet lemmatization
3. **Feature Extraction (`src/train_model.py`)**: Stratified 80/20 train-test split (`random_state=42`), followed by `TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True)` fitted exclusively on training data.
4. **Model Training & Serialization**: Trains `MultinomialNB(alpha=0.5)` and `LinearSVC(C=1.0, random_state=42)`, evaluates both on the test split, and saves artifacts to `models/`.

---

## 📊 Dataset & Actual Model Evaluation Results

**Dataset Source:** [UCI Machine Learning Repository — SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

- **Raw records:** 5,572
- **Duplicates removed:** 414
- **Cleaned records:** 5,158 (`4,516` Ham / `642` Spam)
- **Empty after preprocessing removed:** 12
- **Modeled records:** 5,146 (`4,116` train / `1,030` test)
- **TF-IDF Vocabulary Size:** 5,000 unigram & bigram features

### Held-Out Test Set Metrics (1,030 test samples: 902 Ham, 128 Spam)

| Model | Accuracy | Precision (Spam) | Recall (Spam) | F1-Score (Spam) |
| :--- | :---: | :---: | :---: | :---: |
| **Multinomial Naive Bayes** (`alpha=0.5`) | **97.77%** | **99.07%** | 82.81% | 90.21% |
| **Linear SVM (`LinearSVC`)** (`C=1.0`) | **98.45%** | 96.67% | **90.62%** | **93.55%** |

*(All metrics above are measured directly from `models/metrics.json` produced by `python -m src.train_model`.)*

---

## 📁 Project Structure

```text
spamguard-ai/
│
├── .streamlit/
│   └── config.toml                 # Dark navy Streamlit theme configuration
├── assets/
│   └── logo.png                    # SPAMGUARD AI shield emblem
├── data/
│   └── dataset.csv                 # Cleaned UCI SMS Spam Collection CSV
├── models/
│   ├── naive_bayes_model.pkl       # Trained MultinomialNB model
│   ├── svm_model.pkl               # Trained LinearSVC model
│   ├── tfidf_vectorizer.pkl        # Fitted TF-IDF vectorizer
│   └── metrics.json                # Real test-set evaluation metrics
├── pages/
│   ├── 1_Email_Classifier.py       # Single email analysis & explainability
│   ├── 2_Bulk_Analysis.py          # CSV batch classification & export
│   ├── 3_Model_Performance.py      # Metrics, confusion matrices, & retraining
│   └── 4_About.py                  # Architecture, stack, & internship overview
├── src/
│   ├── __init__.py
│   ├── data_loader.py              # Dataset download, loading, & deduplication
│   ├── evaluation.py               # Metrics calculation & comparison helpers
│   ├── generate_logo.py            # Logo generator script
│   ├── predict.py                  # Inference & feature contribution extraction
│   ├── preprocessing.py            # NLTK text cleaning & normalization
│   ├── train_model.py              # End-to-end training & Joblib export
│   └── ui_theme.py                 # Glassmorphism CSS & session management
├── tests/
│   ├── test_spamguard.py           # Core ML, validation, & batch tests
│   └── test_ui_apptest.py          # Streamlit UI interaction tests
├── app.py                          # Home Dashboard (Page 1)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Installation & Running Locally

### 1. Clone the repository & enter the project folder

```bash
git clone https://github.com/mahamuniy31-cpu/spamguard-ai.git
cd spamguard-ai
```

### 2. Create and activate a Python virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the ML models (optional if pre-trained `.pkl` artifacts are present)

```bash
python -m src.train_model
```

### 5. Launch the Streamlit application

```bash
streamlit run app.py
```

### 6. Run automated tests

```bash
pytest -v
```

---

## 🖼️ Screenshots

Run the application with `streamlit run app.py` and capture screenshots of:
- **Home Dashboard** (`http://localhost:8501`)
- **Email Classifier** (`SPAM DETECTED` & `LEGITIMATE EMAIL` verdicts with feature explanations)
- **Bulk Email Analysis** (CSV batch results & chart)
- **Model Performance** (Naive Bayes vs. Linear SVM comparison & confusion matrices)

---

## ⚠️ Scope & Limitations

- **Text-Only Analysis:** SPAMGUARD AI classifies messages solely from subject and body text. It does not inspect email headers (`SPF`, `DKIM`, `DMARC`), verify sender domains, scan attachments, or check URLs against threat-intelligence databases.
- **Domain Transfer:** The default models are trained on the UCI SMS Spam Collection (short English spam and ham messages), so very long HTML newsletters or non-English emails may behave differently unless retrained on domain-specific email corpora.

---

## 🔮 Future Improvements

- Train on larger multi-domain email corpora (e.g., Enron-Spam + SpamAssassin) alongside SMS spam.
- Add probability calibration (`CalibratedClassifierCV`) as an optional toggle for Linear SVM.
- Support REST API deployment via FastAPI alongside the Streamlit UI.
- Add multilingual spam detection using transformer embeddings.

---

## 👤 Internship Information

- **Program:** CodeC Technologies AI Internship
- **Project:** AI-Powered Spam Email Classifier (**SPAMGUARD AI**)
