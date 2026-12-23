# AI-Powered Multi-Disease Prediction System

A full-stack clinical machine learning application built with **Python**, **scikit-learn**, **XGBoost**, **Plotly**, and **Streamlit** to screen patient risk across three major medical conditions:

1. **Diabetes Mellitus** — Pima Indians Diabetes Dataset (768 records, NIDDK / UCI)
2. **Coronary Heart Disease** — Combined 4-Center Heart Disease UCI Dataset (Cleveland, Hungarian, Switzerland, VA Long Beach — 918 deduplicated records)
3. **Parkinson's Disease** — Oxford Parkinson's Disease Voice Dataset (195 voice recordings, 22 biomedical acoustic biomarkers)

---

## Project Structure

```text
multi-disease-prediction-system/
├── .streamlit/
│   └── config.toml                 # Light medical blue/white/green Streamlit theme
├── app.py                          # Main Streamlit multipage entrypoint
├── data/
│   ├── raw/                        # Raw datasets downloaded from UCI / canonical mirrors
│   └── processed/                  # Cleaned clinical CSVs
├── models/
│   ├── diabetes_best_model.joblib
│   ├── heart_best_model.joblib
│   ├── parkinsons_best_model.joblib
│   └── model_registry.json         # Evaluation metrics, ROC curves, confusion matrices, feature scores
├── scripts/
│   └── run_pipeline.py             # CLI script to download, clean, train, evaluate & save models
├── src/
│   ├── config.py                   # Disease schemas, validation bounds, sample profiles, health advice
│   ├── data_loader.py              # Dataset download & raw ingestion
│   ├── preprocessing.py            # Zero-to-NaN clinical cleaning, median imputation, scaling, SelectKBest
│   ├── train_models.py             # Train & compare Logistic Regression, Random Forest, SVM, XGBoost
│   ├── predictor.py                # Input validation, inference, risk factor analysis & advice
│   └── ui_components.py            # Custom medical CSS, Red/Green result cards, Plotly charts
├── tests/
│   └── test_pipeline.py            # Automated pytest verification suite
├── views/
│   ├── home.py                     # Home / Executive Dashboard
│   ├── disease_prediction.py       # Shared prediction & validation page renderer
│   ├── diabetes.py                 # Diabetes screening page
│   ├── heart.py                    # Heart disease screening page
│   ├── parkinsons.py               # Parkinson's screening page
│   └── about.py                    # About / How It Works
└── requirements.txt
```

---

## Quick Start

### 1. Navigate to the Project Directory (Windows PowerShell)
```powershell
cd C:\Users\zm907\.gemini\antigravity\scratch\multi-disease-prediction-system
```

> **Note:** On Windows PowerShell, if `.\.venv\Scripts\Activate.ps1` is blocked by execution policy, you do not need to activate the environment—run commands directly via `.\.venv\Scripts\python.exe` or `.\.venv\Scripts\streamlit.exe`.

### 2. Run the ML Training & Evaluation Pipeline
```powershell
.\.venv\Scripts\python.exe scripts/run_pipeline.py
```

### 3. Run the Automated Test Suite
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### 4. Launch the Streamlit Application
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

---

## Key Features

- **Leak-Free ML Pipelines**: Missing value imputation (`SimpleImputer(strategy="median")`), feature standardization (`StandardScaler`), and feature selection (`SelectKBest(f_classif)`) are encapsulated inside `sklearn.pipeline.Pipeline`.
- **4-Model Comparison**: Benchmarks **Logistic Regression**, **Random Forest**, **Calibrated SVM (RBF)**, and **XGBoost** using 5-fold stratified cross-validation + 20% holdout test evaluation.
- **Interactive Analytics**: Confusion matrices, ROC curves, multi-metric bar charts, class distribution donuts, and feature importance plots.
- **Clinical Validation & UX**: Strict range validation on every input, 1-click Low-Risk / High-Risk sample profiles, Red (Risk) / Green (Safe) result cards, probability gauge, and personalized biomarker guidance.

> **Disclaimer**: Provided for educational and clinical decision-support prototyping only; not a substitute for professional medical diagnosis.
