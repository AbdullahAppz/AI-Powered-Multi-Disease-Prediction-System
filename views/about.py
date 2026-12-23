"""About / How It Works documentation page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import DISEASE_CONFIG
from src.predictor import load_model_registry
from src.ui_components import render_hero


def render() -> None:
    render_hero(
        "About & How the System Works",
        "End-to-end clinical machine learning architecture, real medical benchmarks, leak-free preprocessing, and responsible AI guidelines.",
    )

    st.markdown("### 1. End-to-End Machine Learning Architecture")
    st.markdown(
        """
        Every disease module follows a unified, leak-free `scikit-learn` pipeline so that imputation, feature scaling,
        and feature selection are fitted **exclusively on training folds** during cross-validation and model training:

        1. **Real Clinical Data Ingestion (`src/data_loader.py`)**: Downloads and loads three canonical medical benchmarks — Pima Indians Diabetes, Combined 4-Center Heart Disease UCI, and Oxford Parkinson's Voice Dataset.
        2. **Clinical Data Cleaning (`src/preprocessing.py`)**:
           - Removes duplicate records.
           - Converts biologically impossible zero measurements (e.g., `Glucose = 0`, `BMI = 0`, `Insulin = 0`, `chol = 0`, `trestbps = 0`) and UCI `?` markers into `NaN`.
           - Applies `SimpleImputer(strategy="median")` inside the training pipeline.
        3. **Standardization & Feature Selection (`src/preprocessing.py`)**:
           - Standardizes features to zero mean and unit variance (`StandardScaler`).
           - Selects the top-K most informative clinical biomarkers using ANOVA F-test (`SelectKBest(f_classif)`).
        4. **Multi-Model Benchmarking (`src/train_models.py`)**:
           - Evaluates **Logistic Regression**, **Random Forest**, **SVM (RBF with probability calibration)**, and **XGBoost** using 5-fold stratified cross-validation plus an 80/20 stratified holdout test split.
           - Tracks **Accuracy**, **Precision**, **Recall**, **F1-Score**, **ROC-AUC**, and **Confusion Matrices**.
        5. **Best Model Persistence & Real-Time Inference (`src/predictor.py`)**:
           - Saves the top-performing pipeline per disease as `.joblib` alongside `models/model_registry.json`.
           - Validates every patient input against clinical range bounds before generating risk probabilities and tailored health advice.
        """
    )

    st.markdown("### 2. Real Medical Datasets Combined in This System")
    try:
        registry = load_model_registry()
        rows = []
        for key, info in registry["diseases"].items():
            stats = info["dataset_stats"]
            bm = info["best_metrics"]
            rows.append(
                {
                    "Disease": info["display_name"],
                    "Dataset": info["dataset_name"],
                    "Total Records": stats["clean_rows"],
                    "Positive Cases": stats["positive_count"],
                    "Negative Cases": stats["negative_count"],
                    "Selected Features": f"{info['selected_features_count']} / {info['total_features']}",
                    "Best Model": info["best_model"],
                    "Holdout Accuracy": f"{bm['accuracy']:.2%}",
                    "ROC-AUC": f"{bm['roc_auc']:.4f}",
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    except FileNotFoundError:
        st.warning("Model registry not found yet. Run `python scripts/run_pipeline.py` to populate live dataset statistics.")

    st.markdown("### 3. Clinical Feature Specifications")
    tabs = st.tabs(["Diabetes Features", "Heart Disease Features", "Parkinson's Voice Features"])
    for tab, key in zip(tabs, ["diabetes", "heart", "parkinsons"]):
        with tab:
            feat_rows = [
                {
                    "Feature": f["name"],
                    "Clinical Label": f["label"],
                    "Unit": f.get("unit") or "categorical",
                    "Typical Reference Range": f["normal_range"],
                    "Description": f["help"],
                }
                for f in DISEASE_CONFIG[key]["features"]
            ]
            st.dataframe(pd.DataFrame(feat_rows), width="stretch", hide_index=True)

    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>Responsible AI & Clinical Disclaimer:</strong> This software is a machine learning decision-support
            and educational prototype trained on historical research datasets. It does not replace laboratory diagnostics,
            imaging, or evaluation by a licensed medical practitioner.
        </div>
        """,
        unsafe_allow_html=True,
    )
