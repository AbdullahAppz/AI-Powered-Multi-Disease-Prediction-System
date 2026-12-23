"""Data cleaning, clinical missing-value handling, scaling, and feature selection."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import DISEASE_CONFIG, PROCESSED_DATA_DIR
from src.data_loader import load_diabetes_raw, load_heart_raw, load_parkinsons_raw

DIABETES_ZERO_AS_NAN_COLS = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]

HEART_ZERO_AS_NAN_COLS = ["trestbps", "chol"]


def clean_diabetes_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Convert biologically impossible zeros to NaN and drop duplicate rows."""
    cleaned = df.copy()
    duplicates_removed = int(cleaned.duplicated().sum())
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    imputed_marker_counts: Dict[str, int] = {}
    for col in DIABETES_ZERO_AS_NAN_COLS:
        zero_count = int((cleaned[col] == 0).sum())
        imputed_marker_counts[col] = zero_count
        cleaned[col] = cleaned[col].replace(0, np.nan)

    return cleaned, {
        "duplicates_removed": duplicates_removed,
        "missing_markers_detected": int(sum(imputed_marker_counts.values())),
        "per_feature_missing": imputed_marker_counts,
    }


def clean_heart_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Clean combined UCI Heart Disease data: handle '?' and impossible zeros."""
    cleaned = df.copy()
    duplicates_removed = int(cleaned.drop(columns=["cohort"], errors="ignore").duplicated().sum())
    # Keep cohort info for EDA while deduplicating on clinical features + target
    dedup_cols = [c for c in cleaned.columns if c != "cohort"]
    cleaned = cleaned.drop_duplicates(subset=dedup_cols).reset_index(drop=True)

    for col in HEART_ZERO_AS_NAN_COLS:
        cleaned[col] = cleaned[col].replace(0, np.nan)

    feature_cols = [f["name"] for f in DISEASE_CONFIG["heart"]["features"]]
    missing_counts = {col: int(cleaned[col].isna().sum()) for col in feature_cols}

    return cleaned, {
        "duplicates_removed": duplicates_removed,
        "missing_markers_detected": int(sum(missing_counts.values())),
        "per_feature_missing": missing_counts,
    }


def clean_parkinsons_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Clean Oxford Parkinson's Voice data, extracting subject_id and dropping name."""
    cleaned = df.copy()
    if "name" in cleaned.columns:
        # e.g. phon_R01_S01_1 -> subject S01
        cleaned["subject_id"] = cleaned["name"].astype(str).str.extract(r"_(S\d+)_")[0]
        cleaned = cleaned.drop(columns=["name"])

    feature_cols = [f["name"] for f in DISEASE_CONFIG["parkinsons"]["features"]]
    duplicates_removed = int(cleaned[feature_cols + ["status"]].duplicated().sum())
    cleaned = cleaned.drop_duplicates(subset=feature_cols + ["status"]).reset_index(drop=True)

    missing_counts = {col: int(cleaned[col].isna().sum()) for col in feature_cols}
    return cleaned, {
        "duplicates_removed": duplicates_removed,
        "missing_markers_detected": int(sum(missing_counts.values())),
        "per_feature_missing": missing_counts,
    }


def prepare_and_save_datasets(
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> Dict[str, Dict]:
    """Load, clean, and save processed CSVs (preserving NaNs for leak-free CV imputation)."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Dict] = {}

    # 1. Diabetes
    raw_diab = load_diabetes_raw()
    clean_diab, diab_stats = clean_diabetes_dataframe(raw_diab)
    clean_diab.to_csv(processed_dir / "diabetes_cleaned.csv", index=False)
    summary["diabetes"] = {
        "raw_rows": int(len(raw_diab)),
        "clean_rows": int(len(clean_diab)),
        "features": [f["name"] for f in DISEASE_CONFIG["diabetes"]["features"]],
        "target_col": "Outcome",
        "positive_count": int(clean_diab["Outcome"].sum()),
        "negative_count": int((clean_diab["Outcome"] == 0).sum()),
        **diab_stats,
    }

    # 2. Heart Disease
    raw_heart = load_heart_raw()
    clean_heart, heart_stats = clean_heart_dataframe(raw_heart)
    clean_heart.to_csv(processed_dir / "heart_cleaned.csv", index=False)
    summary["heart"] = {
        "raw_rows": int(len(raw_heart)),
        "clean_rows": int(len(clean_heart)),
        "features": [f["name"] for f in DISEASE_CONFIG["heart"]["features"]],
        "target_col": "target",
        "positive_count": int(clean_heart["target"].sum()),
        "negative_count": int((clean_heart["target"] == 0).sum()),
        **heart_stats,
    }

    # 3. Parkinson's
    raw_park = load_parkinsons_raw()
    clean_park, park_stats = clean_parkinsons_dataframe(raw_park)
    clean_park.to_csv(processed_dir / "parkinsons_cleaned.csv", index=False)
    summary["parkinsons"] = {
        "raw_rows": int(len(raw_park)),
        "clean_rows": int(len(clean_park)),
        "features": [f["name"] for f in DISEASE_CONFIG["parkinsons"]["features"]],
        "target_col": "status",
        "positive_count": int(clean_park["status"].sum()),
        "negative_count": int((clean_park["status"] == 0).sum()),
        **park_stats,
    }

    return summary


def build_preprocessing_steps(k_features: int) -> List[Tuple[str, object]]:
    """Build leak-free sklearn preprocessing steps: median imputation, scaling, and ANOVA F feature selection."""
    return [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("selector", SelectKBest(score_func=f_classif, k=k_features)),
    ]


def get_feature_selection_report(
    pipeline: Pipeline,
    feature_names: List[str],
) -> List[Dict]:
    """Extract ANOVA F-scores and selection mask from a fitted preprocessing+model pipeline."""
    selector = pipeline.named_steps.get("selector")
    if selector is None:
        return [
            {"feature": name, "selected": True, "score": 0.0}
            for name in feature_names
        ]

    scores = np.nan_to_num(selector.scores_, nan=0.0, posinf=0.0, neginf=0.0)
    support = selector.get_support()
    report = [
        {
            "feature": name,
            "selected": bool(sel),
            "score": round(float(score), 4),
        }
        for name, sel, score in zip(feature_names, support, scores)
    ]
    report.sort(key=lambda item: item["score"], reverse=True)
    return report
