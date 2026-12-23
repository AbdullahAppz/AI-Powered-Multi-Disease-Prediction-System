"""Download and load raw clinical datasets for Diabetes, Heart Disease, and Parkinson's."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd
import requests

from src.config import DATASET_URLS, RAW_DATA_DIR

DIABETES_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome",
]

HEART_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num",
]

HEART_COHORT_FILES = {
    "Cleveland": "heart_cleveland.data",
    "Hungarian": "heart_hungarian.data",
    "Switzerland": "heart_switzerland.data",
    "VA Long Beach": "heart_va.data",
}


def ensure_raw_datasets(raw_dir: Path = RAW_DATA_DIR, timeout: int = 30) -> None:
    """Download any missing raw medical datasets from official sources."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for _, files in DATASET_URLS.items():
        for filename, url in files.items():
            dest = raw_dir / filename
            if dest.exists() and dest.stat().st_size > 0:
                continue
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            dest.write_bytes(response.content)


def load_diabetes_raw(raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Load the Pima Indians Diabetes dataset."""
    ensure_raw_datasets(raw_dir)
    path = raw_dir / "pima_diabetes.csv"
    df = pd.read_csv(path, header=None, names=DIABETES_COLUMNS)
    return df


def load_heart_raw(raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Load and combine all 4 UCI Heart Disease cohorts (920 total patients)."""
    ensure_raw_datasets(raw_dir)
    frames = []
    for cohort_name, filename in HEART_COHORT_FILES.items():
        path = raw_dir / filename
        df_cohort = pd.read_csv(
            path,
            header=None,
            names=HEART_COLUMNS,
            na_values=["?", "NA", ""],
        )
        df_cohort["cohort"] = cohort_name
        frames.append(df_cohort)

    combined = pd.concat(frames, ignore_index=True)
    for col in HEART_COLUMNS:
        combined[col] = pd.to_numeric(combined[col], errors="coerce")
    combined["target"] = (combined["num"] > 0).astype(int)
    return combined


def load_parkinsons_raw(raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Load the Oxford Parkinson's Disease Voice dataset."""
    ensure_raw_datasets(raw_dir)
    path = raw_dir / "parkinsons.data"
    df = pd.read_csv(path)
    return df


def load_all_raw(raw_dir: Path = RAW_DATA_DIR) -> Dict[str, pd.DataFrame]:
    """Load all three raw datasets as a dictionary."""
    return {
        "diabetes": load_diabetes_raw(raw_dir),
        "heart": load_heart_raw(raw_dir),
        "parkinsons": load_parkinsons_raw(raw_dir),
    }
