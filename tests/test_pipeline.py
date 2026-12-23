"""Automated test suite for data loading, preprocessing, model artifacts, validation, and inference."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DISEASE_CONFIG, MODELS_DIR, REGISTRY_PATH
from src.data_loader import load_all_raw
from src.predictor import load_model_registry, predict_disease, validate_patient_inputs
from src.preprocessing import clean_diabetes_dataframe, clean_heart_dataframe, clean_parkinsons_dataframe


def test_raw_datasets_loaded():
    raw = load_all_raw()
    assert len(raw["diabetes"]) == 768
    assert len(raw["heart"]) == 920
    assert len(raw["parkinsons"]) == 195


def test_clinical_cleaning_handles_zeros_and_missing():
    raw = load_all_raw()

    diab_clean, diab_stats = clean_diabetes_dataframe(raw["diabetes"])
    assert diab_stats["missing_markers_detected"] > 0
    assert (diab_clean["Glucose"] == 0).sum() == 0
    assert (diab_clean["BMI"] == 0).sum() == 0

    heart_clean, heart_stats = clean_heart_dataframe(raw["heart"])
    assert heart_stats["missing_markers_detected"] > 0
    assert set(heart_clean["target"].unique()) == {0, 1}

    park_clean, _ = clean_parkinsons_dataframe(raw["parkinsons"])
    assert "name" not in park_clean.columns
    assert set(park_clean["status"].unique()) == {0, 1}


def test_model_artifacts_and_registry_complete():
    assert REGISTRY_PATH.exists(), "model_registry.json must exist"
    registry = load_model_registry()

    expected_models = {"Logistic Regression", "Random Forest", "SVM (RBF)", "XGBoost"}
    for disease_key in ("diabetes", "heart", "parkinsons"):
        model_file = MODELS_DIR / f"{disease_key}_best_model.joblib"
        assert model_file.exists(), f"Missing model artifact for {disease_key}"

        report = registry["diseases"][disease_key]
        assert set(report["models"].keys()) == expected_models
        assert report["best_model"] in expected_models

        for model_metrics in report["models"].values():
            for metric_name in ("accuracy", "precision", "recall", "f1_score", "roc_auc"):
                assert 0.0 <= model_metrics[metric_name] <= 1.0
            cm = model_metrics["confusion_matrix"]
            assert len(cm) == 2 and len(cm[0]) == 2 and len(cm[1]) == 2


@pytest.mark.parametrize("disease_key", ["diabetes", "heart", "parkinsons"])
def test_validation_rejects_invalid_inputs(disease_key: str):
    valid_vals = dict(DISEASE_CONFIG[disease_key]["sample_profiles"]["healthy"]["values"])

    # Out-of-bounds first numeric feature
    first_spec = DISEASE_CONFIG[disease_key]["features"][0]
    bad_vals = dict(valid_vals)
    bad_vals[first_spec["name"]] = float(first_spec["max_val"]) + 999.0
    ok, errors, _ = validate_patient_inputs(disease_key, bad_vals)
    assert not ok
    assert len(errors) >= 1

    # Missing required field
    missing_vals = dict(valid_vals)
    missing_vals.pop(first_spec["name"])
    ok_missing, errors_missing, _ = validate_patient_inputs(disease_key, missing_vals)
    assert not ok_missing
    assert len(errors_missing) >= 1


@pytest.mark.parametrize("disease_key", ["diabetes", "heart", "parkinsons"])
def test_predictions_for_healthy_and_high_risk_profiles(disease_key: str):
    profiles = DISEASE_CONFIG[disease_key]["sample_profiles"]

    res_low = predict_disease(disease_key, profiles["healthy"]["values"])
    res_high = predict_disease(disease_key, profiles["high_risk"]["values"])

    for res in (res_low, res_high):
        assert math.isclose(res.probability_positive + res.probability_negative, 1.0, rel_tol=1e-4)
        assert len(res.recommendations) >= 2
        assert len(res.risk_factors) >= 1

    assert res_low.detected is False
    assert res_high.detected is True
    assert res_high.probability_positive > res_low.probability_positive
