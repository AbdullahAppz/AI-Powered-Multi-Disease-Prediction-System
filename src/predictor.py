"""Inference, strict input validation, and personalized health advice generation."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import pandas as pd

from src.config import DISEASE_CONFIG, MODELS_DIR, REGISTRY_PATH


@dataclass
class PredictionResult:
    disease_key: str
    disease_name: str
    detected: bool
    label: str
    probability_positive: float
    probability_negative: float
    risk_tier: str
    best_model_name: str
    summary: str
    recommendations: List[str]
    risk_factors: List[str]


def load_model_registry(registry_path: Path = REGISTRY_PATH) -> Dict[str, Any]:
    """Load the trained model registry metadata."""
    if not registry_path.exists():
        raise FileNotFoundError(
            f"Model registry not found at {registry_path}. Run scripts/run_pipeline.py first."
        )
    return json.loads(registry_path.read_text(encoding="utf-8"))


def load_disease_model(disease_key: str, models_dir: Path = MODELS_DIR):
    """Load the persisted best sklearn pipeline for a given disease."""
    model_path = models_dir / f"{disease_key}_best_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved model for '{disease_key}' not found at {model_path}."
        )
    return joblib.load(model_path)


def validate_patient_inputs(
    disease_key: str,
    inputs: Dict[str, Any],
) -> Tuple[bool, List[str], Dict[str, float]]:
    """Validate all patient input fields against clinical bounds and types."""
    if disease_key not in DISEASE_CONFIG:
        return False, [f"Unsupported disease key: {disease_key}"], {}

    cfg = DISEASE_CONFIG[disease_key]
    errors: List[str] = []
    cleaned: Dict[str, float] = {}

    for spec in cfg["features"]:
        name = spec["name"]
        label = spec["label"]
        if name not in inputs or inputs[name] is None or inputs[name] == "":
            errors.append(f"'{label}' is required.")
            continue

        raw_val = inputs[name]
        try:
            num_val = float(raw_val)
        except (TypeError, ValueError):
            errors.append(f"'{label}' must be a valid numeric value.")
            continue

        if math.isnan(num_val) or math.isinf(num_val):
            errors.append(f"'{label}' cannot be NaN or infinite.")
            continue

        if spec["dtype"] == "select":
            allowed = set(spec["options"].keys())
            if int(round(num_val)) not in allowed or abs(num_val - round(num_val)) > 1e-6:
                errors.append(
                    f"'{label}' must be one of {sorted(allowed)}."
                )
                continue
            cleaned[name] = float(int(round(num_val)))
        else:
            min_v = float(spec["min_val"])
            max_v = float(spec["max_val"])
            if num_val < min_v or num_val > max_v:
                unit = f" {spec['unit']}" if spec.get("unit") else ""
                errors.append(
                    f"'{label}' must be between {min_v:g}{unit} and {max_v:g}{unit}."
                )
                continue
            if spec["dtype"] == "int":
                cleaned[name] = float(int(round(num_val)))
            else:
                cleaned[name] = num_val

    return len(errors) == 0, errors, cleaned


def _identify_risk_factors(disease_key: str, values: Dict[str, float]) -> List[str]:
    """Highlight clinically notable biomarkers from the submitted patient profile."""
    notes: List[str] = []
    if disease_key == "diabetes":
        if values["Glucose"] >= 140:
            notes.append(f"Elevated plasma glucose ({values['Glucose']:.0f} mg/dL; normal 2-hr OGTT < 140 mg/dL).")
        elif values["Glucose"] >= 100:
            notes.append(f"Borderline glucose level ({values['Glucose']:.0f} mg/dL).")
        if values["BMI"] >= 30:
            notes.append(f"BMI in obese range ({values['BMI']:.1f} kg/m²).")
        elif values["BMI"] >= 25:
            notes.append(f"BMI in overweight range ({values['BMI']:.1f} kg/m²).")
        if values["BloodPressure"] >= 90:
            notes.append(f"Elevated diastolic blood pressure ({values['BloodPressure']:.0f} mm Hg).")
        if values["Insulin"] >= 166:
            notes.append(f"Elevated 2-hr serum insulin ({values['Insulin']:.0f} µU/mL), suggestive of insulin resistance.")
        if values["Age"] >= 45:
            notes.append(f"Age factor ({int(values['Age'])} years >= 45 screening threshold).")

    elif disease_key == "heart":
        if values["trestbps"] >= 140:
            notes.append(f"High resting systolic blood pressure ({values['trestbps']:.0f} mm Hg).")
        if values["chol"] >= 240:
            notes.append(f"High total serum cholesterol ({values['chol']:.0f} mg/dL; desirable < 200 mg/dL).")
        elif values["chol"] >= 200:
            notes.append(f"Borderline-high cholesterol ({values['chol']:.0f} mg/dL).")
        if values["exang"] == 1:
            notes.append("Exercise-induced angina reported during stress testing.")
        if values["oldpeak"] >= 1.5:
            notes.append(f"Significant exercise ST depression (oldpeak = {values['oldpeak']:.1f} mm).")
        if values["ca"] >= 1:
            notes.append(f"Fluoroscopy indicates {int(values['ca'])} major coronary vessel(s) with narrowing.")
        if values["thal"] in (6, 7):
            notes.append("Abnormal thalassemia perfusion scan finding.")

    elif disease_key == "parkinsons":
        if values["MDVP:Jitter(%)"] >= 0.005:
            notes.append(f"Elevated vocal jitter ({values['MDVP:Jitter(%)']:.5f}%), indicating frequency instability.")
        if values["MDVP:Shimmer"] >= 0.025:
            notes.append(f"Elevated vocal shimmer ({values['MDVP:Shimmer']:.5f}), indicating amplitude perturbation.")
        if values["HNR"] < 20.0:
            notes.append(f"Reduced Harmonics-to-Noise Ratio ({values['HNR']:.2f} dB < 20 dB).")
        if values["PPE"] >= 0.18:
            notes.append(f"Elevated Pitch Period Entropy ({values['PPE']:.4f}), reflecting irregular pitch control.")
        if values["spread1"] > -5.5:
            notes.append(f"Elevated nonlinear frequency variation (spread1 = {values['spread1']:.3f}).")

    if not notes:
        notes.append("All submitted primary biomarkers are within typical reference ranges.")
    return notes


def predict_disease(
    disease_key: str,
    inputs: Dict[str, Any],
    models_dir: Path = MODELS_DIR,
    registry_path: Path = REGISTRY_PATH,
) -> PredictionResult:
    """Validate inputs, run inference with the saved best model, and build clinical result."""
    is_valid, errors, cleaned = validate_patient_inputs(disease_key, inputs)
    if not is_valid:
        raise ValueError("Invalid patient inputs: " + " | ".join(errors))

    cfg = DISEASE_CONFIG[disease_key]
    feature_order = [f["name"] for f in cfg["features"]]
    input_df = pd.DataFrame([[cleaned[col] for col in feature_order]], columns=feature_order)

    pipeline = load_disease_model(disease_key, models_dir=models_dir)
    prob_array = pipeline.predict_proba(input_df)[0]
    prob_neg = float(prob_array[0])
    prob_pos = float(prob_array[1])
    pred_class = int(pipeline.predict(input_df)[0])
    detected = pred_class == 1

    if prob_pos >= 0.70:
        risk_tier = "High Risk"
    elif prob_pos >= 0.45:
        risk_tier = "Moderate / Borderline Risk"
    else:
        risk_tier = "Low Risk"

    best_model_name = "Saved Best Pipeline"
    if registry_path.exists():
        reg = load_model_registry(registry_path)
        best_model_name = reg.get("diseases", {}).get(disease_key, {}).get("best_model", best_model_name)

    advice_cfg = cfg["health_advice"]["detected" if detected else "not_detected"]
    label = cfg["positive_label"] if detected else cfg["negative_label"]

    return PredictionResult(
        disease_key=disease_key,
        disease_name=cfg["display_name"],
        detected=detected,
        label=label,
        probability_positive=prob_pos,
        probability_negative=prob_neg,
        risk_tier=risk_tier,
        best_model_name=best_model_name,
        summary=advice_cfg["summary"],
        recommendations=list(advice_cfg["recommendations"]),
        risk_factors=_identify_risk_factors(disease_key, cleaned),
    )
