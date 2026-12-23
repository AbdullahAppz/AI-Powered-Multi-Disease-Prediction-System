"""Shared interactive prediction page renderer for Diabetes, Heart Disease, and Parkinson's."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from src.config import DISEASE_CONFIG
from src.predictor import load_model_registry, predict_disease, validate_patient_inputs
from src.ui_components import (
    build_confusion_matrix_chart,
    build_feature_importance_chart,
    build_model_comparison_chart,
    build_probability_gauge,
    render_hero,
    render_result_card,
)


def _state_key(disease_key: str, feature_name: str) -> str:
    return f"input_{disease_key}_{feature_name}"


def _apply_profile(disease_key: str, values: Dict[str, Any]) -> None:
    for spec in DISEASE_CONFIG[disease_key]["features"]:
        name = spec["name"]
        st.session_state[_state_key(disease_key, name)] = values.get(name, spec["default_val"])


def _ensure_defaults(disease_key: str) -> None:
    for spec in DISEASE_CONFIG[disease_key]["features"]:
        sk = _state_key(disease_key, spec["name"])
        if sk not in st.session_state:
            st.session_state[sk] = spec["default_val"]


def _group_features(features: List[Dict[str, Any]]) -> OrderedDict[str, List[Dict[str, Any]]]:
    groups: OrderedDict[str, List[Dict[str, Any]]] = OrderedDict()
    for spec in features:
        grp = spec.get("group", "Clinical Parameters")
        groups.setdefault(grp, []).append(spec)
    return groups


def render_disease_page(disease_key: str) -> None:
    """Render the complete patient input form, validation, prediction, and charts for a disease."""
    cfg = DISEASE_CONFIG[disease_key]
    _ensure_defaults(disease_key)

    render_hero(
        f"{cfg['display_name']} Prediction",
        f"{cfg['subtitle']} • Trained on {cfg['dataset_name']}",
    )

    try:
        registry = load_model_registry()
        report = registry["diseases"].get(disease_key)
    except FileNotFoundError:
        report = None

    if report:
        bm = report["best_metrics"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Active Best Model", report["best_model"])
        m2.metric("Holdout Accuracy", f"{bm['accuracy']:.1%}")
        m3.metric("F1-Score", f"{bm['f1_score']:.1%}")
        m4.metric("ROC-AUC", f"{bm['roc_auc']:.3f}")

    # One-click sample presets + Reset
    st.markdown("#### Quick Patient Profiles")
    p1, p2, p3, _ = st.columns([1.4, 1.4, 1.1, 2.1])
    healthy_profile = cfg["sample_profiles"]["healthy"]
    high_risk_profile = cfg["sample_profiles"]["high_risk"]

    if p1.button(healthy_profile["label"], key=f"btn_healthy_{disease_key}", width="stretch"):
        _apply_profile(disease_key, healthy_profile["values"])
        st.session_state.pop(f"last_result_{disease_key}", None)
        st.rerun()

    if p2.button(high_risk_profile["label"], key=f"btn_risk_{disease_key}", width="stretch"):
        _apply_profile(disease_key, high_risk_profile["values"])
        st.session_state.pop(f"last_result_{disease_key}", None)
        st.rerun()

    if p3.button("Reset Defaults", key=f"btn_reset_{disease_key}", width="stretch"):
        defaults = {f["name"]: f["default_val"] for f in cfg["features"]}
        _apply_profile(disease_key, defaults)
        st.session_state.pop(f"last_result_{disease_key}", None)
        st.rerun()

    # Patient Input Form
    with st.form(key=f"form_{disease_key}"):
        st.markdown("#### Enter Patient Clinical Measurements")
        groups = _group_features(cfg["features"])
        submitted_values: Dict[str, Any] = {}

        for group_name, specs in groups.items():
            st.markdown(
                f"<div style='color:#0B4F8A; font-weight:700; font-size:0.95rem; "
                f"margin:0.65rem 0 0.35rem 0; border-bottom:1px solid #E2ECF5; padding-bottom:0.2rem;'>"
                f"{group_name}</div>",
                unsafe_allow_html=True,
            )
            cols = st.columns(2 if disease_key != "parkinsons" else 3)
            for idx, spec in enumerate(specs):
                col = cols[idx % len(cols)]
                sk = _state_key(disease_key, spec["name"])
                unit_txt = f" ({spec['unit']})" if spec.get("unit") else ""
                field_label = f"{spec['label']}{unit_txt}"
                help_txt = f"{spec['help']} | Typical range: {spec['normal_range']}"

                with col:
                    if spec["dtype"] == "select":
                        options_map = spec["options"]
                        option_keys = list(options_map.keys())
                        submitted_values[spec["name"]] = st.selectbox(
                            field_label,
                            options=option_keys,
                            format_func=lambda k, m=options_map: m[k],
                            help=help_txt,
                            key=sk,
                        )
                    elif spec["dtype"] == "int":
                        submitted_values[spec["name"]] = st.number_input(
                            field_label,
                            min_value=int(spec["min_val"]),
                            max_value=int(spec["max_val"]),
                            step=int(spec.get("step", 1)),
                            help=help_txt,
                            key=sk,
                        )
                    else:
                        submitted_values[spec["name"]] = st.number_input(
                            field_label,
                            min_value=float(spec["min_val"]),
                            max_value=float(spec["max_val"]),
                            step=float(spec.get("step", 0.1)),
                            format=spec.get("format", "%.2f"),
                            help=help_txt,
                            key=sk,
                        )

        st.markdown("")
        predict_clicked = st.form_submit_button(
            f"Predict {cfg['short_name']} Risk",
            type="primary",
            width="stretch",
        )

    if predict_clicked:
        is_valid, errors, _ = validate_patient_inputs(disease_key, submitted_values)
        if not is_valid:
            for err in errors:
                st.error(err)
        else:
            try:
                result = predict_disease(disease_key, submitted_values)
                st.session_state[f"last_result_{disease_key}"] = result
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

    # Render Prediction Result if available
    result = st.session_state.get(f"last_result_{disease_key}")
    if result is not None:
        render_result_card(result)

        col_gauge, col_advice = st.columns([1.05, 1.45])
        with col_gauge:
            st.plotly_chart(
                build_probability_gauge(result.probability_positive, result.detected),
                width="stretch",
            )

        with col_advice:
            st.markdown("#### Clinical Biomarker Observations")
            for note in result.risk_factors:
                st.markdown(f"- {note}")

            st.markdown("#### Recommended Next Steps & Health Guidance")
            for rec in result.recommendations:
                st.markdown(f"- {rec}")

        st.markdown(
            """
            <div class="disclaimer-box">
                <strong>Medical Disclaimer:</strong> This AI screening result is provided for educational and
                decision-support purposes only. It is not a clinical diagnosis. Always consult a qualified
                physician or specialist before making medical decisions.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Disease-level model metrics & explainability
    if report:
        with st.expander(f"Model Evaluation, Confusion Matrix & Feature Importance ({cfg['short_name']})"):
            rows = []
            for m_name, m_val in report["models"].items():
                rows.append(
                    {
                        "Model": m_name + (" ★" if m_name == report["best_model"] else ""),
                        "Accuracy": f"{m_val['accuracy']:.2%}",
                        "Precision": f"{m_val['precision']:.2%}",
                        "Recall": f"{m_val['recall']:.2%}",
                        "F1-Score": f"{m_val['f1_score']:.2%}",
                        "ROC-AUC": f"{m_val['roc_auc']:.4f}",
                    }
                )
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

            c_left, c_right = st.columns(2)
            with c_left:
                st.plotly_chart(
                    build_confusion_matrix_chart(
                        report["best_metrics"]["confusion_matrix"],
                        report["best_model"],
                        cfg["display_name"],
                    ),
                    width="stretch",
                )
            with c_right:
                st.plotly_chart(build_feature_importance_chart(report), width="stretch")

            st.plotly_chart(build_model_comparison_chart(report), width="stretch")
