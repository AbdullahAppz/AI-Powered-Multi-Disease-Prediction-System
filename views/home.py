"""Home / Executive Clinical Analytics Dashboard page."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import DISEASE_CONFIG, PROCESSED_DATA_DIR
from src.predictor import load_model_registry
from src.ui_components import (
    build_confusion_matrix_chart,
    build_feature_importance_chart,
    build_model_comparison_chart,
    build_roc_curve_chart,
    render_hero,
    render_kpi_card,
)


def render() -> None:
    render_hero(
        "AI-Powered Multi-Disease Prediction System",
        "Unified clinical risk-screening platform combining real medical datasets, leak-free ML pipelines, "
        "multi-model benchmarking, and instant patient risk assessment for Diabetes, Heart Disease, and Parkinson's Disease.",
    )

    try:
        registry = load_model_registry()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info("Run `python scripts/run_pipeline.py` to generate trained models and benchmark metrics.")
        return

    diseases = registry["diseases"]
    total_records = sum(d["dataset_stats"]["clean_rows"] for d in diseases.values())
    total_models = sum(len(d["models"]) for d in diseases.values())
    avg_auc = sum(d["best_metrics"]["roc_auc"] for d in diseases.values()) / len(diseases)
    avg_acc = sum(d["best_metrics"]["accuracy"] for d in diseases.values()) / len(diseases)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Total Patient Records", f"{total_records:,}", "3 real clinical datasets")
    with c2:
        render_kpi_card("Diseases Covered", "3", "Diabetes • Heart • Parkinson's", green=True)
    with c3:
        render_kpi_card("Models Benchmarked", f"{total_models}", "LogReg • RF • SVM • XGBoost")
    with c4:
        render_kpi_card(
            "Mean Best ROC-AUC",
            f"{avg_auc:.3f}",
            f"Mean Holdout Acc: {avg_acc:.1%}",
            green=True,
        )

    st.markdown("### Clinical Screening Modules")
    q1, q2, q3 = st.columns(3)
    cards = [
        (q1, "diabetes", "Metabolic Screening", "pages_diabetes"),
        (q2, "heart", "Cardiovascular Screening", "pages_heart"),
        (q3, "parkinsons", "Neurological Voice Screening", "pages_parkinsons"),
    ]
    for col, key, badge, _ in cards:
        info = diseases[key]
        stats = info["dataset_stats"]
        bm = info["best_metrics"]
        with col:
            st.markdown(
                f"""
                <div class="disease-card">
                    <span class="disease-badge {'teal' if key == 'parkinsons' else ''}">{badge}</span>
                    <h4 style="margin:0.2rem 0; color:#0B3B66;">{info['display_name']}</h4>
                    <p style="font-size:0.85rem; color:#475569; margin-bottom:0.6rem;">{info['dataset_name']}</p>
                    <div style="font-size:0.86rem; color:#1E293B; line-height:1.6;">
                        <strong>Records:</strong> {stats['clean_rows']:,} ({stats['positive_count']} positive)<br/>
                        <strong>Best Model:</strong> {info['best_model']}<br/>
                        <strong>Accuracy:</strong> {bm['accuracy']:.1%} &bull; <strong>F1:</strong> {bm['f1_score']:.1%} &bull; <strong>AUC:</strong> {bm['roc_auc']:.3f}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("---")
    st.markdown("### Model Performance Explorer")

    disease_keys = list(diseases.keys())
    selected_key = st.selectbox(
        "Select Disease Cohort to Inspect",
        options=disease_keys,
        format_func=lambda k: f"{diseases[k]['display_name']} ({diseases[k]['dataset_stats']['clean_rows']:,} records)",
    )
    report = diseases[selected_key]

    # Summary comparison table across all 4 models
    rows = []
    for model_name, m in report["models"].items():
        rows.append(
            {
                "Model": model_name + (" ★ (Best)" if model_name == report["best_model"] else ""),
                "Accuracy": f"{m['accuracy']:.2%}",
                "Precision": f"{m['precision']:.2%}",
                "Recall": f"{m['recall']:.2%}",
                "F1-Score": f"{m['f1_score']:.2%}",
                "ROC-AUC": f"{m['roc_auc']:.4f}",
                "5-Fold CV Acc": f"{m['cv_accuracy_mean']:.2%}",
                "5-Fold CV F1": f"{m['cv_f1_mean']:.2%}",
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.plotly_chart(build_model_comparison_chart(report), width="stretch")

    col_cm, col_roc = st.columns(2)
    with col_cm:
        cm_model = st.selectbox(
            "Confusion Matrix Model",
            options=list(report["models"].keys()),
            index=list(report["models"].keys()).index(report["best_model"]),
            key="home_cm_model",
        )
        st.plotly_chart(
            build_confusion_matrix_chart(
                report["models"][cm_model]["confusion_matrix"],
                cm_model,
                report["display_name"],
            ),
            width="stretch",
        )
    with col_roc:
        st.plotly_chart(build_roc_curve_chart(report), width="stretch")

    col_fi, col_dist = st.columns(2)
    with col_fi:
        st.plotly_chart(build_feature_importance_chart(report), width="stretch")
    with col_dist:
        csv_map = {
            "diabetes": PROCESSED_DATA_DIR / "diabetes_cleaned.csv",
            "heart": PROCESSED_DATA_DIR / "heart_cleaned.csv",
            "parkinsons": PROCESSED_DATA_DIR / "parkinsons_cleaned.csv",
        }
        df_clean = pd.read_csv(csv_map[selected_key])
        target_col = DISEASE_CONFIG[selected_key]["target_col"]
        counts = df_clean[target_col].value_counts().rename(index={0: "Negative (Healthy)", 1: "Positive (Disease)"})
        fig_pie = px.pie(
            values=counts.values,
            names=counts.index,
            hole=0.52,
            title=f"Class Distribution — {report['display_name']} Dataset",
            color=counts.index,
            color_discrete_map={
                "Negative (Healthy)": "#0D9488",
                "Positive (Disease)": "#0B4F8A",
            },
        )
        fig_pie.update_layout(height=380, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_pie, width="stretch")

    with st.expander("View Feature Selection (ANOVA F-Score) Report"):
        fs_df = pd.DataFrame(report["feature_selection"])
        fs_df["Status"] = fs_df["selected"].map({True: "Selected", False: "Filtered Out"})
        st.dataframe(
            fs_df[["feature", "score", "Status"]].rename(
                columns={"feature": "Feature", "score": "ANOVA F-Score"}
            ),
            width="stretch",
            hide_index=True,
        )
