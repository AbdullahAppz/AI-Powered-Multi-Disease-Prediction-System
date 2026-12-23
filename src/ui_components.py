"""Shared medical UI theme, Plotly visualizations, and styled result cards."""

from __future__ import annotations

from typing import Any, Dict, List

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.predictor import PredictionResult

MEDICAL_CSS = """
<style>
/* Global medical theme refinements */
.main .block-container {
    padding-top: 1.6rem;
    padding-bottom: 2.5rem;
    max-width: 1240px;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0A3D6B 0%, #0D5087 55%, #0F6B7A 100%);
    color: #FFFFFF;
}
[data-testid="stSidebar"] * {
    color: #F8FAFC !important;
}
[data-testid="stSidebar"] .stCaption {
    color: #CBD5E1 !important;
}

/* Hero Banner */
.med-hero {
    background: linear-gradient(135deg, #0B4F8A 0%, #1570A6 60%, #0D9488 100%);
    color: #FFFFFF;
    padding: 1.8rem 2rem;
    border-radius: 16px;
    box-shadow: 0 10px 28px rgba(11, 79, 138, 0.16);
    margin-bottom: 1.4rem;
}
.med-hero h1 {
    margin: 0 0 0.45rem 0;
    font-size: 2rem;
    font-weight: 700;
    color: #FFFFFF;
}
.med-hero p {
    margin: 0;
    font-size: 1.02rem;
    color: #E2F1FF;
    line-height: 1.5;
}

/* KPI Cards */
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #DCE8F5;
    border-top: 4px solid #0B5ED7;
    border-radius: 12px;
    padding: 1rem 1.15rem;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
    height: 100%;
}
.kpi-card.green {
    border-top-color: #0D9488;
}
.kpi-label {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #475569;
    font-weight: 600;
    margin-bottom: 0.35rem;
}
.kpi-value {
    font-size: 1.65rem;
    font-weight: 700;
    color: #0B3B66;
    line-height: 1.2;
}
.kpi-sub {
    font-size: 0.82rem;
    color: #64748B;
    margin-top: 0.25rem;
}

/* Disease Overview Cards */
.disease-card {
    background: #FFFFFF;
    border: 1px solid #DCE8F5;
    border-radius: 14px;
    padding: 1.25rem 1.35rem;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
    margin-bottom: 0.75rem;
}
.disease-badge {
    display: inline-block;
    background: #E6F2FF;
    color: #0B4F8A;
    font-size: 0.76rem;
    font-weight: 700;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    margin-bottom: 0.5rem;
}
.disease-badge.teal {
    background: #E6FAF6;
    color: #0F766E;
}

/* Prediction Result Cards: Red for Risk, Green for Safe */
.result-card {
    border-radius: 16px;
    padding: 1.5rem 1.7rem;
    margin: 1rem 0 1.2rem 0;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
}
.result-card.risk {
    background: linear-gradient(135deg, #FEF2F2 0%, #FFF5F5 100%);
    border: 2px solid #DC2626;
    border-left: 10px solid #B91C1C;
}
.result-card.safe {
    background: linear-gradient(135deg, #ECFDF5 0%, #F0FDF4 100%);
    border: 2px solid #16A34A;
    border-left: 10px solid #15803D;
}
.result-pill {
    display: inline-block;
    padding: 0.28rem 0.85rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 0.5rem;
}
.result-pill.risk {
    background: #FEE2E2;
    color: #991B1B;
}
.result-pill.safe {
    background: #DCFCE7;
    color: #166534;
}
.result-title {
    font-size: 1.55rem;
    font-weight: 800;
    margin: 0.15rem 0 0.45rem 0;
}
.result-title.risk { color: #991B1B; }
.result-title.safe { color: #14532D; }
.result-meta {
    font-size: 0.95rem;
    color: #334155;
    line-height: 1.5;
}

/* Section container */
.section-box {
    background: #FFFFFF;
    border: 1px solid #E2ECF5;
    border-radius: 14px;
    padding: 1.2rem 1.35rem;
    margin-bottom: 1rem;
}
.disclaimer-box {
    background: #F0F7FF;
    border: 1px solid #BFDBFE;
    border-left: 5px solid #0B5ED7;
    border-radius: 10px;
    padding: 0.9rem 1.1rem;
    font-size: 0.88rem;
    color: #1E3A5F;
    margin-top: 1rem;
}
</style>
"""


def inject_medical_css() -> None:
    """Apply consistent medical blue/white/green CSS styling."""
    st.markdown(MEDICAL_CSS, unsafe_allow_html=True)


def render_hero(title: str, subtitle: str) -> None:
    """Render a medical-themed gradient hero header."""
    st.markdown(
        f"""
        <div class="med-hero">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str = "", green: bool = False) -> None:
    """Render a clean KPI metric card."""
    cls = "kpi-card green" if green else "kpi-card"
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_result_card(result: PredictionResult) -> None:
    """Render Red (Risk) or Green (Safe) clinical prediction result card."""
    variant = "risk" if result.detected else "safe"
    status_text = "DISEASE DETECTED" if result.detected else "NOT DETECTED"
    prob_pct = result.probability_positive * 100.0
    safe_pct = result.probability_negative * 100.0

    st.markdown(
        f"""
        <div class="result-card {variant}">
            <div class="result-pill {variant}">{status_text} &bull; {result.risk_tier}</div>
            <div class="result-title {variant}">{result.label}</div>
            <div class="result-meta">
                <strong>Positive Risk Probability:</strong> {prob_pct:.1f}% &nbsp;|&nbsp;
                <strong>Negative (Safe) Probability:</strong> {safe_pct:.1f}% &nbsp;|&nbsp;
                <strong>Active Model:</strong> {result.best_model_name}<br/>
                <span>{result.summary}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_probability_gauge(probability: float, detected: bool) -> go.Figure:
    """Create a Plotly risk probability gauge chart (0-100%)."""
    pct = round(probability * 100.0, 1)
    bar_color = "#DC2626" if detected else "#16A34A"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "font": {"size": 34, "color": "#0F172A"}},
            title={"text": "Predicted Disease Risk", "font": {"size": 15, "color": "#334155"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#64748B"},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "#F8FAFC",
                "borderwidth": 1,
                "bordercolor": "#CBD5E1",
                "steps": [
                    {"range": [0, 45], "color": "#DCFCE7"},
                    {"range": [45, 70], "color": "#FEF9C3"},
                    {"range": [70, 100], "color": "#FEE2E2"},
                ],
                "threshold": {
                    "line": {"color": "#0B4F8A", "width": 3},
                    "thickness": 0.75,
                    "value": 50,
                },
            },
        )
    )
    fig.update_layout(
        height=250,
        margin=dict(l=20, r=20, t=45, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_model_comparison_chart(disease_report: Dict[str, Any]) -> go.Figure:
    """Grouped bar chart comparing Accuracy, Precision, Recall, F1, and ROC-AUC across 4 models."""
    models_dict = disease_report["models"]
    metric_keys = [
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1_score", "F1-Score"),
        ("roc_auc", "ROC-AUC"),
    ]
    palette = ["#0B4F8A", "#1D70B8", "#0D9488", "#22C55E"]

    fig = go.Figure()
    for idx, (model_name, metrics) in enumerate(models_dict.items()):
        fig.add_trace(
            go.Bar(
                name=model_name,
                x=[label for _, label in metric_keys],
                y=[round(metrics[k] * 100, 2) for k, _ in metric_keys],
                marker_color=palette[idx % len(palette)],
                text=[f"{metrics[k]*100:.1f}%" for k, _ in metric_keys],
                textposition="outside",
            )
        )

    fig.update_layout(
        barmode="group",
        title=f"{disease_report['display_name']} — Model Benchmark Comparison (%)",
        yaxis=dict(title="Score (%)", range=[0, 112]),
        xaxis=dict(title="Evaluation Metric"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=400,
        margin=dict(l=30, r=20, t=75, b=35),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
    )
    return fig


def build_confusion_matrix_chart(
    cm: List[List[int]],
    model_name: str,
    disease_name: str,
) -> go.Figure:
    """Annotated Plotly confusion matrix heatmap."""
    labels = ["Negative (0)", "Positive (1)"]
    fig = px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale=["#EFF6FF", "#93C5FD", "#1D4ED8", "#0B3B66"],
        labels=dict(x="Predicted Class", y="Actual Class", color="Count"),
    )
    fig.update_traces(textfont_size=16)
    fig.update_layout(
        title=f"Confusion Matrix — {model_name} ({disease_name})",
        height=350,
        margin=dict(l=30, r=20, t=55, b=35),
        paper_bgcolor="#FFFFFF",
    )
    return fig


def build_roc_curve_chart(disease_report: Dict[str, Any]) -> go.Figure:
    """Overlay ROC curves for all 4 trained models."""
    palette = ["#0B4F8A", "#0D9488", "#2563EB", "#16A34A"]
    fig = go.Figure()
    for idx, (model_name, metrics) in enumerate(disease_report["models"].items()):
        roc = metrics["roc_curve"]
        fig.add_trace(
            go.Scatter(
                x=roc["fpr"],
                y=roc["tpr"],
                mode="lines",
                name=f"{model_name} (AUC = {metrics['roc_auc']:.3f})",
                line=dict(width=2.5, color=palette[idx % len(palette)]),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line=dict(dash="dash", color="#94A3B8", width=1.5),
        )
    )
    fig.update_layout(
        title=f"ROC Curves — {disease_report['display_name']}",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        height=350,
        margin=dict(l=30, r=20, t=55, b=35),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        legend=dict(yanchor="bottom", y=0.02, xanchor="right", x=0.98),
    )
    return fig


def build_feature_importance_chart(disease_report: Dict[str, Any]) -> go.Figure:
    """Horizontal bar chart of top feature importances from the selected best model."""
    items = disease_report.get("feature_importances", [])[:12]
    items_sorted = list(reversed(items))
    fig = go.Figure(
        go.Bar(
            x=[round(item["importance"] * 100, 2) for item in items_sorted],
            y=[item["feature"] for item in items_sorted],
            orientation="h",
            marker_color="#0D9488",
            text=[f"{item['importance']*100:.1f}%" for item in items_sorted],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=f"Top Biomarker Importances ({disease_report['best_model']})",
        xaxis_title="Relative Importance (%)",
        xaxis=dict(range=[0, max([i["importance"] * 100 for i in items_sorted] or [10]) * 1.25]),
        height=380,
        margin=dict(l=20, r=30, t=50, b=35),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
    )
    return fig
