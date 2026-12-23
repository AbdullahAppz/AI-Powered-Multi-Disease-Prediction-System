"""Main Streamlit entrypoint for the AI-Powered Multi-Disease Prediction System."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from src.ui_components import inject_medical_css
from views import about, diabetes, heart, home, parkinsons

st.set_page_config(
    page_title="MedAI • Multi-Disease Prediction System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_medical_css()

with st.sidebar:
    st.markdown("## 🩺 MedAI Clinical Suite")
    st.caption("Multi-Disease Risk Screening & ML Benchmark Platform")
    st.markdown("---")

pages = [
    st.Page(home.render, title="Home / Dashboard", icon="🏠", url_path="home", default=True),
    st.Page(diabetes.render, title="Diabetes Prediction", icon="🩸", url_path="diabetes"),
    st.Page(heart.render, title="Heart Disease Prediction", icon="❤️", url_path="heart-disease"),
    st.Page(parkinsons.render, title="Parkinson's Prediction", icon="🧠", url_path="parkinsons"),
    st.Page(about.render, title="About / How it Works", icon="📘", url_path="about"),
]

nav = st.navigation(pages)

with st.sidebar:
    st.markdown("---")
    st.markdown("**Datasets Integrated**")
    st.caption("• Pima Indians Diabetes (768)")
    st.caption("• Heart Disease UCI 4-Cohort (918)")
    st.caption("• Oxford Parkinson's Voice (195)")
    st.markdown("---")
    st.caption("Screening support tool only — not a substitute for clinical diagnosis.")

nav.run()
