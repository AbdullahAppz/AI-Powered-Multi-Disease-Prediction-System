"""Parkinson's disease prediction page."""

from views.disease_prediction import render_disease_page


def render() -> None:
    render_disease_page("parkinsons")
