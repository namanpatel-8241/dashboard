"""Shared styling: light, subtle, professional."""
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

import config

_template = go.layout.Template()
_template.layout = go.Layout(
    font=dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", color="#1F2933", size=13),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    colorway=config.COLOR_SEQUENCE,
    xaxis=dict(gridcolor="#E4E9EE", linecolor="#CBD2D9", zeroline=False),
    yaxis=dict(gridcolor="#E4E9EE", linecolor="#CBD2D9", zeroline=False),
    margin=dict(l=40, r=20, t=50, b=40),
    title=dict(font=dict(size=15)),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
)
pio.templates["dashboard"] = _template
pio.templates.default = "dashboard"

_CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
h1 {font-weight: 600; letter-spacing: -0.01em; color: #1F2933;}
h2, h3 {font-weight: 600; color: #2D3A46;}
.subtitle {color: #6B7785; font-size: 1.02rem; margin-top: -0.6rem; margin-bottom: 1.2rem;}
div[data-testid="stMetric"] {
    background: #F5F7FA; border: 1px solid #E4E9EE; border-radius: 8px; padding: 0.8rem 1rem;
}
div[data-testid="stMetricLabel"] {color: #6B7785;}
.stTabs [data-baseweb="tab-list"] {gap: 1.5rem; border-bottom: 1px solid #E4E9EE;}
.stTabs [data-baseweb="tab"] {padding: 0.6rem 0.2rem; color: #6B7785;}
.stTabs [aria-selected="true"] {color: #3B6E8F;}
.note {background: #F5F7FA; border-left: 3px solid #8FA9BA; padding: 0.7rem 1rem;
       border-radius: 4px; color: #3E4C59; font-size: 0.93rem;}
</style>
"""


def apply_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)
