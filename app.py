"""Entry point. Run locally with:  streamlit run app.py"""
import streamlit as st

import config
import theme
from data_loader import load_data
from tabs import clustering, eda, model, overview

st.set_page_config(page_title=config.APP_TITLE, page_icon="🥗", layout="wide")
theme.apply_css()

st.title(config.APP_TITLE)
st.markdown(f'<div class="subtitle">{config.APP_SUBTITLE}</div>', unsafe_allow_html=True)

df, is_demo = load_data()

tab_overview, tab_eda, tab_model, tab_cluster = st.tabs(
    ["Overview", "Exploratory analysis", "Predictive model", "Clustering"]
)

with tab_overview:
    overview.render(df, is_demo)
with tab_eda:
    eda.render(df)
with tab_model:
    model.render(df)
with tab_cluster:
    clustering.render(df)
