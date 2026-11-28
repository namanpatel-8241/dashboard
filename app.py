"""Entry point. Run locally with:  streamlit run app.py"""
import streamlit as st

import config
import theme
from data_loader import load_data
from tabs import clustering, eda, model, overview

st.set_page_config(page_title=config.APP_TITLE, page_icon="🥗", layout="wide")
theme.apply_css()

df, is_demo = load_data()

n_features = len([f for f in config.ALL_FEATURES if f in df.columns])
chips = [(f"{len(df):,} records", ""), (f"{n_features} nutrients", ""), ("Binary outcome prediction", "")]
if is_demo:
    chips.append(("Demo data", "warn"))
theme.hero(config.APP_TITLE, config.APP_SUBTITLE, chips)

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
