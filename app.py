"""Entry point. Run locally with:  streamlit run app.py"""
import streamlit as st

import config
import features
import theme
from data_loader import load_cohort, load_dictionary
from tabs import clustering, eda, model, overview

st.set_page_config(page_title=config.APP_TITLE, page_icon="🥗", layout="wide")
theme.apply_css()

df = load_cohort()
dictionary = load_dictionary()

n = len(df) if df is not None else config.COHORT_FLOW[-1][1]
chips = [(f"{n:,} adults", ""), ("NHANES 2017–2018", ""), (f"{len(features.POOL)} candidate features", ""),
         ("2 outcomes", "")]
if df is None:
    chips.append(("Cohort file not added", "warn"))
theme.hero(config.APP_TITLE, config.APP_SUBTITLE, chips)

tab_overview, tab_eda, tab_model, tab_cluster = st.tabs(
    ["Overview", "Exploratory analysis", "Predictive model", "Clustering"]
)

with tab_overview:
    overview.render(df, dictionary)
with tab_eda:
    eda.render(df)
with tab_model:
    model.render()
with tab_cluster:
    clustering.render(df)
