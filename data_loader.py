"""Data loading. Every loader returns None when its file is missing so tabs can show instructions."""
import os

import numpy as np
import pandas as pd
import streamlit as st

import config
import features


@st.cache_data(show_spinner="Loading cohort...")
def load_cohort():
    """The analytic cohort with the notebooks' derived columns added, or None if the file is missing."""
    if not os.path.exists(config.COHORT_PATH):
        return None
    df = pd.read_csv(config.COHORT_PATH)
    if "WHTR" not in df.columns and {"BMXWAIST", "BMXHT"} <= set(df.columns):
        df["WHTR"] = df["BMXWAIST"] / df["BMXHT"]
    if "MET_MIN_WK" in df.columns:
        df["LOG_MET"] = np.log1p(df["MET_MIN_WK"])
        df["ANY_PA"] = (df["MET_MIN_WK"] > 0).astype(float).where(df["MET_MIN_WK"].notna())
    return features.add_derived(df)


@st.cache_data(show_spinner=False)
def load_dictionary():
    if not os.path.exists(config.DICTIONARY_PATH):
        return None
    return pd.read_csv(config.DICTIONARY_PATH).fillna("")


@st.cache_data(show_spinner=False)
def load_result(name: str):
    """Read data/results/<name>.csv, or None if it hasn't been exported."""
    path = os.path.join(config.RESULTS_DIR, f"{name}.csv")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def pool_columns(df: pd.DataFrame) -> list[str]:
    """Pool feature names whose density column exists in the cohort."""
    return [f for f in features.POOL if f"{f}_P1K" in df.columns]
