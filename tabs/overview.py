"""Tab 1: project overview and data description."""
import pandas as pd
import streamlit as st

import config
from theme import note


def render(df: pd.DataFrame, is_demo: bool) -> None:
    st.header("Project overview")

    if is_demo:
        note(
            "<b>Demo data in use.</b> No file found at "
            f"<code>{config.DATA_PATH}</code>, so the dashboard is showing synthetic data. "
            "Add your CSV there and update <code>config.py</code> to switch to real data."
        )
        st.write("")

    col1, col2 = st.columns([3, 2], gap="large")

    with col1:
        st.subheader("The question")
        st.write(
            "Nutrition labels in the US list a fixed set of nutrients set by the FDA. "
            "This project asks whether those label nutrients are actually good predictors of a "
            "health outcome, or whether a different combination of nutrients (including ones "
            "not required on the label) predicts it better."
        )
        # TODO: replace with a description of your outcome and population.
        st.subheader("Approach")
        st.markdown(
            "1. **Explore** the data: distributions, correlations, and differences by outcome.\n"
            "2. **Predict** the outcome using (a) FDA label nutrients only, (b) all nutrients, "
            "and (c) a data-driven best subset, then compare performance.\n"
            "3. **Cluster** observations by nutrient profile to see if natural groups emerge "
            "and how outcome rates differ across them."
        )

    with col2:
        st.subheader("Data at a glance")
        fda = [f for f in config.FDA_LABEL_FEATURES if f in df.columns]
        other = [f for f in config.OTHER_FEATURES if f in df.columns]
        m1, m2 = st.columns(2)
        m1.metric("Rows", f"{len(df):,}")
        m2.metric("Nutrient features", len(fda) + len(other))
        m3, m4 = st.columns(2)
        m3.metric("FDA label features", len(fda))
        m4.metric("Other features", len(other))
        if config.TARGET in df.columns:
            st.metric("Outcome prevalence", f"{df[config.TARGET].mean():.1%}")

    st.subheader("Feature groups")
    groups = pd.DataFrame(
        {
            "Group": ["FDA label"] * len(fda) + ["Other"] * len(other),
            "Feature": fda + other,
        }
    )
    st.dataframe(groups, width="stretch", hide_index=True, height=260)

    st.subheader("Data source & notes")
    # TODO: fill in source, collection period, cleaning steps, limitations.
    st.markdown(
        "- **Source:** _add dataset name and link_\n"
        "- **Population / time period:** _add_\n"
        "- **Cleaning steps:** _add_\n"
        "- **Limitations:** _add_"
    )
