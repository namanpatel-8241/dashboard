"""Tab 2: exploratory data analysis."""
import pandas as pd
import plotly.express as px
import streamlit as st

import config
from data_loader import available_features


def render(df: pd.DataFrame) -> None:
    st.header("Exploratory data analysis")

    features = available_features(df, config.ALL_FEATURES)
    has_target = config.TARGET in df.columns

    # --- Dataset preview ------------------------------------------------------
    with st.expander("Dataset preview and summary statistics", expanded=False):
        st.dataframe(df.head(50), width="stretch", height=240)
        st.dataframe(df[features].describe().T.round(2), width="stretch")

    col1, col2 = st.columns(2, gap="large")

    # --- Target distribution --------------------------------------------------
    with col1:
        st.subheader("Outcome distribution")
        if has_target:
            counts = df[config.TARGET].value_counts().sort_index().reset_index()
            counts.columns = [config.TARGET, "count"]
            counts[config.TARGET] = counts[config.TARGET].astype(str)
            fig = px.bar(counts, x=config.TARGET, y="count", text="count",
                         color_discrete_sequence=[config.COLOR_PRIMARY])
            fig.update_traces(textposition="outside")
            fig.update_layout(height=320, xaxis_title=config.TARGET_LABEL, yaxis_title="Count")
            st.plotly_chart(fig, width="stretch")
        else:
            st.warning(f"Target column '{config.TARGET}' not found.")

    # --- Missing values -------------------------------------------------------
    with col2:
        st.subheader("Missing values")
        missing = df[features].isna().mean().mul(100).sort_values(ascending=False).head(15)
        if missing.sum() == 0:
            st.info("No missing values in the nutrient columns.")
        else:
            fig = px.bar(missing[::-1], orientation="h", color_discrete_sequence=[config.COLOR_ACCENT])
            fig.update_layout(height=320, xaxis_title="% missing", yaxis_title="", showlegend=False)
            st.plotly_chart(fig, width="stretch")

    # --- Single-feature distribution -----------------------------------------
    st.subheader("Feature distributions")
    c1, c2 = st.columns([1, 3], gap="large")
    with c1:
        feat = st.selectbox("Nutrient", features, index=features.index("sodium_mg") if "sodium_mg" in features else 0)
        kind = st.radio("Plot type", ["Histogram", "Box"], horizontal=True)
    with c2:
        color = df[config.TARGET].astype(str) if has_target else None
        if kind == "Histogram":
            fig = px.histogram(df, x=feat, color=color, nbins=40, barmode="overlay", opacity=0.65,
                               labels={"color": config.TARGET})
        else:
            fig = px.box(df, x=color, y=feat, color=color, labels={"x": config.TARGET, "color": config.TARGET})
        fig.update_layout(height=360)
        st.plotly_chart(fig, width="stretch")

    # --- Correlations ---------------------------------------------------------
    st.subheader("Correlations")
    scope = st.radio("Features", ["All", "FDA label only"], horizontal=True)
    corr_feats = features if scope == "All" else available_features(df, config.FDA_LABEL_FEATURES)
    corr = df[corr_feats + ([config.TARGET] if has_target else [])].corr().round(2)
    fig = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
    fig.update_layout(height=620)
    st.plotly_chart(fig, width="stretch")

    if has_target:
        st.subheader("Correlation with outcome")
        tgt = df[features].corrwith(df[config.TARGET]).sort_values()
        plot_df = tgt.reset_index()
        plot_df.columns = ["feature", "correlation"]
        plot_df["group"] = plot_df["feature"].map(
            lambda f: "FDA label" if f in config.FDA_LABEL_FEATURES else "Other"
        )
        fig = px.bar(plot_df, x="correlation", y="feature", color="group", orientation="h",
                     color_discrete_map={"FDA label": config.COLOR_PRIMARY, "Other": config.COLOR_ACCENT})
        fig.update_layout(height=600, yaxis_title="")
        st.plotly_chart(fig, width="stretch")
