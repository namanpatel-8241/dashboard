"""Tab 4: clustering model."""
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import config
from data_loader import available_features
from theme import note


@st.cache_data(show_spinner="Clustering...")
def run_kmeans(df: pd.DataFrame, features: tuple, k: int):
    X = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(df[list(features)]))
    km = KMeans(n_clusters=k, n_init=10, random_state=config.RANDOM_STATE).fit(X)
    coords = PCA(n_components=2, random_state=config.RANDOM_STATE).fit(X)
    return X, km.labels_, coords.transform(X), coords.explained_variance_ratio_, silhouette_score(X, km.labels_)


@st.cache_data(show_spinner="Scanning k...")
def k_scan(df: pd.DataFrame, features: tuple, k_max: int) -> pd.DataFrame:
    X = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(df[list(features)]))
    rows = []
    for k in range(2, k_max + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=config.RANDOM_STATE).fit(X)
        rows.append({"k": k, "Silhouette": silhouette_score(X, km.labels_), "Inertia": km.inertia_})
    return pd.DataFrame(rows)


def render(df: pd.DataFrame) -> None:
    st.header("Clustering")
    st.write("Do observations group into distinct nutrient profiles, and do those groups differ in outcome?")

    all_feats = available_features(df, config.ALL_FEATURES)
    c1, c2 = st.columns([2, 1])
    scope = c1.radio("Cluster on", ["All nutrients", "FDA label only"], horizontal=True)
    k = c2.slider("Number of clusters (k)", 2, 10, 4)
    feats = tuple(all_feats if scope == "All nutrients" else available_features(df, config.FDA_LABEL_FEATURES))

    X, labels, pcs, var, sil = run_kmeans(df, feats, k)
    plot_df = df.copy()
    plot_df["cluster"] = pd.Series(labels, index=df.index).astype(str)
    plot_df["PC1"], plot_df["PC2"] = pcs[:, 0], pcs[:, 1]

    m1, m2, m3 = st.columns(3)
    m1.metric("Silhouette score", f"{sil:.3f}")
    m2.metric("Variance in PC1+PC2", f"{var.sum():.1%}")
    m3.metric("Features used", len(feats))

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Clusters in PCA space")
        fig = px.scatter(plot_df, x="PC1", y="PC2", color="cluster", opacity=0.7,
                         category_orders={"cluster": sorted(plot_df["cluster"].unique())})
        fig.update_traces(marker=dict(size=6))
        fig.update_layout(height=400, xaxis_title=f"PC1 ({var[0]:.0%})", yaxis_title=f"PC2 ({var[1]:.0%})")
        st.plotly_chart(fig, width="stretch")

    with right:
        st.subheader("Choosing k")
        scan = k_scan(df, feats, 10)
        fig = px.line(scan, x="k", y="Silhouette", markers=True, color_discrete_sequence=[config.COLOR_PRIMARY])
        fig.update_layout(height=400)
        st.plotly_chart(fig, width="stretch")

    st.subheader("Cluster profiles")
    sizes = plot_df["cluster"].value_counts().sort_index().rename("n")
    profile = plot_df.groupby("cluster")[list(feats)].mean()
    if config.TARGET in df.columns:
        rate = plot_df.groupby("cluster")[config.TARGET].mean().rename("outcome rate")
        fig = px.bar(rate.reset_index(), x="cluster", y="outcome rate", text=rate.round(3).values,
                     color_discrete_sequence=[config.COLOR_ACCENT])
        fig.update_traces(textposition="outside")
        fig.update_layout(height=300, yaxis_tickformat=".0%", yaxis_title="Outcome rate")
        st.plotly_chart(fig, width="stretch")

    z = (profile - profile.mean()) / profile.std()
    fig = px.imshow(z.T, color_continuous_scale="RdBu_r", zmin=-2, zmax=2, aspect="auto",
                    labels=dict(color="z-score"))
    fig.update_layout(height=max(380, 22 * len(feats)))
    st.plotly_chart(fig, width="stretch")

    with st.expander("Raw cluster means"):
        st.dataframe(pd.concat([sizes, profile.round(2)], axis=1), width="stretch")

    # TODO: replace with your interpretation of the clusters.
    note("<b>Takeaway:</b> _describe what each cluster represents once real data is loaded._")
