"""Tab 4: clustering of diets (k-means on per-1,000-kcal densities), computed live from the cohort.

Exploratory. The notebooks plan a "healthy-cluster" test (is a cluster's adjusted outcome below average
on held-out data?) but the exact rule is still an open question, so this tab uses the whole cohort and
reports adjusted differences with 95% intervals.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import config
import features
from theme import empty_state, note

FEATURE_SETS = {"Candidate pool (83 features)": features.POOL, "FDA label nutrients (13)": features.LABEL}


@st.cache_data(show_spinner="Clustering...")
def _fit(df: pd.DataFrame, names: tuple, k: int):
    X = np.log1p(df[features.cols(names)]).dropna()
    Z = pd.DataFrame(StandardScaler().fit_transform(X), index=X.index, columns=list(names))
    km = KMeans(n_clusters=k, n_init=10, random_state=config.SEED).fit(Z)
    # Number clusters 1..k from largest to smallest so labels are stable and readable
    order = pd.Series(km.labels_).value_counts().index.tolist()
    remap = {old: new + 1 for new, old in enumerate(order)}
    labels = pd.Series(km.labels_, index=X.index).map(remap)
    pca = PCA(n_components=2, random_state=config.SEED).fit(Z)
    pcs = pd.DataFrame(pca.transform(Z), index=X.index, columns=["PC1", "PC2"])
    return Z, labels, pcs, pca.explained_variance_ratio_, silhouette_score(Z, labels)


@st.cache_data(show_spinner="Comparing different k...")
def _scan(df: pd.DataFrame, names: tuple) -> pd.DataFrame:
    X = np.log1p(df[features.cols(names)]).dropna()
    Z = StandardScaler().fit_transform(X)
    rows = []
    for k in range(2, 9):
        lab = KMeans(n_clusters=k, n_init=10, random_state=config.SEED).fit_predict(Z)
        rows.append({"k": k, "Silhouette": silhouette_score(Z, lab)})
    return pd.DataFrame(rows)


def _residualize(y: np.ndarray, age: np.ndarray, female: np.ndarray) -> np.ndarray:
    Z = np.column_stack([np.ones(len(y)), age, female])
    beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
    return y - Z @ beta


def _outcome_by_cluster(df: pd.DataFrame, labels: pd.Series, outcome: str, adjust: bool) -> pd.DataFrame:
    d = df.loc[labels.index, [outcome, "RIDAGEYR", "RIAGENDR"]].assign(cluster=labels).dropna()
    y = d[outcome].to_numpy(float)
    if adjust:
        v = _residualize(y, d["RIDAGEYR"].to_numpy(float), (d["RIAGENDR"] == 2).to_numpy(float))
    else:
        v = y - y.mean()
    d = d.assign(v=v)
    g = d.groupby("cluster")["v"].agg(["mean", "std", "count"])
    g["diff"] = g["mean"]
    g["half"] = 1.96 * g["std"] / np.sqrt(g["count"])
    g["lo"], g["hi"] = g["diff"] - g["half"], g["diff"] + g["half"]
    g["verdict"] = np.where(g["lo"] > 0, "Higher than average", np.where(g["hi"] < 0, "Lower than average", "Not clearly different"))
    return g


def render(df) -> None:
    st.header("Clustering")
    if df is None:
        empty_state(
            "Add the cohort file to see this tab.",
            f"Save the cohort from <code>combining.ipynb</code> as <code>{config.COHORT_PATH}</code>. "
            "Clusters are computed live from it.",
        )
        return

    note("<b>Exploratory.</b> The notebooks don't contain a clustering model yet. This tab clusters people by what "
         "they eat (log1p, standardized, per 1,000 kcal) and asks whether clusters differ in outcome, following the "
         "planned “healthy-cluster” idea. The final rule (for example, testing on held-out folds) is still open.")
    st.write("")

    c1, c2 = st.columns([3, 2], gap="large")
    fs = c1.radio("Cluster on", list(FEATURE_SETS), horizontal=True)
    k = c2.slider("Number of clusters (k)", 2, 8, 4)
    names = tuple(n for n in FEATURE_SETS[fs] if f"{n}_P1K" in df.columns)
    if len(names) < 2:
        st.warning("The cohort file is missing the density columns needed for this feature set.")
        return

    Z, labels, pcs, var, sil = _fit(df, names, k)

    m1, m2, m3 = st.columns(3)
    m1.metric("People clustered", f"{len(labels):,}")
    m2.metric("Silhouette score", f"{sil:.3f}")
    m3.metric("Variance in PC1 + PC2", f"{var.sum():.1%}")
    if sil < 0.15:
        st.caption("A silhouette this low means the clusters overlap heavily: diets vary along a spectrum more than "
                   "in separate groups. Treat the clusters as a way to slice the spectrum.")

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Clusters in PCA space")
        plot = pcs.assign(cluster="C" + labels.astype(str))
        fig = px.scatter(plot, x="PC1", y="PC2", color="cluster", opacity=0.65,
                         category_orders={"cluster": [f"C{i}" for i in range(1, k + 1)]},
                         color_discrete_sequence=config.COLOR_SEQUENCE)
        fig.update_traces(marker=dict(size=5))
        fig.update_layout(height=400, xaxis_title=f"PC1 ({var[0]:.0%})", yaxis_title=f"PC2 ({var[1]:.0%})")
        st.plotly_chart(fig, width="stretch", theme=None)
    with right:
        st.subheader("Choosing k")
        scan = _scan(df, names)
        fig = px.line(scan, x="k", y="Silhouette", markers=True, color_discrete_sequence=[config.COLOR_PRIMARY])
        fig.add_vline(x=k, line_dash="dot", line_color=config.COLOR_ACCENT)
        fig.update_layout(height=400, xaxis_title="Number of clusters (k)")
        st.plotly_chart(fig, width="stretch", theme=None)

    # --- What do the clusters eat? ----------------------------------------------------------------
    st.subheader("What each cluster eats")
    prof = Z.groupby(labels).mean()
    prof.index = [f"C{i}" for i in prof.index]
    top_n = min(25, prof.shape[1])
    top = prof.var(axis=0).sort_values(ascending=False).head(top_n).index
    fig = px.imshow(prof[top].T, color_continuous_scale=config.DIVERGING, zmin=-1.5, zmax=1.5, aspect="auto",
                    labels=dict(color="z"))
    fig.update_xaxes(type="category")
    fig.update_layout(height=max(380, 22 * top_n + 100))
    st.plotly_chart(fig, width="stretch", theme=None)
    st.caption(f"Mean standardized intake per cluster for the {top_n} features that differ most between clusters. "
               "Warm = eats more than average; cool = less.")

    # --- Outcome by cluster ------------------------------------------------------------------------
    st.subheader("Do clusters differ in outcome?")
    avail = {c: l for c, l in config.OUTCOMES.items() if c in df.columns}
    o1, o2 = st.columns([2, 1])
    default = list(avail).index("WHTR") if "WHTR" in avail else 0
    outcome = o1.selectbox("Outcome", list(avail), index=default, format_func=avail.get)
    adjust = o2.checkbox("Adjust for age and sex", value=True)
    g = _outcome_by_cluster(df, labels, outcome, adjust)

    colors = {"Higher than average": config.COLOR_ACCENT, "Lower than average": config.COLOR_TEAL,
              "Not clearly different": config.COLOR_NEUTRAL}
    fig = go.Figure()
    for verdict, color in colors.items():
        s = g[g["verdict"] == verdict]
        if s.empty:
            continue
        fig.add_trace(go.Scatter(
            x=s["diff"], y=[f"C{i}" for i in s.index], mode="markers", name=verdict, marker=dict(color=color, size=12),
            error_x=dict(type="data", symmetric=False, array=s["hi"] - s["diff"], arrayminus=s["diff"] - s["lo"],
                         color=color, thickness=2.5, width=0),
            hovertemplate="%{y}<br>difference %{x:.4f}<extra></extra>"))
    fig.add_vline(x=0, line_color="#0F172A", line_width=1)
    fig.update_layout(height=60 * k + 120, yaxis_autorange="reversed", yaxis_title="",
                      xaxis_title=f"Difference from the overall mean, {avail[outcome]}"
                                  + (" (adjusted for age and sex)" if adjust else ""))
    st.plotly_chart(fig, width="stretch", theme=None)

    # --- Summary table -----------------------------------------------------------------------------
    st.subheader("Cluster summary")
    base = df.loc[labels.index].assign(cluster=labels)
    summary = base.groupby("cluster").agg(
        People=("cluster", "size"),
        **({"Mean calories": ("KCAL", "mean")} if "KCAL" in base else {}),
        **({"Mean age": ("RIDAGEYR", "mean")} if "RIDAGEYR" in base else {}),
    )
    if "RIAGENDR" in base:
        summary["% female"] = 100 * base.groupby("cluster")["RIAGENDR"].apply(lambda s: (s == 2).mean())
    summary["Share of cohort"] = 100 * summary["People"] / summary["People"].sum()
    summary[f"Mean {avail[outcome].split(' (')[0]}"] = base.groupby("cluster")[outcome].mean()
    summary["Verdict"] = g["verdict"]
    summary.index = [f"C{i}" for i in summary.index]
    st.dataframe(summary.round(2), width="stretch")
