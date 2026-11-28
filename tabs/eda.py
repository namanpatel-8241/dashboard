"""Tab 2: exploratory data analysis, computed live from the cohort (data/analytic_cohort.csv)."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import config
import features
from data_loader import pool_columns
from theme import empty_state, note

LOG_BY_DEFAULT = {"LBXHSCRP", "LBDHDD", "BMXBMI"}  # skew fixed by a log transform (decisions log)


def _log(s: pd.Series) -> pd.Series:
    return np.log(s) if (s > 0).all() else np.log1p(s)


# ---- cached computations -------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _feature_stats(df: pd.DataFrame, pool: tuple) -> pd.DataFrame:
    rows = []
    for f in pool:
        v = df[f"{f}_P1K"]
        rows.append({"feature": f, "group": features.feature_group(f), "share_zero": (v == 0).mean(),
                     "skew_raw": v.skew(), "skew_log1p": np.log1p(v).skew()})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def _corr_order(corr: pd.DataFrame) -> list:
    d = 1 - corr.abs().to_numpy()
    d = (d + d.T) / 2
    np.fill_diagonal(d, 0)
    order = leaves_list(linkage(squareform(d, checks=False), "average"))
    return [corr.columns[i] for i in order]


def _residualize(V: np.ndarray, age: np.ndarray, female: np.ndarray) -> np.ndarray:
    Z = np.column_stack([np.ones(len(age)), age, female])
    beta, *_ = np.linalg.lstsq(Z, V, rcond=None)
    return V - Z @ beta


@st.cache_data(show_spinner=False)
def _associations(df: pd.DataFrame, outcome: str, pool: tuple) -> pd.DataFrame:
    """Spearman correlation of each log1p density with the outcome, raw and adjusted for age and sex."""
    d = df[["RIDAGEYR", "RIAGENDR", outcome] + features.cols(pool)].dropna()
    X = np.log1p(d[features.cols(pool)].to_numpy())
    y = d[outcome].to_numpy()[:, None]
    female = (d["RIAGENDR"] == 2).to_numpy(float)
    age = d["RIDAGEYR"].to_numpy(float)

    def spearman(A, b):
        ra = pd.DataFrame(A).rank().to_numpy()
        rb = pd.DataFrame(b).rank().to_numpy()
        ra, rb = ra - ra.mean(0), rb - rb.mean(0)
        return (ra * rb).sum(0) / np.sqrt((ra ** 2).sum(0) * (rb ** 2).sum(0))

    return pd.DataFrame({
        "feature": list(pool),
        "rho_raw": spearman(X, y),
        "rho_adj": spearman(_residualize(X, age, female), _residualize(y, age, female)),
    })


@st.cache_data(show_spinner=False)
def _pca(df: pd.DataFrame, pool: tuple):
    X = np.log1p(df[features.cols(pool)].dropna())
    Z = StandardScaler().fit_transform(X)
    p = PCA(n_components=min(20, Z.shape[1])).fit(Z)
    return len(X), p.explained_variance_ratio_, pd.DataFrame(p.components_[:4].T, index=list(pool),
                                                              columns=["PC1", "PC2", "PC3", "PC4"])


# ---- sections --------------------------------------------------------------------------------------

def _outcomes(df: pd.DataFrame) -> None:
    st.subheader("Outcomes")
    avail = {c: l for c, l in config.OUTCOMES.items() if c in df.columns}
    left, right = st.columns([1, 3], gap="large")
    with left:
        outcome = st.selectbox("Outcome", list(avail), format_func=avail.get)
        log = st.checkbox("Log transform", value=outcome in LOG_BY_DEFAULT, key=f"log_{outcome}")
        s = df[outcome].dropna()
        st.metric("Observations", f"{len(s):,}")
        st.caption(f"{df[outcome].isna().sum()} missing. Skew: {s.skew():.2f} raw → {_log(s).skew():.2f} logged")
    with right:
        x = _log(s) if log else s
        fig = px.histogram(x=x, nbins=50, color_discrete_sequence=[config.COLOR_PRIMARY])
        fig.update_layout(height=330, xaxis_title=avail[outcome] + (" (log)" if log else ""),
                          yaxis_title="People", bargap=0.04)
        if outcome == "LBXGH" and not log:
            for v, lab in [(5.7, "Prediabetes range"), (6.5, "Diabetes range")]:
                fig.add_vline(x=v, line_dash="dash", line_color=config.COLOR_ACCENT,
                              annotation_text=lab, annotation_position="top")
        st.plotly_chart(fig, width="stretch", theme=None)
    if outcome == "LBXGH":
        hi = (s >= 6.5).sum()
        note(f"<b>{hi} people ({hi / len(s):.1%}) have HbA1c in the diabetes range (≥ 6.5) without a diagnosis.</b> "
             "They stay in the main analysis. The skew comes from a few extreme values, so the log transform doesn't help.")

    corr = df[list(avail)].corr(method="spearman")
    corr.index = corr.columns = [avail[c].split(" (")[0] for c in corr.columns]
    fig = px.imshow(corr.round(2), text_auto=".2f", color_continuous_scale=config.DIVERGING, zmin=-1, zmax=1,
                    aspect="auto", title="Spearman correlation between outcomes")
    fig.update_layout(height=470)
    st.plotly_chart(fig, width="stretch", theme=None)


def _controls(df: pd.DataFrame) -> None:
    st.subheader("Controls")
    rows = []
    for c in config.CONTROLS_NUM + config.CONTROLS_CAT:
        if c not in df.columns:
            continue
        s = df[c]
        if c in config.CONTROLS_NUM:
            q = s.quantile([0.25, 0.5, 0.75])
            summary = f"median {q[0.5]:,.1f} (IQR {q[0.25]:,.1f}–{q[0.75]:,.1f})"
        else:
            vc = s.value_counts(normalize=True)
            summary = f"most common: {vc.index[0]} ({vc.iloc[0]:.0%})"
        rows.append({"Control": c, "Type": "numeric" if c in config.CONTROLS_NUM else "categorical",
                     "% missing": round(100 * s.isna().mean(), 1), "Summary": summary})
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    with right:
        c = st.selectbox("Distribution", [r["Control"] for r in rows])
        if c in config.CONTROLS_NUM:
            fig = px.histogram(df, x=c, nbins=40, color_discrete_sequence=[config.COLOR_SECONDARY])
        else:
            vc = df[c].astype(str).value_counts().sort_index().reset_index()
            vc.columns = [c, "count"]
            fig = px.bar(vc, x=c, y="count", color_discrete_sequence=[config.COLOR_SECONDARY])
            fig.update_xaxes(type="category")
        fig.update_layout(height=260, yaxis_title="People")
        st.plotly_chart(fig, width="stretch", theme=None)


def _diet(df: pd.DataFrame, pool: list) -> None:
    st.subheader("Diet features")
    st.caption("Per-1,000-kcal densities for the 83-feature candidate pool. Zeros are common because "
               "a 24-hour recall misses foods eaten only now and then.")
    stats = _feature_stats(df, tuple(pool))
    left, right = st.columns(2, gap="large")
    with left:
        fig = px.strip(stats, x="group", y="share_zero", color="group", hover_name="feature",
                       color_discrete_sequence=config.COLOR_SEQUENCE)
        fig.update_layout(height=340, showlegend=False, xaxis_title="", yaxis_title="Share of people at zero",
                          yaxis_tickformat=".0%")
        st.plotly_chart(fig, width="stretch", theme=None)
    with right:
        fig = px.scatter(stats, x="skew_raw", y="skew_log1p", color="group", hover_name="feature",
                         color_discrete_sequence=config.COLOR_SEQUENCE)
        fig.update_layout(height=340, xaxis_title="Skew (raw)", yaxis_title="Skew after log1p")
        st.plotly_chart(fig, width="stretch", theme=None)

    default = pool.index("MOIS") if "MOIS" in pool else 0
    feat = st.selectbox("Feature distribution", pool, index=default,
                        format_func=lambda f: f"{f}  ·  {features.feature_group(f)}  ·  cost {features.COST.get(f, '?')}")
    v = df[f"{feat}_P1K"]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Raw density", "log1p"))
    fig.add_trace(go.Histogram(x=v, nbinsx=50, marker_color=config.COLOR_PRIMARY), row=1, col=1)
    fig.add_trace(go.Histogram(x=np.log1p(v), nbinsx=50, marker_color=config.COLOR_TEAL), row=1, col=2)
    fig.update_layout(height=300, showlegend=False, bargap=0.04)
    st.plotly_chart(fig, width="stretch", theme=None)


def _correlations(df: pd.DataFrame, pool: list) -> None:
    st.subheader("How correlated are the features?")
    sets = {
        "FDA label (13)": features.LABEL,
        "Expert heuristic (13)": features.HEURISTIC,
        "Candidate pool (83)": features.POOL,
    }
    choice = st.radio("Feature set", list(sets), horizontal=True)
    names = [n for n in sets[choice] if f"{n}_P1K" in df.columns]
    corr = df[features.cols(names)].corr(method="spearman")
    corr.columns = corr.index = names
    order = _corr_order(corr)
    corr = corr.loc[order, order]
    fig = px.imshow(corr.round(2), color_continuous_scale=config.DIVERGING, zmin=-1, zmax=1, aspect="auto")
    fig.update_layout(height=max(420, 17 * len(names) + 140))
    st.plotly_chart(fig, width="stretch", theme=None)
    st.caption("Spearman correlation, features ordered by hierarchical clustering so related features sit together.")


def _associations_section(df: pd.DataFrame, pool: list) -> None:
    st.subheader("Which features track an outcome?")
    avail = {c: l for c, l in config.OUTCOMES.items() if c in df.columns}
    c1, c2 = st.columns([2, 1])
    default = list(avail).index("WHTR") if "WHTR" in avail else 0
    outcome = c1.selectbox("Outcome ", list(avail), index=default, format_func=avail.get)
    top = c2.slider("Features shown", 10, 40, 20)
    a = _associations(df, outcome, tuple(pool))
    a["abs"] = a["rho_adj"].abs()
    a = a.sort_values("abs", ascending=False).head(top).sort_values("abs")

    def membership(f):
        return "FDA label" if f in features.LABEL else ("Expert heuristic" if f in features.HEURISTIC else "Other")

    a["set"] = a["feature"].map(membership)
    fig = px.bar(a, x="rho_adj", y="feature", color="set", orientation="h",
                 color_discrete_map={"FDA label": config.COLOR_LABEL, "Expert heuristic": config.COLOR_HEURISTIC,
                                     "Other": config.COLOR_OTHER})
    fig.add_trace(go.Scatter(x=a["rho_raw"], y=a["feature"], mode="markers", name="Unadjusted",
                             marker=dict(symbol="diamond", size=8, color="#0F172A")))
    fig.update_layout(height=max(380, 22 * top + 120), xaxis_title="Spearman ρ (bars: adjusted for age and sex)",
                      yaxis_title="")
    fig.update_yaxes(categoryorder="array", categoryarray=list(a["feature"]))
    st.plotly_chart(fig, width="stretch", theme=None)


def _pca_section(df: pd.DataFrame, pool: list) -> None:
    st.subheader("Principal components of the diet")
    n, var, loadings = _pca(df, tuple(pool))
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Variance explained", "Cumulative"))
    k = np.arange(1, len(var) + 1)
    fig.add_trace(go.Bar(x=k, y=var * 100, marker_color=config.COLOR_PRIMARY), row=1, col=1)
    fig.add_trace(go.Scatter(x=k, y=np.cumsum(var) * 100, mode="lines+markers",
                             line=dict(color=config.COLOR_PRIMARY)), row=1, col=2)
    fig.update_xaxes(title_text="Component")
    fig.update_yaxes(title_text="% of variance", row=1, col=1)
    fig.update_layout(height=300, showlegend=False)
    st.plotly_chart(fig, width="stretch", theme=None)
    st.caption(f"{n:,} people, {len(pool)} features (log1p, standardized, outcome-free).")

    pc = st.radio("Component", list(loadings.columns), horizontal=True)
    s = loadings[pc].sort_values()
    show = pd.concat([s.head(8), s.tail(8)])
    fig = px.bar(x=show.values, y=show.index, orientation="h", color=(show.values > 0).astype(str),
                 color_discrete_map={"True": config.COLOR_PRIMARY, "False": config.COLOR_ACCENT})
    fig.update_layout(height=420, showlegend=False, xaxis_title=f"{pc} loading ({var[int(pc[2:]) - 1]:.1%} of variance)",
                      yaxis_title="")
    st.plotly_chart(fig, width="stretch", theme=None)


def render(df) -> None:
    st.header("Exploratory data analysis")
    if df is None:
        empty_state(
            "Add the cohort file to see this tab.",
            f"Save the cohort from <code>combining.ipynb</code> as <code>{config.COHORT_PATH}</code>. "
            "This tab is computed live from it.",
        )
        return
    pool = pool_columns(df)
    _outcomes(df)
    _controls(df)
    if pool:
        _diet(df, pool)
        _correlations(df, pool)
        if "RIDAGEYR" in df.columns and "RIAGENDR" in df.columns:
            _associations_section(df, pool)
        _pca_section(df, pool)
