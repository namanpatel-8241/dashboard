"""Tab 3: predictive model results."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
from data_loader import available_features
from theme import note

MODEL_NAMES = ["Logistic Regression", "Random Forest", "Gradient Boosting"]


def build_pipeline(model_name: str, k: int | None = None) -> Pipeline:
    if model_name == "Logistic Regression":
        clf = LogisticRegression(max_iter=1000)
    elif model_name == "Random Forest":
        clf = RandomForestClassifier(n_estimators=100, random_state=config.RANDOM_STATE)
    else:
        clf = GradientBoostingClassifier(random_state=config.RANDOM_STATE)
    steps = [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    if k:
        # Feature selection happens inside CV so there is no leakage.
        steps.append(("select", SelectKBest(f_classif, k=k)))
    steps.append(("clf", clf))
    return Pipeline(steps)


@st.cache_data(show_spinner="Cross-validating...")
def cv_scores(df: pd.DataFrame, features: tuple, model_name: str, k: int | None, folds: int) -> dict:
    cv = StratifiedKFold(folds, shuffle=True, random_state=config.RANDOM_STATE)
    res = cross_validate(
        build_pipeline(model_name, k), df[list(features)], df[config.TARGET],
        cv=cv, scoring=["roc_auc", "accuracy", "f1"],
    )
    return {
        "ROC AUC": res["test_roc_auc"].mean(),
        "ROC AUC std": res["test_roc_auc"].std(),
        "Accuracy": res["test_accuracy"].mean(),
        "F1": res["test_f1"].mean(),
    }


@st.cache_data(show_spinner="Fitting model...")
def holdout_roc(df: pd.DataFrame, features: tuple, model_name: str, k: int | None):
    X_tr, X_te, y_tr, y_te = train_test_split(
        df[list(features)], df[config.TARGET], test_size=0.25,
        stratify=df[config.TARGET], random_state=config.RANDOM_STATE,
    )
    pipe = build_pipeline(model_name, k).fit(X_tr, y_tr)
    fpr, tpr, _ = roc_curve(y_te, pipe.predict_proba(X_te)[:, 1])
    return fpr, tpr


@st.cache_data(show_spinner="Computing importances...")
def rf_importances(df: pd.DataFrame, features: tuple) -> pd.Series:
    X = SimpleImputer(strategy="median").fit_transform(df[list(features)])
    rf = RandomForestClassifier(n_estimators=150, random_state=config.RANDOM_STATE)
    rf.fit(X, df[config.TARGET])
    return pd.Series(rf.feature_importances_, index=list(features)).sort_values(ascending=False)


def render(df: pd.DataFrame) -> None:
    st.header("Predictive model results")

    if config.TARGET not in df.columns:
        st.warning(f"Target column '{config.TARGET}' not found.")
        return

    fda = tuple(available_features(df, config.FDA_LABEL_FEATURES))
    everything = tuple(available_features(df, config.ALL_FEATURES))

    # --- Controls -------------------------------------------------------------
    c1, c2, c3 = st.columns(3)
    model_name = c1.selectbox("Model", MODEL_NAMES)
    folds = c2.slider("CV folds", 3, 10, 5)
    k = c3.slider("Best-subset size (top-k features)", 3, len(everything), min(10, len(everything)))

    # --- Core question: compare feature sets ---------------------------------
    st.subheader("FDA label nutrients vs. alternatives")
    sets = {
        "FDA label nutrients": (fda, None),
        "All nutrients": (everything, None),
        f"Best {k} (data-driven)": (everything, k),
    }
    rows = []
    for name, (feats, kk) in sets.items():
        s = cv_scores(df, feats, model_name, kk, folds)
        rows.append({"Feature set": name, "# features": kk or len(feats), **s})
    results = pd.DataFrame(rows)

    cols = st.columns(len(results))
    for col, (_, r) in zip(cols, results.iterrows()):
        col.metric(r["Feature set"], f"AUC {r['ROC AUC']:.3f}", f"± {r['ROC AUC std']:.3f}", delta_color="off")

    fig = px.bar(results, x="Feature set", y="ROC AUC", error_y="ROC AUC std", text=results["ROC AUC"].round(3),
                 color="Feature set", color_discrete_sequence=[config.COLOR_PRIMARY, config.COLOR_SECONDARY, config.COLOR_ACCENT])
    fig.update_traces(textposition="outside")
    fig.update_layout(height=340, showlegend=False, yaxis_range=[0.4, 1.0], xaxis_title="")
    st.plotly_chart(fig, width="stretch")

    st.dataframe(results.drop(columns="ROC AUC std").round(3), width="stretch", hide_index=True)
    # TODO: replace with your written conclusion once real results are in.
    note("<b>Takeaway:</b> _write your interpretation here once real data is loaded._")

    # --- ROC and importances --------------------------------------------------
    left, right = st.columns(2, gap="large")

    with left:
        st.subheader("ROC curves (25% holdout)")
        fig = go.Figure()
        colors = [config.COLOR_PRIMARY, config.COLOR_SECONDARY, config.COLOR_ACCENT]
        for color, (name, (feats, kk)) in zip(colors, sets.items()):
            fpr, tpr = holdout_roc(df, feats, model_name, kk)
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=name, line=dict(color=color, width=2)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance",
                                 line=dict(color=config.COLOR_NEUTRAL, dash="dash")))
        fig.update_layout(height=380, xaxis_title="False positive rate", yaxis_title="True positive rate",
                          legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fig, width="stretch")

    with right:
        st.subheader("Feature importance (random forest)")
        imp = rf_importances(df, everything).head(15)[::-1].reset_index()
        imp.columns = ["feature", "importance"]
        imp["group"] = imp["feature"].map(lambda f: "FDA label" if f in config.FDA_LABEL_FEATURES else "Other")
        fig = px.bar(imp, x="importance", y="feature", color="group", orientation="h",
                     color_discrete_map={"FDA label": config.COLOR_PRIMARY, "Other": config.COLOR_ACCENT})
        fig.update_layout(height=380, yaxis_title="", legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fig, width="stretch")

    # --- Which features does top-k pick? -------------------------------------
    with st.expander(f"Which {k} features were selected? (fit on full data, for illustration)"):
        X = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(df[list(everything)]))
        sel = SelectKBest(f_classif, k=k).fit(X, df[config.TARGET])
        picked = [f for f, m in zip(everything, sel.get_support()) if m]
        st.write(", ".join(f"`{f}`" for f in picked))
        n_fda = sum(f in config.FDA_LABEL_FEATURES for f in picked)
        st.caption(f"{n_fda} from the FDA label, {len(picked) - n_fda} from outside it.")
