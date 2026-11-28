"""Tab 3: predictive model results, read from data/results/*.csv (exported from modeling.ipynb).

R-squared is out-of-fold (5-fold CV). "dR2" is the change in out-of-fold R-squared between two models
on the same people, with a paired-bootstrap 95% interval.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
import features
from data_loader import load_dictionary, load_result
from theme import empty_state, note

MODEL_COLORS = {
    "B0": "#94A3B8", "Label": config.COLOR_LABEL, "Heuristic": config.COLOR_HEURISTIC,
    "Selected": config.COLOR_SELECTED, "Knee": "#A78BFA", "B1": "#F2C14E",
}
VERDICT = {"better": ("Better", config.COLOR_PRIMARY), "worse": ("Worse", config.COLOR_ACCENT),
           "no clear difference": ("No clear difference", config.COLOR_NEUTRAL)}
SET_NAMES = {"pure_prediction": "Data-selected (pure prediction)", "knee": "Cost-aware knee"}


# ---- criteria ------------------------------------------------------------------------------------------

def _criteria(outcome: str) -> None:
    crit = load_result("outcome_criteria")
    if crit is None or outcome not in set(crit["outcome"]):
        return
    r = crit[crit["outcome"] == outcome].iloc[0]
    st.subheader("Is there diet signal to find?")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Meets criteria", "Yes" if r.meets_criteria else "No")
    c2.metric("Lasso ΔR² vs baseline", f"{r.lasso_dR2:.3f}")
    c2.caption(f"95% CI {r.lasso_lo:.3f} to {r.lasso_hi:.3f}")
    c3.metric("Features kept per fold", str(r.lasso_features_per_fold).replace(",", ", "))
    c3.caption("Lasso with cross-validated strength")
    c4.metric("Best size (k)", f"{int(r.best_k)}")
    c4.caption(f"ΔR² {r.best_dR2:.3f}; within 0.01 of best from k = {int(r.saturation_k)}")
    if not r.meets_criteria:
        note("<b>Not enough signal.</b> The interval for the lasso model includes zero, so diet features add "
             "nothing reliable beyond the controls. The comparisons below are shown for completeness.")


# ---- model comparison ----------------------------------------------------------------------------------

def _r2_chart(models: pd.DataFrame) -> None:
    base = float(models.loc[models["key"] == "B0", "R2"].iloc[0])
    m = models.iloc[::-1]
    fig = go.Figure()
    fig.add_bar(y=m["model"], x=[base] * len(m), orientation="h", name="Explained by controls",
                marker_color="#E2E8F0", hoverinfo="skip")
    fig.add_bar(y=m["model"], x=(m["R2"] - base).clip(lower=0), orientation="h", name="Added by diet",
                marker_color=[MODEL_COLORS.get(k, config.COLOR_PRIMARY) for k in m["key"]],
                customdata=m["R2"], hovertemplate="%{y}<br>R² %{customdata:.4f}<extra></extra>")
    for _, r in m.iterrows():
        fig.add_annotation(x=max(r["R2"], base), y=r["model"], text=f"  {r['R2']:.3f}", showarrow=False,
                           xanchor="left", font=dict(size=12, color="#334155"))
    fig.update_layout(barmode="stack", height=60 * len(m) + 110, xaxis_title="Out-of-fold R²",
                      xaxis_range=[0, models["R2"].max() * 1.15], yaxis_title="")
    st.plotly_chart(fig, width="stretch", theme=None)


def _forest(models: pd.DataFrame, outcome: str) -> None:
    refs = {"Baseline (controls only)": "B0", "FDA label": "label"}
    choice = st.radio("Compare against", list(refs), horizontal=True, key=f"ref_{outcome}")
    s = refs[choice]
    cols = {"d": f"dR2_vs_{s}", "lo": f"lo_vs_{s}", "hi": f"hi_vs_{s}", "res": f"result_vs_{s}"}
    d = models.dropna(subset=[cols["d"]])
    if d.empty:
        st.info("No paired comparisons are available against this reference.")
        return
    fig = go.Figure()
    for res, (label, color) in VERDICT.items():
        r = d[d[cols["res"]] == res]
        if r.empty:
            continue
        fig.add_trace(go.Scatter(
            x=r[cols["d"]], y=r["model"], mode="markers", name=label,
            marker=dict(color=color, size=11),
            error_x=dict(type="data", symmetric=False, array=r[cols["hi"]] - r[cols["d"]],
                         arrayminus=r[cols["d"]] - r[cols["lo"]], color=color, thickness=2.5, width=0),
            hovertemplate="%{y}<br>ΔR² %{x:.4f}<extra></extra>",
        ))
    fig.add_vline(x=0, line_color="#0F172A", line_width=1)
    fig.update_layout(height=60 * len(d) + 130, xaxis_title=f"Out-of-fold ΔR² vs {choice.lower()} (95% paired interval)",
                      yaxis_title="", yaxis_autorange="reversed")
    st.plotly_chart(fig, width="stretch", theme=None)
    if s == "B0":
        st.caption("Intervals are valid for comparing each model with zero. Compare models with each other using "
                   "the “FDA label” view, because every model is evaluated on the same people.")


# ---- size curve and frontier ------------------------------------------------------------------------------

def _size_curve(prefix: str, outcome: str) -> None:
    st.subheader("How many features are enough?")
    curve = load_result(f"{prefix}_size_curve")
    if curve is None:
        note(f"Run the export cell in <code>export_results_cell.py</code> to add <code>{prefix}_size_curve.csv</code> "
             "and see the full curve of predictive gain against the number of selected features.")
        return
    refs = {"Baseline (controls only)": "B0", "FDA label": "label"}
    choice = st.radio("Reference", list(refs), horizontal=True, key=f"curve_ref_{outcome}")
    s = refs[choice]
    d, lo, hi = curve[f"dR2_vs_{s}"], curve[f"lo_vs_{s}"], curve[f"hi_vs_{s}"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=pd.concat([curve["k"], curve["k"][::-1]]), y=pd.concat([hi, lo[::-1]]),
                             fill="toself", fillcolor="rgba(79,91,213,.14)", line=dict(width=0),
                             hoverinfo="skip", name="95% interval"))
    fig.add_trace(go.Scatter(x=curve["k"], y=d, mode="lines", line=dict(color=config.COLOR_PRIMARY, width=3),
                             name="Data-selected set of size k"))
    fig.add_hline(y=0, line_dash="dash", line_color="#0F172A")
    fig.add_vline(x=13, line_dash="dot", line_color=config.COLOR_LABEL,
                  annotation_text="13 = FDA label size", annotation_position="top")
    fig.update_layout(height=380, xaxis_title="Number of selected diet features (k)",
                      yaxis_title=f"Out-of-fold ΔR² vs {choice.lower()}")
    st.plotly_chart(fig, width="stretch", theme=None)


def _frontier(models: pd.DataFrame) -> None:
    fr = load_result("whtr_frontier")
    if fr is None:
        return
    st.subheader("Accuracy versus how easy it is to talk about")
    st.caption("Each point is a different penalty on hard-to-explain features (γ). Higher is more predictive, "
               "further left is simpler to communicate. All values are relative to the FDA label.")
    by_key = models.set_index("key")
    front = fr[fr["on_front"]].sort_values("cost")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fr["cost"], y=fr["dR2"], mode="markers", name="All penalties",
                             marker=dict(color=config.COLOR_SECONDARY, size=7, opacity=0.6),
                             customdata=fr["gamma"], hovertemplate="γ %{customdata:.3f}<br>cost %{x:.1f}"
                             "<br>ΔR² %{y:.4f}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=front["cost"], y=front["dR2"], mode="lines+markers", name="Frontier",
        line=dict(color=config.COLOR_PRIMARY, width=2.5), marker=dict(size=8),
        error_y=dict(type="data", symmetric=False, array=front["hi"] - front["dR2"],
                     arrayminus=front["dR2"] - front["lo"], color="rgba(79,91,213,.45)", thickness=1.2, width=3)))
    knee = fr[fr["is_knee"]]
    if len(knee):
        fig.add_trace(go.Scatter(x=knee["cost"], y=knee["dR2"], mode="markers", name="Knee",
                                 marker=dict(size=20, color="rgba(0,0,0,0)", line=dict(color="#0F172A", width=2))))
    label_cost = sum(features.COST[f] for f in features.LABEL)
    heur_cost = sum(features.COST[f] for f in features.HEURISTIC)
    fig.add_trace(go.Scatter(x=[label_cost], y=[0], mode="markers", name="FDA label (reference)",
                             marker=dict(symbol="square", size=13, color=config.COLOR_LABEL)))
    if "Heuristic" in by_key.index:
        h = by_key.loc["Heuristic"]
        fig.add_trace(go.Scatter(
            x=[heur_cost], y=[h["dR2_vs_label"]], mode="markers", name="Expert heuristic",
            marker=dict(symbol="diamond", size=13, color=config.COLOR_HEURISTIC),
            error_y=dict(type="data", symmetric=False, array=[h["hi_vs_label"] - h["dR2_vs_label"]],
                         arrayminus=[h["dR2_vs_label"] - h["lo_vs_label"]], color=config.COLOR_HEURISTIC, width=3)))
    fig.add_hline(y=0, line_dash="dash", line_color="#0F172A")
    fig.update_layout(height=440, xaxis_title="Total discursive cost of the 13 features (average across folds)",
                      yaxis_title="Out-of-fold ΔR² vs FDA label")
    st.plotly_chart(fig, width="stretch", theme=None)
    if len(knee):
        k = knee.iloc[0]
        note(f"<b>The knee:</b> γ = {k['gamma']:.2f} gives a set with cost {k['cost']:.1f} "
             f"(the label costs {label_cost}) that is still {k['dR2']:.3f} ΔR² better than the label.")


# ---- selected features -------------------------------------------------------------------------------------

def _selected(prefix: str, outcome: str, desc: dict) -> None:
    sel = load_result(f"{prefix}_selected")
    if sel is None:
        return
    st.subheader("Which features were chosen?")
    sets = [s for s in SET_NAMES if s in set(sel["set"])]
    choice = sets[0]
    if len(sets) > 1:
        choice = st.radio("Feature set", sets, horizontal=True, format_func=SET_NAMES.get, key=f"set_{outcome}")
    d = sel[sel["set"] == choice].copy()
    d["what"] = d["feature"].map(lambda f: desc.get(f, f))
    d["cost"] = d.apply(lambda r: features.COST.get(r["feature"], r["cost"]), axis=1)

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Folds in which each feature was selected**")
        st.caption("Out of 5 cross-validation folds. Dark bars are in the final 13.")
        s = d[d["feature"] != "KCAL"].sort_values(["folds", "feature"], ascending=[True, False])
        fig = px.bar(s, x="folds", y="feature", orientation="h", color="in_full", hover_data=["what", "cost"],
                     color_discrete_map={True: config.COLOR_PRIMARY, False: config.COLOR_OTHER})
        fig.update_layout(height=max(320, 22 * len(s) + 100), showlegend=False, xaxis_title="Folds selected (of 5)",
                          yaxis_title="", xaxis_range=[0, 5])
        fig.update_yaxes(categoryorder="array", categoryarray=list(s["feature"]))
        st.plotly_chart(fig, width="stretch", theme=None)
    with right:
        c = d[d["coef"].notna()].sort_values("coef")
        if c.empty:
            st.markdown("**Final 13 features**")
            st.dataframe(d[d["in_full"] == True][["feature", "what", "cost"]].rename(
                columns={"feature": "Feature", "what": "What it is", "cost": "Cost"}),
                width="stretch", hide_index=True, height=420)
        else:
            st.markdown("**Ridge coefficients (final fit)**")
            st.caption(f"Change in {outcome} per 1 SD of log intake, holding controls and the other features fixed. "
                       "Associations, not causal effects.")
            fig = px.bar(c, x="coef", y="feature", orientation="h", color=(c["coef"] > 0).astype(str),
                         hover_data=["what", "cost"],
                         color_discrete_map={"True": config.COLOR_ACCENT, "False": config.COLOR_PRIMARY})
            fig.update_layout(height=max(320, 28 * len(c) + 100), showlegend=False,
                              xaxis_title=f"Coefficient (Δ {outcome})", yaxis_title="")
            fig.update_yaxes(categoryorder="array", categoryarray=list(c["feature"]))
            st.plotly_chart(fig, width="stretch", theme=None)

    with st.expander("What each selected feature is"):
        show = d[d["in_full"] == True][["feature", "what", "cost", "folds", "coef"]].rename(
            columns={"feature": "Feature", "what": "What it is", "cost": "Discursive cost", "folds": "Folds",
                     "coef": "Coefficient"})
        st.dataframe(show, width="stretch", hide_index=True)


def _hba1c_extras() -> None:
    d = load_result("hba1c_dropone")
    if d is None:
        return
    st.subheader("Which label nutrients matter for HbA1c?")
    st.caption("Out-of-fold R² lost when each nutrient, or a group of them, is dropped from the label model. "
               "Values near zero mean the model doesn't need it.")
    left, right = st.columns(2, gap="large")
    for col, kind, title in [(left, "nutrient", "Drop one nutrient"), (right, "group", "Drop a group")]:
        with col:
            x = d[d["kind"] == kind].sort_values("dR2_loss")
            fig = px.bar(x, x="dR2_loss", y="dropped", orientation="h", title=title,
                         color=(x["dR2_loss"] > 0).astype(str),
                         color_discrete_map={"True": config.COLOR_ACCENT, "False": config.COLOR_NEUTRAL})
            fig.update_layout(height=max(280, 30 * len(x) + 90), showlegend=False, xaxis_title="ΔR² loss",
                              yaxis_title="")
            st.plotly_chart(fig, width="stretch", theme=None)


def _notes(outcome: str, models: pd.DataFrame) -> None:
    by_key = models.set_index("key")
    with st.expander("How to read this (from the modeling notebook)", expanded=False):
        if outcome == "HbA1c":
            st.markdown(
                "- Controls alone explain most of what any model explains. The label adds only a sliver, and the "
                "83-feature model does no better than controls.\n"
                "- Alcoholic drinks was the first feature chosen in every fold and a single feature gave the best "
                "gain; performance fell as more features were added, which points to noise rather than signal.\n"
                "- Because the outcome fails the signal criteria, the notebook does not carry HbA1c into the "
                "frontier analysis."
            )
        else:
            st.markdown(
                "- The label beats controls by a small amount. Data-selected sets do clearly better, and gains "
                "plateau by about 7 to 13 features.\n"
                "- Water intake (MOIS) has a positive coefficient and alcohol a negative one. The notebook reads "
                "these as likely reverse causation and dieting behavior, not that water adds to waist size. "
                "Isoflavones and added vitamin E partly track nutrition shakes and bars.\n"
                "- The cost-aware knee keeps most of the gain using everyday foods, and its nested-CV estimate "
                "avoids the optimism of choosing the knee on the same folds."
            )
        st.caption("Diet is measured by 24-hour recall and outcomes at the same visit, so all results are "
                   "cross-sectional associations.")


# ---- page ------------------------------------------------------------------------------------------------------

def render() -> None:
    st.header("Predictive model results")
    choices = {k: v for k, v in config.MODEL_OUTCOMES.items() if load_result(f"{v[1]}_models") is not None}
    if not choices:
        empty_state(
            "Add the model results to see this tab.",
            "Run <code>export_results_cell.py</code> at the end of <code>modeling.ipynb</code>; it writes the CSV files "
            f"this tab reads into <code>{config.RESULTS_DIR}/</code>.",
        )
        return

    badges = {"WHtR": "main analysis", "HbA1c": "does not meet criteria"}
    outcome = st.radio("Outcome", list(choices), horizontal=True,
                       format_func=lambda k: f"{choices[k][0]}  ·  {badges[k]}" if k in badges else choices[k][0])
    label, prefix = choices[outcome]
    models = load_result(f"{prefix}_models")
    desc = features.description_map(load_dictionary())

    _criteria(outcome)
    st.subheader("How well does each feature set predict?")
    _r2_chart(models)
    _forest(models, outcome)
    _size_curve(prefix, outcome)
    if outcome == "WHtR":
        _frontier(models)
    if outcome == "HbA1c":
        _hba1c_extras()
    _selected(prefix, outcome, desc)
    _notes(outcome, models)
