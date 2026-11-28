"""Tab 1: project overview, cohort, data sources and data dictionary."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
import features
from data_loader import load_result
from theme import card, note


def _headline_results() -> None:
    """Three headline cards, computed from the exported results (skipped if they aren't there yet)."""
    crit = load_result("outcome_criteria")
    wm = load_result("whtr_models")
    if crit is None or wm is None:
        return
    st.subheader("Headline results")
    c1, c2, c3 = st.columns(3, gap="medium")

    hb = crit[crit["outcome"] == "HbA1c"]
    if len(hb):
        r = hb.iloc[0]
        with c1:
            card(
                "HbA1c",
                '<span class="tag-bad">Not enough diet signal</span>' if not r.meets_criteria
                else '<span class="tag-good">Diet signal found</span>',
                f"A lasso-chosen diet model improved on controls alone by ΔR² {r.lasso_dR2:.3f} "
                f"(95% CI {r.lasso_lo:.3f} to {r.lasso_hi:.3f}). {r.note}.",
            )
    by_key = wm.set_index("key")
    if {"Label", "Selected", "Knee"} <= set(by_key.index):
        lab, sel, knee = by_key.loc["Label"], by_key.loc["Selected"], by_key.loc["Knee"]
        with c2:
            card(
                "Waist-to-height ratio: the FDA label",
                f'<span class="tag-mid">Small gain over controls</span>',
                f"ΔR² {lab.dR2_vs_B0:.3f} over a controls-only baseline "
                f"(95% CI {lab.lo_vs_B0:.3f} to {lab.hi_vs_B0:.3f}); out-of-fold R² {lab.R2:.3f}.",
            )
        with c3:
            card(
                "Waist-to-height ratio: better sets exist",
                f'<span class="tag-good">+{sel.dR2_vs_label:.3f} ΔR² over the label</span>',
                f"The best 13-feature set beats the label (95% CI {sel.lo_vs_label:.3f} to {sel.hi_vs_label:.3f}). "
                f"A cost-aware set that uses everyday foods keeps +{knee.dR2_vs_label:.3f}.",
            )
    st.write("")


def render(df, dictionary) -> None:
    st.header("Project overview")

    # --- Question + KPIs ----------------------------------------------------------------
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("The question")
        st.write(
            "The FDA Nutrition Facts label lists a fixed set of nutrients. This project asks whether those "
            "nutrients are the ones that best predict health, or whether a different set of diet features "
            "does better. Every diet model gets the same budget (calories plus 13 features), so the "
            "comparison is fair."
        )
        st.write(
            "Diet comes from 24-hour recalls of 3,286 US adults without diagnosed diabetes (NHANES 2017–2018), "
            "turned into nutrient, food-group and flavonoid intakes per 1,000 kcal. Models predict two health "
            "outcomes, **HbA1c** and **waist-to-height ratio (WHtR)**, after controlling for age, sex, "
            "race/ethnicity, education, income, food security, smoking and physical activity."
        )
    with right:
        k1, k2 = st.columns(2)
        k1.metric("Adults in cohort", f"{config.COHORT_FLOW[-1][1]:,}")
        k2.metric("Candidate features", len(features.POOL))
        k3, k4 = st.columns(2)
        k3.metric("Label nutrients", len(features.LABEL))
        k4.metric("CV folds", 5)

    _headline_results()

    # --- Cohort funnel ------------------------------------------------------------------
    st.subheader("Who is in the study")
    steps, counts = zip(*config.COHORT_FLOW)
    fig = go.Figure(go.Funnel(
        y=list(steps), x=list(counts), textinfo="value+percent initial",
        marker=dict(color=config.COLOR_PRIMARY, line=dict(width=0)),
        connector=dict(fillcolor="#E8ECFF"),
    ))
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch", theme=None)

    # --- Data sources ------------------------------------------------------------------
    st.subheader("Where the data come from")
    a, b, c = st.columns(3, gap="medium")
    with a:
        card("NHANES 2017–2018", "",
             "<ul><li>Demographics and 24-hour dietary recalls (two days)</li>"
             "<li>Outcomes: HbA1c, HDL, total cholesterol, hs-CRP, BMI, waist, blood pressure</li>"
             "<li>Questionnaires: diabetes, smoking, physical activity, food security</li></ul>")
    with b:
        card("USDA FPED", "",
             "<ul><li>Food-group equivalents (fruit, vegetables, grains, protein foods, dairy, oils, "
             "added sugars, solid fats, alcohol)</li><li>Linked to each food eaten by its 8-digit food code</li></ul>")
    with c:
        card("USDA Flavonoid Database", "",
             "<ul><li>Flavonoid compounds and class totals per food</li>"
             "<li>About 90% of non-zero values are imputed, not directly measured</li></ul>")
    st.write("")
    note(
        "<b>How diet is built:</b> each food is scaled by grams eaten and summed to daily totals, then averaged "
        "over reliable recall days. Densities are the daily mean divided by mean energy in thousands of kcal "
        "(columns ending <code>_P1K</code>). Models use <code>log1p</code> of each density, standardized."
    )

    # --- Models compared ------------------------------------------------------------------
    st.subheader("What the models compare")
    models = pd.DataFrame(
        [
            ["Baseline (B0)", "None", "Controls only: how much the demographics and lifestyle already explain."],
            ["FDA label", "Calories + 13 label nutrients",
             "Total fat, saturated fat, cholesterol, sodium, carbohydrate, fiber, total and added sugars, protein, "
             "vitamin D, calcium, iron, potassium. Trans fat isn't in the food database."],
            ["Expert heuristic", "Calories + 13 foods", "Foods and food groups chosen from the nutrition literature."],
            ["Data-selected", "Calories + 13 chosen by lasso",
             "The 13 features that predict best from the 83-feature pool (pure prediction)."],
            ["Cost-aware knee", "Calories + 13 chosen by cost-weighted lasso",
             "Trades a little accuracy for features that are easier to talk about; picked at the knee of the frontier."],
            ["All 83 (ceiling)", "Calories + 83 features", "Everything in the pool: an upper bound on what diet can add."],
        ],
        columns=["Model", "Diet features", "Idea"],
    )
    st.dataframe(models, width="stretch", hide_index=True)

    st.subheader("How results are judged")
    st.markdown(
        "- **Out-of-fold R²** from 5-fold cross-validation (folds stratified by HbA1c group). Selection and "
        "preprocessing are re-fit inside each training fold.\n"
        "- **ΔR² with a paired bootstrap 95% interval** compares two models on the same people. An "
        "interval entirely above zero means better; below zero means worse.\n"
        "- **Outcome must show diet signal first:** a lasso-chosen model must beat the controls-only baseline "
        "with a 95% interval above zero, ideally saturating beyond 3 features.\n"
        "- **Discursive cost (0–4)** scores how hard a feature is to talk about in everyday language, "
        "from household foods like yogurt (0) to specific compounds like flavonoids (4). "
        "The label totals 26 and the heuristic 9."
    )

    # --- Data dictionary --------------------------------------------------------------------
    st.subheader("Data dictionary")
    if dictionary is None:
        note(f"Add <code>{config.DICTIONARY_PATH}</code> to browse every column.")
        return
    f1, f2 = st.columns([2, 3])
    groups = sorted(dictionary["group"].unique())
    picked = f1.multiselect("Column group", groups, placeholder="All groups")
    query = f2.text_input("Search columns and descriptions", placeholder="e.g. sodium, HbA1c, flavonoid")
    view = dictionary
    if picked:
        view = view[view["group"].isin(picked)]
    if query:
        q = query.lower()
        view = view[view["column"].str.lower().str.contains(q, regex=False)
                    | view["description"].str.lower().str.contains(q, regex=False)]
    st.caption(f"{len(view):,} of {len(dictionary):,} columns")
    st.dataframe(view[["column", "description", "units", "group", "source", "notes"]],
                 width="stretch", hide_index=True, height=360)
