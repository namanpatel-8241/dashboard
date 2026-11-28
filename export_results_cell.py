# ---------------------------------------------------------------------------------------------
# Paste this as the LAST cell of modeling.ipynb and run it after everything else.
# It writes the CSVs the dashboard reads into data/results/. Copy that folder into the repo.
# Variable names below are the ones used in modeling.ipynb; if you renamed anything, fix it here.
# ---------------------------------------------------------------------------------------------
import os
import numpy as np
import pandas as pd

OUT = "data/results"
os.makedirs(OUT, exist_ok=True)

B0, LAB = "B0 (control baseline) | 0 features", "FDA label | 13 features"
SHORT = {B0: "B0", LAB: "Label"}
KEY = ["B0", "Label", "Heuristic", "Selected", "Knee", "B1"]
LABELS = ["Baseline (controls only)", "FDA label", "Expert heuristic", "Data-selected (all prediction)",
          "Cost-aware knee", "All 83 features (ceiling)"]
NFEAT = [0, 13, 13, 13, 13, 83]


def models_table(target, models):
    """One row per model: raw metrics + paired comparisons against B0 and against the FDA label."""
    names = list(models)
    raw = raw_table(target, models).reindex(names)
    vs0 = comparison_table(target, models, B0)
    vsl = comparison_table(target, models, LAB)
    rows = []
    for name, key, label, nf in zip(names, KEY, LABELS, NFEAT):
        r = {"model": label, "key": key, "n_features": nf, **raw.loc[name].rename(
            {"R2": "R2", "RMSE": "RMSE", "MAE": "MAE"}).to_dict()}
        for tag, tab in (("B0", vs0), ("label", vsl)):
            if name in tab.index:
                t = tab.loc[name]
                r.update({f"dR2_vs_{tag}": t["dR2"], f"lo_vs_{tag}": t["lo"], f"hi_vs_{tag}": t["hi"],
                          f"result_vs_{tag}": t["result"]})
            else:
                r.update({f"dR2_vs_{tag}": np.nan, f"lo_vs_{tag}": np.nan, f"hi_vs_{tag}": np.nan,
                          f"result_vs_{tag}": "reference"})
        rows.append(r)
    return pd.DataFrame(rows)


def size_curve_table(target, curve_pred, fixed):
    a = delta_r2_curve(target, curve_pred, fixed["B0"])
    b = delta_r2_curve(target, curve_pred, fixed["Label"])
    return pd.DataFrame({"k": a.index, "dR2_vs_B0": a["dR2"].values, "lo_vs_B0": a["lo"].values,
                         "hi_vs_B0": a["hi"].values, "dR2_vs_label": b["dR2"].values,
                         "lo_vs_label": b["lo"].values, "hi_vs_label": b["hi"].values})


def selected_table(name, stab, coefs):
    t = stab.reset_index(names="feature").assign(set=name)
    t = t.merge(coefs["coef"].rename_axis("feature").reset_index(), on="feature", how="outer")
    t["set"] = name
    return t[["set", "feature", "folds", "cost", "in_full", "coef"]]


# ---------------- WHtR ----------------
models_w_out = models_table(yw, models_w)
models_w_out.round(4).to_csv(f"{OUT}/whtr_models.csv", index=False)

size_curve_table(yw, curve_pred_w, fixed_w).round(4).to_csv(f"{OUT}/whtr_size_curve.csv", index=False)

fr = front_vl[["cost", "dR2", "lo", "hi", "on_front"]].reset_index()
fr["is_knee"] = np.isclose(fr["gamma"], g_knee)
fr.to_csv(f"{OUT}/whtr_frontier.csv", index=False)

full_sel = front_w.loc[0, "features"]
full_knee = front_w.loc[g_knee, "features"]
pd.concat([
    selected_table("Selected", fold_stability(dw, yw, full_sel), full_fit_coefs(dw, yw, full_sel)),
    selected_table("Knee", fold_stability(dw, yw, full_knee, weights=1 + g_knee * w_cost),
                   full_fit_coefs(dw, yw, full_knee)),
]).to_csv(f"{OUT}/whtr_selected.csv", index=False)

nested_choices.reset_index(drop=True).to_csv(f"{OUT}/whtr_nested_knee.csv", index=False)

# ---------------- HbA1c ----------------
# 'models' / 'full_sel_h' are the HbA1c equivalents. Rename to match your HbA1c section if they differ.
models_h = {
    B0: oof[("B0", "ridge")], LAB: oof[("Label", "ridge")], "Heuristic": oof[("Heuristic", "ridge")],
    "Selected": oof[("Selected", "ridge")], "Knee": oof[("Selected", "ridge")], "B1": oof[("B1", "ridge")],
}
# HbA1c has no knee analysis; the dashboard hides that row when its comparison is missing.
models_h_out = models_table(y, models_h)
models_h_out = models_h_out[models_h_out["key"] != "Knee"]
models_h_out.round(4).to_csv(f"{OUT}/hba1c_models.csv", index=False)

fixed_h = {n: oof[(n, "ridge")] for n in ["B0", "Label", "Heuristic"]}
size_curve_table(y, curve_pred, fixed_h).round(4).to_csv(f"{OUT}/hba1c_size_curve.csv", index=False)

# Drop-one analysis on the label (same loop as the notebook)
base_mse = np.mean((y - oof[("Label", "ridge")]) ** 2)
var_y = y.var()
rows = [{"kind": "nutrient", "dropped": f, "dR2_loss": (np.mean((y - oof_predict(
    df, y, ["KCAL"] + cols([g for g in LABEL if g != f]), "ridge")) ** 2) - base_mse) / var_y} for f in LABEL]
rows += [{"kind": "block", "dropped": g, "dR2_loss": (np.mean((y - oof_predict(
    df, y, ["KCAL"] + cols([f for f in LABEL if f not in feats]), "ridge")) ** 2) - base_mse) / var_y}
    for g, feats in groups.items()]
pd.DataFrame(rows).round(4).to_csv(f"{OUT}/hba1c_dropone.csv", index=False)

# Selected features for HbA1c: set `full_sel_h` to the HbA1c gamma = 0 feature list from your notebook.
if "full_sel_h" in globals():
    selected_table("Selected", fold_stability(df, y, full_sel_h),
                   full_fit_coefs(df, y, full_sel_h)).to_csv(f"{OUT}/hba1c_selected.csv", index=False)

# ---------------- Does each outcome meet the criteria? ----------------
def crit_row(name, target, curve_pred_, oof_, n_lasso_, note):
    las = delta_r2_curve(target, {"x": oof_[("LassoCV", "ridge")]}, oof_[("B0", "ridge")]).iloc[0]
    c = delta_r2_curve(target, curve_pred_, oof_[("B0", "ridge")])
    best = c["dR2"].idxmax()
    sat = int(c.index[c["dR2"] >= c["dR2"].max() - 0.01][0])
    return {"outcome": name, "lasso_dR2": las["dR2"], "lasso_lo": las["lo"], "lasso_hi": las["hi"],
            "lasso_features_per_fold": ",".join(map(str, n_lasso_)), "best_k": int(best),
            "best_dR2": c["dR2"].max(), "saturation_k": sat, "meets_criteria": bool(las["lo"] > 0 and sat > 3),
            "note": note}

pd.DataFrame([
    crit_row("HbA1c", y, curve_pred, oof, n_lasso, "Edit this note"),
    crit_row("WHtR", yw, curve_pred_w, oof_w, n_lasso_w, "Edit this note"),
]).round(4).to_csv(f"{OUT}/outcome_criteria.csv", index=False)

print("Wrote:", sorted(os.listdir(OUT)))
