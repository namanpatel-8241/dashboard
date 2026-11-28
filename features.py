"""Feature-set definitions, copied from the analysis notebooks (eda_andrew.ipynb / modeling.ipynb).

If a definition changes in the notebooks, update it here too.
All diet features are per-1,000-kcal densities, stored in the cohort as <NAME>_P1K.
"""
import pandas as pd

# The 13 nutrients on the FDA Nutrition Facts label that exist in FNDDS 2017-2018 (no trans fat).
# Every "Label" model also includes KCAL (calories).
LABEL = ["TFAT", "SFAT", "CHOL", "SODI", "CARB", "FIBE", "SUGR", "ADD_SUGARS", "PROT", "VD", "CALC", "IRON", "POTA"]

# 13 foods/nutrients chosen from the literature.
HEURISTIC = ["VEG_OTHER_NS", "G_WHOLE", "G_REFINED", "ADD_SUGARS", "F_WHOLE", "V_DRKGR", "LEGUMES",
             "PF_NUTSDS", "PF_MEAT", "PF_CUREDMEAT", "D_YOGURT", "PF_SEAFD_HI", "FL_TOT_ANTHOCYAN"]

# Candidate pool: 83 features the lasso may choose from.
POOL = [
    "PROT", "FIBE", "SFAT", "CHOL", "ATOC", "ATOA", "RET", "ACAR", "BCAR", "CRYP", "LYCO", "LZ", "VB1", "VB2",
    "NIAC", "VB6", "FA", "FF", "CHL", "VB12", "B12A", "VC", "VD", "VK", "CALC", "PHOS", "MAGN", "IRON", "ZINC",
    "COPP", "SODI", "POTA", "SELE", "CAFF", "THEO", "MOIS", "M161", "M181", "M201", "M221", "P182", "P183",
    "P184", "P204", "F_CITMLB", "F_OTHER", "F_JUICE", "V_DRKGR", "V_REDOR_TOMATO", "V_REDOR_OTHER",
    "V_STARCHY_POTATO", "V_STARCHY_OTHER", "V_OTHER", "G_WHOLE", "G_REFINED", "PF_MEAT", "PF_CUREDMEAT",
    "PF_POULT", "PF_SEAFD_HI", "PF_SEAFD_LOW", "PF_EGGS", "PF_SOY", "PF_NUTSDS", "D_MILK", "D_YOGURT",
    "D_CHEESE", "OILS", "SOLID_FATS", "ADD_SUGARS", "A_DRINKS", "FL_APIGEN", "FL_LUTEOL", "FL_ISORHAM",
    "FL_KAEMF", "FL_MYRIC", "FL_QUERCE", "FL_TOT_ANTHOCYAN", "FL_TOT_FLAVAN3OL", "FL_TOT_FLAVANONE",
    "FL_TOT_ISOFLAV", "LEGUMES", "MARINE_N3", "NATURAL_SUGR",
]

# "Discursive cost" (0-4) of each feature, from the EDA notebook's decisions log.
COST = {
    **dict.fromkeys(["F_CITMLB", "F_OTHER", "F_JUICE", "V_DRKGR", "V_REDOR_TOMATO", "V_REDOR_OTHER",
                     "V_STARCHY_POTATO", "V_OTHER", "LEGUMES", "PF_MEAT", "PF_CUREDMEAT", "PF_POULT",
                     "PF_EGGS", "PF_SOY", "PF_NUTSDS", "D_MILK", "D_YOGURT", "D_CHEESE", "A_DRINKS"], 0),
    **dict.fromkeys(["V_STARCHY_OTHER", "G_WHOLE", "G_REFINED", "PF_SEAFD_HI", "PF_SEAFD_LOW",
                     "OILS", "SOLID_FATS", "CAFF", "MARINE_N3"], 1),
    **dict.fromkeys(["PROT", "FIBE", "SFAT", "CHOL", "VD", "CALC", "IRON", "SODI", "POTA",
                     "ADD_SUGARS", "NATURAL_SUGR"], 2),
    **dict.fromkeys(["ATOC", "ATOA", "RET", "VB1", "VB2", "NIAC", "VB6", "FA", "FF", "CHL", "VB12",
                     "B12A", "VC", "VK", "PHOS", "MAGN", "ZINC", "COPP", "SELE", "MOIS"], 3),
    **dict.fromkeys(["ACAR", "BCAR", "CRYP", "LYCO", "LZ", "THEO",
                     "M161", "M181", "M201", "M221", "P182", "P183", "P184", "P204",
                     "FL_APIGEN", "FL_LUTEOL", "FL_ISORHAM", "FL_KAEMF", "FL_MYRIC", "FL_QUERCE",
                     "FL_TOT_ANTHOCYAN", "FL_TOT_FLAVAN3OL", "FL_TOT_FLAVANONE", "FL_TOT_ISOFLAV"], 4),
}
COST.update({"TFAT": 2, "CARB": 2, "SUGR": 2, "F_WHOLE": 0, "VEG_OTHER_NS": 0})

# Plain-English names for features that are not plain columns in the cohort file.
DERIVED_DESCRIPTIONS = {
    "MARINE_N3": "Marine omega-3 fats (EPA + DPA + DHA)",
    "NATURAL_SUGR": "Natural sugars (total minus added)",
    "LEGUMES": "Legumes (cup equivalents)",
    "F_WHOLE": "Whole fruit (citrus/melon/berry + other)",
    "VEG_OTHER_NS": "Other non-starchy vegetables (red/orange + other)",
}


def description_map(dictionary) -> dict:
    """feature name -> plain-English description, built from the data dictionary (dictionary may be None)."""
    m = dict(DERIVED_DESCRIPTIONS)
    m["KCAL"] = "Energy (calories)"
    if dictionary is not None:
        for col, desc in zip(dictionary["column"], dictionary["description"]):
            if col.endswith("_P1K"):
                m.setdefault(col[:-4], str(desc).replace(", per 1,000 kcal.", "").rstrip("."))
    return m


def cols(names):
    """Cohort column names (per-1,000-kcal densities) for feature names."""
    return [f"{n}_P1K" for n in names]


def feature_group(name: str) -> str:
    if name.startswith("FL_"):
        return "Flavonoid"
    if name.startswith(("F_", "V_", "G_", "PF_", "D_")) or name in (
        "OILS", "SOLID_FATS", "ADD_SUGARS", "A_DRINKS", "LEGUMES", "VEG_OTHER_NS", "F_WHOLE"
    ):
        return "Food group"
    return "Nutrient"


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Add the engineered density columns used in the notebooks (skips any whose inputs are missing)."""
    d = df.copy()

    def has(*c):
        return all(x in d.columns for x in c)

    if has("P205_P1K", "P225_P1K", "P226_P1K"):
        d["MARINE_N3_P1K"] = d["P205_P1K"] + d["P225_P1K"] + d["P226_P1K"]
    if has("SUGR_P1K", "ADD_SUGARS_P1K"):
        d["NATURAL_SUGR_P1K"] = (d["SUGR_P1K"] - 4.2 * d["ADD_SUGARS_P1K"]).clip(lower=0)
    if has("V_LEGUMES_P1K"):
        d["LEGUMES_P1K"] = d["V_LEGUMES_P1K"]
    if has("F_CITMLB_P1K", "F_OTHER_P1K"):
        d["F_WHOLE_P1K"] = d["F_CITMLB_P1K"] + d["F_OTHER_P1K"]
    if has("V_REDOR_TOTAL_P1K", "V_OTHER_P1K"):
        d["VEG_OTHER_NS_P1K"] = d["V_REDOR_TOTAL_P1K"] + d["V_OTHER_P1K"]
    return d
