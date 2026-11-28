"""Central project settings. Edit this file first.

Data files the dashboard looks for (all optional; tabs show instructions for whatever is missing):
  data/analytic_cohort.csv        cohort from combining.ipynb       -> Exploratory analysis + Clustering tabs
  data/data_dictionary.csv        column descriptions               -> Overview tab
  data/results/*.csv              exported from modeling.ipynb      -> Predictive model tab
"""

APP_TITLE = "Do FDA Label Nutrients Predict Health?"
APP_SUBTITLE = (
    "Do the 13 nutrients on the Nutrition Facts label predict health outcomes as well as other combinations "
    "of what people eat? NHANES 2017–2018, 3,286 US adults."
)

# --- Data paths ----------------------------------------------------------------
COHORT_PATH = "data/analytic_cohort.csv"
DICTIONARY_PATH = "data/data_dictionary.csv"
RESULTS_DIR = "data/results"

SEED = 6021  # same seed as the notebooks

# --- Outcomes (column -> label) --------------------------------------------------
OUTCOMES = {
    "LBXGH": "HbA1c (%)",
    "WHTR": "Waist-to-height ratio",
    "BMXWAIST": "Waist circumference (cm)",
    "BMXBMI": "BMI (kg/m²)",
    "LBXHSCRP": "C-reactive protein (mg/L)",
    "LBDHDD": "HDL cholesterol (mg/dL)",
    "LBXTC": "Total cholesterol (mg/dL)",
    "SBP": "Systolic BP (mm Hg)",
    "DBP": "Diastolic BP (mm Hg)",
}

# Outcomes that have exported modeling results: key -> (label, results-file prefix)
MODEL_OUTCOMES = {
    "WHtR": ("Waist-to-height ratio", "whtr"),
    "HbA1c": ("HbA1c", "hba1c"),
}

# Controls used in every model
CONTROLS_NUM = ["RIDAGEYR", "INDFMPIR", "MET_MIN_WK", "SED_MIN"]
CONTROLS_CAT = ["RIAGENDR", "RIDRETH3", "DMDEDUC2", "SMOKING", "FSDHH"]

# --- Cohort construction (from the data dictionary) --------------------------------
COHORT_FLOW = [
    ("All NHANES 2017–2018 participants", 9254),
    ("Adults 20+", 5569),
    ("Has HbA1c", 5018),
    ("Reliable dietary recall", 4561),
    ("Not pregnant", 4518),
    ("No diagnosed diabetes", 3790),
    ("No insulin or diabetes pills", 3730),
    ("Plausible energy intake", 3286),
]

# --- Colors (charts). UI colors live in theme.py. --------------------------------
COLOR_PRIMARY = "#4F5BD5"    # indigo
COLOR_SECONDARY = "#A9B3F2"  # soft indigo
COLOR_ACCENT = "#F08A5D"     # warm coral
COLOR_TEAL = "#2BB5A0"
COLOR_NEUTRAL = "#94A3B8"    # slate
COLOR_SEQUENCE = ["#4F5BD5", "#F08A5D", "#2BB5A0", "#A78BFA", "#F2C14E", "#64748B", "#E5707E", "#38BDF8"]
DIVERGING = ["#4F5BD5", "#F4F6FB", "#F08A5D"]  # heatmaps (low, mid, high)

# Feature-set colors used across the dashboard
COLOR_LABEL = COLOR_ACCENT       # FDA label
COLOR_HEURISTIC = COLOR_TEAL     # expert heuristic
COLOR_SELECTED = COLOR_PRIMARY   # data-selected
COLOR_OTHER = "#CBD5E1"
