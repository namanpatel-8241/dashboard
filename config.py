"""Central project settings. Edit this file first when you plug in your real data."""

APP_TITLE = "Nutrients & Health Outcome"
APP_SUBTITLE = "Do the nutrients on the FDA label predict well, or is there a better combination?"

# --- Data -------------------------------------------------------------------
# If this CSV exists it is used; otherwise the app falls back to synthetic demo data.
DATA_PATH = "data/nutrition_data.csv"

# Name of the outcome column (binary: 0/1). Change to match your dataset.
TARGET = "health_outcome"
TARGET_LABEL = "Health outcome (1 = condition present)"

# Nutrients that appear on the FDA Nutrition Facts label.
FDA_LABEL_FEATURES = [
    "calories",
    "total_fat_g",
    "saturated_fat_g",
    "trans_fat_g",
    "cholesterol_mg",
    "sodium_mg",
    "total_carbs_g",
    "fiber_g",
    "total_sugars_g",
    "added_sugars_g",
    "protein_g",
    "vitamin_d_mcg",
    "calcium_mg",
    "iron_mg",
    "potassium_mg",
]

# Nutrients NOT required on the label, which we test as potential extra predictors.
OTHER_FEATURES = [
    "vitamin_c_mg",
    "vitamin_a_mcg",
    "vitamin_e_mg",
    "vitamin_b12_mcg",
    "folate_mcg",
    "magnesium_mg",
    "zinc_mg",
    "phosphorus_mg",
    "omega3_g",
    "caffeine_mg",
]

ALL_FEATURES = FDA_LABEL_FEATURES + OTHER_FEATURES

RANDOM_STATE = 42

# --- Theme colors (used by charts) -------------------------------------------
COLOR_PRIMARY = "#3B6E8F"    # muted steel blue
COLOR_SECONDARY = "#8FA9BA"  # soft blue-grey
COLOR_ACCENT = "#C27C5A"     # muted terracotta
COLOR_NEUTRAL = "#9AA5B1"
COLOR_SEQUENCE = ["#3B6E8F", "#C27C5A", "#6B9080", "#8E7DBE", "#D4A84F", "#7A8B99", "#B5656B", "#5F8DA8"]
