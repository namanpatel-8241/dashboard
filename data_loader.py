"""Data loading. Uses your CSV if present, otherwise generates synthetic demo data."""
import os

import numpy as np
import pandas as pd
import streamlit as st

import config


def _make_demo_data(n: int = 1500) -> pd.DataFrame:
    """Synthetic data so the dashboard runs before real data is added."""
    rng = np.random.default_rng(config.RANDOM_STATE)
    cal = rng.normal(2000, 450, n).clip(900, 4000)
    scale = cal / 2000

    df = pd.DataFrame(
        {
            "calories": cal,
            "total_fat_g": rng.normal(75, 20, n) * scale,
            "saturated_fat_g": rng.normal(25, 8, n) * scale,
            "trans_fat_g": rng.gamma(2, 0.6, n),
            "cholesterol_mg": rng.normal(280, 90, n) * scale,
            "sodium_mg": rng.normal(3400, 900, n) * scale,
            "total_carbs_g": rng.normal(250, 55, n) * scale,
            "fiber_g": rng.normal(16, 6, n),
            "total_sugars_g": rng.normal(95, 30, n) * scale,
            "added_sugars_g": rng.normal(65, 25, n) * scale,
            "protein_g": rng.normal(80, 20, n) * scale,
            "vitamin_d_mcg": rng.gamma(3, 2, n),
            "calcium_mg": rng.normal(950, 280, n),
            "iron_mg": rng.normal(14, 4, n),
            "potassium_mg": rng.normal(2800, 700, n),
            "vitamin_c_mg": rng.gamma(3, 30, n),
            "vitamin_a_mcg": rng.gamma(3, 280, n),
            "vitamin_e_mg": rng.normal(9, 3, n),
            "vitamin_b12_mcg": rng.gamma(3, 1, n),
            "folate_mcg": rng.normal(420, 120, n),
            "magnesium_mg": rng.normal(310, 85, n),
            "zinc_mg": rng.normal(11, 3, n),
            "phosphorus_mg": rng.normal(1250, 300, n),
            "omega3_g": rng.gamma(2, 0.5, n),
            "caffeine_mg": rng.gamma(2, 90, n),
        }
    ).clip(lower=0)

    # Made-up relationship: label nutrients matter, but so do a few non-label ones.
    z = (
        0.9 * (df["sodium_mg"] - 3400) / 900
        + 0.7 * (df["added_sugars_g"] - 65) / 25
        - 0.6 * (df["fiber_g"] - 16) / 6
        - 0.5 * (df["potassium_mg"] - 2800) / 700
        - 0.6 * (df["magnesium_mg"] - 310) / 85
        - 0.5 * (df["omega3_g"] - 1) / 0.7
        + rng.normal(0, 1.1, n)
    )
    df[config.TARGET] = (z > np.quantile(z, 0.7)).astype(int)
    return df.round(2)


@st.cache_data(show_spinner=False)
def load_data() -> tuple[pd.DataFrame, bool]:
    """Returns (dataframe, is_demo)."""
    if os.path.exists(config.DATA_PATH):
        return pd.read_csv(config.DATA_PATH), False
    return _make_demo_data(), True


def available_features(df: pd.DataFrame, features: list[str]) -> list[str]:
    """Keep only features that actually exist in the dataframe."""
    return [f for f in features if f in df.columns]
