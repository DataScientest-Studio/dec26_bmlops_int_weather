"""Load data from databank and preprocess the features."""

import numpy as np
import pandas as pd
from pathlib import Path
import sqlite3

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PATH_DIR_DB = PROJECT_ROOT / "src/data/database"


def load_db():

    with sqlite3.connect(PATH_DIR_DB / "weather.db") as conn:
        df = pd.read_sql_query(
            "SELECT * FROM weather_observations",
            conn
        )
    return df

def preprocess_data(df):
    df = df.copy()

    # Make cyclic feature out of day_of_year, keep Date aswell for train/test split
    df["Date"] = pd.to_datetime(df["Date"])
    day = df["Date"].dt.day_of_year
    period = np.where(df["Date"].dt.is_leap_year, 366, 365)
    angle = 2 * np.pi * (day - 1) / period
    df["Date_sin"] = np.sin(angle)
    df["Date_cos"] = np.cos(angle)

    # Make One-Hot-Encoding to the categorical columns
    categorical_cols = [
        "Location",
        "WindGustDir",
        "WindDir9am",
        "WindDir3pm"
    ]
    df = pd.get_dummies(
        df,
        columns=categorical_cols,
        dtype=int,
        dummy_na=True
    )

    # Map strings of RainToday and RainTomorrow to 0 and 1
    df["RainToday"] = df["RainToday"].map({"Yes": 1, "No": 0})
    if "RainTomorrow" in df.columns:
        df["RainTomorrow"] = df["RainTomorrow"].map({"Yes": 1, "No": 0})

    return df

if __name__ == "__main__":
    df = load_db()
    df_pp = preprocess_data(df)
    print(df_pp.head())
    df_pp.dtypes.to_csv("src/data/raw/dtypes_pp.csv")
