import numpy as np
import pandas as pd
from pathlib import Path
import sqlite3

def load_db():

    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    DB_PATH = PROJECT_ROOT / "weather.db"
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(
            "SELECT * FROM weather_observations",
            conn
        )
    return df

def preprocess_data(df):

    #Make cyclic feature out of day_of_year, keep Date aswell for train/test split
    df["Date"] = pd.to_datetime(df["Date"])
    day = df["Date"].dt.day_of_year
    period = np.where(df["Date"].dt.is_leap_year, 366, 365)
    angle = 2 * np.pi * (day - 1) / period
    df["Date_sin"] = np.sin(angle)
    df["Date_cos"] = np.cos(angle)

    #Make One-Hot-Encoding to the categorical columns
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

    #map strings of RainToday and RainTomorrow to 0 and 1
    df["RainToday"] = df["RainToday"].map({"Yes": 1, "No": 0})
    df["RainTomorrow"] = df["RainTomorrow"].map({"Yes": 1, "No": 0})

    return df

if __name__ == "__main__":
    df = load_db()
    df_preprocessed = preprocess_data(df)
    print(df_preprocessed.head())
