"""Load data from databank and preprocess the features."""

import numpy as np
import pandas as pd
import sqlite3

from src.config import PATH_DIR_DB, NAME_DB


def load_db():
    rename_map = {
        "date": "Date",
        "location": "Location",
        "mintemp": "MinTemp",
        "maxtemp": "MaxTemp",
        "rainfall": "Rainfall",
        "evaporation": "Evaporation",
        "sunshine": "Sunshine",
        "windgustdir": "WindGustDir",
        "windgustspeed": "WindGustSpeed",
        "winddir9am": "WindDir9am",
        "winddir3pm": "WindDir3pm",
        "windspeed9am": "WindSpeed9am",
        "windspeed3pm": "WindSpeed3pm",
        "humidity9am": "Humidity9am",
        "humidity3pm": "Humidity3pm",
        "pressure9am": "Pressure9am",
        "pressure3pm": "Pressure3pm",
        "cloud9am": "Cloud9am",
        "cloud3pm": "Cloud3pm",
        "temp9am": "Temp9am",
        "temp3pm": "Temp3pm",
        "raintoday": "RainToday",
        "raintomorrow": "RainTomorrow",
    }
    with sqlite3.connect(PATH_DIR_DB / f"{NAME_DB}.db") as conn:
        df = pd.read_sql_query("SELECT * FROM weather_data", conn)
    return df.rename(columns=rename_map)

def preprocess_data(df):
    df = df.copy()

    # Convert dates if not already in datetime format
    if not pd.api.types.is_datetime64_any_dtype(df["Date"]):
        df["Date"] = pd.to_datetime(df["Date"], format="mixed")

    # Create cyclic features from the day of the year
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
